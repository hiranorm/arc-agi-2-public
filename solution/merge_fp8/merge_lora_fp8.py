#!/usr/bin/env python3
"""exp157: sft126 の LoRA を Qwen3.8-27B の公式 FP8 に焼き込む（層ごと・CPU）。

    ~/exp157_merge_tmp/venv/bin/python experiments/exp157/merge_lora_fp8.py --layers 3 0      # 試し（2 層）
    ~/exp157_merge_tmp/venv/bin/python experiments/exp157/merge_lora_fp8.py --layers all

- 本番の重み = HF `Qwen/Qwen3.8-27B-FP8`（rev 017b9c7・層ごとのファイル layers-N.safetensors）。adapter の対象（q/k/v/o・in_proj_qkv/z・out_proj・
  gate/up/down）は全部 FP8 E4M3 の 128 × 128 ブロック・scale（`weight_scale_inv`）は BF16・dequant = w8 × scale（exp101 / exp105）
- adapter（exp126 の sft126・sha 59b22adf0ecc）は bf16 の `Qwen/Qwen3.8-27B`（rev 1d4bf0f）の上で学習 → ΔW = (α / r)·B·A（α 32・r 16・rslora なし）
- 焼き込み: **公式の scale を変えずに** q = fp8(clamp((W_bf16 + ΔW) / (amax_block(W_bf16) / 448), ±448))（割り算は float32 = 公式の作り方・保存の scale は公式の BF16）。ΔW が刻みを越えない要素は公式の値のまま残る
  （FP8 の重みに直接足すと、公式の値は既に格子の上にあるので ΔW の大半が丸めで消える = その経路は使わない）
- bf16 の W は shard の header から位置を出して、必要な tensor だけ HTTP の range で取る（ディスクに残さない）
- 出力: out_dir/layers-N.safetensors（公式の層ファイルの全 tensor を、対象の weight だけ差し替えて書く・scale は公式のまま）・
  report.json（tensor ごとの検算）
- 検算（tensor ごと）:
  - g1_exact = 同じ式で W_bf16 だけを量子化したものが公式の FP8 の byte と一致する割合（式と bf16 の元が公式と同じかの確かめ）・scale_eq = BF16(amax / 448) = 公式の scale の割合
  - retention = <dq(merged) − dq(公式), ΔW> / ‖ΔW‖²（1 に近いほど ΔW が平均で残る）・flip = 公式から値が変わった要素の割合
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request

import torch
from safetensors.torch import load_file, save_file

FP8_REPO, FP8_REV = "Qwen/Qwen3.8-27B-FP8", "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
BF_REPO, BF_REV = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
FP8_MAX = 448.0
BLOCK = 128
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ADAPTER = os.path.join(ROOT, "experiments/exp126/runs/colab/sft126_ds_v1/adapter_vllm")
ADAPTER_SHA = "59b22adf0ecc"
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "F16": torch.float16}


def url(repo, rev, fn):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"


def http_range(u: str, a: int, b: int, tries: int = 5) -> bytes:
    """[a, b]（両端を含む）の byte を取る"""
    for t in range(tries):
        try:
            req = urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) != b - a + 1:
                raise IOError(f"short read {len(data)} != {b - a + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            if t == tries - 1:
                raise
            print(f"  retry {t + 1}: {e}", file=sys.stderr, flush=True)
            time.sleep(3 * (t + 1))


def st_header(u: str) -> tuple[dict, int]:
    n = struct.unpack("<Q", http_range(u, 0, 7))[0]
    return json.loads(http_range(u, 8, 7 + n)), 8 + n


def fetch_tensor(u: str, hdr: dict, base: int, key: str) -> torch.Tensor:
    m = hdr[key]
    s, e = m["data_offsets"]
    b = http_range(u, base + s, base + e - 1)
    return torch.frombuffer(bytearray(b), dtype=DT[m["dtype"]]).reshape(m["shape"]).clone()


def load_adapter(path: str = ADAPTER) -> tuple[dict, float]:
    f = os.path.join(path, "adapter_model.safetensors")
    sha = hashlib.sha1(open(f, "rb").read()).hexdigest()[:12]
    assert sha == ADAPTER_SHA, sha
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern"), cfg
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(f)
    pairs = {}
    for k in sd:
        if ".lora_A." not in k:
            continue
        tgt = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
        pairs[tgt] = (sd[k], sd[k.replace(".lora_A.", ".lora_B.")])
    assert 2 * len(pairs) == len(sd), (len(pairs), len(sd))
    return pairs, scale


def quant_with_scale(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """w [out, in]（float32）を、与えた block の scale（[ceil(out/128), ceil(in/128)]・割り算は float32）で FP8 E4M3 に"""
    out, inn = w.shape
    sf = s.float().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:out, :inn]
    return (w / sf).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def block_scale32(w: torch.Tensor) -> torch.Tensor:
    """公式の量子化の scale: block の amax / 448 を float32 のまま（保存は BF16 に丸めた値 = weight_scale_inv）。
    層 3 の実測: bf16 の W を BF16 の scale で割ると公式と 98.4% 一致・float32 の amax / 448 で割ると 99.9%（残りは公式の元が bf16 より細かい公算）"""
    out, inn = w.shape
    wp = torch.nn.functional.pad(w.float(), (0, (-inn) % BLOCK, 0, (-out) % BLOCK))
    bo, bi = wp.shape[0] // BLOCK, wp.shape[1] // BLOCK
    return (wp.view(bo, BLOCK, bi, BLOCK).abs().amax(dim=(1, 3)) / FP8_MAX).clamp_min(1e-12)


def dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out, inn = q.shape
    return q.float() * s.float().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:out, :inn]


def merge_tensor(w_bf: torch.Tensor, q_off: torch.Tensor, s_off: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float) -> tuple[torch.Tensor, dict]:
    assert q_off.dtype == torch.float8_e4m3fn and s_off.dtype == torch.bfloat16, (q_off.dtype, s_off.dtype)
    w = w_bf.float()
    dW = scale * (B.float() @ A.float())
    assert dW.shape == w.shape == q_off.shape, (dW.shape, w.shape, q_off.shape)
    s32 = block_scale32(w)
    s_eq = float((s32.to(torch.bfloat16) == s_off).float().mean())   # 公式の scale = BF16(amax(W_bf16) / 448) か
    q0 = quant_with_scale(w, s32)
    g1 = float((q0.view(torch.uint8) == q_off.view(torch.uint8)).float().mean())
    q1 = quant_with_scale(w + dW, s32)                                  # scale は公式のまま（block の amax は W から）
    d_eff = dequant(q1, s_off) - dequant(q_off, s_off)
    nd = float((dW * dW).sum())
    st = {"g1_exact": g1, "scale_eq": s_eq, "flip": float((q1.view(torch.uint8) != q_off.view(torch.uint8)).float().mean()),
          "retention": float((d_eff * dW).sum()) / max(nd, 1e-30),
          "rel_noise": float((d_eff - dW).norm()) / max(nd ** 0.5, 1e-30),
          "dW_rms": float(dW.pow(2).mean().sqrt()), "w_rms": float(w.pow(2).mean().sqrt()),
          "clamped": float(((w + dW).abs() / s32.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:w.shape[0], :w.shape[1]] > FP8_MAX).float().mean())}
    return q1, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", nargs="+", required=True)
    ap.add_argument("--work", default=os.path.expanduser("~/exp157_merge_tmp"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    out_dir, fp8_dir = os.path.join(args.work, "out"), os.path.join(args.work, "fp8_src")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fp8_dir, exist_ok=True)
    pairs, scale = load_adapter()
    fidx = json.load(urllib.request.urlopen(url(FP8_REPO, FP8_REV, "model.safetensors.index.json")))["weight_map"]
    bidx = json.load(urllib.request.urlopen(url(BF_REPO, BF_REV, "model.safetensors.index.json")))["weight_map"]
    missing = [k for k in pairs if k not in fidx or k not in bidx or (k[:-len("weight")] + "weight_scale_inv") not in fidx]
    assert not missing, missing[:5]
    layers = sorted({int(k.split(".layers.")[1].split(".")[0]) for k in pairs}) if args.layers == ["all"] else [int(x) for x in args.layers]
    hdrs = {}
    rep_path = os.path.join(out_dir, "report.json")
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {"scale": scale, "fp8": [FP8_REPO, FP8_REV], "bf16": [BF_REPO, BF_REV],
                                                                       "adapter_sha": ADAPTER_SHA, "layers": {}}
    for L in layers:
        fn = f"layers-{L}.safetensors"
        dst = os.path.join(out_dir, fn)
        if str(L) in report["layers"] and os.path.exists(dst):
            print(f"layer {L}: done（skip）", flush=True)
            continue
        t0 = time.time()
        keys = sorted(k for k in pairs if f".layers.{L}." in k)
        assert {fidx[k] for k in keys} == {fn}, {fidx[k] for k in keys}
        src = os.path.join(fp8_dir, fn)
        if not os.path.exists(src):
            urllib.request.urlretrieve(url(FP8_REPO, FP8_REV, fn), src + ".part")
            os.replace(src + ".part", src)
        sd = load_file(src)
        shards = sorted({bidx[k] for k in keys})
        for sh in shards:
            if sh not in hdrs:
                hdrs[sh] = st_header(url(BF_REPO, BF_REV, sh))
        with cf.ThreadPoolExecutor(args.threads) as ex:
            futs = {k: ex.submit(fetch_tensor, url(BF_REPO, BF_REV, bidx[k]), hdrs[bidx[k]][0], hdrs[bidx[k]][1], k) for k in keys}
            wbf = {k: f.result() for k, f in futs.items()}
        t_dl = time.time() - t0
        st = {}
        for k in keys:
            sk = k[:-len("weight")] + "weight_scale_inv"
            A, B = pairs[k]
            q1, st[k] = merge_tensor(wbf[k], sd[k], sd[sk], A, B, scale)
            sd[k] = q1.contiguous()
        save_file(sd, dst + ".part", metadata={"format": "pt"})
        os.replace(dst + ".part", dst)
        os.remove(src)
        report["layers"][str(L)] = {"tensors": st, "bytes": os.path.getsize(dst), "dl_s": round(t_dl, 1), "total_s": round(time.time() - t0, 1)}
        json.dump(report, open(rep_path + ".tmp", "w"), indent=1)
        os.replace(rep_path + ".tmp", rep_path)
        g1 = min(v["g1_exact"] for v in st.values())
        ret = [v["retention"] for v in st.values()]
        print(f"layer {L}: {len(keys)} tensors  g1_min {g1:.6f}  retention {min(ret):.3f}..{max(ret):.3f}  "
              f"flip {max(v['flip'] for v in st.values()):.4f}  dl {t_dl:.0f}s  total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
