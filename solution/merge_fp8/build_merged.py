#!/usr/bin/env python3
"""exp157 の notebook を生成する: exp156（exp155 ＋ A ＋ NCCL_BUFFSIZE）の LoRA を、焼き込んだ FP8 の層（dataset）に置き換える。

    python3 experiments/exp157/build_merged.py   # → notebooks/exp157_merged_l4.ipynb + .kernel-metadata.json

- exp156 の notebook との差: INTRO・main を呼ぶセル（cell 13）の main の直前（SPEED_BLOCK の後）に MERGE_BLOCK・metadata（slug・model を 1 つ足す）
- v2（10-31）: 焼き込み版の置き場を dataset から Kaggle Models に替えた（commit v1 で dataset = FUSE.GCSFUSE・vLLM の自動先読みが無効で読み込み 727 s）。
  1 instance は 50 ファイルまでなので 2 instance に分け、層ファイルは manifest の dir と目印 exp157_part.json の dir から探す（どちらか 1 つにだけあること）。commit だけ、準備に失敗したら止める
- MERGE_BLOCK:
  - /tmp/q27b_merged に公式の FP8 の dir の全ファイルを symlink し、layers-N.safetensors（64 本）だけを焼き込んだ版に差し替える
    （manifest の adapter の sha・本数・大きさ・safetensors の header のキー / dtype / 形が公式と同じこと・焼き込みで触っていない tensor が公式と byte で同じこと）
  - 起動の候補 = [焼き込み版 × exp156 の 6 候補（LoRA の引数を外す）] ＋ [今の LoRA の経路 × 6 候補（予備・exp156 と同じ）]
    予備は env の印（Q27B_MDIR・Q27B_SERVED）で、vllm serve の dir と served-model-name だけを Popen の手前で差し替える
  - 焼き込み版の served-model-name は q27b（要求の model 名は今と同じ）
  - どこかで例外 → 何も変えない（exp156 と同じ LoRA の経路）
  - commit だけ: サーバが上がったら、LoRA の preflight と同じ 255 トークンの prompt_logprobs を q27b で 2 回・温度 0 の 32 トークン → merge_preflight.json
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("build_speed_exp156", os.path.join(EXP, "exp156", "build_speed.py"))
E156 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E156)

NB_DIR = os.path.join(HERE, "notebooks")
NAME, SLUG = "exp157_merged_l4", "arc-agi2-exp157-merged-l4"
DATASET = "hiranorm/arc2-exp157-q27b-sft126-merged-fp8"   # v1 の置き場（FUSE.GCSFUSE → vLLM の自動先読みが無効・読み込み 727 s）
# v2 の置き場（Kaggle Models = NFS → 自動先読み・公式の重みと同じ）。1 instance は 50 ファイルまで → 層 0〜31 ＋ manifest ＋ report（a）と層 32〜63 ＋ 目印 exp157_part.json（b）
MODELS = ["hiranorm/arc2-exp157-q27b-sft126-merged-fp8/PyTorch/merged-a/1", "hiranorm/arc2-exp157-q27b-sft126-merged-fp8/PyTorch/merged-b/1"]
MAIN_CALL = E156.MAIN_CALL

MERGE_BLOCK = '''# exp157: sft126 の LoRA を焼き込んだ FP8 の層（dataset・exp157/merge_lora_fp8.py）で起動する（LoRA の kernel = 1 歩の ~4.7%・exp148 の profiler）。
# 焼き込み版の 6 候補の後に、今の LoRA の経路の 6 候補を予備に残す。準備のどこかで例外 → 何も変えない（exp156 と同じ）。
import copy, glob, json, os, struct, threading, time, urllib.request  # noqa: E401
import subprocess as _subprocess_real
import submit_main as _sm_mod

# LoRA の節が足した引数 = ["--enable-lora", "--max-lora-rank", r, "--max-loras", "1", "--lora-modules", "q27b=<dir>"]（7 個）


def _st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def _st_keys(path):
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in _st_header(path)[0].items()}


def _same_untouched(merged, official, modified):
    """焼き込みで触っていない tensor（scale・norm・conv など）が公式と byte で同じ = 焼き込みの元の版（HF rev 017b9c7）と Kaggle の公式が同じ（実施前レビュー 🟡）"""
    hm, bm = _st_header(merged)
    ho, bo = _st_header(official)
    n = 0
    with open(merged, "rb") as fm, open(official, "rb") as fo:
        for k in sorted(hm):
            if k in modified:
                continue
            (a1, b1), (a2, b2) = hm[k]["data_offsets"], ho[k]["data_offsets"]
            fm.seek(bm + a1)
            fo.seek(bo + a2)
            assert fm.read(b1 - a1) == fo.read(b2 - a2), k
            n += 1
    return n


def _assemble_merged(official, out="/tmp/q27b_merged"):
    man_p = sorted(glob.glob("/kaggle/input/**/exp157_manifest.json", recursive=True))
    assert len(man_p) == 1, man_p
    mdir = os.path.dirname(man_p[0])
    mdirs = [mdir] + [os.path.dirname(p) for p in sorted(glob.glob("/kaggle/input/**/exp157_part.json", recursive=True))]   # v2: Models の 2 instance
    man = json.load(open(man_p[0]))
    assert man["adapter_sha"] == LORA_SHA, man["adapter_sha"]
    files = man["files"]
    modified = set(man["modified"])
    assert len(files) == 64 and all(n.startswith("layers-") for n in files), len(files)
    assert len(modified) == 400, len(modified)
    n_same = 0
    names = sorted(os.listdir(official))
    assert all(n in names for n in files), sorted(set(files) - set(names))[:3]
    os.makedirs(out, exist_ok=True)
    for n in names:
        if n in files:
            _c = [os.path.join(d, n) for d in mdirs if os.path.exists(os.path.join(d, n))]
            assert len(_c) == 1, (n, _c)
            src = _c[0]
            assert os.path.getsize(src) == files[n], (n, os.path.getsize(src), files[n])
            assert _st_keys(src) == _st_keys(os.path.join(official, n)), n
            n_same += _same_untouched(src, os.path.join(official, n), modified)
        else:
            src = os.path.join(official, n)
        dst = os.path.join(out, n)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    man["n_untouched_same"] = n_same
    return out, mdir, man


def _strip_lora(v):
    v = copy.deepcopy(v)
    ex = v["extra"]
    i = ex.index("--enable-lora")
    assert ex[i + 1] == "--max-lora-rank" and ex[i + 3] == "--max-loras" and ex[i + 5] == "--lora-modules" and ex[i + 6].startswith("q27b="), ex[i:i + 7]
    del ex[i:i + 7]
    assert not any("lora" in a for a in ex), ex
    v["note"] = (v.get("note", "") + " | exp157 merged").strip(" |")
    return v


class _PopenShim:
    """game_submit_main の subprocess の代わり。env に Q27B_MDIR があれば vllm serve の dir と served-model-name を差し替える（予備の LoRA の候補）"""
    def __getattr__(self, name):
        return getattr(_subprocess_real, name)

    @staticmethod
    def Popen(cmd, *a, **kw):  # noqa: N802
        env = kw.get("env") or {}
        if isinstance(cmd, list) and len(cmd) > 2 and cmd[1] == "serve":
            if env.get("Q27B_MDIR"):
                cmd = list(cmd)
                cmd[2] = env["Q27B_MDIR"]
                j = cmd.index("--served-model-name")
                cmd[j + 1] = env["Q27B_SERVED"]
            try:   # 実際に渡した serve の cmd（notebook の launch の行は差し替える前の cmd = 実施前レビュー 🟡）
                game_submit_main.LOG.setdefault("merged", {}).setdefault("popen", []).append(
                    {"t": time.time(), "mdir": cmd[2], "served": cmd[cmd.index("--served-model-name") + 1],
                     "lora": "--enable-lora" in cmd})
            except Exception:  # noqa: BLE001
                pass
        return _subprocess_real.Popen(cmd, *a, **kw)


_MERGE = {"ok": False}
try:
    _official = _sm_mod.model_dir("qwen3-8-27b-fp8")
    assert _official, "公式の FP8 の dir が無い"
    _mdir, _ddir, _man = _assemble_merged(_official)
    _merged_v = [_strip_lora(v) for v in CFG["server_variants"]]
    _lora_v = []
    for v in CFG["server_variants"]:
        v = copy.deepcopy(v)
        v["env"] = {**v.get("env", {}), "Q27B_MDIR": _official, "Q27B_SERVED": CFG.get("served_model_name", "q27b_base")}
        v["note"] = (v.get("note", "") + " | exp157 fallback LoRA").strip(" |")
        _lora_v.append(v)
    _orig_model_dir = _sm_mod.model_dir
    # ここから書き換え（上で例外なら何も変えていない）
    CFG["server_variants"] = _merged_v + _lora_v
    CFG["served_model_name"] = "q27b"
    _sm_mod.model_dir = lambda name_part, _o=_orig_model_dir: _mdir if "qwen3-8-27b-fp8" in name_part else _o(name_part)
    game_submit_main.subprocess = _PopenShim()
    _MERGE.update(ok=True, mdir=_mdir, dataset_dir=_ddir, official=_official, n_merged=len(_merged_v), n_fallback=len(_lora_v),
                  manifest={k: v for k, v in _man.items() if k not in ("files", "modified")})
except Exception as e:  # noqa: BLE001  焼き込み版が使えない → exp156 と同じ LoRA の経路のまま
    _MERGE.update(ok=False, error=f"{type(e).__name__}: {e}"[:500])
game_submit_main.LOG["merged"] = _MERGE
print("exp157 merged", json.dumps({k: v for k, v in _MERGE.items() if k != "manifest"}, ensure_ascii=False), flush=True)
if not _MERGE["ok"] and not os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
    # commit だけ: 焼き込み版を測る run なので、LoRA の経路で 1.5h 走らせずに止める（v2・実施前レビュー 🟡）
    raise RuntimeError("exp157 commit: merged の準備に失敗 → " + _MERGE.get("error", ""))


def _merge_preflight(url="http://127.0.0.1:8000", out="/kaggle/working/merge_preflight.json", n_ids=256):
    """commit だけ: 焼き込み版で上がったら、LoRA の preflight と同じ 255 トークンの prompt_logprobs（q27b・2 回 = 床）と温度 0 の 32 トークン"""
    res = {"t_start": time.time()}

    def post(path, body):
        rq = urllib.request.Request(f"{url}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(rq, timeout=1800).read())
    try:
        t0 = time.time()
        while time.time() - t0 < 4 * 3600:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=5)
                break
            except Exception:  # noqa: BLE001
                time.sleep(20)
        res["variant"] = game_submit_main.SERVER.get("variant")
        res["merged_server"] = res["variant"] is not None and res["variant"] < _MERGE.get("n_merged", 0)
        _p = sorted(glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True))[0]
        _ch = json.load(open(_p))
        tid = min(_ch, key=lambda t: len(json.dumps(_ch[t])))
        msgs = direct.build_messages(_ch[tid], 0, CFG["direct"].get("images"))
        full = post("/tokenize", {"model": "q27b", "messages": msgs, "add_generation_prompt": True,
                                  "chat_template_kwargs": {"reasoning_effort": "xhigh"}})["tokens"]
        ids = full[:n_ids]
        res.update(task=tid, n_tokens_full=len(full), ids=ids, lp={}, gen={})
        for name in ("merged", "merged2"):
            r = post("/v1/completions", {"model": "q27b", "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0})
            pl = r["choices"][0]["prompt_logprobs"]
            res["lp"][name] = [d[str(t)]["logprob"] if d and str(t) in d else None for t, d in zip(ids[1:], pl[1:])]
        res["lp_sum"] = {k: sum(x for x in v if x is not None) for k, v in res["lp"].items()}
        r = post("/v1/completions", {"model": "q27b", "prompt": ids, "max_tokens": 32, "temperature": 0.0, "skip_special_tokens": False})
        res["gen"]["merged"] = r["choices"][0]["text"]
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:500]
    res["t_end"] = time.time()
    res["variant_end"] = game_submit_main.SERVER.get("variant")   # health と variant の更新の隙間（実施前レビュー 🟢）
    res["merged_server_end"] = res["variant_end"] is not None and res["variant_end"] < _MERGE.get("n_merged", 0)
    try:
        json.dump(res, open(out, "w"))
    except Exception:  # noqa: BLE001
        pass
    print("merge_preflight", {k: v for k, v in res.items() if k not in ("ids", "lp")}, flush=True)


if _MERGE["ok"] and not os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    threading.Thread(target=_merge_preflight, daemon=True).start()
'''

INTRO = """
# exp157 — exp156（exp155 ＋ A ＋ NCCL_BUFFSIZE）の LoRA を、焼き込んだ FP8 の重みに置き換える

- exp156 との差: sft126 の LoRA を Qwen3.8-27B の公式 FP8 の層に焼き込んだ版（Kaggle Models `hiranorm/arc2-exp157-q27b-sft126-merged-fp8`・NFS で vLLM が自動で先読みする）で起動し、`--enable-lora` を外す
- 根拠: exp148 の profiler で LoRA の kernel は 1 歩の ~4.7%。焼き込みは bf16 の元の重み ＋ ΔW を公式の scale で量子化し直す（ΔW は平均で残る・retention ~1.00）
- 起動できなければ、今の LoRA の経路（exp156 と同じ）に落ちる

コード: `experiments/exp157/build_merged.py`・`merge_lora_fp8.py`。事前登録は exp157 の README。
"""


def build(out_dir: str = NB_DIR) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "_exp156_tmp")
    E156.build(tmp)
    nb = json.load(open(os.path.join(tmp, f"{E156.NAME}.ipynb")))
    meta = json.load(open(os.path.join(tmp, f"{E156.NAME}.kernel-metadata.json")))
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    src = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731
    s13 = src(nb["cells"][13])
    assert s13.count(MAIN_CALL) == 1 and s13.count("def _speed_variant(") == 1
    nb["cells"][13]["source"] = s13.replace(MAIN_CALL, MERGE_BLOCK + MAIN_CALL)
    nb["cells"][0]["source"] = INTRO
    meta.update(id=f"hiranorm/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    meta["model_sources"] = meta["model_sources"] + MODELS
    with open(os.path.join(out_dir, f"{NAME}.ipynb"), "w") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, f"{NAME}.kernel-metadata.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  {NAME}.ipynb -> {meta['id']}")
    return {"nb": nb, "meta": meta}


if __name__ == "__main__":
    build()
