#!/usr/bin/env python3
"""exp126: DeepSeek-V4.1-Flash-1017 の当たりの本（exp124 の池・DeepInfra）から、27B の SFT の本を選ぶ（決定的・CPU・tokenizer が要る）。

    PYTHONPATH=<transformers の置き場> python experiments/exp126/make_sft_set_ds.py <Qwen3.8-27B の tokenizer の dir>
    → experiments/exp126/sft_set_ds_v1.json

規則（README の設計）:
1. 池 = exp124 の evalnoh1 / train120 / trainB120 × DeepInfra × k1（h1 は池に無い・念のため assert）
2. 当たり・finish stop・やり直しなし（tries 1）・extras_idx 0（effort が通った）
3. 27B の chat template（reasoning_effort xhigh）と tokenizer で描き直した列（プロンプト ＋ 思考 ＋ </think> ＋ 本文 ＋ <|im_end|>）が
   ≤ 61,440 トークン（exp053 の G4 の上限）。描き直した長さは expect_prompt_len / expect_completion_len に残し、Colab の notebook は
   生成時の記録（DeepSeek の tokenizer の数）ではなくこの値と完全一致を確かめる
4. 1 test input につき 1 本（k1 だけ）
5. 思考と本文の境目を 27B の形に揃える（実施前レビュー 🟡）: DeepSeek の raw は思考の末尾に改行が無く本文の先頭に空行が無い（275 / 275）・
   27B の template と 27B 自身の本は「思考\n</think>\n\n本文」→ norm_ds() で reasoning.rstrip("\n") + "\n"・"\n\n" + content.lstrip("\n")
   （notebook の build_sample も同じ式 = tol 0 の照合で片側だけの変更は止まる）
"""
import collections
import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "experiments", d) for d in ("exp034", "exp019", "exp007")]
import direct  # noqa: E402
import rft_core as RC  # noqa: E402

MAX_SEQ = 61440
CHAT_KWARGS = {"reasoning_effort": "xhigh"}


def norm_ds(reasoning: str, content: str) -> tuple[str, str]:
    """思考と本文の境目を 27B の形（思考\n</think>\n\n本文）に揃える。notebook の build_sample の式と同じ。"""
    return reasoning.rstrip("\n") + "\n", "\n\n" + content.lstrip("\n")
RUNS = [("evaluation", "experiments/exp124/runs/api/evalnoh1_dsv41f_deepinfra_k1_v1"),
        ("training", "experiments/exp124/runs/api/train120_dsv41f_deepinfra_k1_v1"),
        ("training", "experiments/exp124/runs/api/trainB120_dsv41f_deepinfra_k1_v1")]


def build(tok) -> dict:
    h1 = set(json.load(open(os.path.join(ROOT, "experiments", "exp007", "task_sets", "strat65h1_v1.json")))["tasks"])
    CH = {ds: json.load(open(os.path.join(ROOT, "data", "inputs", f"arc-agi_{ds}_challenges.json"))) for ds in ("training", "evaluation")}
    drop, sel = collections.Counter(), []
    for ds, run in RUNS:
        cfg = json.load(open(os.path.join(ROOT, run, "config.json")))["cfg"]
        assert cfg["model"] == "deepseek/deepseek-v4.1-flash-1017" and cfg["provider"]["order"] == ["deepinfra/fp8"], cfg
        for t in sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, run, "tasks"))):
            assert not (ds == "evaluation" and t in h1), f"h1 のタスク {t} が池にある"
            rel_raw = f"{run}/raw/{t}.json.gz"
            d = json.load(open(os.path.join(ROOT, run, "tasks", f"{t}.json")))
            raw = json.load(gzip.open(os.path.join(ROOT, rel_raw)))
            for s, rs in zip(sorted(d["samples"], key=lambda x: x["k"]), sorted(raw, key=lambda x: x["k"])):
                assert s["k"] == rs["k"] == 1
                for a, r in zip(s["attempts"], rs["attempts"]):
                    assert a["j"] == r["j"]
                    if not a.get("correct"):
                        drop["wrong"] += 1
                    elif a.get("finish") != "stop" or (a.get("tries") or 1) != 1 or a.get("extras_idx") != 0:
                        drop["not_stop_or_retried"] += 1
                    else:
                        smp = RC.sft_sample(tok, direct.build_messages(CH[ds][t], a["j"]), *norm_ds(r["reasoning"], r["content"]), CHAT_KWARGS)
                        n = smp["prompt_len"] + smp["completion_len"]
                        if n > MAX_SEQ:
                            drop["seq>max"] += 1
                            continue
                        sel.append({"src": "colab", "run": run, "exp": "exp124", "dataset": ds, "task": t, "j": a["j"], "k": s["k"],
                                    "raw": rel_raw, "teacher": cfg["model"], "provider": "DeepInfra", "effort": cfg["extras_chain"][0]["reasoning"]["effort"],
                                    "reasoning_tokens": a.get("reasoning_tokens"), "completion_tokens": a.get("completion_tokens"),
                                    "prompt_tokens": a.get("prompt_tokens"), "tries": 1, "parse": a.get("parse"),
                                    "images": None, "lora": None, "forced": False,
                                    "expect_prompt_len": smp["prompt_len"], "expect_completion_len": smp["completion_len"]})
    for i, r in enumerate(sel):
        r["id"] = f"{r['dataset'][:2]}_{r['task']}_{r['j']}_ds_{r['k']}_{i}"
    st = {}
    for ds in ("training", "evaluation"):
        s = [r for r in sel if r["dataset"] == ds]
        L = sorted(r["expect_prompt_len"] + r["expect_completion_len"] for r in s)
        st[ds] = {"traces": len(s), "keys": len({(r["task"], r["j"]) for r in s}), "tasks": len({r["task"] for r in s}),
                  "tokens": sum(L), "label_tokens": sum(r["expect_completion_len"] for r in s),
                  "seq_p50_p90_max": [L[len(L) // 2], L[int(.9 * (len(L) - 1))], L[-1]],
                  "completion_gt_32k": sum(r["expect_completion_len"] > 32768 for r in s)}
    return {"version": "sft_set_ds_v1", "rules": {"max_seq": MAX_SEQ, "per_key": 1, "chat_kwargs": CHAT_KWARGS, "exclude_eval_tasks": "strat65h1_v1",
                                                  "natural_only": True, "boundary": "think\\n</think>\\n\\ncontent（27B の形に揃える）", "teacher": "deepseek/deepseek-v4.1-flash-1017 @ DeepInfra fp8 effort max"},
            "dropped": dict(drop), "stats": st, "items": sel,
            "sha": hashlib.sha1(json.dumps(sel, sort_keys=True).encode()).hexdigest()[:12]}


if __name__ == "__main__":
    from transformers import AutoTokenizer
    out = build(AutoTokenizer.from_pretrained(sys.argv[1]))
    json.dump(out, open(os.path.join(HERE, "sft_set_ds_v1.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, ensure_ascii=False, indent=1))
