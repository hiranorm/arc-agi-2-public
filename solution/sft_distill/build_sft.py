#!/usr/bin/env python3
"""exp126: DeepSeek-V4.1-Flash-1017 の当たりの本（sft_set_ds_v1.json・275 本）で 27B を QLoRA の SFT（Colab G4・1 セッション）。

    python3 experiments/exp126/build_sft.py   # → experiments/exp126/notebooks/exp126_sft_ds_v1.ipynb

- exp053（build_sft）との差だけを置き換える:
  ①本 = sft_set_ds_v1.json（exp124 の API の run・保存の形は Colab の run と同じ = sft_data.load_pair の "colab" で読む）
  ②照合: 生成時の記録（DeepSeek の tokenizer の数）ではなく、手元で 27B の tokenizer と template で描き直した長さ
    （item の expect_prompt_len / expect_completion_len）と**完全一致**を確かめる（27B 自身の本 = 診断の組は従来どおり生成時の記録と照合）
  ③診断の組: train_unseen（学習していない training のタスク）は、池が training の 240 タスクをほぼ全部覆うので作れない →
    「own_train」= 27B 自身の当たりの training の本（学習した本と別の本・学習したタスクを含む）に替える。fit・h1_correct は同じ
  ④保存先・RUN_ID・notebook の名前
- 学習の設定（NF4・r16 / α32・lr 1e-4・1 エポック・4 本ずつ・warmup 5・MAX_LEN 61,440・メモリの実測・OOM の上限・途中の保存）は exp053 と同じ
- 評価は exp007 の PRESET（h1・61k・adapter 2 本 k1 / k2 ＝ exp053 の素の 2 本と同じ seed）

⚠️ Colab で開いている間は、この notebook をローカルから再生成しない。
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(EXP, "exp053")]
# exp053 の build_sft を別名で読む（このファイルと同じ名前なので、import build_sft では自分を読みうる）
_spec = importlib.util.spec_from_file_location("build_sft_exp053", os.path.join(EXP, "exp053", "build_sft.py"))
B53 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B53)

BR = B53.BR
NB_NAME = "exp126_sft_ds_v1.ipynb"
SD_SHA = B53.SD_SHA
SET = json.load(open(os.path.join(HERE, "sft_set_ds_v1.json")))


def _rep(s: str, old: str, new: str, count: int = 1) -> str:
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


PARAMS = _rep(B53.PARAMS, 'RUN_ID = "sft53_v1"', 'RUN_ID = "sft126_ds_v1"')
PARAMS = _rep(PARAMS, 'SET_PATH = "experiments/exp053/sft_set_v1.json"', 'SET_PATH = "experiments/exp126/sft_set_ds_v1.json"')
PARAMS = _rep(PARAMS, f'SET_SHA = "{B53.SET["sha"]}"', f'SET_SHA = "{SET["sha"]}"')
PARAMS = _rep(PARAMS, f'N_EXPECT = {len(B53.SET["items"])}', f'N_EXPECT = {len(SET["items"])}')
PARAMS = _rep(PARAMS, "MAX_LEN = 61440                # sft_set_v1 の規則", "MAX_LEN = 61440                # sft_set_ds_v1 の規則（27B の tokenizer で数えた長さ）")

SETUP = _rep(B53.SETUP, 'experiments/exp053"), f"repo が Drive に無い', 'experiments/exp126"), f"repo が Drive に無い')
SETUP = _rep(SETUP, 'RUN_DIR = f"{REPO}/experiments/exp053/runs/colab/{RUN_ID}"', 'RUN_DIR = f"{REPO}/experiments/exp126/runs/colab/{RUN_ID}"')
SETUP = _rep(SETUP, 'WORK = "/content/exp053"', 'WORK = "/content/exp126"')

CORE = B53.CORE

# ② 照合の相手: DeepSeek の本は手元で数えた 27B の長さ・27B 自身の本（診断）は生成時の記録
DATA = _rep(B53.DATA, '''    return smp, RC.check_against_generation(smp, a["prompt_tokens"], (a.get("try_tokens") or [a["completion_tokens"]])[-1])''',
            '''    if "expect_prompt_len" in it:   # exp126: DeepSeek の本（生成時の記録は DeepSeek の tokenizer の数）→ 手元で 27B で数えた長さと完全一致
        return smp, RC.check_against_generation(smp, it["expect_prompt_len"], it["expect_completion_len"], tol=0)
    return smp, RC.check_against_generation(smp, a["prompt_tokens"], (a.get("try_tokens") or [a["completion_tokens"]])[-1])''')
DATA = _rep(DATA, "# ① 学習の本: 305 本。生成時の prompt_tokens（完全一致）と最後の試行の completion_tokens（±2）を全部確かめる（手元の照合と同じ関数）",
            "# ① 学習の本（DeepSeek の 275 本）: 手元で 27B の tokenizer で描き直した長さ（プロンプト・本とも完全一致）を全部確かめる")
# ②' 思考と本文の境目を 27B の形に揃える（make_sft_set_ds.norm_ds と同じ式・実施前レビュー 🟡）
DATA = _rep(DATA, '''    smp = RC.sft_sample(tok, direct.build_messages(CH[it["dataset"]][it["task"]], it["j"]), r["reasoning"], r["content"], CHAT_KWARGS)''',
            '''    if "expect_prompt_len" in it:   # exp126: DeepSeek の本は思考の末尾の改行・本文の先頭の空行が無い → 27B の形（思考\\n</think>\\n\\n本文）に
        r = {"reasoning": r["reasoning"].rstrip("\\n") + "\\n", "content": "\\n\\n" + r["content"].lstrip("\\n")}
    smp = RC.sft_sample(tok, direct.build_messages(CH[it["dataset"]][it["task"]], it["j"]), r["reasoning"], r["content"], CHAT_KWARGS)''')
# ③ 診断の組: train_unseen → own_train（27B 自身の当たりの training の本・学習の本と別）
DATA = _rep(DATA, '''        "train_unseen": diag_from(lambda m: m["dataset"] == "training" and plain(m) and (m["dataset"], m["task"]) not in learned_tasks),''',
            '''        "own_train": diag_from(lambda m: m["dataset"] == "training" and plain(m)),   # exp126: 池が training をほぼ覆うので「学習していないタスク」は作れない''')

TRAIN = _rep(B53.TRAIN, 'ADAPTER_DIR = "/content/adapter_sft"', 'ADAPTER_DIR = "/content/adapter_sft126"')
TRAIN = _rep(TRAIN, 'ADAPTER_VLLM = "/content/adapter_sft_vllm"', 'ADAPTER_VLLM = "/content/adapter_sft126_vllm"')
# 実施前レビュー 🟡: adapter は h1 以外の eval タスクも学習している → rft_meta に学習した eval タスクを残す（h1 以外のローカル集合で測るときの注意）
TRAIN = _rep(TRAIN, '''json.dump({"run_id": RUN_ID, "session": SESSION, "complete": True, "epochs": EPOCHS, "updates": TR["updates"],
           "sha": RES["adapter_vllm_sha"]}''', '''json.dump({"run_id": RUN_ID, "session": SESSION, "complete": True, "epochs": EPOCHS, "updates": TR["updates"],
           "sha": RES["adapter_vllm_sha"], "set_sha": SET_SHA, "valid_eval": "strat65h1_v1 だけ（h1 以外の eval タスクは学習に入っている）",
           "trained_eval_tasks": sorted({it["task"] for it in SET["items"] if it["dataset"] == "evaluation"})}''')
# ⑤ Triton の autotune を、メモリが空いているうちに済ませる（10-25 の 1 回目: 最長の本 61,434 の probe の逆向きの最中に、fla の
#   l2norm_bwd の autotune の試し打ちが「Triton Error [CUDA]: out of memory」で落ちた。exp053 の probe は 61,365 で山 90.3 / 95 GiB）。
#   fla 0.5.2 の l2norm・conv・norm の鍵には系列長の桶 NB が入る = 新しい長さの本の最初の逆向きで autotune が走る（学習中も同じ）→
#   先頭の 4 層（linear ×3 ＋ full ×1・layer_types の添字はそのまま）だけに切り詰めた模型で、学習の本を全部 1 回ずつ前向き ＋ 逆向き（勾配は捨てる・
#   更新しない）。学習の本・設定・順序は変えない
WARMUP = '''model.train()


def _nontorch_gib():
    """PyTorch の確保の外で使われている GPU のメモリ（context・Triton の module・kernel の local memory など）。"""
    _free, _tot = torch.cuda.mem_get_info()
    return round((_tot - _free - torch.cuda.memory_reserved()) / 2**30, 2)


_lm = LC.backbone_and_head(model)[0].language_model
_full_layers, _nw = _lm.layers, 4
assert set(_lm.config.layer_types[:_nw]) == {"linear_attention", "full_attention"}, _lm.config.layer_types[:_nw]
_t0 = time.time()
TR["warmup"] = {"layers": _nw, "n": len(SAMPLES), "nontorch_gib_before": _nontorch_gib()}
_lm.layers = torch.nn.ModuleList(list(_full_layers)[:_nw])
torch.cuda.reset_peak_memory_stats()
try:
    for _k, _x in enumerate(SAMPLES):
        _ids = torch.tensor([_x["input_ids"]], device="cuda")
        _out = _lm(input_ids=_ids, use_cache=False)
        _out.last_hidden_state.float().pow(2).mean().backward()
        _ids = _out = None
        opt.zero_grad(set_to_none=True)
        if (_k + 1) % 25 == 0:
            log(f"[warmup] {_k + 1}/{len(SAMPLES)} {time.time() - _t0:.0f}s")
except Exception as e:  # noqa: BLE001
    TR["warmup"].update(error=f"{type(e).__name__}: {e}"[:300], at=_k, id=_x["id"], len=len(_x["input_ids"]))
    save()
    raise
finally:
    _lm.layers = _full_layers
    _ids = _out = None
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
assert len(_lm.layers) == _lm.config.num_hidden_layers, len(_lm.layers)
TR["warmup"].update(peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1), s=round(time.time() - _t0, 1), nontorch_gib_after=_nontorch_gib())
log(f"[warmup] {TR['warmup']}")
save()
# 最長の本で前向き ＋ 逆向きを 1 回'''
TRAIN = _rep(TRAIN, "model.train()\n# 最長の本で前向き ＋ 逆向きを 1 回", WARMUP)
# 実施前レビュー 🟡: probe がまた落ちたとき「PyTorch の外の分が居座った」か「本番の確保で足りない」かを分けられるよう、外の分を記録する
# （fits の判定は exp053 と同じに据え置く = 外の分を足すと exp053 で通った山でも止まりうる・判定を変えるなら別の設計の変更）
TRAIN = _rep(TRAIN, "TR[\"probe\"].update(adam_gib=round(_adam, 2), total_gib=round(_total, 1),",
             "TR[\"probe\"].update(adam_gib=round(_adam, 2), total_gib=round(_total, 1), nontorch_gib=_nontorch_gib(),")
DIAG_CELL = B53.DIAG_CELL


def build():
    cells = [BR.md(f"# exp126 DeepSeek の本で 27B の SFT（{NB_NAME}）\n\nexp124 の池（DeepSeek-V4.1-Flash-1017・DeepInfra）から選んだ {len(SET['items'])} 本"
                   f"（sft_set_ds_v1・sha {SET['sha']}）で QLoRA の SFT（1 エポック・exp053 と同じ設定）。G4 で「すべてのセルを実行」。結果は Drive の "
                   "`experiments/exp126/runs/colab/<RUN_ID>/`（`rft.<session>.json`・`adapter_vllm/`）。終わるとランタイムを解放する。"
                   "評価は exp007 の PRESET（h1・61k・adapter 2 本 k1 / k2 対 exp053 の素の 2 本）。"),
             BR.code(PARAMS), BR.code(SETUP), BR.code(BR.ENV_PROBE), BR.code(CORE), BR.code(BR.INSTALL), BR.code(BR.DOWNLOAD),
             BR.code(DATA), BR.code(TRAIN), BR.code(DIAG_CELL)]
    return BR.notebook(cells)


if __name__ == "__main__":
    out = os.path.join(HERE, "notebooks")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, NB_NAME), "w") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
    print(f"{out}/{NB_NAME} (set {SET['sha']} / sft_data {SD_SHA} / rft_core {BR.RCORE_SHA})")
