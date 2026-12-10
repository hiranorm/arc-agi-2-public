# serving の版（vLLM 0.31.0・SGLang 0.5.21）— L4×4 の直答に効きうる変更（2026-10-15 調査）

> 調べた日: 2026-10-15。出典: https://github.com/vllm-project/vllm/releases/tag/v0.31.0 ・ https://github.com/sgl-project/sglang/releases ・Kaggle の dataset 一覧（`kaggle datasets list -s ...`）。いま使っているのは **vLLM 0.30.0**（wheelhouse `aihelpme/kcc-vllm0300-wheelhouse`・docker `57e612b4…` = Python 3.12）。

## 自分たちが使った版

- **vLLM 0.30.0**: 本番（exp037 以降の MTP 2・L4×4）・Colab の生成器・exp036 / exp060 の速度のリグ
- **SGLang 0.5.20**（`huikang/arc3-sglang-v0520`・cp312・torch 2.13 cu130）: exp016（Colab G4・ゲーム）・exp017（L4×4・ゲーム・動いた）・exp036（L4×4 の直答・S1 = SGLang ＋ MTP 272 tok/s 対 vLLM ＋ MTP 3 393・S0 は OOM）。0.5.19 は Flash-Next の調査で他人の wheel を見ただけ

## vLLM 0.31.0（10-05・0.30.0 の次で唯一の新しい版）

[事実・リリースノート] L4 / sm_89 / Ada・Qwen3.5〜3.8 の dense（GDN）向けの速度の項目は**無い**。速度の数字は DeepSeek-V4.1 / MiniMax-M3 / GLM-5.3 など他のモデルのものだけ。当たりうる項目:
- FlashInfer 0.6.18 → **0.7.0.post1**（#58069・sm89 の jit cache の wheel あり）
- スケジューラ: 待ち行列で KV の block を既に持つ要求を優先・`--max-num-active-seqs`（RUNNING の上限）・`--long-prefill-token-threshold` が待ちの prefill に合わせて動く → L4 の直答は KV 容量律速（同時 21）なので、preempt の挙動が変わりうる
- MTP: 「prompt の末尾の prefix hit を MTP で戻した」（#58368）・KV connector ＋ MTP の deadlock（#57104）・HiSparse の FULL graph での受理の崩れ（#59309・HiSparse 限定）
- GDN / hybrid: stateless な GDN の最初の chunk（#51565）・CuteDSL BF16 GDN prefill の Qwen3.5 での食い違いの修正（#53864）・Model Runner V2 で Mamba / GDN の metadata を KV のグループ間で使い回す（#58762）
- DFlash の async scheduling（#58065）—— exp060 の D3 は受理長が MTP 3 と並び、遅さは async の欠如ではなかったので逆転の根拠は薄い
- 破壊的変更: `--enable-mamba-fine-grained-prefix-cache` → `--enable-mamba-shared-prefix-checkpoint`（本番は使っていない）・`quantization="fp8"` → `fp8_per_tensor`（本番は checkpoint の FP8 で指定していない）
- 依存: torch 2.13（0.30 と同じ）・既定の wheel は CUDA 13.0
- **見込み（推論）**: 版を上げるだけで大きく速くなる根拠は無い。効くとすれば FlashInfer とスケジューラ経由の数 %。測るまで分からない

## vLLM 0.32.0（10-18・2026-10-20 追記）

> 出典: https://github.com/vllm-project/vllm/releases/tag/v0.32.0 ・ https://github.com/vllm-project/vllm/pull/46963 ・PyPI（`vllm-0.32.0-cp38-abi3-manylinux_2_28_x86_64.whl`・requires torch==2.13.0・flashinfer-python==0.7.0.post1・transformers>=5.16.1,<5.20.0・Python 3.11〜3.14）。0.31.0 は [exp062](../../../experiments/exp062/README.md) で 0.30.0 と同じ速さ（R 1.0044）→ 0.30.0 のまま

[事実] L4 の直答に効きうる項目:
- **NVFP4 の KV が SM8x / SM12x で動く（#46963・FlashInfer の fa2 の prefill / decode を読みに使う）**。L4 は sm_89 = SM8x。条件: `--attention-backend FLASHINFER`（本番は FLASHINFER を選んでいる = exp092 の起動ログ）・head_size 64 と attention sink は起動時に拒否（27B は head 256・sink なし）・DCP 不可。SM8x では「単一トークンの decode の graph だけ取る」（MTP 2 の 3 トークンの検証が graph に乗るかは未確認）
  - PR の検証: sm_80 で KV の容量 1,446,932 → 4,805,405 トークン（×3.32・小さいモデル）。精度は GSM8K で Qwen3-4B 0.915 → 0.880・Qwen3-0.6B 0.384 → 0.174（小さいモデルほど崩れる）。Qwen3.5-4B の MRCR（16〜33k トークンのプロンプト）も測っている（本文の途中で切れて数字は未読）
- `mamba_cache_mode="all"` の削除（本番は "none"・影響なし）・Python 3.10 を落とした（docker は 3.12 で可）・transformers の下限 5.16.1
- GDN の SSM の状態の確率的丸めは無い（`--mamba-ssm-cache-dtype` が KDA に効くようになっただけ）→ [AN032](../../analysis/AN032-2026-10-20-kv-pool-breakdown.md) の bf16 の状態の保留は変わらない
- Qwen の dense hybrid（Qwen3.5〜3.8 の GDN）の速度の項目は無い（Qwen の項目は Flash-Next / 多モーダルの前処理）

[推論・未測定] **NVFP4 の KV は AN032 の内訳では大きい**: プールの ~79% が attention の KV（FP8）→ 4 bit ＋ scale で ~半分。GDN の状態（~20%・fp32）はそのまま。同時 21 で attention に使える量は ~1.9 倍の見込み → 12h の KV 律速（AN031 の天井 ~+0.6 点 @ exp088 の容量）が消え、同時を上げる側が開く（exp092 の α 0.43 なら 21 → 28 で全体 ×1.18 の見込み・外挿）。長い文脈の 1 歩で KV の読み出しが半分になる分の速さも乗りうる。**負け筋**: ①4 bit の KV の精度（思考 ~5 万トークンで誤差が積もる・GSM8K の 4B で −3.5pt）②思考が伸びる（AN032 の Nemotron の前例は状態の丸めの話で別の経路だが、同じく長さで確かめる）③MTP の検証が graph に乗らず 1 歩が遅くなる ④0.32 の Qwen3.8 / GDN の経路の新しいバグ

## SGLang 0.5.21（10-02・0.5.20 の次で唯一の新しい版）

[事実] Qwen の dense hybrid の名指しは無い。関係しうるのは「target の検証で GDN の QKV を実体化しない」（メモリ）・検証の XQA backend・prefix cache の Rust 化（既定）。sm89 の言及なし。exp036 の差（S1 は vLLM ＋ MTP 3 の 0.69 倍・S0 は L4 に載らない）を埋める根拠は見えない

## Kaggle の wheelhouse（10-15 時点）

- `aihelpme/kcc-vllm0310-wheelhouse`（6.7 GB・10-13）: **cp313**（torch-2.13.0-cp313）→ Python 3.12 の docker `57e612b4…` には入らない（cp313 の image に替えるなら候補）
- `konstantinboyko/vllm-0-31-0-py12-torch-2-13-0-cu13-0`（1.6 GB・10-05）: vllm-0.31.0（abi3）・torch 2.13 cu130 cp312・triton 3.7.1。flashinfer の wheel は見当たらない
- `eneskulak/vllm031-cp312-wheelhouse`（10-09）: torch cp312・flashinfer 0.7.0.post1（sm89 jit cache 込み）・nccl 2.29.7・SHA256SUMS。vllm の wheel は一覧の 3 ページ目までに見えなかった（未確認）
- 他人の dataset は中身を確かめてから使う（自分で `pip download` した wheelhouse を private dataset にする方が確実）

## EAGLE-3.1 と DSpark（10-15 追記・ユーザー「EAGLE-3.1 が長文コンテキストに強く、Qwen3.8 27B との相性もいいらしい」）

> ユーザー（10-15・調査の後）:「ハルシネーションだったっぽい」→ **Qwen3.8-27B と EAGLE-3.1 の組の情報は誤り**。下の EAGLE-3.1 の一般論（vLLM の blog）は事実、Qwen3.8-27B 向けの drafter は無い

- **EAGLE-3.1**（https://vllm.ai/blog/2026-05-26-eagle-3-1 ・2026-05）[事実]: EAGLE 3 の FC の前に正規化を足し、post-norm の隠れ状態を次の歩へ渡す。深い歩で drafter の注意が sink から自分の生成へ流れる「attention drift」を抑え、長い文脈で受理長が最大 2 倍（EAGLE 3 比）。報告は Kimi K2.6（GB200・TP4）で同時 1 / 4 / 16 に 2.03 / 1.71 / 1.66 倍。vLLM では `method: "eagle3"` のまま config で切り替わる（EAGLE 3 の checkpoint と互換）。学習は TorchSpec
  - **Qwen3.8-27B 向けの EAGLE-3.1 の drafter は 10-15 時点で HF に見当たらない**（"eagle3.1" の検索は Kimi / MiniMax / DeepSeek / Qwen2.5-7B など。"Qwen3.8 speculator" の検索は DSpark と DFlash2 だけ）。自分で学習するなら TorchSpec / speculators で隠れ状態の抽出 ＋ 学習（RedHatAI の DSpark は 8×H200・174 万本 × 8k）→ 締切までに現実的でない
- **DSpark**（RedHatAI/Qwen3.8-27B-speculator.dspark・2026-09-21・3.98 GB BF16）[事実・model card と config]: DFlash を拡張し、ブロック内の依存を Markov head（rank 256）で、位置ごとの受理の確率を confidence head で出す。5 層・**全層 sliding window 2,048**（DFlash2 と同じ）・target の層 4, 12, …, 60 の 8 本を読む・block 8。受理長: math_reasoning 5.74（位置 0〜2 = 0.896 / 0.799 / 0.701）・長い文脈（MRCR 4k〜1M）で 4.0〜4.8 と長さに対して平ら。MTP（8 トークン）より同時 128 まで速い（H100 系・グラフのみ）
  - **vLLM 0.30.0 で動く**（ソース: `config/speculative.py` に `method: "dspark"`・`model_executor/models/qwen3_dspark.py`・`v1/worker/gpu/spec_decode/dspark/speculator.py`）。`enable_adaptive_verification: true`（dspark だけ）で、**confidence head の確率から要求ごとに検証の幅を決める** → exp060 で DFlash2 が負けた「1 歩の検証のトークン × 同時 21」の費用を、受理されそうにない位置で削れる可能性（推論・未測定）
  - **10-15 訂正（exp064 の実施前レビュー・ソースで確認）: `enable_adaptive_verification` は target の全 attention backend が「device / CPU の query 長の食い違い」に対応することを要求し、GDN などの SSM の backend は一律に opt out（`supports_device_cpu_query_lens_mismatch() = not is_ssm()`）→ Qwen3.8（hybrid）では vLLM 0.30 / 0.31 とも起動時に ValueError（HARD・この 2 版）**。上の「検証の費用を削れる可能性」は Qwen3.8 では成り立たない
  - 負け筋: drafter の重み 4 GB（TP4 で ~1 GB / GPU）と sliding の KV で、exp060 の D3 と同じく KV の容量が ~−29% 前後減る見込み。ドメイン（ARC の思考）での受理率は未知（exp060 の DFlash2 は MTP 3 と並んだだけ）
