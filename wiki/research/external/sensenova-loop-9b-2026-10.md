# SenseNova-Loop-9B-Preview を Qwen3.8-27B とベンチマークで比べる（調べ 2026-10-31）

> きっかけ: ユーザー（10-31）「どうせやらないと思うけど一応ベンチマーク比較だけ Qwen3.8 27B と比較しといて」。前例: [looped-transformers-2026-10](looped-transformers-2026-10.md)・[nanbeige43-33b-2026-10](nanbeige43-33b-2026-10.md)（4.2-3B は Looped）・[nine-b-reasoning-candidates-2026-10](nine-b-reasoning-candidates-2026-10.md)
> 出典: HF の model card・`config.json`・ベンチマークの画像 `assets/loop9b-benchmark-results.png`（10-31 取得）／Qwen3.8-27B は HF の model card（10-31 取得）

**結論（SOFT・未測定）**: 両者が同じ表で並ぶベンチマークは無い。重なる名前は Terminal Bench 2.1 だけで、測った harness が違う。SenseNova の表の中でも、9B は Qwen3.5-27B（2 世代前）に Terminal Bench 2.1 と τ³-Banking で負けている。推論・数学（GPQA・AIME・HLE）と ARC の値は公表されていない。vLLM に実装が無い（trust_remote_code・SGLang は未マージの PR）。11-02 の締切には載らない（資源時間）。方針（10-31: 新しいモデルはやめる）とも合う

## 構造（config.json）

- `model_type: sensenova_loop`。text_config は `qwen3_5_text`、語彙 248,320 → Qwen3.5 系の config を土台にしている（何から派生したかの記述は無い）
- 32 層（3 × 線形 attention ＋ 1 × full attention の 4 層組・hidden 4,096・FFN 12,288・full attention 16 head / KV 4 × 256）
- 層 4〜27 の 24 層を同じ重みで 2 回通す → 1 回の forward で 56 層。重みは ~9B（safetensors は 10B 表記）、1 トークンの計算は ~14.6B 相当
- ループ区間は 2 本の残差の流れ（mHC・Sinkhorn 20 回）
- MTP 1 層あり。Dspark / DFlash2 は学習中
- 文脈 262,144・画像入力あり・`enable_thinking` で思考の on / off（effort の knob の記述は無い）
- license Apache-2.0・公開 10-30・技術報告は TBD

## ベンチマーク（SenseNova の画像の表・比較相手は Qwen3.5 / 3.6 と Nanbeige 4.2-3B・IQuest-Coder-40B-Loop）

| ベンチマーク | SenseNova-Loop-9B | Qwen3.5-27B | Qwen3.6-35B-A3B | Qwen3.5-9B |
|---|---|---|---|---|
| BIRD-Dev | **71.38** | 69.84 | 69.80 | 68.48 |
| WorkBuddy Bench | **66.89** | 60.53 | 61.98 | 41.63 |
| AIDABench | **58.87** | 57.19 | 54.24 | 40.78 |
| TeamBench | **48.89** | 44.44 | 44.44 | 33.33 |
| Terminal Bench 2.1 | 40.45 | **47.19** | 40.45 | 29.20 |
| τ³-Banking | 18.56 | **19.59** | 13.54 | 9.47 |
| AutomationBench | **13.72** | 10.17 | 9.33 | 1.05 |
| RaccoonPPTBench（自社） | **70.70** | 59.08 | 64.30 | 33.60 |

- 8 本とも agent・業務・SQL・スライド生成の系。数学・推論・コード生成（LiveCodeBench など）は無い

## Qwen3.8-27B との比較

| | SenseNova-Loop-9B | Qwen3.8-27B |
|---|---|---|
| Terminal Bench 2.1 | 40.45（SenseNova の測定） | 73.0（Qwen の測定・Terminus harness）／58.4（Vals・第三者） |
| 同じ表の Qwen の旧版 | Qwen3.5-27B 47.19（SenseNova の測定） | Qwen3.6-27B 63.4（Qwen の測定） |
| GPQA / HLE / LiveCodeBench v6 | 公表なし | 89.2 / 30.8 / 90.3 |
| ARC-AGI | 公表なし | 公表なし（我々の本番は public 44.86） |

- Terminal Bench 2.1 は harness で値が大きく変わる（Qwen3.8-27B は Qwen 73.0 / Vals 58.4）。SenseNova の 40.45 と Qwen の 73.0 は直接は比べられない
- 同じ表の中での順位なら読める: SenseNova の表で 9B < Qwen3.5-27B。Qwen の表で Qwen3.6-27B < Qwen3.8-27B（+9.6）→ Qwen3.8-27B は SenseNova-9B より上の公算が高い（推論・別 harness をつないだ読み）

## このコンペへの転用 —— 無し（SOFT）

- 負けうる側: 公表値の領域が ARC と違う。重なる Terminal Bench でも 27B に届かない
- 資源時間: vLLM 0.32 に `sensenova_loop` の実装が無い（ループ・mHC を書く必要がある）。sft126 相当の SFT もやり直しになる。11-02 の締切に収まらない
- 前例: Looped 系は public eval で最良 ~25%（[looped-transformers-2026-10](looped-transformers-2026-10.md)）
- 再開の条件: ARC-AGI-2 か推論系（GPQA・AIME）の公表値が出て、Qwen3.8-27B に並ぶとき
