# exp121 — Ling-3.0-flash（公式 int4・124B / 有効 5.1B）の当たりの関門: h1 の 33 タスクで直答 × 2 本（Colab G4 × 1 本）【10-24 設計・生成器 v97（CPU テスト 556 passed）・事前登録 → **回さない（保留）**: 10-24 ユーザー「AA の評価ではめっちゃ低い」→ Artificial Analysis の Intelligence Index で Ling-3.0-flash 38 対 Qwen3.8-27B 52】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。調査: [ling-3.0-flash-2026-10](../../wiki/research/external/ling-3.0-flash-2026-10.md)（vLLM 0.30.0 に BailingMoeV3 と ling3 の parser・KV が Flash-Next の ~半分・公式 int4 は L4×4 で KV が残らず、REAP-320 の自前 W4A16 なら机上の上限で 27B の ~1.0〜1.3 倍）。前提: [exp118](../exp118/README.md)（同じ形の関門・Flash-Next は 27B と区別できない）・[exp119](../exp119/README.md)（9B の 3 本は ~2・その場の FP8 の交絡）
> 方向: ユーザー（10-23〜24）「Ling の新モデル…いい塩梅のパラメータ数」→「Sante より元の flash のほうがいいかもしれない」→「先に Ling-3.0-flash をやろう」
> 既存記録の grep（`grep -rln -i "Ling-3\|ling3" wiki/experiments/ experiments/*/README.md <memory>/`）: ideas の 10-23 の項だけ = **Ling の ARC の当たりは一度も測っていない**

## 目的

Ling-3.0-flash の 1 本の当たりが 27B より十分に高いか。L4×4 に載せるには REAP-320 を自分で W4A16 にする必要があり（数日・机上の速さの上限は 27B の ~1.3 倍）、当たりが 27B と同じなら投資に見合わない（exp118 と同じ理屈）

## 設計（生成器 `experiments/exp007/build_colab.py` v97・ARM "ling3"）

- **重み**: HF `inclusionAI/Ling-3.0-flash-int4`（revision `7a27e9e` 固定・35 ファイル 71.75 GiB）= 公式の compressed-tensors W4A16（group 32・attention / shared expert / dense / lm_head は BF16）。素の Ling-3.0-flash（Sante ではない）
- **サーバ**: vLLM 0.30.0（27B と同じ Kaggle の wheelhouse の venv）・TP1・util 0.90・`--trust-remote-code`（config は repo の configuration_bailing_moe_v3.py）・prefix cache・`--mamba-cache-mode align`（KDA の状態・model card と同じ）・`--reasoning-parser ling3`・KV は auto（BF16 = 較正なしの FP8 attention を避ける・exp119 の即時監査）・同時 32・MTP なし・variant は graph → FULL_DECODE_ONLY → eager（初めての arch・どれで動いたかは env）
- **要求**: 公式の直答のプロンプト（対照と同じ）・`chat_template_kwargs: {enable_thinking: true}` ＋ `thinking_token_budget` 61,440・1 要求 65,536・解析のやり直し 2・**sampling は model card の推奨（T 0.6 / top_p 0.95 / top_k 20）**（27B の対照は T 1.0）。template は repo の物（system 側に `detailed thinking on`・生成の頭は `\n<think>`・effort の knob は無い・generation_config は無い）
- **preflight**: 思考が reasoning に分かれ・予算 64 で止まり・答えの中身（2, 3, 5, 7 の部分列）がある（3 seed で 1 回）・~3k トークンの先頭の合言葉（3 seed で 2 回以上 = KDA ＋ MLA の長い距離）

| PRESET（notebook `experiments/exp121/notebooks/exp121_ling3_direct_colab_v97.ipynb`） | 中身 | 対照（既存・回し直さない） | 対照との差 |
|---|---|---|---|
| `s65h1_direct_ling3_n2` | 直答 × 2 本（k0, k1）・h1 の 33 タスク（46 test input） | 27B の直答 xhigh 61k の k1 / k2（exp053・raw 17.0 / 19.5 = **18.25**）。参考: Flash-Next 19.5（exp118・1 本）・Spark 14.25（exp106） | PRESET は s65h1_direct_q35_9b_n2 と RUN_ID・ARM・重み・KV（auto）・保存先だけ（テストで確認）。27B とは腕・重み・量子化（W4A16 対 公式 FP8）・KV（BF16 対 FP8）・effort（なし 対 xhigh）・**温度（0.6 対 1.0）**・tokenizer が違う = 1 因子ではない（モデルの推奨の設定での当たりを測る） |

- 結果: `experiments/exp121/runs/colab/strat65h1_ling3_direct_t61k_n2_v1/`（読む前に env の server.variant と think / needle の preflight を確かめる）
- **費用の見込み**: DL 71.75 GiB（~4〜6 分）＋ 起動 ~5〜15 分 ＋ 生成 92 試行 × ~60k ≈ 550 万トークン。G4 の速さは未測定（有効 5.1B・KV が軽い → 同時 32 が入る見込み・~1,500〜2,500 tok/s なら ~40〜60 分）→ **~1〜2h・~9〜18 units**（MAX_HOURS 4.0 で上限 ~36）
- CPU テスト: `python3 experiments/exp007/test_exp007.py` → **556 passed**（v97 で追加 13: PRESET と q35_9b の差・設定のセル → PLAN が通る・RCFG（enable_thinking ＋ 予算の 1 段・T 0.6・既製の W4A16・ling3・KV auto・revision）・q35_9b との RCFG の差・サーバの引数（量子化 / KV / MM / 投機の指定なし・mamba align）・禁止の組 6 つ（revision・repo・FP8 KV・1 回書き・effort・投機）・preflight の 2 つを ling3 にも・notebook 1 本）

## 事前登録（2026-10-24・回す前）

**読みの単位**: raw（2 本の平均・33 タスク）。2 本の平均どうしの差の SD は ~2 タスク → **差 2 タスク未満は読まない**

- **主**: Ling の raw（2 本の平均）を 27B の 18.25 と比べる
  - **raw ≥ 21.5**（+3.25・exp118 と同じ線）→ **GO**: L4 の道（REAP-320 の bf16 → 自前の W4A16・REAP 後の当たりを G4 で・L4×4 で起動と tok/s）を机上から測定へ
  - **raw ≤ 16.25**（27B − 2）→ **NO**: Ling の器は見送り（SOFT・適用範囲「公式 int4・直答・思考 61k・T 0.6・h1」）
  - **間（16.25〜21.5）→ 当たりは 27B と並ぶ = 価値は速さだけ**（机上の上限 ~1.3 倍・REAP の目減りの前）→ 記録して相談（1 試行のトークンが 27B より ≥ 25% 少なければ実効の速さが上がる = 副の値も並べて読む）
- **副（判定にしない・全部 dump）**: 1 試行のトークン（やり直し込み・最後の試行の思考）・思考の予算で切られた率と切られなかった試行の当たり（選抜込み）・解析の率・盤の形が合う率・G4 の生成 tok/s（同時本数の帯ごと = exp118 の即時監査）・KV のトークン・variant・27B / Flash-Next / Spark とのタスクごとの 2×2・2 本の票の top-2

**この計器に負けうる経路は写るか**: 写る —— 当たりが低い・解析できない・予算で切られた後に答えない（exp118 の Flash-Next の 4 / 46）・思考が予算に効かない（preflight で止まる）・起動しない（KDA / MLA / compressed-tensors の MoE の kernel が sm_120 で）。**写らないもの**: REAP の目減り（この重みは刈り込む前 = 上限）・L4×4 の速さと KV・hidden・**public eval の混入**（Ling の学習データは TDS の要約だけ → 高く出る向き）・温度の差（0.6 対 1.0 = 1 因子でない）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab G4 `strat65h1_ling3_direct_t61k_n2_v1` | Ling-3.0-flash int4 × k0,k1 | **回さない（保留）**・実施前レビューは途中で止めた（未レビュー = 回すなら最初から通す） |

## 回さない（10-24・保留）

- ユーザー（10-24）「Ling-3.0-flash、AA の評価ではめっちゃ低いわ。3.1 のほうが性能高いらしいがそっちはパラメータ増えるから動かせないと思う」
- 確かめた: Artificial Analysis の Intelligence Index（v4.1.1・9 評価の合成）で **Ling 3.0 Flash 38 対 Qwen3.8 27B 52**（−14）https://artificialanalysis.ai/models/comparisons/qwen3-8-27b-vs-ling-3-0-flash
- 読み（推測）: GO（27B ＋ 3.25 タスク）には Ling が 27B を ARC で上回る必要があり、汎用の合成指標で 14 点下のモデルがそうなる事前の見込みは低い。しかも L4 の道は速さの上限でも ~1.3 倍 = 当たりが並ぶだけでは投資に見合わない → ~9〜18 units を使わない
- **再開条件**: Ling 系で AA の指標が 27B 並み以上かつ L4×4 に載る大きさの版が出たとき（3.1 は大きくなる = 載らない見込み・ユーザー）。v97 の腕（ARM "ling3"）と notebook は残す（実施前レビューは未了 = 回すなら最初から通す）
