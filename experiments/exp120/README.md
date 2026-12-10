# exp120 — 学習の器の候補 4B の当たりの関門: Qwen3.5-4B（対照）・empero Qwen3.8-4B-Distill・FrogNano-4B の直答を h1 の 33 タスク × 2 本（Colab G4 × 3 本並列）【10-23 設計・生成器 v96（CPU テスト 543 passed）・事前登録 → **回さない**（10-24・ユーザー: exp119 の 9B が 3 本とも raw ~2）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。調査: [four-b-reasoning-candidates-2026-10](../../wiki/research/external/four-b-reasoning-candidates-2026-10.md)（Qwen3.5-2B / 4B / 9B の tokenizer.json はバイト一致・27B と Flash-Next と同じ id 空間・4B の ARC の公開値は無い）。前提: [exp119](../exp119/README.md)（同じ腕の 9B の 3 本・実施前レビュー済み）・[exp106](../exp106/README.md)（Spark-X2.6-4B の h1 の直答 raw 14.25）
> 方向: ユーザー（10-23）「ついでに qwen3.5 4B モデルの派生も調べておこうか。flash next でプログラムが強かったら、flash next で正解データ作って 4B ないし 9B に SFT または DPO でもいける」→ 調査の後「作ろう・3 本目は FrogNano で」（見送った候補: wflying/Qwen3.5-4B-RL-MATH = non-thinking で学習・評価・DL 149）
> 既存記録の grep（`grep -rln -i "qwen3.5-4b\|frognano\|empero" wiki/experiments/ experiments/*/README.md <memory>/`）: ideas（10-23 の 9B / Flash-Next の蒸留の項）だけ = Qwen3.5-4B 系の ARC の当たりは測っていない

## 目的

Spark-X2.6-4B と同じ大きさで、**tokenizer が 27B・Flash-Next と同じ**（教師の本を同じ token id 列のまま学習に使える・Spark は tokenizer が違う）器があるか。Spark と並ぶなら、tokenizer の利点だけで学習の器として上になる。FrogNano はテストの実行の報酬だけで RL した code の派生（プログラムの生徒の候補）、empero は Qwen3.8-2.4T の思考の SFT（私たちの「Qwen3.8 の本を 4B に」の安い先行例）

## 設計（生成器 v96・ARM "q35_9b" = exp119 と同じ腕）

| PRESET（notebook `experiments/exp120/notebooks/`） | 重み（HF・revision 固定） | license | 公表値（調査より・自己申告） |
|---|---|---|---|
| `s65h1_direct_q35_4b_n2`（`exp120_q35_4b_direct_colab_v96.ipynb`） | `Qwen/Qwen3.5-4B@851bf6e` | Apache-2.0（LICENSE あり） | 第三者: MathArena AIME 2026 ~89.7（上限 65.5k・平均出力 ~27.9k）・Noema の測定で 32k の上限だと難問で繰り返し / 未完 30〜65% |
| `s65h1_direct_empero4b_n2`（`exp120_empero4b_direct_colab_v96.ipynb`） | `empero-ai/Qwen3.8-4B-Distill@c83cb7a` | Apache-2.0（teacher は qwen3.8-max） | Qwen3.8-2.4T の思考 ~4.5 万件の full SFT・gsm8k −6.5（証拠は弱い） |
| `s65h1_direct_frognano4b_n2`（`exp120_frognano4b_direct_colab_v96.ipynb`） | `microsoft/FrogNano-4B-2609@b90468c` | MIT（metadata・本文は Apache-2.0 とも） | テストの実行の RL だけ・SWE-bench Verified 39.4 → 61.5 |

- 3 本とも `Qwen3_5ForConditionalGeneration`・`chat_template.jinja` は Qwen3.5-4B / 9B と同じ sha（`f54c154d3de0`）・`tokenizer.json` も同じ。empero だけ generation_config がある（eos と pad だけ = sampling の既定は入らない）
- 要求・サーバ・preflight は exp119 と同じ（その場の FP8・FP8 KV・qwen3 の parser・enable_thinking ＋ 予算 61,440・1 要求 65,536・T1.0 / top_p 0.95 / top_k 20 = Qwen3.5 の推奨から presence_penalty 1.5 を外した形）。PRESET は exp119 の q35_9b と RUN_ID・重み・保存先だけが違い、RCFG の差は重みだけ（テストで確認）
- **実施前レビュー: 対象外**（腕のコードは exp119 でレビュー済み・ここは重みの定数と PRESET の設定値だけ）
- 対照（既存）: Spark-X2.6-4B の h1（raw **14.25**）・27B（**18.25**）・同じ腕の 9B（exp119・並走 / 先行）
- **費用の見込み**: 4B は 9B より速い → 1 本 ~8〜14 units・3 本で ~25〜40 units（MAX_HOURS 4.0）
- 回す順: Flash-Next（exp118）→ 9B（exp119）→ この 4B（Colab の同時は 3 本まで）

## 事前登録（2026-10-23・回す前）

**読みの単位**: raw（2 本の平均・33 タスク）。差 2 タスク未満は読まない

- **主**: 3 本の最良の raw を Spark の 14.25 と比べる
  - **最良 ≥ 16.25**（Spark ＋ 2）→ 4B の器の候補（Spark より上）。exp119 と同じく勝者の呪いがある → 器に決める前に k2, k3 を足して 4 本でも ≥ Spark ＋ 1
  - **最良 ≤ 12.25**（Spark − 2）→ Qwen3.5-4B 系の器は見送り（SOFT・適用範囲「この 3 本・その場の FP8・直答・思考 61k・h1」）
  - **間（12.25〜16.25）→ Spark と並ぶ = tokenizer の利点（27B / Flash-Next の本をそのまま使える）で器の候補に残す**。Spark の段 2 と並べて、教師の本の出どころで決める
- **副**: 派生 − 素（Qwen3.5-4B）≥ +2 → その派生を出発点に。FrogNano は直答が低くても 1 回書き（プログラム）は別に測る価値がある（直答の関門は code の力を写さない）→ 低ければ 1 回書きの追試を相談
- **副（判定にしない・全部 dump）**: exp119 と同じ（トークン・上限に当たった率 = 繰り返しの交絡の検出・自然に終えた本の当たり・解析の率・tok/s・Spark / 27B / 9B とのキーごとの 2×2）
- **この計器に負けうる経路は写るか**: exp119 と同じ。加えて **写らないもの**: FrogNano の code の力（直答だけを測る）・empero の teacher の license が学習の器に使えるか

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab G4 `strat65h1_q35_4b_direct_t61k_n2_v1` | Qwen3.5-4B × k0,k1 | Colab 待ち |
| Colab G4 `strat65h1_empero4b_direct_t61k_n2_v1` | empero Qwen3.8-4B-Distill × k0,k1 | Colab 待ち |
| Colab G4 `strat65h1_frognano4b_direct_t61k_n2_v1` | FrogNano-4B-2609 × k0,k1 | Colab 待ち |

## 回さない（10-24）

- exp119 で同じ腕の 9B（素・Ornith・NeoHorse）が 3 本とも raw ~2（Spark 14.25）→ 4B が Spark を超える見込みは低い・同じ FP8 の腕なので回しても 9B の追認にもならない（exp119 の即時監査）→ ユーザー「回さない」（見送った案は ideas）
- 再開条件: exp119 の BF16 の対照（ideas の保留）で Qwen3.5-9B が ≥ 16.25 に戻ったとき（FP8 の経路が原因）→ 4B も BF16 で回す
