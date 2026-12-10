# exp144 — 【10-31 LB 35.69 = exp140 に −6.81 = 害の候補（SOFT）】exp140（exp068 ＋ LoRA ＋ vLLM 0.32.0）の adapter を sft132（r16）→ sft138（r32）に差し替えた提出 kernel（L4×4・commit → Submit は枠と相談）【10-28 生成（`build_sft138.py`）・CPU テスト all ok・事前登録 → dataset 作成（10-28 00:10 UTC）→ 10-28 ~00:20 UTC push（ユーザー「push までしていい」）→ **commit v1: 関門 1〜7 通過（lp_diff +120.8 = exp140 と同じ・tok/s 0.985 倍）・上限の後の答えの length 2 / 8（0.32 の 2 本で 6 / 17 対 0.30 の 2 本で 1 / 22）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp138](../exp138/README.md): sft138 = sft132 と同じ 831 本・同じ設定で LoRA の rank だけ r16 / α32 → r32 / α64。h1 20.50 対 sft132 19.50（+1.00・区別できない・**キー単位は 53 対 53 = 差 0**）。上限 18 / 92 対 23（帰無の内）
> - [exp140](../exp140/README.md): 土台（commit で関門 1〜7 通過・lp_diff +120.6・tok/s 374.2・同じ 22 キーで上限 9 / 当たり 6）
> - [exp142](../exp142/README.md): 0.32 の答えの部分は G4 で害なし → exp140 は提出の候補
>
> 方向: ユーザー（10-28）「push までしていい」（exp138 の事前登録の分岐「区別できない → commit の上限の数で選ぶ」から）
>
> 既存記録の grep（`grep -rln "sft138-adapter\|exp144\|r32 の提出\|sft138 を提出" wiki/ experiments/*/README.md <memory>/`）: handoff（今日の 1 行）だけ。**r32 の adapter を L4×4 の本番の経路で回した記録は無い**

## 目的と仮説

- exp140 と 1 因子（adapter の rank: 同じ本・同じ設定で r16 → r32）だけ違う提出 kernel を作り、r32 が本番の経路（vLLM 0.32・MTP 2・同時 21・`--max-lora-rank 32`）で壊れずに載ることを commit で確かめる
- 負けうる経路:
  - ①`--max-lora-rank 32` で LoRA の buffer が増え、KV の容量か速さが落ちる（G4 の h1 では KV −0.6%・速さは同じ）
  - ②r32 の adapter が vLLM で弱く / 違って載る（exp138 の即時監査: Colab の preflight の lp_diff は sft138 +10 / +94 対 sft132 +1,311 / +1,231。ただし Colab の preflight は生成した列の採点で base の lp_sum も run ごとに動く = 不具合の証拠ではない）→ Kaggle の preflight は固定の 256 トークンなので、exp134 / exp140 の +118.7 / +120.6 と直接並べられる
  - ③h1 で見えない事実ありの経路での縮み・伸び

## 設計（[build_sft138.py](build_sft138.py) → `notebooks/exp144_v032_sft138_l4.ipynb`・kernel `hiranorm/arc-agi2-exp144-v032-sft138-l4`）

- exp140 の生成器（[exp140/build_v032.py](../exp140/build_v032.py)）に、exp134 → exp130 と同じ差し替え方で adapter だけを渡す
  - LORA_SHA 99c0e59b1e1a → **81d4349419de**・LoRA の節のコメント 1 行・INTRO・kernel の slug
  - dataset: `hiranorm/arc2-exp132-sft132-adapter` → **`hiranorm/arc2-exp138-sft138-adapter`**（private・adapter_config.json・adapter_model.safetensors 830 MiB・rft_meta.json）
  - `--max-lora-rank` は adapter_config.json の r を読む（exp127 の節）→ 32
- 同じもの: vLLM 0.32.0・起動の引数・要求の側のコード（直答・rescue・tail・fill）・docker・model
- CPU テスト [test_exp144.py](test_exp144.py)（**all ok**）: exp140 の notebook との差はセル 0（INTRO）と 13（LORA_SHA とコメントの 4 行）だけ・sft132 の sha がどこにも残っていない・0.32.0・全セルの構文・metadata の差は id / title / code_file / dataset だけ・253 KB・**上げる adapter の実物で notebook と同じ照合**（sha1 先頭 12 = 81d4349419de・rft_meta の sha と complete・r 32）
- 実施前レビュー: 対象外（学習コードではない・adapter の差し替え）
- 費用: commit ~1.5h（exp140 の wall 1.50h）→ L4×4 のクォータ ~3h

## 事前登録（2026-10-28・push の前）

### commit の関門（exp140 の 1〜7 と同じ・adapter の値だけ替える）

1. variant 0（MTP 2・同時 21）で LoRA 付きで上がる・`lora.sha` = 81d4349419de・`lora.rank` = 32・`served_model_name` = q27b_base
2. LoRA が効いている: |lp_diff| ≥ max(10, 5 × |lp_floor|)、または生成が素と adapter で違い素と素で同じ
3. smoke・rescue・本番の要求で error 0・`short_room` 0
4. running ≥ 16 の生成 tok/s の中央値 ≥ 290・adapter が学習していないタスクの試行の解析率 ≥ 0.70
5. fill が発火して errors 0
6. 起動ログの `v0.32.0`
7. lora_preflight の `n_tokens_full` = 1,342（exp134 / exp140 と同じ）

### 記録（判定にしない）

- lp_diff を exp134 +118.7・exp140 +120.6 と並べる（同じ固定の 256 トークン）。**sft132 の 1/10 未満（< 12）なら、r32 が vLLM で弱く載っている疑い → Submit の前に原因を見る**（関門 2 を通っても）
- tok/s ÷ exp140 の 374.2（**0.93 未満**なら原因を見る）・KV の容量・受理率（exp140 0.708）・起動の秒数
- 同じ 22 キーで上限に当たった本（exp140 は 9）・当たり（6）・上限の後の答えの length（exp140 4 / 9）
  - **これで adapter を選ばない**（exp138 の即時監査: exp140 自身が「1 キー 1 本の数え上げは読まない」と書いた計器・同じ sft132 で exp134 7 → exp140 9 と版で動く・h1 では上限 −5 が正解キー ±0 に変わった = 機序がスコアを動かさない）。exp138 の事前登録の分岐「commit の上限の数で選ぶ」は、この理由で**使わない**（事前登録からの変更・push の前に書く）

### Submit の読み

- r16 と r32 は h1 でキー単位 53 対 53 = どの計器でも区別できていない → **commit で選ぶことはしない**。Submit するかは関門を通った後に枠と相談（単発の LB ±4.5 では差は読めない。出すなら「r32 が本番の経路で害でない」の検算 = LB − exp140 ≤ −4 で害の候補・それ以外は読まない）

### この計器に負けうる経路は写るか

- 写る: 起動しない・LoRA が載らない / 弱く載る（lp_diff）・遅さ・KV・error
- **写らない**: r16 と r32 の当たりの差（22 キー・1 本）・12h の後半

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `arc-agi2-exp144-v032-sft138-l4` v1 commit | 上の関門 1〜7 | dataset `hiranorm/arc2-exp138-sft138-adapter`（private・3 ファイル・safetensors 870,439,776 B を files で確かめた）→ 10-28 ~00:20 UTC push → **COMPLETE（wall 1.50h）**・出力は `runs/commit_v1/`・解析は [analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json` |

## 結果（10-28・`python3 experiments/exp144/analyze_commit.py`）

| 関門 | 値 | 判定 |
|---|---|---|
| 1. variant 0 で LoRA 付き | variant 0・launches 1・起動 520 s・`lora.sha` 81d4349419de・`lora.rank` 32（起動の引数 `--max-lora-rank 32`）・`served_model_name` q27b_base | 通過 |
| 2. LoRA が効いている | lp_diff **+120.76**・床 0.0（素 = 素）。生成の枝は不成立（1 トークン " Python" が 3 腕で同じ・exp134 / exp140 は違った）→ lp の枝で通過 | 通過 |
| 3. error | 要求の error 0・rescue 2 本（解析 2・error 0・short_room 0）・result_errors 0 | 通過 |
| 4. 速度・解析率 | running ≥ 16 の生成 tok/s の中央値 **368.5**（線 290）・未学習のタスクの試行の解析率 13 / 15 = 0.87 | 通過 |
| 5. fill | started 4・done 4・errors 0 | 通過 |
| 6. 版 | `Initializing a V1 LLM engine (v0.32.0)` | 通過 |
| 7. プロンプト | n_tokens_full **1,342**・先頭 256 の ids が exp140 と同じ | 通過 |

**関門 1〜7 を通過 → Submit できる状態**（関門の定義の上で）

| 記録 | exp134（0.30・sft132） | exp140（0.32・sft132） | **exp144（0.32・sft138）** |
|---|---|---|---|
| lp_diff（固定の 256 トークン） | +118.75 | +120.63 | **+120.76**（exp140 の 1.001 倍） |
| tok/s の中央値（running ≥ 16） | 367.5 | 374.2 | **368.5**（exp140 の 0.985 倍） |
| MTP の受理率 | 0.701 | 0.708 | 0.715 |
| KV の容量 | 1,097,313 | 1,108,097 | 1,093,269（exp140 の −1.3%） |
| 起動（s） | 540 | 530 | 520 |
| 見捨て | 0 | 2 | 1 |
| 1 回目の試行が返ったキー（tries の行）/ eval の keys_done | 28 / 28 | 30 / 29 | 28 / 27 |
| 共通 27 キーで上限 / 当たり | 7 / 10 | 9 / 8 | 8 / 6 |
| 共通 27 キーの思考（平均 / 中央値） | 46.7k / 53.4k | 46.2k / 52.9k | 45.1k / 48.0k |
| **上限に当たった本のうち、答えも 4,096 で切れた（finish = length）** | 0 / 7 | 4 / 9 | **2 / 8** |

- **Kaggle の本番の経路では r32 は載って効く**: 固定の 256 トークンで lp_diff は sft132 と同じ大きさ・トークンごとの adapter の lp は exp140 と 82 / 255 で 0.5 以上違う（base は 18 / 255）= sft132 とは別の adapter が同じ大きさで効いている。ただし同じ版でも base の lp_sum が run 間で −5.5 動く = 「1.001 倍」の精度は ±5 程度。exp138 の Colab の preflight の +10 / +94 の原因（生成した列の採点の揺れか、Colab 側の載り方か）はこの計器に写らない（未検証）
- **速さ・KV は害の線の内**（0.985 倍 > 0.93）。KV の −1.3% は設定が同じなら決定的な値（exp130 = exp134 = 1,097,313）= r32 の LoRA の buffer の実在の費用。tok/s の ~3% の損は commit の分解能（exp140 の区間 [0.97, 1.06]）では否定できない
- 共通 27 キーの上限 / 当たり（8 / 6）は **事前登録どおり読まない・adapter はこれで選ばない**（1 キー 1 本・exp134 / exp140 も同じ adapter で 10 → 8 と動く）
- **上限の後の length（exp142 の即時監査の保留 = 本番の経路でプールして読む）**: 0.32 の 2 本（exp140 sft132・exp144 sft138）で **6 / 17**、0.30 の 2 本（exp130 sft128 1 / 15・exp134 sft132 0 / 7）で **1 / 22**（Fisher 片側 p 0.019・exp134 だけと比べると 0.09）
  - **p 0.019 は仮説を生んだ exp140 の 4 / 9 を含めたプール**（即時監査）。独立した新しい観測は exp144 の 2 / 8 だけで、これだけなら対 1 / 22 で p 0.17・対 exp134 で 0.27・**対 0.30 の同じ経路の commit 15 本の全プール（18 / 190 = 9.5%）で 0.20 = 再現は未確認**
  - 対照の選び方: 0.30 側を 2 本（1 / 22・率の低い側）に絞っていた。全プールでは 6 / 17 対 18 / 190 で p 0.007（向きは強まる）が、その強さは exp140 単独（4 / 9・p 0.007）から来る。run 間のばらつきも大きい（0.30 でも exp054 は 4 / 12）。同じキーで揃えると 0.30 は 8 / 87 対 0.32 の 6 / 17（p 0.011）= 「どのキーが上限に当たったか」の構成だけでは説明しにくい
  - 効果が本物なら、exp142（G4・MTP なし・文字列の `</think>`）で答えの部分の版の害が無かったので、候補は ①本番の経路にしか無い差（L4 の kernel・MTP 2・思考の予算での `</think>` の差し込み・同時 21 本）②0.32 の思考そのものが切れやすい本を作る（exp142 の写らない経路 ④・出どころ別の L 0.188 対 0.152 の向き）
  - 損の経路: 上限の本の当たりはもともと ~0 = 当たりへの直接の害ではなく時間の損。exp144 の length 2 本はどちらも rescue で読めた（69 s・90 s）。**見捨ての 1 本（13e47133#0・exp140 と同じキー）は length ではなく「上限 → 答えは stop（1,864 トークン）だが解析できない → rescue の対象外 → やり直し → 締切」**。損を数える計器は「上限 → 解析できない」にも広げる: exp144 3 / 8・exp140 4 / 9・exp134 0 / 7・exp130 1 / 15
  - 再開の読み: 次の 0.32 の commit か提出の上限の本を、exp140 を除いて事前登録した線で読む
- Submit の読み（事前登録のまま）: r16 と r32 は区別できていない → commit で adapter を選ばない。出すなら LB − exp140 ≤ −4 で害の候補・それ以外は読まない。差は 1 因子ではない（adapter の中身 = 別の学習 run と、max-lora-rank の buffer = KV −1.3% が一緒に動く）= LB の差は rank に帰属できない

## 即時監査（agent・2026-10-28）

| 指摘 | 処置 |
|---|---|
| 関門 1〜7 の数値は一次データと一致・r32 は本番の経路で載って効く（トークンごとに sft132 と別物） | 受け入れ（本文のまま・トークンごとの照合を足した） |
| 関門 2 の生成の枝は不成立（1 トークンで同じ）・lp の枝で通過 | 受け入れ → 表に書いた |
| Colab の +10 / +94 の原因の帰属は未検証 | 受け入れ → 「写らない」に直した・handoff も「載って効く」まで |
| KV −1.3% は決定的な費用・tok/s の ~3% の損は否定できない | 受け入れ → 直した |
| 「終わったキー」は tries の行数（keys_done は 28 / 29 / 27） | 受け入れ → 列を直した |
| 見捨ての 1 本は length ではなく「上限 → 解析できない」（13e47133#0） | 受け入れ → 損の計器を広げて書いた（3 / 8・4 / 9・0 / 7・1 / 15） |
| p 0.019 は発見に使った exp140 を含めたプール・exp144 だけなら p ≈ 0.2 = 再現は未確認 | 受け入れ → 本文・results・handoff に併記 |
| 0.30 側の対照を 2 本に絞った（同じ経路の 15 本で 18 / 190） | 受け入れ → 全プールと run のばらつきを書いた（向きは同じ） |
| 候補から「0.32 の思考そのものが切れやすい本を作る」が落ちていた | 受け入れ → 候補 ② として戻した |
| LB の差は rank に帰属できない（adapter の中身と buffer も動く） | 受け入れ → Submit の読みに書いた |
| Colab の preflight を固定の 256 トークンで回して sft132 / sft138 を並べる | 保留（Kaggle で載ることは確かめた・Colab の評価の妥当性が要るときだけ） |

## LB（10-31）

- **35.69**（57790993）= exp140（42.50）に **−6.81** → 事前登録の「LB − exp140 ≤ −4 で害の候補」に当たる（SOFT・単発・sd ~2.3 で ~3 sd）。差は 1 因子でない（adapter の中身 ＋ rank の buffer = KV −1.3%）→ rank に帰属できない
- adapter の LB を並べると sft126 44.86・sft128 44.44・sft132 39.72 / 42.50・sft138 35.69 → **final の adapter は sft126 のまま**（ユーザー 10-31「LoRA アダプターは今の最高で確定っぽい」）
