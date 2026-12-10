# exp103 — exp068 の MTP 2 の draft を probabilistic に（本番の kernel・L4×4・commit → 検算 → Submit）【10-21 生成・CPU テスト 10 passed・事前登録 → **10-21 push（ユーザー「検証 + OK ならそのまま提出形式で」・version 1）→ commit v1: 関門 1〜3 すべて通過 → 提出の候補（枠は 10-22 09:00 JST から）** → 10-22 提出 **57502665**（ユーザー・採点中）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp100](../exp100/README.md)（G4・受理長 2.364 → 2.528）・[exp102](../exp102/README.md)（L4×4 の本番の設定の ABBA・R = 1.036・12h の模擬 +1.04）・[exp068](../exp068/README.md)（土台・LB 41.39 / 41.53 / 41.67）
> 既存記録の grep（`grep -rln "exp103\|mtpprob-l4" wiki/ experiments/*/README.md`）: なし

## 設計（[build_prob.py](build_prob.py) → `notebooks/exp103_mtpprob_l4.ipynb`・kernel `hiranorm/arc-agi2-exp103-mtpprob-l4`）

- **提出した exp068 の notebook（ディスクの版）**の CFG の server_variants だけを替える（exp082 と同じ作り）: 先頭に「exp068 の variant 0 の `--speculative-config` に `"draft_sample_method":"probabilistic"` を足した形」→ 後ろは exp068 の 4 本そのまま（P が起動しない・途中で落ちる → exp068 の greedy の MTP 2 に落ちる）
- プロンプト・思考の予算・rescue・fill・rerun / commit の締切・並び・metadata（docker・wheelhouse・model）は exp068 と同じ
- CPU テスト [test_exp103.py](test_exp103.py)（10 passed）: 後ろの 4 本 = exp068・先頭は speculative の中身以外 exp068 の variant 0 と同じ・speculative の文字列は exp102 の P2_21 と同じ・CFG のほかのキーは同じ・notebook の差は markdown と CFG の 1 行だけ・compile・0.25 MB・metadata は id / title / code_file だけ違う
- 実施前レビュー: 対象外（設定の 1 キー。サーバの引数としては exp102 の P2_21 で L4×4 で起動・4 腕とも ok）
- 費用: commit は exp068 と同じ締切（新規停止 0.8h・見捨て 1.5h）→ 壁時計 ~1.5h（exp068 の commit は 5,442 s）= **クォータ ~3.0h**（push の時点の残り 5h25m・ユーザー）

## 事前登録（2026-10-21・push の前）

**commit の関門**（全部通ったら提出の候補。どれか落ちたら出さない）
1. 起動: `server up (variant 0 …)` かつ server の log に `draft_sample_method': 'probabilistic'`（variant 1 に落ちたら P は本番の引数の組で起動しない → 原因を見る）
2. 受理: commit の server の log の受理長（exp099 の analyze_acc.py）≥ **2.43**（exp068 の commit 2.335 × 1.04・exp102 の比 1.062 の 2/3 強）
3. 完走: exp068 の commit と同じ形で終わる（submission.json が全タスク・fill が発火・例外なし）。commit の正解は小さい数なので判定に使わず、exp068 の commit と並べて記述だけ

**提出の条件**（10-21 ユーザーの判断で改訂・push の前）: **関門 1〜3 を通ったらそのまま提出**。分布の同一性の検算は提出の前に置かない（見送った選択肢 2026-10-21）→ exp101 の 3 回目は並行の傍証として後から読む。exp102 の事前登録の「提出は検算の後」はこの判断で上書き

**LB の読み**: 期待の大きさ（模擬 +1.04 の単位の得）は単発の分解能 ±4.5pt より小さい → LB は効果を測れない。**壊れていないかの検算**だけ: ≥ 37 なら壊れていない・< 34.5 なら害を疑う（exp082 と同じ線・基準 exp068 の 41.53 / 41.67）

- **この計器に負けうる経路は写るか**: commit は「起動しない・受理が伸びない・完走しない」を写す。**写らない: 正解率（分布の歪み）**→ 検算を別に置く・LB は大きな壊れ方だけ

## 分布の同一性の検算（提出の前には置かない・後からの傍証）

- (a) exp101 の 3 回目（ユーザーの Colab）: 理論の Σ min(p', q') が exp100 の実測の位置 1（0.845）に合う → 「vLLM の棄却判定が理論どおりの q を使っている」の傍証（出力の分布を直接は見ない）
- (b) 直接の検定: P のサーバの生成に target の logprobs（top 20）を付け、引かれたトークンの PIT（top_k 20 → top_p 0.95 で正規化した p' の累積で乱数化）が一様かを χ²。G のサーバを対照に（G4・vLLM 0.30・~3 units の見込み）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp103-mtpprob-l4` v1 commit → `runs/commit_v1/` | exp068 ＋ probabilistic | 10-21 push（version 1）→ COMPLETE → 10-21 回収・関門通過 |

## 結果（10-21・commit v1・一次: `runs/commit_v1/`（direct_l4_log.json・vllm_0_1.log・kernel の log）・受理は `analysis/acc.json`（exp099 の analyze_acc.py・exp068 の commit も同じ式で））

| 関門 | 値 | 判定 |
|---|---|---|
| 1 起動 | `launch variant 0` → `server up (variant 0, kv fp8, seqs 21) in 610s`・server の log に `draft_sample_method': 'probabilistic'`・再起動 0 | 通過 |
| 2 受理長（commit の server の log 全体） | **2.519**（位置 0.843 / 0.676・時間の 4 分位 2.53 / 2.50 / 2.50 / 2.57）対 exp068 の commit 2.335（0.759 / 0.576）= ×1.079 | 通過（≥ 2.43） |
| 3 完走 | 要求の例外 0・fill 3 / 3 本が終わり（exp068 は 2 / 2）・rescue 2 本・smoke 通過・KV の容量 1,193,024（exp068 1,194,372）・preempt の counter 41（exp068 68・log の行は両方 0）。submission.json は exp068 とバイト一致 = commit は fallback を書くだけ（答えを書く経路は rerun で初めて通る・即時監査） | 通過 |

- 速さ（commit の中・同じ 1.5h の締切・参考）: 生成の tok/s の中央 373.2 対 341.5（+9%）・忙しい区間の中央 403.1 対 382.8（+5%）・1 本の壁時計の中央 3,558 s 対 3,947 s（−10%）。**別の日・別のノードの比較**で、同じセッションの ABBA（exp102 の R 1.036）の ~2.5 倍 → 12h の模擬には exp102 の R を使い、この +9% は使わない
- 起動が 160 s 遅い（610 s 対 450 s）が、**原因は重みの読み込みが遅いノード**（Loading weights 182.8 s 対 36.3 s・install も 223 対 178 s）で、torch.compile（54 対 55 s・同じキャッシュのハッシュ）・warmup・graph capture は同じ → P の負担ではない（即時監査で訂正・exp102 の「起動は遅くならない」と整合）。窓の損は server_up 834 対 628 s = 206 s
- 正解（記述だけ・判定に使わない）: 8 / 23 キー 対 7 / 25（予算が揃った main 同士の 20 キーで 7 対 5）
- **パース 21 / 25 対 23 / 25 は説明できていない**（即時監査で訂正: 初稿の「窓が短い分」は誤り）: exp103 の 4 本のうち 142ca369#0・f560132c#0 は思考 61,439 で打ち切り → finish stop → 締切の ~950 s 前に終わってから**1 回目の解析に失敗**（見捨てたのはその投げ直し）・残り 2 本は length。exp068 では同じ 2 キーが解析でき 142ca369 は正解。差は main で 3 / 21 対 1 / 21（Fisher p 0.61）・打ち切りの中で 3 / 14 対 1 / 15（p 0.33）= 有意ではないが**分布の歪みの向きの小さな信号として残す**。答えの本文は raw に無く未確認 → exp104 の PIT で、思考の打ち切りの後の答えの区間も見る
- **提出前の差分の確認**: exp068 の notebook との差は intro の markdown と CFG の 1 行（server_variants の先頭に probabilistic の 1 本）だけ（CPU テスト）

### 読み

- 本番の kernel の形で probabilistic が起動し、受理長が exp068 の commit の ×1.079（ベンチの ×1.062 と同じ向き・別の日の対照なので大きさは比べない）・完走の形も同じ → **事前登録どおり提出の候補**
- 提出は 1 日 1 本・10-21 の枠は exp082（00:34 UTC）で使った → **10-22 09:00 JST 以降に Submit**（ユーザー）。台帳: `--set <id> kernel=arc-agi2-exp103-mtpprob-l4 baseline_id=57376106`
- LB の読みは事前登録のとおり（≥ 37 壊れていない・< 34.5 害）。分布の検算は exp104（Colab）で並行
- **この commit に写らないもの**（即時監査で足した・exp088 は commit の関門を全部通ったのに LB 32.36）: 12h の後半の長い文脈と安定性・hidden の最長のプロンプト・途中で落ちて greedy の variant に移るときの走行中の要求の見捨て・答えを書く経路
- **LB が 34.5〜37 の間のとき**（commit の後・LB の前に追記した読み方）: 壊れたとも壊れていないとも言わない。切り分け: exp104 の関門 B（分布）が通っていれば「12h の事故か揺れ」の側・外れていれば分布の側 → 次の提出で exp068 に戻すかを決める

## 即時監査（agent・2026-10-21）

| 指摘 | 処置 |
|---|---|
| 関門 1・2 は log と Prometheus の counter の 2 系統で再現（2.519 / 2.335・4 分位は閾値の上で exp068 と重ならない） | — |
| 「submission.json 240 タスク」は commit では空の検証（exp068 とバイト一致・答えの経路は rerun だけ） | 受け入れ → 文面を直した |
| 「preempt 0」は log の行数・counter では 41 対 68（exp088 の EN の物差しと違う） | 受け入れ → 訂正 |
| 起動 +160 s は重みの読み込みの遅いノード（182.8 対 36.3 s）・コンパイルは同じ | 受け入れ → 訂正（results も） |
| パース 21 / 25 の差は「窓が短い分」ではない（打ち切り → stop の後の 1 回目の解析失敗 2 本・exp068 では解析でき 1 本は正解）・有意ではない | 受け入れ → 「説明できていない小さな信号」として記録・exp104 の PIT で答えの区間も見る（答えの本文は raw に無い） |
| commit の中の +9% は別の日・別のノード（ABBA の ~2.5 倍） | 受け入れ → 模擬には exp102 の R を使うと明記 |
| 「写らないもの」から 12h の後半が抜けている（exp088 の前例） | 受け入れ → 足した・LB が 34.5〜37 のときの読み方を LB の前に追記 |
| 「ベンチの ×1.062 より少し大きい」は比べられる精度ではない | 受け入れ → 「同じ向き」までに |

## LB（10-22・提出 57502665）

**36.53**（基準 exp068 の 2 本の平均 41.53 と −5.00）→ 事前登録の**間**（34.5 ≤ LB < 37）= 害とも無害とも言わない（SOFT・単発）。台帳の verdict に同じ文

- ユーザーの読み（10-22）:「probabilistic は精度を下げるようだ」。**手元の証拠はこの読みを支えない**: Colab の rand30 で probabilistic の exp100（k7）と stock の exp099（k6）は 1 本の当たり 0.348 / 0.348・oracle 14 / 14・top-2 11.5 / 12.0。受理の方式は理論上どちらも target の分布を保つ（greedy = draft を one-hot として p(argmax) で受理・probabilistic = min(1, p / q)）。崩れうる所: vLLM の実装で q と p にかかる top_k / top_p の扱いが揃っていないと分布がずれる（未確認）・commit のパース 21 / 25 対 23 / 25（小さな未説明の信号）
- 交絡: exp068 から新しく push した派生 4 本（exp088 32.36・exp082 34.03・exp103 36.53・exp071 39.03）が全部 exp068 の 2 本（41.39・41.67）の下 → 個々の害と「exp068 の水準・環境のずれ」が分けられない → 次の枠は exp068 の 3 本目（handoff の予定どおり）
- 本番の土台に probabilistic を入れない（exp068 の greedy のまま）。再開条件: exp068 の 3 本目が ~35 前後に出て水準のずれと分かる、または Colab で probabilistic の害が 2 本以上で見える
