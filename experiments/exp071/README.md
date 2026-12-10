# exp071 — exp068 の rerun の並びを「test 入力のマス数の小さい順」に（L4×4・commit → Submit）【10-17 commit v1: 実質的に通ったのは関門 1（起動・構成）だけ・関門 2〜4 は完了 0 本で測れず / 情報なし（設計の誤り・記録から予見できた）・**commit は rerun の並びを一度も走らせていない**（commit は interleave で並べ直す）→ Submit は事前登録の外の判断（継承の議論）・即時監査で格下げ】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。根拠: [AN020](../../wiki/analysis/AN020-2026-10-17-order-and-grid-format.md)。土台: [exp068](../exp068/README.md)（exp058 の事実のブロック ＋ fill・57291598 LB 待ち）

## 背景と目的

- ユーザー案（10-17）:「output の予想が簡単でサイズが小さいやつは序盤に回す」・user_memo の「output のサイズのほうが難易度に関係するかも」
- AN020: 12h では 342 キー中 ~2 割が周 0 を投げられない（fill 込み）。解く前に分かる量のうち **test 入力のマス数**が当たりやすさと 1 本の長さを最もよく予測した（小さい 1/3: p 0.49・46.7k トークン／大きい 1/3: p 0.23・58.4k）。現行の並び（プロンプトの短い順）より、落とすキーを大きい入力の側に寄せられる → 模擬で **+4.8**（前半 / 後半の世界で +1.3 / +8.2・SOFT）。**即時監査の補正: 対照を本番の文字数の順・材料の長さを 67,564 で打ち切ると +4.15（前半 / 後半 +0.98 / +6.18）・タスクの復元抽出 40 回で 5〜95% が +2.9〜+7.7（負 0 / 40）・投げきれない割合は 16.6〜21%**
- **追記（10-17 夜）**: 鍵選びに使っていない exp069（無作為・事実入り・4 本）の材料で模擬し直すと **+9.5（タスクの復元抽出で 5〜95% +0.7〜+14.6・負 1 / 40）** → 向きは 2 つの材料で正（[AN020 の追記](../../wiki/analysis/AN020-2026-10-17-order-and-grid-format.md)）
- 費用も負け筋も小さい（並びの 1 行・プロンプトも要求も変えない）。**事実入りの提出の 2 本目を兼ねる**（35.83 を単独の土台にしない —— handoff の方針）

## 設計（`build_order.py` → `notebooks/exp071_order_mtp2_l4.ipynb`・kernel `hiranorm/arc-agi2-exp071-order-mtp2-l4`）

- exp068 の生成器（`build_obj_tail`）の出力の、direct_submit_main の並びの 1 行だけを置き換える:
  `keys = sorted(keys, key=lambda k: (test 入力の行数 × 列数, プロンプトの文字数, k))`（現行は `(プロンプトの文字数, k)`）
- commit: 起動と通常の流れの smoke だけ（新規停止 0.4h・見捨て 0.55h = exp065 v2 と同じ・GPU を節約）。rerun の締切（9.0h / 11.15h / 周 2）・プロンプト・サーバ・rescue・fill は exp068 と同じ
- CPU テスト: `python3 experiments/exp071/test_exp071.py` → **10 passed**（exp068 との差は冒頭の説明・並びの 1 行・commit の締切の 3 か所だけ・並びのコードを eval の 172 キーで実行して順を確認・metadata は id / title / code_file だけが違う）。exp068 の回帰（`TAIL_TARGET=exp068` の exp065 のテスト）33 passed
- 実施前レビュー: 学習コードではない・差は並びの 1 行 → 通していない

## 事前登録（2026-10-17・push の前）

> 既存記録の grep（`grep -rln -i "並び\|軽い順\|largest-first\|in_test" wiki/ <memory>/`）: ideas の「大きいタスクから先に処理するキュー（largest-first）」（未着手・逆向き —— 4 GPU の遊びを防ぐ目的。本番は 1 サーバ × 同時 21 で、遊びは fill が埋める）・AN001 §4 C1 の「軽い順」・hybrid の撤回（大きいタスクの top-1 が最低 —— AN020 と同じ向き）

**commit の関門（全部満たせば Submit）**: exp068 の関門 1〜4 と同じ（サーバが variant 0 で上がる・`cfg.direct.images` = `labels_objects_v1`・smoke と rescue・本番の要求で error 0・running ≥ 16 の生成 tok/s の中央値 ≥ 340・解析率 ≥ 0.70）。関門 5（fill）は 0.55h の commit では発火しない（cap < 16k）ので外す

**LB の読み**:
- 並びの効きは単発の LB では読めない（模擬の +4.8 は 1 本対 1 本の比較の 2σ ~7〜8 の中・1 本の std は 2.3〜2.8）→ ~~exp068 と並べ、事実入りの点の 1 つとして平均で水準を読む~~ **即時監査で訂正: exp058（事実）・exp068（＋ fill・模擬 +2.8）・exp071（＋並び・模擬 ~+4）は期待値の違う点 → 平均に入れるなら模擬の期待値を差し引いた残差で読む**（事実の水準 ≈ LB − 模擬の上乗せ）。並びの採否は模擬（AN020）で決めたもの（SOFT）として扱う
- **破局の線**: LB ≤ 23.9（exp068 と同じ線）→ hidden で並びが壊したか（大きい test 入力のタスクだけが残る終盤の偏り）・揺れか。commit のログを先に見る
- 写らないもの: 並びの効きの大きさ（hidden の分布が eval と違えば動く）・材料の選抜の偏り（AN019）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp071-order-mtp2-l4` v1 | commit（0.4h / 0.55h）→ Submit | **10-17 04:19 UTC push**（ユーザー確認・exp070 と並行で 2 枠目を使う例外許可）→ COMPLETE（wall 0.55h）・出力 `runs/commit_v1/` |

## 結果（commit v1・2026-10-17）

一次データ: `runs/commit_v1/`（`direct_l4_log.json`・`metrics_series.json`・`vllm_0_1.log`・kernel log・`submission.json`）

| 関門（exp068 の 1〜4） | 結果 | 判定 |
|---|---|---|
| 1. サーバが variant 0（MTP 2・同時 21）で上がる・再起動 0・tail installed（fill True・turn2 False）・`tail.disabled` None・log が書かれる・`cfg.direct.images` = `labels_objects_v1` | variant 0・fp8・21・起動 440 s・restarts 0・tail installed `{'fill': True, 'turn2': False, …}`・disabled None・images labels_objects_v1・窓 106,496・130 キー | 通過 |
| 2. smoke が 200・rescue の本番の発火で prefix の差 5〜12・rescue の error 0 | rescue `fired 0`・error 0。**0.55h では本番の試行が 1 本も終わらず（21 本とも見捨て）、rescue は発火しようがない** | **測れず** |
| 3. 本番の要求で error 0（見捨ての後に切れた要求は除く） | errors 0・transport 0（done 0・abandoned 21） | 通過（ただし完了 0 で弱い） |
| 4. running ≥ 16 の生成 tok/s の中央値 ≥ 340・解析率 ≥ 0.70 | tok/s 中央値 **410.7**（41 区間）・解析率は完了 0 で**測れず** | 速度は通過・解析率は測れず |

- vLLM のログに ERROR / OOM なし・kernel log の「error」は nbformat の警告と集計の行の文字列だけ。submission.json は exp068 の commit とバイト一致（commit は fallback）
- **事前登録の不備（受け入れる）**: commit を 0.4h / 0.55h の smoke にしたのに、関門は 1.5h の exp068 の 1〜4 をそのまま置いた → 完了した試行が要る関門 2・4（rescue・解析率・smoke の 200）は測れない組だった。~~exp065 v2 も…完了は少なかったはず（未確認）~~ **訂正（即時監査）: exp065 v2 の 0.55h の smoke は完了 0 本と記録済みで、exp068 はそれを理由に 1.5h を選んでいた → 記録から予見できた誤り**。速度の線 340 も 1.5h の窓で決めた線で、0.55h の序盤（KV が軽い）では自動的に通る（同じ窓 ≤ 2,000 s の exp068 は 408.7 対 exp071 411.9 = 差なし、という読みが正しい）
- **commit は rerun の並びを走らせていない**（即時監査）: commit の経路は sort の直後に `gsm.interleave(keys)` で重さが散らばる並びに直す → 並びの機構（小さい入力が序盤・大きい入力が終盤と fill）は commit のどの数字にも写らない。実機を通ったのは「並びの行が eval で例外を出さない → サーバ → 21 本の投入」まで
- **判定: Submit の候補（事前登録の「全部満たせば Submit」の外の判断）**。根拠は「exp068 は同じ部品で関門 1〜5 を通過済み（1.5h の commit）・exp071 との差は rerun の並びの 1 行だけ（CPU テストで notebook の差を確認・並びのコードを eval の 172 キーで実行）・この commit で起動 / 速度 / 通常の流れが壊れていない」。並びが hidden で何かを壊す経路（大きい test 入力が終盤に固まり fill の短い上限で切られる）は commit に写らない → LB の破局線 23.9 で見る
- 提出: 10-18 09:00 JST（00:00 UTC）以降の枠で、ユーザーが kernel の version 1 から Submit → `sync` → `--set <id> kernel=arc-agi2-exp071-order-mtp2-l4 baseline_id=57291598`

## 即時監査（agent・2026-10-17）

| 指摘 | 処置 |
|---|---|
| commit は rerun の並びを一度も走らせていない（commit は `gsm.interleave` で並べ直す）→「通常の流れが壊れていない」は並びについて何も言わない | 受け入れ → 結果の節に書き分けた。並びの実機の確かめは rerun（提出）だけ |
| 関門 2〜4 は完了 0 本で空振り / 自動的に通る組。exp065 v2 の完了 0 本は記録済みで予見できた。速度の線 340 は 1.5h の窓の線（同じ窓の exp068 は 408.7） | 受け入れ → 冒頭・結果を格下げ（実質は関門 1 だけ）・「未確認」を訂正。以後、smoke の commit には完了を要しない関門だけを置く（guardrails に 1 行） |
| 提出は事前登録の外の判断と明記すべき | 受け入れ → 判定に明記 |
| 模擬の対照は材料の pt_med 順で本番の文字数順ではない・材料の 49 / 850 本は 65,536 超（rescue 前の再試行の合算）→ 補正で +4.15（+0.98 / +6.18）・未投入 16.6% | 受け入れ → 背景に併記・AN020 にも追記 |
| 「± 0.4」は模擬の乱数の SE で不確かさではない（タスクの復元抽出で 5〜95% +2.9〜+7.7） | 受け入れ → 背景・AN020 を直した。notebook のコメントの「± 0.4」は提出する版（v1）なのでそのまま（挙動に影響なし） |
| 保存の `AN020_order_sim.json` が表と食い違う | 受け入れ → **原因: 速度 ×1.08 の模擬（V21 20.2）を同じファイル名で走らせて上書きした**。既定で再生成して表と一致（28.51 / +4.77）・速度の版は `AN020_order_sim_v21_20.2.json` に分け、スクリプトに TAG を足した |
| LB を「事実入りの点の平均」に入れるのは交絡 | 受け入れ → 模擬の期待値を差し引いた残差で読むと事前登録を直した（LB が返る前） |
| 鍵選びは in-sample・材料の p は事実なしの prompt が大半・KV の飽和は模擬に無い | 保留 → 確かめられない（事実入りの試行は ~48 本）。exp069（rand30・事実入り・4 本）の結果で「test 入力の大きさ × 事実入りの p」の順位関係を見直す |
