# exp054 — 直答 ＋ MTP 2 ＋ lbl（exp042・LB 28.19）に rescue（exp051）を足して 10-15 の枠で出す（L4×4・commit → Submit）【10-14 生成（`build_lbl_rescue.py`）・CPU テスト 26 passed・事前登録 → 10-14 push（v1・ユーザー「Push して良い」）→ commit v1 完走（1.70h）: **関門 1・2・4・5 通過・関門 3 は文字どおりには割った（error 1）が、原因は commit の見捨て（1.7h）でサーバを止めた瞬間に走っていた rescue の要求（同時に 20 本の通常の要求も transport で切れた）** → **ユーザー決定（10-14）: 10-15 09:00 JST の枠で Submit**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp042](../exp042/README.md)（lbl・LB 28.19 = exp037 と Δ +6.80 → lbl を土台に入れる）· [exp051](../exp051/README.md)（rescue の本体・commit v1 で本番の長さの prefix を通過・即時監査で 1 発火 ~2.2 万トークン相当の stall）

## 背景と目的

- 10-14: exp042（直答 ＋ MTP 2 ＋ lbl）の LB 28.19 が事前登録の Δ ≥ +4 に当たり、lbl を直答の土台に入れることになった。10-15 の枠は exp051（exp037 ＋ rescue・lbl なし）の予定だった
- **ユーザー決定（10-14）: 10-15 の枠は exp054（lbl ＋ rescue）に差し替える**（exp051 は出さない・見送った選択肢は ideas）
- この提出の役: ①lbl の 2 本目（exp042 の +6.80 が高い引きでないか）②本線に rescue の費用の得（正味 ~4.2 万トークン / 発火）を載せる

## 設計（[build_lbl_rescue.py](build_lbl_rescue.py)）

- exp042 の CFG（lbl = `images: labels_v1`・MTP 2・同時 21・`--chat-template-content-format openai`・思考 61,440・締切 新規停止 1.5h / 見捨て 1.7h）に、exp051 の build_rescue.build で rescue.py（exp051 と同一）と install を足す。**exp042 との差は rescue だけ**
- rescue の /tokenize は `direct.build_messages(task, j, cfg["images"])` で元の要求と同じ messages（lbl の text part の list）を描く
- テスト: [test_exp054.py](test_exp054.py)（exp051 のテストを lbl の list のプロンプトに直したもの）: notebook は exp042 と CFG・モジュール・POLLER・CHECK が同一で main は install の行だけ違う・rescue.py が exp051 と一致・偽の vLLM で commit / rerun を端から端まで（本番の要求も rescue の /tokenize も list でサイズの列入り）→ **26 passed**
- 実施前レビュー: 学習コードではなく、exp051（レビュー済み・🟡 3 を直した版）の rescue と exp042 の CFG の組み合わせだけ（差分は生成器 1 本）→ agent のレビューは通さない。新しい経路は「list の messages を /tokenize が元の要求と同じに描くか」だけで、commit の関門 2 で実測する

## 事前登録（2026-10-14・push の前）

> 既存記録の grep（`grep -rln -i "lbl.*rescue\|rescue.*lbl\|exp054" wiki/ experiments/*/README.md`）: exp042 の LB の節（同じ日に書いた「次: lbl を rescue などに入れる」の 1 行）だけ。lbl と rescue を組んだ記録は無い

### commit の関門（全部満たせば Submit）

1. サーバが variant 0（MTP 2・同時 21）で上がる
2. **smoke（短い / 長い）が通る**（/v1/completions が 200・finish stop か length）＋ **lbl の描画の一致**: 長い smoke と本番の発火の各行で `prefix_tokens − 元の要求の prompt_tokens − 思考のトークン` が 5〜12（exp051 は 7〜8 = `</think>` ＋ `Final answer:\n[[` の分）。外れたら /tokenize が list の messages を元の要求と違って描いている
3. 本番の発火で error 0（発火 0 なら「本番の経路は未発火」と記録して関門 2 で代える）
4. running ≥ 16 の生成 tok/s の中央値 ≥ 349（exp042 の commit 387.8 × 0.9）・`eval.parse_rate` ≥ 0.95（exp042 1.00 − 0.05）
5. **破局の検出（線を引き直した —— exp051 の即時監査）**: 完了したキーの当たりを、過去の commit 5 本（exp021・037・042・047・051）のキーごとの当たり率（(当たり + 0.5) / (本数 + 1)）の和と比べた z = (当たり − 期待) / sd が **−2.5 より上**。過去 5 本を 1 本抜きで測った z は −1.57〜+1.23（exp051 −1.57・exp047 −1.42・exp042 −0.50）で、この線は単発の揺れでは割れない

記録（関門にしない）: 発火の数・解析・当たり・rescue のトークンと壁時計・**発火ごとの stall（vllm log の 10 秒区間で、発火の間に失った decode のトークン）**・`speed.stall_frac`・投げ直しの残り（stop なのに読めない試行）

### LB の読み

- exp042（28.19）との差: ±4 の帯は読まない（rescue の見込みは正味 +0.4 程度で分解能の 1/10）。**この提出は事実上 lbl（＋ rescue）の 2 本目**として、exp042 と平均した lbl の LB を出す（exp037 系は exp037 と exp046 rerun の平均と比べる）
- Δ ≤ −4: rescue の経路（lbl の list の描画・MTP の下の長い prefill の stall）を commit のログで先に疑う。lbl が高い引きだった可能性と分けるには exp042 の再提出が要る
- この計器に負けうる経路は写るか: 写る（rescue が壊れて投げ直しも消えれば commit の解析率と当たりに出る・stall の費用は記録で見える・hidden の破局は −4 で写る）。写らないのは rescue の +0.4 の大きさの得

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| 生成 | `notebooks/exp054_lbl_rescue_mtp2_l4.ipynb`（0.20 MB） | テスト 26 passed |
| commit v1 | exp042 の CFG ＋ rescue・新規停止 1.5h・見捨て 1.7h | 10-14 11:25 頃 push（version 1）→ 13:17 完走 → `runs/commit_v1/` |

## commit の結果（2026-10-14・`runs/commit_v1/`・L4×4・variant 0 = MTP 2・同時 21・1.70h）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. variant 0（MTP 2・同時 21） | variant 0・起動 450 s・launches 1・restarts 0 | 通過 |
| 2. smoke ＋ lbl の描画の一致 | 短い: 1818057f#0・prefix 6,927 → 200・stop・解析 ✓（64.2 s）／長い: 409aa875#0 の全思考（34,712）・prefix 40,390 → 200・stop・解析 ✓（67.9 s）。`prefix − prompt_tokens − 思考` = 本番の発火 3 本で **8**・長い smoke で 5（思考の再トークン化の ±3） → /tokenize は lbl の list の messages を**トークン数の水準で**元の要求と同じに描いている（length の 3 本は exp051 と同じ 8。列の中身の一致は未検証 —— 即時監査） | 通過 |
| 3. 本番の発火で error 0 | 発火 4・読めた 3・**error 1**（`RemoteDisconnected`）・窓不足 0。読めた 3 本: f560132c#1（prefix 66,624・79.6 s）・a32d8b75#0（74,164・123.4 s）・80a900e0#0（69,092・109.8 s）。当たり 0 / 3 | **文字どおりには割った**（下） |
| 4. 速度・解析率 | running ≥ 16 の生成の中央値 **388.4**（exp042 387.8・線 349）・eval.parse_rate 1.00・KV 最大 100%・preempt 0 | 速度は通過・**解析率は計器として空**（即時監査: 完了キーは全部 1 試行で、読めずに投げ直したキーは見捨てられて分母に入らない。試行の単位では 15 / 22・rescue 込み 18 / 22 —— exp042 24 / 26・exp051 19 / 22） |
| 5. 破局（過去 5 本のキーごとの率からの z > −2.5） | 完了 18 キー（過去にあるのは 17）で当たり 5・期待 7.27・**z −1.38**（過去 5 本の 1 本抜き −1.57〜+1.23 の中） | 通過 |

- **関門 3 の error 1 の中身**: 20a9e565#0 が 04:11:33 に length で終わり（chat/completions 200）、rescue の /tokenize 2 本（200）の後に /v1/completions の prefill が始まった（vllm の生成が 04:11:43 から 44 → 37 tok/s に落ちる = prefill の stall）。その 28 秒後の 04:12:01 に commit の見捨て（1.7h）でサーバを止め、走っていた要求が全部切れた —— 通常の要求 20 本も同じ時刻に transport で切れている（tries の error_kind transport 20 本 ＋ rescue 中のワーカー 1 = stats.abandoned 21・exp042 の即時監査と同じ機序）。**rescue の経路の不具合ではなく、締切の kill に当たった**。rerun でも 12h の終わりに同じことが起きうるが、その行は元の行（答えなし）に落ちるだけで、提出は壊れない（例外を外に出さない —— exp051 のテストで確認済みの経路）
- 事前登録の関門 3 は「締切の kill に当たった要求」を除く書き方になっていなかった（書き方の漏れ）。文字どおりには割った → **ユーザー決定（10-14）「出す結論で OK」: 10-15 の枠で Submit**（次の rescue 系の事前登録では、見捨ての時刻の後に切れた要求を error から除く）
- 記録: exp042 と共通の 16 キーで 5 対 7（参考・exp042 は他 run より高くも低くもない）・`speed.stall_frac` 0.044（exp042 0.006・exp051 0.026。stall 23 区間のうち rescue 由来 18（本番の発火 16・長い smoke 2）・起動直後 1・無関係 4 —— 即時監査）・**発火ごとの stall（失った decode）: f560132c ~2.29 万・a32d8b75 ~1.72 万（過小）・80a900e0 ~1.77 万・kill された 20a9e565 ~0.80 万トークン**（exp051 の ~2.2 万と同じ桁）・**投げ直しの残り（stop なのに読めない）3 本**（7c66cb00#0・13e47133#0・e12f9a14#0 —— exp042 0 / 26・exp037 / 047 / 051 は各 1。rescue は length にしか発火しないので rescue の害ではない。lbl か引きかは分けられず、未完了のキーなので raw が無い）・rescue の当たり 0 / 3（exp048・051 と合わせて 0 / 16）・思考の上限に当たった率 0.50

## LB（2026-10-16 sync・submission 57199568）

- **public 27.64**（exp042 28.19 と **−0.55 ≈ −1 タスク**）→ 事前登録どおり ±4 の帯で読まない（rescue の効き・損は分からない）。lbl 系の点として記録（直答系の 6 本目）
- 10-15 の訂正（rescue で 1 因子違うので lbl の 2 本目ではない）のとおり、exp042 と平均した「lbl の LB」には使わない。exp058 の LB の Δ の土台の片方（(28.19 + 27.64) / 2 = 27.92）にだけ使う（[exp058](../exp058/README.md) の「LB」節）

## 即時監査（agent・2026-10-14）

| 指摘 | 処置 |
|---|---|
| 関門 1・2・3・5 の数字・z −1.38・発火の明細・共通 16 キーで 5 対 7 は一次データと一致。関門 3 の error 1 の帰属（見捨ての kill）は時刻とサーバの生存（/metrics が最後まで 200・Traceback なし・rescue は 80〜123 s かかり 28 秒では終わらない）で維持。kill の後も submission.json は書き切った | 維持 |
| 「通常の 21 本も切れた」は 20 本（21 = 20 ＋ rescue 中の 1） | 受け入れ → 本文・results を直した |
| 関門 4 の eval.parse_rate はこの日程では構造上 1.00 にしかならない（読めずに投げ直したキーは見捨てられる）。試行の単位では 15 / 22 | 受け入れ → 関門 4 の表に明記。次の commit の事前登録では試行の単位（rescue で救った分を含む）で引く |
| 事前登録の記録「発火ごとの stall」「投げ直しの残り」が未記載。後者は 3 本で過去（0〜1）より多い | 受け入れ → 本文に追記（stall ~1.7〜2.3 万 / 発火・stop 未解析 3 本は lbl か引きか分けられない） |
| 関門 2 の一致はトークン数の水準まで（列の中身は未検証）・「再トークン化の ±3」は未検証の説明 | 受け入れ → 表を「トークン数の水準で」に限定 |
| stall_frac の内訳は「発火 4 ＋ smoke 2」だけではない（rescue 由来 18 / 23） | 受け入れ → 本文を直した |
| LB の読みは「lbl の 2 本目」ではなく「lbl（＋ rescue）の 2 本目」 | 受け入れ → 直した |
| 未完了キーの raw を保存していない（stop 未解析の本文が読めない） | 保留 → 次に提出 kernel を作り直すときに、見捨てた / 未解析の試行の raw も保存する（ideas） |
