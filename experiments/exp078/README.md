# exp078 — 出力の検算を本番の提出 kernel に入れる（exp071 ＋ outcheck・L4×4・commit → Submit）【10-18 設計・実装・CPU テスト済み・実施前レビュー「投入可」（🟡 3 を直した）・10-18 push → **commit v1: 関門 1〜3 通過**／**2 ターン目は 2 段とも prefix cache 0（5〜8 万トークンを 2 回 prefill し直す）→ 実費を入れた模擬で見込みは r_c 0.20 で −0.25〜−1.8（即時監査）→ このままでは出さない側**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。根拠: [exp076](../exp076/README.md)・[exp077](../exp077/README.md)（独立の答えで層の集計は再現・r_w 0.024 → 0.333）・[AN026](../../wiki/analysis/AN026-2026-10-18-check-vs-think-cap.md)（上限は 61k のまま）。土台: [exp071](../exp071/README.md)（exp068 ＋ test 入力の小さい順・10-18 提出 57337550・LB 待ち）

## 背景と目的

- ユーザー（10-18）:「設計入って」（exp077 の後）
- 本番の見込み（exp077 の即時監査を受けて）: 本番の事実入りプロンプトでは、検算が効く「性質を破り自然に止まった外れ」の型は other 55%・誤報 40%・same_shape（行の書き落とし）5% → **r_c ≈ 0.22 → AN026 の模擬で ~+1 点**（sd ~0.9）。単発の LB では読めない大きさ → commit で機構と費用を実測し、LB は破局の検出に使う

## 設計（`build_check.py` → `notebooks/exp078_check_mtp2_l4.ipynb`・kernel `hiranorm/arc-agi2-exp078-check-mtp2-l4`）

- **土台は提出した exp071 の notebook（ディスクの版）そのもの**。生成器を回し直すと direct.py が現行の v54 に変わり 1 因子でなくなるため、notebook を読んで差分だけを当てる
- 差（テストで確認）:
  1. `outcheck.py`（新規・[outcheck.py](outcheck.py)）・`invariant_check.py`（scripts/ のまま）・`make_check_set.py`（exp076 の check_text のまま）を %%writefile で足す
  2. `turn2.py` を exp077 版に（exp063 版の上位互換・tail の 2 ターン目は切ったまま）
  3. install のセル: `tail.install` の後に `outcheck.install`・モジュールの pop
  4. commit の締切: 新規停止 1.2h・見捨て 2.0h（検算を実機で発火させる・exp071 は 0.4h / 0.55h）
- **outcheck の動き**:
  - 周 0（k == 0）の試行の文脈を direct.attempt の包みでスレッドに置く → **job が行を返した直後（行の t_end の後）に、同じスレッドで**判定と 2 ターン目を投げる
    - 1 つ目の生成のブロックが prefix cache に残っているうちに読み直す（exp065 v1 では、後回しの 2 ターン目の再 prefill が fill を止めた）
    - t_end の後なので、tail の速さの見積もり（fill の cap）を乱さない
  - 条件: 自然に止まった（最後の試行の思考 < 0.99 × その要求の予算・finish stop・rescue なし）・解析できた・`invariant_check.check` が空でない
  - 2 ターン目: exp077 と同じ列（1 つ目のプロンプト ＋ 思考 ＋ `</think>` ＋ 本文 ＋ check_text ＋ TURN2_TEXT）・n 1・思考 ≤ 16,384（窓の残りで縮む）→ 答え 4,096
  - 2 つ目は `CHECK_ROWS` に置き、`build_submission` を包んで **attempt_2 の第 1 候補**にする（k = 0.5 の行として差し込む → 1 つ目と同じなら次の候補 = 従来どおり）。attempt_1 は従来のまま
  - **時間の守り**: 見捨て − 余白 300 s − 今 < (16,384 ＋ 4,096) ÷ 12 tok/s ＋ prefill ÷ 1,400 tok/s なら投げない
  - **1 つ目の行の保険**: 検算の途中で見捨てに当たっても 1 つ目を失わないよう、検算の前に周 0 の行を `SAFE_ROWS` に控え、提出で欠けていれば補う
  - 例外はすべて飲み込む（1 つ目の行はそのまま）。集計は `game_submit_main.LOG["outcheck"]`（commit の `direct_l4_log.json`）: 周 0 の数・自然・性質を破る・投げた / 終わった / 時間で飛ばした・2 つ目の解析・1 つ目と違う・正解（commit）・p / f の照合・**cached tokens**（2 ターン目の 1 段目の prefix cache）・トークン・wall
- 性質は試した形のまま全 17 種（誤報の少ない性質に絞る案は ideas・in-sample のため見送り）
- CPU テスト:
  - [test_exp078.py](test_exp078.py) **15 passed**（notebook の差は 4 か所だけ・他のモジュールは exp071 と同一・**kernel の direct.py で作った check_text が exp076 / exp077 の 75 本と一致**・eligible・attempt_2 の順・保険・偽の run_episodes で「job の後に投げる / 強制・性質なし・k1 は投げない / 時間の守り / 例外を飲む」）
  - [test_exp078_e2e.py](test_exp078_e2e.py) **10 passed**（commit の smoke・raw の書き出し・rerun では smoke なしも含む。notebook のモジュールのまま **direct_submit_main.main() を偽の vLLM で**: commit で検算は行を書き落とした 1 キーだけ・2 つ目が正解・rescue / fill は従来どおり・tail の 2 ターン目は出ない・rerun の submission で attempt_2 = 検算の答え）

## 事前登録（2026-10-18・push の前）

> 既存記録の grep（`grep -rln -i "outcheck\|検算\|attempt_2 の第 1 候補" wiki/ experiments/*/README.md`）: exp076 / 077・AN025 / AN026・exp065（tail の 2 ターン目 = 後回しで再 prefill が重く切った）。本番に検算を入れた試行は無い

**commit（1.2h / 2.0h）の関門（全部満たせば Submit の候補）**

1. 起動と構成: サーバが variant 0 で上がる・再起動 0・`outcheck installed`・tail は fill True / turn2 False・`cfg.direct.images` = `labels_objects_v1`
2. 2 ターン目の経路が L4 で通る: **`outcheck.done ≥ 1` または commit の smoke（`STATS.smoke` が dict）**・`errors 0`・通った行の `p_ok` が全部真・`|f_diff| ≤ 8`。done = 0 でも smoke が通れば経路は確認済み（check_text の有無は CPU テストで同一の経路と確認）。done = 0 かつ smoke も無い → Submit しない
3. 本番の流れを壊さない: 本番の要求の error 0・tail.disabled None・rescue の error 0・submission.json が検証を通る・**preemption の行が exp068 の commit より大きく増えない**（長い 2 ターン目の KV の逼迫・記録して比べる）
4. 費用の記録（関門にしない・模擬を直す材料）: 2 ターン目の wall・`wall_total`（検算が席を塞いだ秒の合計 → 本番の被覆の損の外挿）・トークン・**cached_r1 / prompt_r1**（prefix cache の効き）・同じ時間帯の生成 tok/s（exp068 の 1.5h の commit の窓 ≤ 2,000 s の 408.7 と並べる）・raw の `*_check.json.gz`（2 ターン目の全文）

**LB の読み**

- 見込みは ~+1（r_c ≈ 0.22・AN026）で単発の std 2.3〜2.8 より小さい → **LB で効きは読まない**。exp071 の LB（並びの効き）と合わせて、模擬の期待値を差し引いた残差で水準を読む
- **破局の線**: LB ≤ 23.9 → 検算が本番の流れを壊したか（2 ターン目の時間で周 0 の被覆が落ちた等）を commit / log で確かめる
- 写らないもの: hidden の型の比率（same_shape の書き落としの頻度）・2 ターン目が 12h の被覆を削る量（commit の 2h では序盤だけ）

## 実施前レビュー（agent・2026-10-18）

判定「投入可」・🔴 0 / 🟡 3 / 🟢 5 → 🟡 3 と 🟢 4 を直した（テスト 15 ＋ 10 passed）。レビューの検算: notebook のセル単位の diff は 4 か所だけ・docker image / L4 / datasets は exp071 と同一・hidden の rerun で attempt_1 を落とす筋書きは無い（`write_submission` は module global の build_submission を呼ぶので差し替えが効く・pred2 は is_grid で濾される・SAFE_ROWS は検算の前に書く）・exp068 / exp071 の commit で reasoning_tokens と cached_tokens（`--enable-prompt-tokens-details`）が返っている。

| 指摘 | 処置 |
|---|---|
| 🟡 commit で性質を破る自然な答えが 0 本の公算（exp068 の commit の再生で 0 / 8・期待 2.25 本）→ 関門 2 が空振りしてクォータを無駄にする | 直した → **commit だけの smoke**（最初の自然な周 0 が性質を破らなくても check_text なしの 2 ターン目を 1 本・提出に入れない）・関門 2 を「done ≥ 1 または smoke が通る」に |
| 🟡 commit で 2 ターン目の全文が残らない | 直した → commit だけ `raw/{key}_check.json.gz`（check_text・思考・答え・pred2・usage） |
| 🟡 検算が席を塞ぐ量（rerun の被覆の損）を外挿する記録が無い | 直した → `wall_total`・`t_start_s`・`to_abandon_s` |
| 🟢 速さの仮定 12 tok/s は保守側でない（実測 ~12.7） | 直した → 10 tok/s |
| 🟢 chat_template_kwargs を常に extras の先頭から取る | 直した → rescue と同じく extras_idx で選ぶ |
| 🟢 seed が hash() で実行ごとに変わる | 直した → crc32 |
| 🟢 make_check_set の import で /scripts を sys.path に足す | 記録のみ（無害） |

確かめられなかったこと（レビュー）: L4 の vLLM 0.30（MTP 2・fp8 KV）での prefix cache の効き（再トークン化で途中から外れうる）・~100k の 2 ターン目が増えたときの KV の逼迫・rerun の 12h で何本発火し被覆をどれだけ削るか

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp078-check-mtp2-l4` v1 | commit（1.2h / 2.0h）→ 関門 → Submit | **10-18 06:22 UTC push**（ユーザー確認「OK、push して」）→ **08:51 UTC COMPLETE**（壁時計 2.0h・GPU クォータ ~4h）→ `runs/commit_v1/`（log・direct_l4_log.json・vllm log・submission.json・raw 35 本 ＋ 検算 2 本） |

## 結果（commit v1・2026-10-18）

一次データ: `runs/commit_v1/direct_l4_log.json`（`outcheck`・`rescue`・`tail`・`stats`・`speed`）・`vllm_0_1.log`・`raw/*_check.json.gz`・`submission.json`

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. 起動と構成 | variant 0・再起動 0・`outcheck installed True`・tail `{'fill': True, 'turn2': False}`・images `labels_objects_v1` | ✅ |
| 2. 2 ターン目の経路 | 周 0 の 40 本中 自然に止まった 11・性質を破る 1（65b59efc#1・`same_bg`）→ **done 1**・smoke 1（d8e07eb2#1・性質なしで check_text なし）・errors 0・p_ok 2 / 2・f_diff −1 / −1 | ✅ |
| 3. 本番の流れ | 要求 35 本 error 0・tail.disabled None・fill 13 / 13（error 0）・rescue 発火 1（解析できず・error 0）・**preemption 68**（Prometheus の `vllm:num_preemptions_total`・うち 55 は検算の 2 段目の投入直後の 1 分 —— exp068 の commit も 68 で同水準。log の行の grep（`preempt_lines`）は v1 系では常に 0 で計器にならない）・submission.json 240 タスクで形が正しい（ただし commit の提出物は fallback = 差し込みの経路は実データで未通過） | ✅（限定） |
| 4. 費用（記録） | 下 | — |

- **検算の 1 本（65b59efc#1）は誤報**: 1 つ目は正解（`first_correct` True）で、`same_bg` を破ると判定された → 2 つ目は別の答え（不正解）。attempt_2 に入るので attempt_1 の正解は残る（設計どおり）。commit の 35 キーの正解は 10
- 費用（即時監査で直した値）:
  - 2 ターン目 1 本: 17,168 / 18,365 トークン・壁時計 1,664 / 1,653 秒・`wall_total` 3,317 秒。**2 本とも 1 段目が思考 16,384 に当たって打ち切り**（`finish1 length`・`natural2 False`）—— r_c を測った exp076 / 077 の条件（自然に止まった 2 ターン目）とは違う
  - **prefix cache は 2 段とも 0**: 1 段目（49,056 / 68,476）も、直前に同じ列を prefill した直後の 2 段目（65,442 / 84,863）も全量を計算（vLLM の prompt throughput の積算で確認）。一方、同じ run の rescue の smoke は 8,000 / 9,604 トークン（ブロック 1,600 の倍数）当たっていて「差し込む手は必ず全外れ」ではない。原因（KV 93〜100% での追い出し / hybrid の `Mamba cache mode 'align'` / MTP / 列の不一致 —— p_ok は長さしか見ていない）は未特定
  - 再 prefill の重さ: prefill のまとまりごとに（基準 ~385 tok/s からの生成の不足）÷（計算した prompt 量）= 0.277 / 0.280 / 0.279 / 0.302 / 0.268 → **L トークンの再 prefill ≈ 生成 0.28 × L の損**（初版の 0.18 は、vLLM が prompt 量を prefill の終わった区間にまとめて記録するのを見落とした仕分けの誤り）。検算 1 本の実費 ≈ 自分の生成 17〜18k ＋ 再 prefill 2 回の損 33〜43k ≈ **1 本の平均（45.5k）の ~1.1〜1.3 本分**
  - 生成の中央値 361.5 tok/s（exp068 の commit の窓 ≤ 2,000 s で 408.7 —— 窓の長さが違い KV が満ちた区間を含むので直接は比べない）
  - commit の観察（n 小）: 自然に止まった 11 本のうち外れ 4 本はどれも性質で指されず（0 / 4）・指された 1 本は当たり（誤報）

**判定**: 関門 1〜3 は通過（経路は L4 で動き、本番の流れは落ちていない）。ただし**費用が見込みの 2〜3 倍**で、実測に寄せた模擬（即時監査）では r_c 0.20 で **−0.25（T2 17.7k・損 0.28 を 1 段だけ）〜 −1.84（2 段とも再 prefill・12 引き中 11 本が負）**・r_c 0.39 でも +0.1〜+2.0 → **このままの形では Submit しない側**（Submit で得られるのは「hidden で落ちない」ことだけで、期待値は 0 か負）。出すなら費用を下げた形（2 段目を 1 要求にまとめる＝thinking_token_budget で強制・または検算の答えを 1 段で）にしてから模擬を引き直す
- 学び（AN027 の次の手に直結）: L4 の本番で「1 本目の後に何かを差し込む」手は、cache が当たらない限り **再 prefill 1 回 ≈ 生成 0.28 × L** を払う → **同じ要求の中で済ませる形（exp079 の `reasoning_end_str` でコードを書かせる）を優先**

## 即時監査（agent・2026-10-18）

総合: 関門 1〜3 の通過と `cached_r1 = 0` は残った。費用の見積もり（損 0.18・r1 だけ・T2 13.3k）・機序の帰属・「preempt 0」・「負にはならない向き」は一次データと合わず、実測に寄せると見込みの符号が反転する。

| 指摘 | 処置 |
|---|---|
| 🔴 損の係数 0.18 は仕分けの誤り（prompt 量は prefill の終わった区間に記録される）→ prefill のまとまりごとに 0.27〜0.30 | 受け入れ → 本文を 0.28 に |
| 🔴 2 段目（答えの段）も cached 0 で 65〜85k を再 prefill・T2 は実測 17〜18k → r_c 0.20 で −0.25〜−1.84（12 引き中 8〜11 本が負） | 受け入れ → 判定を「このままの形では Submit しない側」に。AN026 の追記も直す |
| 🔴「preempt 0」は盲点の計器（log の行は v1 系で出ない）→ Prometheus のカウンタで 68（55 は検算の 2 段目の直後の 1 分）・exp068 も 68 | 受け入れ → 関門 3 の表を直す。exp068 の EN に訂正の 1 行 |
| 🟡「差し込む手はすべて全文の再 prefill」は言い過ぎ（rescue の smoke は 8,000 / 9,604 当たった）・game-harness の記録とも合わない（2 段目は直前の列の延長なのに全外れ） | 受け入れ → 原因未特定と書く。切り分けの追試（低負荷時に 1 本・2 段目を短くした要求）は ideas へ |
| 🟡 2 ターン目は 2 本とも 1 段目が 16k で打ち切り（natural2 False）→ r_c ≈ 0.22 の前提（自然に止まった 2 ターン目）と違う | 受け入れ → 本文に追記 |
| 🟡 commit の提出物は fallback（差し込みの経路は実データで未通過）・p_ok は長さだけ | 受け入れ → 関門 3 を「限定」に。列のハッシュ照合は次に作るときに |
| 🟢 raw は 35 ＋ 2 本（40 ではない）・results / handoff の行が未更新 | 受け入れ → 直した |
