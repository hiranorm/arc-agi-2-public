# 直答 —— 27B に出力グリッドを直接答えさせる（道具なし・プログラムなし）

> 関連: [index](index.md) · [budgeted-inference](budgeted-inference.md)（予算の下の比較）· [game-harness](game-harness.md) · [oneshot-program](oneshot-program.md) · [results](../experiments/results.md) · [exp019](../../experiments/exp019/README.md)（導入・公式の形）· [exp020](../../experiments/exp020/README.md)（rest88 でゲームと比較）· [exp021](../../experiments/exp021/README.md)（L4×4 の提出）· [exp022](../../experiments/exp022/README.md)（思考の上限）· [exp029](../../experiments/exp029/README.md)（投げる順）· [exp036](../../experiments/exp036/README.md) / [exp037](../../experiments/exp037/README.md)（速度・MTP）· [AN011](../analysis/AN011-2026-10-11-direct-game-agreement.md)

**ステータス**: 採用（いまの 27B の土台・exp021 から）。速度の軸（exp037 の MTP 2）はこの形の上で測っている

## 一言で

test input ごとに 1 要求。公式の arc-agi-benchmarking と同じプロンプトで、27B に xhigh で長く考えさせ（上限 61,440 トークンで思考を打ち切って強制回答）、本文の最後のグリッドを答えにする。検証の手段は無い。

## 仕組み

### 1 要求（`direct._one_try`）

- **プロンプト**（[exp019/direct.py](../../experiments/exp019/direct.py) の `PROMPT`・`build_messages`）: 公式の `system_prompt.txt` と `convert_task_pairs_to_prompt` をそのまま。system なしの user 1 通で、train を `--Example i--  INPUT: <json> OUTPUT: <json>`、test を `--Test Input--` に **json.dumps の 1 行**で並べる。指示は「パターンを見つけて test に当て、train の出力の形式で答えよ」だけ
- **effort**: `chat_template_kwargs.reasoning_effort = "xhigh"`。Qwen3.8 の template が system の位置に「Reasoning effort is set to xhigh. Please think carefully … validate key assumptions, consider plausible alternatives …」を差し込む（system が無いのでこの 1 文だけの system になる）
- **思考の上限**: `thinking_token_budget = 61,440`（vLLM が思考をこの長さで閉じて本文へ移らせる）・`max_tokens = 65,536`（強制の後に答えを書く残り 4,096）。窓に収まらない長いプロンプトだけ両方を縮める（思考が 8k 未満になるなら答えない）
- サンプリング: temperature 1.0・top_p 0.95・top_k 20・seed は (タスク, k, j) で決定的
- **解析**（公式の `parse_and_validate_json` の順）: 本文の最初の `\boxed{...}` → 無ければ本文の末尾から括弧を数えて最後の JSON の 2 次元リスト。0〜9 の整数の長方形でなければ None（`true/false` も弾く）。思考の中のグリッドは記録だけ（`reasoning_pred_correct`）で答えにしない
- **解析の失敗のやり直し**: 答えが読めなければ seed を変えて最大 2 回まで投げ直す（公式の `retry_attempts` の既定と同じ）。外れのグリッドはやり直さない。トークンはやり直しの分も数える

### 配り方（本番・exp155 / exp156 の notebook・2026-10-31 に書き出し）

> コード: `experiments/exp155/notebooks/exp155_final2_l4.ipynb` の cell 8（`direct_submit_main.main`・`build_submission`）・cell 9（`rescue`）・cell 11（`tail.run_episodes` = 配る関数の差し替え）・cell 13（LoRA・見捨ての書き換え・main の呼び出し）。exp156 は cell 13 で起動の候補を足すだけで、配り方は同じ。下の表（exp021 の頃の値）より、こちらが新しい

**単位と順**
- 1 ジョブ = **(test input, 周 k)**。周は 2 つ（`max_rounds: 2`）。ジョブの列は「周 0 の全キー → 周 1 の全キー」
- 順は**プロンプトの文字数の短い順**（`prompt_chars`・事実のブロック `labels_objects_v1` 込みの文字数・同じなら key の名前）。commit だけは重さを散らす `interleave`
- 同時はサーバの `max_num_seqs`（MTP の候補で 21）。ThreadPool の席が 1 つ空くたびに、次の 1 本を投げる

**時間割**（T0 = main の先頭。install と重みの読み込みは T0 の後）

| 時刻 | 何をするか |
|---|---|
| 0〜9.0h（`stop_new_h`） | 普通に投げる（思考 61,440・`max_tokens` 65,536） |
| 9.0h〜（**fill**・exp065 / exp068・[AN018](../analysis/AN018-2026-10-15-rerun-schedule-idle.md)） | 席が空いたら、まだ投げていないジョブを「見捨てまでに終わる長さ」に縮めて投げる。cap = (見捨て − 300 s − 今) × 1 本の速さ（直近 40 本の completion ÷ 経過の 25% 分位）・思考 = cap − 4,096・cap < 16,384 なら投げない・縮めた本は解析の投げ直しをしない |
| 見捨て | 走っている本を捨てて最後の submission を書く。exp127 は T0 + 11.15h。exp155 / 156 は **PID 1（コンテナの起動）+ 11.80h**（≈ T0 + 11.79h・[AN037](../analysis/AN037-2026-10-30-tail-abandon.md)・exp153） |

- fill の上限は 9.0h の直後でも ~2.7h × 速さ > 65,536 なので、実際には 9.0h を境に要求の形は変わらず、見捨てが近づいてから縮み始める
- turn2（後出しの 2 ターン目）は切ってある（exp065 v2: 再 prefill が終わりかけの fill を止めた）

**1 本の中**
1. 400 が返ったら extras を順に外す（effort xhigh ＋ 思考の上限 → 思考の上限だけ → なし）
2. 思考が上限で切られて答えを書き切れなかった本（`finish = length`）は **rescue**（exp051）: 同じ思考の続きに `\n</think>\n\nFinal answer:\n[[` を付けて答えだけ書かせる（max 3,072・1 要求 1,800 s まで）
3. それでも読めなければ seed を変えて投げ直す（`parse_retries: 2` = 合わせて最大 2 試行）。外れのグリッドは投げ直さない

**2 枠への詰め方**（`build_submission`）: attempt_1 = いちばん小さい k の答え・attempt_2 = それと違う答えがあれば・無ければ test input のコピー（fallback）。L4 では周 1 にほとんど届かないので、attempt_2 は大半が fallback

**落ちたとき**: 最初に fallback だけの submission を書き、10 分ごとに上書き。通信エラーのジョブは retry の列に戻し、次に空いた席で先に投げる。通信エラーが 8 回続いたら、次の起動候補でサーバを上げ直す（新規停止の 15 分前まで）

### 配り方で試したこと（2026-10-31 時点・数字の正は各 EN / AN / 台帳）

| 手 | 結果 | 状態 |
|---|---|---|
| 周 0 を全キー → 周 1（2 本目より新しいキー） | 限界の当たり: 新しいキー 0.2〜0.3 対 同じキーの 2 本目 0.06〜0.08（ideas 2026-10-06） | 採用 |
| 順: プロンプトの短い順 | 無作為な順より模擬で +5〜+8（exp028） | 採用 |
| 順: `prompt_chars × n_test`（価値 / コスト） | 模擬 +3.3（−0.9〜+8.6）・重ならない 49 タスクでは +0.8 → 「間」（[exp029](../../experiments/exp029/README.md)） | 入れていない |
| 順: test 入力のマス数の小さい順 | 模擬 +4〜+9.5 → LB 39.03（exp068 の 3 本の平均 40.56 に −1.5）= 模擬の大きさは LB で支持されない（[exp071](../../experiments/exp071/README.md)・[AN020](../analysis/AN020-2026-10-17-order-and-grid-format.md)・SOFT・単発） | 入れていない |
| fill（新規停止の後も縮めて投げる） | 模擬 +2.8（[AN018](../analysis/AN018-2026-10-15-rerun-schedule-idle.md)）・exp068 から本番 | 採用 |
| fill のつまみ（分位・余白・min_cap） | ±0.1・倍率 0.85 だけ −0.29（AN037 の追記） | 今のまま |
| 見捨てを 12h に寄せる | 11.15 → 11.80h で模擬 +1.76（AN037）→ exp155 で本番の検定中 | 検定中 |
| 空きで turn2（2 つ目の答え） | 模擬 +1.8 → commit で fill を止めた（exp065）・上限 44 キー中 1〜2（[AN038](../analysis/AN038-2026-10-31-second-answer-ceiling.md)） | 切った |
| 同時の数（19 / 18・ずらす・入場の制限・28） | 模擬で全部負ける（[AN031](../analysis/AN031-2026-10-20-kv-bound-12h.md)）・21 → 28 で ×1.007（exp095） | 21 のまま |
| TP2 × 2 組 | 害（exp148 の T2） | 閉じた（SOFT） |

### 提出 kernel（[exp021/direct_submit_main.py](../../experiments/exp021/direct_submit_main.py)・exp021 の頃の値）

| 項目 | 値 | メモ |
|---|---|---|
| 1 ジョブ | (test input, 周) | L4 で 1 要求 1.5〜2h かかりうるので、test input の多いタスクを 1 ジョブで順に答えない |
| 周 | 周 0 = attempt_1 → 周 1 = attempt_2（違う答えなら） | L4 の予算では周 1 はほぼ回らない → attempt_2 はほとんど fallback |
| 投げる順 | プロンプトの文字数の短い順（test input の単位） | 予算のモデルでは直答に一番有利な順（budgeted-inference）。n_test で割る順は「間」（exp029） |
| サーバ | vLLM 0.30・TP4・FP8 重み・FP8 KV・同時 24（exp037 から MTP 2・同時 21） | 起動しなければ TRITON_ATTN → BF16 KV |
| 締切 | 新規停止 9.0h・見捨て 11.15h | 新規停止から見捨てまで ~2.1h = 64k の 1 要求が L4 で終わる時間 |
| fallback | 最初に全部 test input のコピーで submission.json を書く・10 分ごとに書き直す | |

## 実測での形（数字の正は各 EN）

- rest88（88 タスク・130 test input・Colab G4・1 試行）: D1 **26.17**（61k）・1 test input の生成 ~6.2 万・1 タスク ~9.2 万。**67% が 61k の上限で強制回答**（強制の中でも当たる）
- 思考の上限の曲線（rest88・D1）: 24k 9.00・32k 9.83 / 12.17（2 本）・40k 20.83・61k 26.17 —— 32k → 40k で急に伸びる（exp022・exp034）
- eval 120 全体で 37.2%（ゲーム 34.2%）。直答だけが取るタスク 15 対 ゲームだけ 5（exp020）
- 回すたびに当たる行が入れ替わる: 素の直答 4 本（32k × 2・40k・61k）の和集合は 52 行で、61k 単発の 39 行より +33%
- L4×4（exp021 の commit）: 266 tok/s（同時 16 本以上）・85 分で KV 95%・preemption 0。exp036 のベンチで MTP 2・同時 21 は 1.40 倍
- 解析できない本（やり直しの後）は 32k で 2 / 7（2 本）・40k で 6 / 130（強制の後の 4,096 で答えを書き切れない本を含む・内訳は未集計）

## なぜ効くと考えられるか

- **Qwen3.8 の公式の評価の形そのもの**: 公式 LB（v2 Semi-Private）で xhigh 42.4・medium 13.2・low 22.8。モデルがこの形で強く出るように作られている（とみる）
- **長く考えるほど当たる**: 思考の中で仮説を立てて train に当てて確かめる、をモデル自身が言葉でやる。上限を 40k → 61k に伸ばしても当たりが増える
- **transduction 向きのタスクを取る**: プログラムに書きにくいが答えは見える（局所の模様・数え上げ）タスクを、プログラム合成（1 回書き・ゲーム）より取る

## このコンペでどう効くか（予算の下で）

- 1 タスク ~9.2 万トークンで、L4 の 1 タスクの予算（~2.9〜3.6 万）の ~3 倍 → **被覆 0.35〜0.5 で、精度より被覆が律速**（budgeted-inference の「1 タスクのトークン > 予算」の領分）
- だから効く手は「速度（被覆を上げる）」と「トークンあたりの精度」。上限を下げる（40k）は被覆と精度の交換で、61k と未分離。全タスクに一律に足す支出（ゲーム 1 エピソード・直答の 2 本目を 2 枠目に）は被覆の減りで相殺され、+2 タスクに届かない（AN011・試した腕の範囲）
- 見込みの LB は「短い順が重さをよく並べる」前提に強く依存（無作為な順で −5〜−8）

## 効かない / 悪化する条件

- **思考の上限を下げる**: 32k 以下は大きく落ちる（被覆の得で取り返せない）
- **effort を下げる**: low は短くならず当たりも落ちる（公式 LB とゲームの向きは一致しない —— exp018 / exp019）
- **短い正解で RFT**: 32k でだけ上向き、40k では −7.5（exp034・SOFT）
- **答えを書く残りが足りない**: 強制の後の 4,096 で 30×30 を書き切れない本がある
- **検証ができない**: train で答えを確かめる手段が無いので、自信のある外れと当たりを区別できない（別の run との一致の上乗せは、易しいタスクの選抜を除くと小さく、不一致では直答のほうが当たる —— AN011）

## 実装

| 部品 | ファイル | 主な関数 |
|---|---|---|
| プロンプト・解析・やり直し・job | [exp019/direct.py](../../experiments/exp019/direct.py) | `build_messages`・`parse_answer`（`_boxed`・`_backscan`）・`_one_try`・`attempt`・`make_direct_job`・`summarize`（D1 = `pass1_tasks`） |
| 提出 kernel | [exp021/direct_submit_main.py](../../experiments/exp021/direct_submit_main.py) | `main`・`request_cfg`（窓に合わせて縮める）・`build_submission`（周 0 / 周 1）・`dump`（commit の記録） |
| 生成器 | [exp021/build_direct_submit.py](../../experiments/exp021/build_direct_submit.py)・[exp037/build_direct_mtp.py](../../experiments/exp037/build_direct_mtp.py) | CFG |
| Colab の測定 | [exp007/build_colab.py](../../experiments/exp007/build_colab.py) の MODE "direct" | PRESET（rest88a/b_direct_xhigh・rest88_direct_xhigh_t32k など） |
| 見込みの LB | [exp022/analyze_caps.py](../../experiments/exp022/analyze_caps.py) | |

## ここから出たアイデア

- **attempt_2 をただで埋める**（→ AN012: 上限は外れ 91 行中 2 行・予算の中で 1 行（s 平均 +0.88）で見送り）: L4 では周 1 がほぼ回らず、attempt_2 は test input のコピー。直答の思考の中には、途中で書いた別の候補のグリッドが残っている（いまは本文が読めないときの記録にしか使っていない）。本文の答えと違う、思考の中の最後のグリッドを attempt_2 に入れれば、トークン 0 で 2 枠目が埋まる。既存の raw（rest88 の思考）で CPU で測れる →（[ideas](../experiments/ideas.md) に転記）
- **強制の後の残りを広げる**: answer_reserve 4,096 → 6〜8k。解析できない 2〜7 本のうち何本が書き切れなかったかは raw で数えられる（exp034 の追記）
  - **→ 10-13 [AN015](../analysis/AN015-2026-10-13-forced-answer-reserve.md)**: 4,096 は 30×30（~2.7k）に足りている。書き切れない 15% は本文で考え続ける型で、損の主因は投げ直し（全トークンの 9.4%・1 正解）→ 候補は「投げ直さず、同じ文脈の続きで `Final answer:\n[[` から答えだけ書かせる」

## 参考

- 公式: arc-agi-benchmarking（`prompts/system_prompt.txt`・`prompt_manager.py`・`utils/parsing.py`・2026-10-08 に取得）
