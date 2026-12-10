# exp110 — Spark-X2.6-4B を hidden で測る: exp068 の提出 kernel を Spark（L4×4・TP4・vLLM 0.30 ＋ plugin）に替える【10-22 設計・実装（CPU テスト 23 passed）・事前登録 → 実施前レビュー「修正後に投入」（🔴 1 = 重みの出力先の名前のずれを直した・🟡 4 を直した）→ CPU テスト 28 passed → 重みの kernel の push（CPU・確認待ち）→ commit は土曜 10-24 のクォータの戻りの後】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp106](../exp106/README.md)（G4 の直答: Spark 1 本 14.25 / 33 対 27B 18.25・同じ G4 時間で並ぶ）・[exp108](../exp108/README.md)（L4 1 枚 = DP 4 は m ~1.0・TP4 の見込み m 1.4〜1.6）・[exp109](../exp109/README.md)（思考の延長・実施中）・[spark-x26-4b](../../wiki/research/external/spark-x26-4b-2026-10.md)（ARC の値なし・学習データの記述なし）
> 既存記録の grep（`grep -rln "spark.*hidden\|spark.*提出\|kernel_sources" wiki/ experiments/*/README.md`）: ideas の 10-22 の決定の行・exp106 の「写らないもの」（hidden・混入）だけ。Spark を Kaggle で動かした記録は無い

## 背景と目的

- ユーザー（10-22）:「Spark を hidden で測る道を先に作るのは進めておこうか」「トークン追加で正解率が上がるのであれば、4B のほうの学習をやるべき」「27B だと QLoRA しかできないし、ちょっと精度が上がっても、速度制限で上限がある」
- Spark の h1 の 14.25 は 30B 級（Gemma 4 31B 3.33・Muse 30B 5.5）の 3〜4 倍 → public eval の混入の疑い。ユーザー:「NVARC も eval をリークさせててもスコアが高かった」= 学習の出どころは問題ではない。**問いは手元の値が hidden を予測するか**で、手元では分けられない → 提出で測る
- この 1 本が決めること: ①Spark を本番に持ち込めるか ②「ARC に絞った学習で小さいモデルがここまで来る」が hidden で成り立つか（成り立てば Spark 4B の学習の軸を開ける・ideas 10-22）③L4×4 の TP4 の速さ（exp108 の見込みの検算）

## 設計（[build_spark.py](build_spark.py)・[spark_setup.py](spark_setup.py)）

- **重みの kernel** `hiranorm/spark-x26-4b-weights-2f1d811`（`notebooks/exp110_spark_weights.ipynb`）: CPU・internet あり・competition なし。HF の `XHToken/Spark-X2.6-4B@2f1d811` を `/kaggle/working/spark-x26-4b-2f1d811/` に snapshot_download（json / safetensors / jinja などだけ）し、5 ファイルの sha を exp108 の Colab の DL（env の model_files_sha1）と照合して止める。safetensors は symlink でないことを確かめ、sha を manifest（`exp110_manifest.json`・revision 入り）に記録する。提出 kernel は `kernel_sources` でこの出力を読む（GPU のクォータを使わない）
- **提出 kernel** `hiranorm/arc-agi2-exp110-spark-tp4-l4`（`notebooks/exp110_spark_tp4_l4.ipynb`・282 KB）= **提出した exp068 の notebook（ディスクの版）にパッチ**（exp082 / exp103 と同じ作り）:
  1. `spark_setup.py` を足す: plugin（XHToken/Spark-plugin@3e1040e の `src/vllm_spark2_5_plugin` だけを tar.gz・base64 で埋める）を vLLM の venv の site-packages に置き、entry point の dist-info を書く（offline では build backend が無いので pip を使わない）。exp106 の Colab と同じ 2 つの patch（AutoWeightsLoader の引数名 = awl030・transformers 5.17 の rope = rope517）。venv の python で register・entry point・**vLLM の ModelRegistry への登録**を確かめ、だめならサーバの前で止める。chat template（HF の 2f1d811 と同じ）を書く
  2. 包み: `sm.install`（元の install の後に plugin）・`sm.model_dir`（27B の名前で呼ばれても Spark の出力を返し、manifest の revision と、venv の transformers で config を組めるか = 入れ子の rope・full 層 9 を確かめて止める = exp106 の Colab と同じ検査）・`gsm.start_server`（最初の起動の後だけ、思考の予算 64 と ~3k トークンの合言葉の preflight・1 要求 180 s・記録だけ）
  3. vLLM の引数から `--limit-mm-per-prompt` と tool の parser（qwen3_coder）を外す（Spark は text だけ・exp106 の Colab でも付けていない）。served-model-name は q27b のまま。exp068 の全 variant にあった `--chat-template-content-format openai` も外した（直答の content は文字列 = 効かない見込み・Colab の Spark でも付けていない）
  4. CFG: server_variants = Spark（`--trust-remote-code`・`--chat-template`・FP8 KV・**TP4**）の同時 **40** → 32 → TRITON_ATTN の 32 → BF16 KV の 24（MTP なし）・`direct.images` None（**公式のプロンプト = exp106 で測った形**・lbl / 事実のブロックなし）・extras_chain = enable_thinking ＋ reasoning_effort high ＋ 予算 61,440（exp106 と同じ）
  5. metadata: `kernel_sources` に重みの kernel・`model_sources` 空。docker の pin・wheelhouse・L4・competition は exp068 と同じ
- 変えないもの: 思考 61,440・1 要求 65,536・やり直し 2・rescue・fill（tail）・rerun の締切（新規停止 9.0h・見捨て 11.15h・周 2）・commit（0.8h / 1.5h）・並び（短い順）・gpu_util 0.92
- **因子**: モデル・プロンプト（事実なし）・サーバの引数が exp068 と同時に違う → exp068 との LB の差は Spark の効きではない。比べる相手は **27B の公式のプロンプトの直答の LB**（exp021 24.72・exp037 21.39・exp046 30.28 = MTP の 2 本の平均 25.84）
- CPU テスト [test_exp110.py](test_exp110.py) **28 passed**（実施前レビューの後 +5: 本物の model_dir で重みの出力を 2 通りの階層で見つける・revision / config / 登録の検査で止める・preflight は最初の起動だけ）: 決定的・変えたセルは 3 つだけで差は意図した行だけ・CFG の差・extras / sampling が exp106 の config と同じ・**gsm.start_server を実際に通した vLLM の argv**（TP4・FP8 KV・mm / tool の parser なし）・埋めた plugin が exp106 の tar と同じ・plugin の置き方と patch（2 回呼んでも同じ）・entry point を importlib.metadata が見つける・venv で読めなければ止める・包み・**プロンプトが Kaggle の direct.py と exp106 の Colab の direct.py で eval 全 test input 同じ**・重みの kernel の sha が exp108 の env と同じ・metadata

## 事前登録（2026-10-22・回す前）

**commit の関門**（土曜 10-24 のクォータの戻りの後・~1.7h × 2 倍 = ~3.4h のクォータ）:

1. 起動: `spark.plugin` の ep / rope が True・Spark の variant（0 か 1）で TP4 が起動・preflight の思考（reasoning に分かれて止まる）と合言葉 ≥ 2 / 3
2. 速さ（記述・**提出は止めない**）: running ≥ 30 の生成 tok/s の中央値 S（metrics_series）→ **m = S × (65,484 ÷ 92,550) ÷ 373**（373 = exp103 の commit の中央値 = 同じ種類の計器・exp108 の即時監査の揃え方）。見込み m 1.4〜1.6（exp108）。< 1.0 なら TP4 の見込みが外れた（KV / 通信 / CPU の内訳を vllm のログで）
3. 解析率 `eval.parse_rate` ≥ 0.70・errors 0・サーバの再起動 0・submission の検査・`spark.model_check.rope_ok`
4. **rescue が Spark で通るか**（`rescue.smoke` / `smoke_long` の ok が 1 本以上）: rescue の接尾辞 `\n</think>\n\nFinal answer:\n[[` は Qwen の形（Spark の template は `<think>…</think>` を改行なしで書く）で Spark では未測定 → 通らなければ rescue を外した版を作り直してから提出（rescue は書き切れなかった本の救済だけで、外しても exp106 の測定と同じ形）
- 1・3・4 のどれかが通らなければ提出しない（ログで直して commit をやり直す）
- **push の手順**: 重みの kernel が COMPLETE で、`kaggle kernels output` に safetensors 5 本と manifest があることを確かめてから提出 kernel を push（空 / 古い出力が attach されるのを避ける・実施前レビュー 🟡）。push は一時ディレクトリで metadata を `kernel-metadata.json` に、notebook を `code_file` の名前にして行う
- 速さ m が見込みを下回ったとき、次の候補は同時 40 → 48〜64（4B の TP4 は 1 枚の重み ~2 GB で KV に余裕がある・同時が律速になりうる）

**LB の読み**（単発の分解能 ±4.5・1 本の std 2.3〜2.8）: 比べる相手は 27B の公式のプロンプトの直答（~25.8）。手元が hidden に移るなら、粗い被覆の式（exp108）で Spark ÷ 27B ≈ 0.8〜1.2（m 次第）→ **LB ~20〜31**
- **LB ≥ 20** → 手元の Spark の水準は hidden に移る（混入だけでは説明できない）→ Spark の軸を開ける（事実のブロック・思考の延長・Spark 4B の学習）
- **LB ≤ 10**（27B の公式の直答の ~0.4 倍以下）→ 移らない（規則の暗記の公算・SOFT）→ Spark を閉じ、eval 由来のデータで学習する筋も hidden に効かない見込み
- その間 → 単発では読まない（速さ m と commit の当たりを並べて次の 1 本を決める）
- **この計器に負けうる経路は写るか**: 写る（hidden で解けない・遅くて回り切らない・plugin が TP4 / L4 で壊れる）。**写らない**: 事実のブロックを入れた Spark（未測定）・延長した思考（exp109）・exp068 との差は複数の因子の package

## 実施前レビュー

`pre-run-reviewer`（10-22）: 判定「修正後に投入」・🔴 1 / 🟡 4 / 🟢 4。検算: テスト 23 passed・セル単位の diff（意図した行だけ）・**偽の /kaggle/input に重みの kernel の出力を 2 通りの階層で置き、本物の submit_main.model_dir で探して 🔴 を再現**・HF の API（gated False・safetensors 5 本 8.22e9 B）・TP4 の割り切れ（kv 4・q 16）・template と extras の整合・指標の書き先

| 指摘 | 処置 |
|---|---|
| 🔴 重みの出力先 `…/spark-x26-4b-weights-2f1d811/` に model_dir が探す `spark-x26-4b-2f1d811` が含まれない → None → サーバを起動せずに終わる（rerun なら fallback だけで提出枠を使う）。CPU テストは偽の model_dir で通っていた | 直した → 出力先を `spark-x26-4b-2f1d811` に（`MODEL_DIRNAME` = `MODEL_NAME_PART` をテストで照合）・**テストを本物の model_dir のソースで 2 通りの階層を探す形に**・manifest が無ければ明示のメッセージで止める |
| 🟡 preflight の 4 要求が timeout 900 s で直列・restart のたびに走る → 最大 ~1h 遅れうる | 直した → 1 要求 180 s・最初の起動だけ |
| 🟡 Colab の exp106 でやっていた config の組み立て（rope・full 層 9）と ModelRegistry の登録の確認を落としていた | 直した → install で登録・model_dir で config（Colab と同じ検査）。だめならサーバの前で止める |
| 🟡 rescue が Spark で通るかが commit の関門に無い（接尾辞は Qwen の形） | 直した → 関門 4 |
| 🟡 重みの kernel が完了する前に提出 kernel を push すると空の出力が attach されうる | 直した → push の手順を事前登録に |
| 🟢 snapshot_download が images / README も落とす・safetensors の中身を照合していない・code_file の名前・同時 40 が律速になりうる | allow_patterns・symlink の assert と safetensors の sha を manifest に・push の手順に改名・m が低いときの次の候補として記録 |
| 未確認: TP4（L4×4・PCIe）で plugin のモデルが起動し正しく生成するか（Colab は TP1）・手で置いた dist-info を TP の worker が読むか・rescue の接尾辞・thinking_token_budget が TP4 で効くか・kernel の出力を hidden の rerun で読めるか（規約上の可否を含む）・240 タスクが 12h に収まるか | commit の関門 1〜4 で見る（rerun で読めるかは提出でしか分からない） |

- 直した差分は 🔴 の名前の揃え・検査の追加・preflight の打ち切りで、テストで照合した（28 passed）→ 再レビューは通していない

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| 重みの kernel | HF → 出力・sha の照合 | 10-22 push（ユーザー「push してよい」・version 1）→ **COMPLETE**（DL 35 s・7.67 GiB）: 5 ファイルの sha が exp108 と一致・revision 2f1d811・safetensors 5 本（合計 8.22e9 B・sha を manifest に）・config.json は exp106 の写しとバイト一致 |
| Kaggle Models `hiranorm/spark-x26-4b-2f1d811`（v2） | 重みの kernel の出力をそのまま private の Models に（instance `transformers/bf16/1`） | 10-24 **完了**（ユーザー「Models に移す」）: 手元に落とした 16 ファイルが manifest のサイズ・safetensors の sha と一致 → upload → version 1 のファイル一覧 17（16 ＋ manifest）のサイズが manifest と全部一致・instance の metadata は上がっていない |
| commit | L4×4・TP4（v2） | 10-24 push（ユーザー「push して良い」・version 1・QUEUED）。見る: kernel のページの Models の attach・ログの `model_dir(...) → Spark /kaggle/input/...`・事前登録の関門 |

## v2（10-24・commit の前）: 重みを Kaggle Models に ＋ exp117 の 2 つの直し

- きっかけ: ホストの回答（discussion/751344・[§8](../../wiki/research/competition/discussion.md)）—「dataset の cache が一部の region で不安定だった・直した」「Models は dataset でなく Kaggle Models に置くことを強く勧める（読みの型に合う cache に置ける）」。ユーザーの決定（10-24・見送った案は ideas の 10-24）
- 差（`build_spark.py`・CPU テスト 28 → **31 passed**）:
  1. metadata: `kernel_sources` 空・`model_sources = ["hiranorm/spark-x26-4b-2f1d811/transformers/bf16/1"]`。Models の中身は重みの kernel の出力（`spark-x26-4b-2f1d811/`・safetensors 5 本 ＋ exp110_manifest.json）をそのまま。slug = MODEL_DIRNAME なので model_dir の探し方（パスに `spark-x26-4b-2f1d811` を含む config.json）は変えない。テストは Models の 2 通りの階層（`<slug>/transformers/bf16/1`・`models/hiranorm/<slug>/…`）で本物の model_dir を通す
  2. server_variants の 4 本すべてに `--safetensors-load-strategy prefetch`（exp117 と同じ 2 語）
  3. cfg 版の start_server の起動の待ち `min(2400, …)` → `min(5400, …)`（exp117 v2 と同じ行・古い形の submit_main は触らない）
- 事前登録の関門と LB の読みは変えない（読み込みの経路だけの変更）。ただし LB の基準は、exp117 の 2 本目（10-24 の提出）の結果で 41.53 か exp068 系の平均かを決めてから読む
- **実施前レビュー（`pre-run-reviewer`・10-24・v2 の差分）**: 「修正後に投入」・🔴 1 / 🟡 2 / 🟢 2
  - 🔴 レビューの時点で Models が API から見えない（403・未作成）→ そのまま push すると model_dir が None → fallback で COMPLETE → **処置: 手順に組み込む**（Models の version 1 の完成とファイル一覧 = 重みの kernel の出力 17 ファイルを確かめてから push・push の後は kernel のページの attach と commit のログの `model_dir(...) → Spark /kaggle/input/...` を見る）
  - 🟡 manifest は revision しか照合せず、上げの欠けが vLLM の起動まで見えない → **直した**: `check_model` で manifest の `files`（全ファイルのサイズ）を照合し、欠け・サイズ違い・files なしをサーバの前で止める（テスト 1 件・32 passed）
  - 🟡 code_file の名前と生成物の名前が違う → push の一時ディレクトリで notebook も改名する（既存の手順どおり）・push の後に `kaggle kernels status`
  - 🟢 commit の締切では待ちが ~2,000 s で頭打ち = **5,400 s は commit には写らない**（rerun だけで効く・最悪 variant 0 で 1.5h を失う）→ 写らないものに記録 / 🟢 v1 の文言の残り → 直した
  - 確かめられていない（レビュー）: private の Models を hidden の rerun で読めるか（27B は他人の public の Models）・.py が無いときの tokenizer の経路（全ファイルを上げるので踏まない見込み）・TP4 の起動時間

## commit v1（v2 の中身）の結果（10-24・`runs/commit_v1/`）

一次データ: `runs/commit_v1/direct_l4_log.json`・`metrics_series.json`・`vllm_0_1.log`・`raw/`。kernel `hiranorm/arc-agi2-exp110-spark-tp4-l4` version 1（10-24 push・COMPLETE・1.51h）

| 関門（事前登録） | 値 | 判定 |
|---|---|---|
| 1 起動 | plugin ep / rope / registered True（rc 0・stderr に `Error in sitecustomize` の 1 行があるが登録は通った）・**model_dir = `/kaggle/input/models/hiranorm/spark-x26-4b-2f1d811/transformers/bf16/1`**（Models・manifest の revision と全ファイルのサイズの照合を通過）・variant 0（FP8 KV・同時 40）で TP4 が 260 s で起動・preflight の思考は reasoning に分かれて stop（100 トークン）・合言葉 3 / 3 | 通過 |
| 2 速さ（記述） | running ≥ 30 の生成 tok/s の中央値 S = 762.7（136 区間）→ 事前登録の式で m = 762.7 × 0.708 ÷ 373 = 1.447。**ただし 373 は exp103 の running > 0 の全区間の中央値（同時の上限 21）で、同じ計器ではなかった（即時監査）**。揃えると 全区間どうし 704.0 ÷ 373.2 × 0.708 = **1.335**・busy（running ≥ 20）どうし 1.331・metrics の全区間どうし 1.357（exp068 を基準にすると 1.40〜1.46） | **m 1.33〜1.46 = 見込みの下限 1.4 の前後**。言えるのは m > 1.0（DP4 より速い）まで |
| 3 解析・安定 | `eval.parse_rate` **0.853**（≥ 0.70・事前登録の文面どおり）・errors 0・restarts 0・preempt 0・rope_ok True。**ただし分母は終わった 68 キーだけ**で、見捨てた 6 キーは全部 1 回目に解析できずやり直しの途中だった → 試行単位では 47 / 74 = **0.635**（rescue を数えて 58 / 74 = 0.784・即時監査） | 文面では通過 |
| 4 rescue | smoke / smoke_long とも ok・本番の発火 11 本が全部解析できた（正解は 0 / 11）= 接尾辞は Spark でも通る。**ただし rescue は finish = length でしか発火しない**（下の失敗の型は拾わない） | 通過 |

- **判定: 関門 1・3・4 を通った → 提出の候補**（事前登録どおり）。Submit は 10-25 以降の枠（今日の枠は exp117 の 2 本目）
- 記述（判定にしない・**即時監査で fill を分けて書き直した**）: 終わったキー 68 = **主 37（max_tokens 65,536）＋ fill 31（上限 18.5k〜44.8k）**（27B の exp068: 主 23 ＋ fill 2 = 主どうしの 37 対 23 は同時 40 対 21 の 1 波の差にほぼ重なる）。正解は主 10 / 37・fill **0 / 31**（fill は 10 / 31 が解析できず = 解析の失敗 10 件は全部 fill）。**上限に当たった率は主の本で 30 / 37 = 0.81**（見捨てた 6 を入れて 36 / 43 = 0.84・27B の主 0.65 / 0.60）= Spark は 27B より上限に当たりやすい（`eval.think_cut_rate` 0.441 は fill を分母に含めた値）。1 試行の平均トークンは主だけで 60.3k（27B の主 55.9k / 57.0k・混合の 42.9k は読まない）。KV 329 万トークン（同時 40 で使用 ≤ 67.8%）・prefix cache の当たりの中央 7.1%。共通の 12 キーで Spark 0・27B 3 は読まない（n が小さいうえ、5 キーは Spark 側が fill の上限で予算が違い・プロンプトも公式 対 事実ブロック入りで別物・主どうしの 7 キーでは 0 対 2）
- **Spark に固有の失敗の型（即時監査で見つかった・関門にも rescue にも写っていなかった）**: 思考が上限 61,440 で切られた後、本文を **3 トークン程度（`0`・中国語の断片など）書いて finish = stop** で終わる。**74 試行中 16 本**（主 6・fill 10）・27B は 1 / 26（exp068）・2 / 25（exp103）。rescue は length でしか発火しないので、主の本では満額のやり直し（~61k トークン・~3,200 s）を払う。commit で見捨てた 6 キーは全部この型。12h の rerun での時間の損は未測定
- commit の submission.json は exp068 / exp103 とバイト一致（fallback だけ）= **Spark の答えを書き出す経路は rerun で初めて通る**（未検証）
- 読み込み: FS は **NFS**・7.66 GiB の prefetch 6.4〜11.4 s（rank ごと）・Loading weights 11.4 s（Models が速いかは対照が無い = 同じ重みを kernel の出力から読んだ Kaggle の測定は無い）
- 写らないもの: hidden の rerun の FS と速さ・12h の後半（commit は 1.5h）・起動の待ち 5,400 s（commit の締切では 1,967 s で頭打ち）
- **LB の読みの線**: 事前登録の絶対値（≥ 20 移る / ≤ 10 移らない）のまま。v2 節の「基準を決めてから読む」は 27B の派生の基準の話で、この線には当てない（即時監査で食い違いを指摘された）
- 事前登録の「同時 40 → 48〜64」には KV の制約: 観測の最大 67.8% を線形に伸ばすと 48 で ~81%・64 で ~108%（preempt の側）

## 即時監査（agent・2026-10-24）

| 指摘 | 処置 |
|---|---|
| 関門 1・3・4 は事前登録の文面どおり通過・「提出の候補」は残る | 維持 |
| m の基準 373 は別の計器（全区間の中央値）→ 揃えると 1.33〜1.36（見込みの帯の外） | **受け入れ** → 表を直した・results の行も格下げ |
| Spark 固有の「思考の打ち切り後に 3 トークンで stop」の型（16 / 74）を rescue が拾わない・見捨てた 6 キーは全部これ・試行単位の解析 0.635 | **受け入れ** → 記述に書いた。処置（rescue の発火の条件を広げるか）はユーザーと決める |
| 記述の数字（68 キー・上限率・平均トークン・共通キー）に fill 31 本が混ざっている | **受け入れ** → 主と fill に分けた |
| commit の submission は fallback と同一 = 答えの書き出しは未検証 | **受け入れ** → 1 行足した |
| 「Models の cache は速い」に対照が無い | **受け入れ** → 削った |
| LB の線の基準の食い違い・同時 48〜64 の KV | **受け入れ** → 線は事前登録の絶対値のまま・KV の見積もりを足した |

## v3（10-24・v2 の commit の即時監査の後）: rescue の発火を Spark の「打ち切り後の stop」にも広げる

- きっかけ: 上の即時監査（思考の打ち切り後に数トークンで stop が 16 / 74・rescue は length だけ）。生の例: `269e22fb#0` は思考が「…c0-9: 8,8,8,8,7,7,7,」の途中で 61,440 に切られ、本文は `0` だけで stop・`271d71e2#0` は本文 `1.`。ユーザーの決定（10-24「v3 で直してから出す」・見送った案は ideas の 10-24）
- 差（`build_spark.py`・rescue.py のセルの 3 か所 ＋ direct.py のセルの 2 か所・CPU テスト 32 → **37 passed**）: `should_fire(row, raw, cfg, last)` = 従来の length に加えて「error なし・解析できず・思考あり・finish = stop・思考 ≥ 0.99 × その試行の予算・**その答えの最後の試行**」でも発火。最後の試行かは direct.attempt が thread-local の `LAST_TRY.on` に立てる（主の本は parse_retries 2 = 2 回目だけ・fill は 1 = 最初から）。予算は cfg の extras_chain[extras_idx] の thinking_token_budget（無ければ think_budget）= fill の行は fill の予算。包みは cfg を渡し、STATS に `fired_stop` を数える。rescue の本体（接尾辞・max_tokens・記録）は変えない
- **実施前レビュー（10-24）**: 1 回目は「投入可」・🔴 0・🟡 1 = 「主の本で stop の rescue が満額のやり直しを置き換える（v2 で rescue の正解 0 / 11・予算に当たって解析できた主の試行は 4 / 26 が正解）= 時間と引き換えに当たる見込みを捨てる・commit には写らない」→ **ユーザー「最後の試行でだけ」**: やり直しを先に使い、最後の試行が stop 型のときだけ rescue（v2 で答えが無かった行に答えを足すだけ = v2 に対して負ける経路は rescue の ~15〜130 s の時間だけ）。🟢: rescue の rec の finish は rescue の生成の finish（発火の元は eval の rows の attempt.finish と parse の `rescue_` で読む）・予算の無い段は think_budget で判定・dict で包んだ盤（`5dbc8537#1`）は解析が捨てる → ideas。2 回目のレビュー（最後の試行だけの差分）: **投入可・🔴 0・🟡 0**。`direct` は install に渡る direct モジュールそのもの・ThreadPoolExecutor(16) の並列の模擬で主は 2 回目の seed だけ・fill は 1 回目で 60 / 60 発火・埋め直し（first）の経路も last が立つ。v2 の commit の行に当てると stop の発火 10（全部 fill）＋ length 11 = 関門 5 は fill から出る見込み。🟢: 主の 1 回目が stop 型で 2 回目が見捨ての時刻までに終わらないと拾えない（v2 と比べて損なし・rerun の 9.0h 開始でも ~10.8h に終わる見込み）・cap ≥ 65,536 の fill は parse_retries 2 のまま（v2 の最大 44,777）
- **commit の関門（v3・事前登録・回す前）**: v2 の関門 1・3・4 と同じ ＋ **5: `rescue.fired_stop ≥ 1` で、その行の解析が通る**（v2 の commit で 16 / 74 あった型。最後の試行だけになったので、commit の 1.5h では主の本の 2 回目まで届く前に見捨てられやすく、出るのは主に fill（v2 で 10 本）の見込み。1 本も出ないなら条件が効いていない）。判定は eval の rows で attempt.finish = stop かつ parse が `rescue_` で始まる行を数える。記述: 試行単位の解析率（v2 0.635 / rescue 込み 0.784）・見捨てたキーの数（v2 6）・主の本の終わった数（v2 37）・rescue の正解
- **LB の読み**: v2 の事前登録の線（≥ 20 移る / ≤ 10 移らない・絶対値）のまま
- この計器に負けうる経路は写るか: 写る（stop の rescue が盤を書かない・時間を食う）。最後の試行だけなので、やり直しの当たりを置き換える経路は無い（1 回目のレビューの 🟡 を処置）。写らない: 12h の後半・hidden の FS・答えを書き出す経路（commit は fallback）
- 既存記録の grep（`grep -rln "fired_stop\|stop でも発火\|打ち切り後" wiki/ experiments/*/README.md <memory>/`）: この EN と、別の話の exp012（ゲームの思考の持ち越し）・exp043（判定の 16k の打ち切り）だけ（ほかは今日の handoff / ideas / results）= rescue の発火の条件を変えるのは初めて
- **push（10-24・ユーザー「push してよい」）**: kernel `hiranorm/arc-agi2-exp110-spark-tp4-l4` **version 2**（v3 の中身・37 passed）・QUEUED → 結果は `runs/commit_v2/` に回収する

## v3 の commit（10-25 回収・`runs/commit_v2/`・kernel version 2・COMPLETE・1.51h）

| 関門（事前登録） | 値 | 判定 |
|---|---|---|
| 1 起動 | plugin ep / rope / registered True・model_dir = Models・revision 2f1d811・rope_ok・variant 0（FP8 KV・同時 40）で TP4 が 270 s で起動・preflight の思考は分かれて stop・合言葉 3 / 3 | 通過 |
| 2 速さ（記述） | running の生成 tok/s の中央値 **432.0**（v2: 704.0）・busy の中央値 435.9（v2: 758.4）・最大 539.9（v2: 1,328.1）→ **m = 432.0 × 0.708 ÷ 373 = 0.82**（v2 の揃えた値 1.33）。**設定（cfg の差 0）・vLLM の起動の行（FLASHINFER の attention・PYNCCL の all-reduce・custom allreduce は無効・KV 3,288,512 トークン・同時の上限 36.49）・CUDA graph の捕捉の時間（1 枚 ~90 s）は v2 と同じ** = 同じ kernel・同じ設定で生成だけが −39% | **m < 1.0**（事前登録の「TP4 の見込みが外れた」の側。ただし v2 と同じ設定なので、原因は割り当てられたノードの側の公算・未確認） |
| 3 解析・安定 | `eval.parse_rate` 1.0・errors 0・restarts 0・preempt 0・rope_ok。**ただし終わったキーは 5 / 130**（正解 3）・見捨てた 37（主 35・fill 2）= 最初の波の 35 本が全部 552.9 s に始まり 1.5h の見切りまでに終わらない（1 本 ~10.8 tok/s × 残り ~4,850 s ≈ 52k < 主の本の上限 ~61k） | 文面では通過（分母 5） |
| 4 rescue | smoke / smoke_long とも ok | 通過 |
| 5 `fired_stop ≥ 1` | **0（fired 0）**: 最後の試行まで届いた本が 1 本も無い（終わった 5 本は 1 回目で stop・解析） | **測れず**（条件が効いていない、ではなく、計器が届かなかった） |

- **読み**: v3 の変更（rescue の発火の条件）は、この commit では効き目を測れない。関門 1・3・4 は文面では通り、5 は未測定。**v2 と同じ設定で生成が −39% 遅い**のは、exp117 の 2 本（37.64 / 36.53）などの 10-20 以降の提出が低い件と同じ「環境（ノード）の揺れ」の候補の直接の証拠（commit と hidden の rerun は同じノードとは限らない）
- 12h の rerun で同じ遅さなら: 主の本 1 本 ~95 分 → 240 タスク（~260 キー）× 試行の本数が 12h に収まらない公算（fill の枠で埋まる）= LB は v2 の commit の速さで見積もった値より下がる
