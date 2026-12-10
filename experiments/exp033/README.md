# exp033 — QLoRA（NF4 ＋ LoRA）で学習した adapter は、Kaggle で使える推論の経路（vLLM・FP8）で効きを保つか: 丸暗記させた adapter の保持率（Colab G4）【判定: GO（限定・SOFT）—— 公式の FP8 ＋ vLLM の LoRA は adapter を PEFT と同じ形で適用し、丸暗記の効きを 0.997（NLL）/ 0.988（一致率）で保つ。ただし自然な本での adapter の効きは NF4 → bf16 / FP8 で ~0.78 しか残らない（即時監査）→ RFT は Kaggle の経路で評価する。本番の設定（L4・TP4・prefix caching）と LoRA での生成速度は未測定】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp030](../exp030/README.md)（27B の QLoRA は G4 で回る・bf16 の腕は Colab の torchao 0.10 で未測定）・[exp032](../exp032/README.md)（RFT のデータ生成の試し）

## 背景と目的

- RFT は QLoRA で学習する（exp030: bf16 の LoRA は合計 28k 程度まで・QLoRA は合計 61,440 まで）。QLoRA の adapter は **NF4 で量子化した重み**の上で学習する（NF4 の誤差を補う向きにも学習しうる）
- Kaggle の推論は **公式の FP8 の重み**を vLLM（L4×4・TP4）で回す。adapter を持ち込む経路は 2 つ: ①vLLM の LoRA（`--enable-lora`・adapter 415 MB だけを上げる）②bf16 にマージして、vLLM でその場の FP8 化（52 GB のマージ済みの重みを上げる）。どちらも「学習した重み」と「推論の重み」が違う
- 問い: **学習の経路（HF の NF4）で得た効きが、Kaggle の経路でどれだけ残るか**。残らなければ RFT の学習を回しても Kaggle で効かない → 本番の学習の前に確かめる
- ユーザー（2026-10-11）「exp033 は作って」

## 設計（notebook `notebooks/exp033_transfer_v1.ipynb`・生成器 [build_transfer.py](build_transfer.py)・中身 [transfer_core.py](transfer_core.py) ＋ exp030 の [lora_core.py](../exp030/lora_core.py)）

- 効きを作る: exp030 と同じ QLoRA（NF4・r 16・alpha 32・言語モデルの線形層・lr 1e-3）に、**思考 2,048 トークンを決定的に並べ替えた列**（exp008 の Flash-Next の思考が一番長いタスクのプロンプトの後ろ・本文のコードは入れない）を**丸暗記**させる（loss < 0.05 か 80 歩まで）。自然な思考の本は素のモデルがすでに ~85〜90% 当てる（exp030 の同じ本で NLL 0.337）ので伸びの余地が足りない → 並べ替えて素の一致率をほぼ 0・NLL を大きくし、余地を作る（実施前レビュー 🔴）。held-out は別のタスクの自然な思考（並べ替えない）で、マージや量子化が壊していないかを見る
- 計器: teacher forcing の **NLL**（主・連続量）と**一致率**（次のトークンの argmax / vLLM の prompt_logprobs の順位 1）。位置ごとの値も Drive に残す（`positions.<session>.json.gz`）。HF と vLLM の計器は同じ位置を数える（CPU テストで一致を確認）
- **経路**（どれも adapter あり / なしの対・同じトークン列）:
  1. **hf_nf4**（学習した経路・基準）: HF の NF4 ＋ adapter / `disable_adapter`
  2. **hf_bf16**: HF の bf16 ＋ 同じ adapter（量子化のずれだけを動かす）
  3. **vllm_merged_fp8**: bf16 にマージして保存 → vLLM 0.30（Kaggle と同じ wheel）で `--quantization fp8`（その場の FP8 化）。なし = 素の bf16 を同じくその場の FP8 化
  4. **vllm_fp8_lora**: Kaggle と同じ公式の FP8 の重み（`mikedan7/qwen3-8-27b-fp8-official`）＋ vLLM の LoRA（同じサーバで なし = 素 を先に、あり = "mem" を別に）。adapter_config の target_modules は vLLM 用に層の名前の list にした写しを使う。**判定の主役なので ① の直後に回す**（②③ が落ちても測れる）。起動できなければ Gated DeltaNet の層（in_proj_qkv / in_proj_z / out_proj）を除いた adapter の写しで測り直す（`vllm_fp8_lora_nogdn`・効きは部分的 = 記述 —— RFT で GDN に LoRA を付けない設計の材料）
  5. **vllm_bf16_lora**（1 因子の対照・記述）: 量子化しない bf16 ＋ vLLM の LoRA。④ が低いとき、FP8 のせいか vLLM の LoRA の適用のせいかを分ける
  - vLLM: FP8 KV・窓 16,384・同時 4・`--max-num-batched-tokens 2048`（prompt_logprobs のメモリ）・prefix caching なし。サーバは止まったのを待ってから次を起動（古いサーバが /health を返す罠・exp007）。ログは成否によらず Drive に。adapter も Drive に残す
- 環境: transformers 5.17.0 ほか exp030 と同じ版・**torchao を外す**（外れたことを assert・exp030 の bf16 の腕の失敗）・vLLM は Kaggle の wheelhouse から別の venv に。G4 でなければ止める。マージ済みの config.json は原本との差を残して原本で上書き
- 想定: ダウンロード（bf16 52 GB ＋ FP8 ~30 GB）・学習 ~5 分・bf16 の読み込みとマージの保存 ~10 分・vLLM の install と起動 3 回 → **~1〜1.5h・~10〜14 units**（MAX_HOURS 2.5）
- CPU テスト: [test_exp033.py](test_exp033.py)（23・計器の一致・保持率・notebook の構文と定義前の名前）
- 結果: Drive の `experiments/exp033/runs/colab/transfer_q27b_v1/transfer.<session>.json`

## 事前登録（2026-10-11・回す前）

> 既存記録の grep（`grep -rln -E "マージ|merge_and_unload|enable-lora|LoRA.*vLLM|adapter.*FP8" wiki/ experiments/*/README.md <memory>/`）: exp030（QLoRA のスモーク）・ideas（Flash-Next を教師にした蒸留・27B FP8 / 小さめの Qwen3.8 を LoRA SFT）。adapter を FP8 の推論に載せた記録は無い

- **主の指標**: 経路ごとの**保持率**（NLL）=（その経路の記憶の NLL の下がり: なし − あり）÷（hf_nf4 の下がり）。副: 余地で正規化した一致率の保持率 = [(acc_あり − acc_なし) / (1 − acc_なし)] の比（素の一致率が経路で違っても一方向にずれない）
- **計器が立つ条件**: hf_nf4 で丸暗記できた = 記憶の一致率（あり）≥ 0.9 かつ NLL の下がり ≥ 2.0 nat / トークン。立たなければ学習を延ばして測り直す（実施前レビュー 🔴 で改訂: 初版の「一致率の伸び ≥ 0.3」は、自然な本では素が 0.85〜0.9 で構造的に届かない見込みだった）
- **判定**:
  - 経路が「使える」= NLL の保持率 ≥ 0.8 **かつ 余地で正規化した一致率の保持率 ≥ 0.8** かつ held-out の NLL の増え（あり − なし）が hf_nf4 の増えより +0.05 nat / トークン以下（実施前レビュー 2 回目で一致率を AND に: 並べ替えた列は素の NLL が大きく、NLL の比だけでは あり の NLL が 0.05 → 1.8 に悪化しても 0.8 を通りうる）
  - 計器が立つかは学習の直後に見て、立たなければ ②③④ を払わずに止める
  - **GO（Kaggle の経路が決まる）**: vllm_fp8_lora が使える → adapter だけを Kaggle に持ち込む／vllm_merged_fp8 だけが使える → 52 GB のマージ済みの重みを上げる（条件つき）
  - **NO-GO**: どちらも使えない → RFT の推論の経路を設計し直す（bf16 の LoRA で学習し 28k 以下の本に絞る・など）。ただし ①**未測定**（④③ のどちらも測れていない —— install・起動の失敗）と ②**LoRA が適用されていない疑い**（④ の あり と なし の記憶の NLL の差 < 1e-3）は NO-GO と分けて記録する（GDN を除いた写しが ok ならその旨も）
- **副（判定に使わない）**: ΔW の大きさ（‖ΔW‖/‖W‖）と、FP8 の丸めで W と W + sΔW が違う要素の割合（s = 1 / 0.1 / 0.01・16 層）—— ③ が ok でも、RFT の小さい ΔW は FP8 の刻みに丸められて消えうる（③ の GO は「大きな ΔW に限る」）・vllm_bf16_lora の保持率・hf_bf16 の保持率（NF4 → bf16 のずれの大きさ）・素の重みの経路ごとの NLL（その場の FP8 化 対 公式の FP8）・学習の歩数と loss・マージの時間と大きさ・vLLM の LoRA の起動の失敗の中身（Qwen3.5 の Gated DeltaNet の層の LoRA に vLLM が対応しているか）
- **この計器に写らないこと**: 丸暗記（並べ替えた列）は RFT の学習（多くの本・1〜数エポック）より大きく、局所的な効き。保持率が高くても、細かい効き（推論の振る舞いの変化）が量子化のずれで消える可能性は残る。TP4（Kaggle）と TP1（ここ）の違い・GPU の世代の違い（Kaggle は L4 の sm_89、ここは sm_120 —— FP8 の GEMM の経路が変わりうる）

## 実施前レビュー（pre-run-reviewer・2026-10-11）

判定「修正後に投入」・🔴 1・🟡 8・🟢 2 → 全部直した（回す前に事前登録を改訂）。差分が大きいので再レビューに出す。

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🔴 | 計器が立つ条件（一致率の伸び ≥ 0.3）が構造的に満たせない見込み: 自然な本は素の NLL 0.337（exp030）で一致率 ~0.85〜0.9・本文のコードも混ざる | 丸暗記の対象を「思考を並べ替えた列」に（素はほぼ当てられない）・本文を外す・主の指標を NLL の下がりの保持率に・条件を「一致率（あり）≥ 0.9 かつ NLL の下がり ≥ 2.0」に |
| 🟡 | 保持率の分子と分母で素が違う（NF4 の素が最も悪い → 一方向のずれ） | 副の指標を余地で正規化した一致率に |
| 🟡 | stop_server が終わるのを確かめない → 古いサーバの /health で別の重みを測りうる | 終わるのを待つ（SIGKILL まで）・port が空くのを assert・health の後に自分のサーバか確かめる |
| 🟡 | 起動後の失敗の理由が残らない・④ のあり / なしが同じ try | ログは成否によらず Drive に・HTTP の本文を残す・なしを先に別に測る |
| 🟡 | torchao の除去の失敗で ② が落ちると ④ も道連れ | torchao が外れたことを assert・④ を ① の直後に・②③ を try で囲む |
| 🟡 | adapter が Drive に残らない | 2 つの写しを RUN_DIR に |
| 🟡 | 位置ごとの値が残らない | `positions.<session>.json.gz` に経路 × あり / なし × 本ごとに |
| 🟡 | ④ が GDN の層の LoRA で落ちると、attention と MLP だけなら使えるかが分からない | GDN を除いた写しで測り直す（記述） |
| 🟡 | マージ済みの config.json が transformers 5.17 の書き方 | 原本との差を残し、原本で上書き |
| 🟢 | prefix caching | 切った |
| 🟢 | GPU の世代の違いが写らないことに無い | 書き足した |

### 2 回目（pre-run-reviewer・2026-10-11）

判定「投入可」（🔴 なし・🟡 7・🟢 4）。事前登録の判定式に関わるものは回す前に入れた（CPU テスト 29）:

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🟡 | NLL の保持率だけでは甘い（並べ替えた列は素の NLL が大きい） | 余地で正規化した一致率の保持率 ≥ 0.8 を AND に |
| 🟡 | 測れなかったのに「NO-GO: 残らない」と書かれる | 「未測定」の枝 |
| 🟡 | vLLM の LoRA が黙って効かない（名前の対応・GDN）と FP8 のせいに読まれる | あり ≈ なし を lora_noop として記録し分ける・そのときも GDN を除いた写しを試す |
| 🟡 | ④ は ref と 3 因子違う | bf16 ＋ vLLM の LoRA（量子化なし）の対照を足した |
| 🟡 | 丸暗記の大きな ΔW は マージ → FP8 で残っても、RFT の小さい ΔW は丸めで消えうる | ΔW の大きさと FP8 の丸めの統計を記録・③ の GO の文言を「大きな ΔW に限る」に |
| 🟡 | vLLM の install の失敗で ② も道連れ | try で包み、失敗を記録して ② へ |
| 🟡 | EngineCore の GPU メモリの解放が遅れて次が OOM | 空きが 9 割を超えるまで待ち、空きを記録 |
| 🟢 | 計器が立たないのに ②③④ を払う・pkill の形・safetensors の dtype の交絡・samples の記録 | 学習の直後に判定して止める・`vllm[ ]serve`・dtype の集合を記録・repeats / 末尾の長さ / ids の sha を記録 |

## 結果（2026-10-11・Colab G4・0.37 h）

一次データ: `runs/colab/transfer_q27b_v1/`（`transfer.1791651592.json`・`positions.1791651592.json.gz`・`run.log.1791651592`・`vllm_*.log`・adapter の写し 2 つ）。

- 計器が立つ条件: **立った**。hf_nf4 で 27 歩（loss 5.68 → 0.019）・記憶の一致率（あり）0.9976・NLL の下がり 5.666 nat / トークン（条件 ≥ 0.9・≥ 2.0）
- 対象: 記憶 = training 00dbd492 の思考を並べ替えた 2,052 トークン（素の一致率 0.105）・held-out = 0e671a1a の自然な本 2,052 トークン（素の一致率 0.89）

| 経路 | 記憶の NLL なし → あり | 記憶の一致率 なし → あり | 保持率 NLL / 一致率 | held-out の NLL なし → あり（増えの hf_nf4 との差）| 判定 |
|---|---|---|---|---|---|
| ① hf_nf4（学習した経路・基準）| 5.679 → 0.012 | 0.105 → 0.998 | 1 / 1 | 0.316 → 0.826（基準 +0.509）| — |
| ② hf_bf16 | 5.687 → 0.032 | 0.108 → 0.995 | 0.998 / 0.997 | 0.325 → 0.725（−0.109）| 使える |
| **④ vllm_fp8_lora（公式 FP8 ＋ vLLM の LoRA・Kaggle の経路）** | 5.696 → 0.044 | 0.107 → 0.987 | **0.997 / 0.988** | 0.318 → 0.717（−0.111）| **使える**（lora_noop = False）|
| vllm_bf16_lora（④ の 1 因子の対照: 量子化なし）| 5.686 → 0.033 | 0.107 → 0.994 | 0.998 / 0.996 | 0.326 → 0.731（−0.104）| 使える |
| ③ vllm_merged_fp8（マージ → その場の FP8 化）| — | — | — | — | **未測定**（下）|
| vllm_fp8_lora_nogdn | — | — | — | — | 走らせていない（④ が ok のため設計どおり省略）|

**判定（事前登録どおり・SOFT）: GO —— 公式の FP8 ＋ vLLM の LoRA が使える経路として立った（adapter は r16・415 MiB）。** ただし「adapter だけ持ち込めば効きがそのまま残る」までは言えない（下の「自然な本での効きの移り方」・本番の起動設定は未測定）

- ④ と bf16 の対照の差（保持率 0.997 対 0.998・一致率 0.988 対 0.996）は、重みのファイルに加えて GEMM の経路（fp8 側は活性化も量子化する CutlassFp8BlockScaledMM）も違う 2 本の各 1 回の差で、vLLM の繰り返しの誤差は測っていない。どちらも判定の線から遠い
- Gated DeltaNet の層（in_proj_qkv / in_proj_z / out_proj）の LoRA も効いている: 根拠は位置ごとの一致 —— vllm_bf16_lora と hf_bf16（PEFT）の効き（あり − なし）の相関は記憶 0.9999・held-out 0.998（adapter の 800 キーのうち linear_attn 288・self_attn 128・mlp 384）。ログの `Loaded new LoRA adapter` は登録しか示さず、lora_noop（差 > 1e-3）は部分的な適用を検出できない
- **自然な本での効きの移り方（即時監査で解釈を訂正）**: held-out の NLL の増え（0.32 → 0.83）が ① より小さい（−0.11）のは「壊し方が弱まる」ではなく、**adapter の効きの ~2 割が NF4 の外で失われた**と読む。位置ごとの効き（あり − なし）を ① に回帰した傾きは hf_bf16 0.836・vllm_bf16 0.842・vllm_fp8 0.817、平均の比は 0.786 / 0.796 / 0.783（64 トークンのブロック bootstrap の 95% CI ~0.74〜0.83）—— 事前登録の線 0.8 の付近〜下。**失われる分はほぼ全部 NF4 → bf16 で出ていて**（HF の中で既に 0.786）、vLLM と FP8 はほとんど足していない。背景で心配した「NF4 の誤差を補う向きに学習する」が写った形。丸暗記の列は NLL の下がりが 5.67 nat と大きく、比が飽和して見えない（主の計器の限界）。帰結: ④ を選ぶ判断は変わらない（どの Kaggle の経路でも同じだけ失う）が、**RFT の評価は学習した経路（HF NF4）でなく Kaggle の経路（vLLM FP8 ＋ LoRA）で測る**。2 割を取り戻す手は bf16 の LoRA で学習する（exp030 で bf16 の腕は torchao で未測定・長さに上限）
- 起動: 公式 FP8 ＋ LoRA は 210 s（bf16 ＋ LoRA は 110 s）。Triton の LoRA の kernel が推論の最初に JIT される（warmup に含まれない）

### ③ マージの経路が未測定になった理由（notebook の不具合）

vLLM が 2 回とも「起動時の空きが 47.66 / 94.97 GiB で gpu_memory_utilization 0.88 に足りない」で落ちた（`vllm_vllm_merged_fp8_*.log`）。`gpu_free_after_stop_gib` も MERGE のセルから 93.9 → 48.2 に落ちている。MERGE のセルの ΔW の統計のループで、モデルの層への参照（`_mods` のリスト・ループ変数 `m`）が残り、`del model, base, merged` の後も bf16 のモデル（~48 GiB）が GPU に残ったと読む（コードからの推定・再実行での確認はしていない）。vLLM のマージの経路の可否を示す結果ではない。④ が立ったので今は測り直さない（SOFT）。**再開条件**: L4 / TP4 で LoRA が起動しない、または LoRA で生成が大きく遅い（予算のモデルで RFT の利得を食う）とき。

### 副（判定に使わない）

- ΔW の大きさ: ‖ΔW‖/‖W‖ = 0.028〜0.052。FP8（e4m3・テンソルごとの scale）で W と W + sΔW の丸めが違う要素の割合: s = 1 で 43〜52%・s = 0.1 で 9〜13%・**s = 0.01 で 1.0〜2.1%** —— RFT の ΔW が丸暗記の 1/100 程度なら、マージ → FP8 化で ~98% の要素は丸めが変わらない。ただし**「要素が変わらない」は「効きが消える」ではない**（即時監査）: 最近接の丸めは W の位置で dither されるので ΔW 方向への射影は期待値でほぼ保たれ、SNR が落ちる（純 Python の toy で射影 1.00 / 1.01 / 1.12・出力での cos 0.73 / 0.29 / 0.08）。スコアへの影響は未測定。adapter を別に持つ ④ の経路にはこの丸めがない（LoRA の積は bf16 で足される）。注意: 16 層を等間隔に取ったつもりが、間隔が層あたりの LoRA の数と揃い、**全部 linear_attn.out_proj** になった（attention / MLP の層は測っていない）
- 素の重みの経路ごとの NLL（記憶 / held-out）: hf_nf4 5.679 / 0.316・hf_bf16 5.687 / 0.325・公式 FP8 5.696 / 0.318・vLLM bf16 5.686 / 0.326 —— 素の重みの経路の差は小さい

### 読み・この計器に写らないこと

- RFT の adapter を Kaggle に載せる経路は立った。残る未測定は **本番の起動設定（L4 の sm_89・TP4・`--enable-prefix-caching`・max-num-seqs 16・reasoning-parser・ideas の MTP）と LoRA の組み合わせ**（ここは sm_120・TP1・prefix caching なし・同時 4）と、**LoRA を付けたときの生成速度**（ここは prompt_logprobs だけで生成していない）。予算のモデルでは速度 s がそのまま被覆に効くので、LoRA の punica の kernel で生成が何割落ちるかは RFT の利得から引く必要がある → RFT の評価の run（G4）で LoRA あり / なしの tok/s を同じ負荷で測り、L4 では commit で確かめる
- 丸暗記（並べ替えた列）は RFT（多くの本・数エポック・小さい ΔW）より大きく局所的な効き。④ では ΔW が丸められないので小さい ΔW の消失の心配は ③ より小さいが、FP8 の活性化（W8A8）と LoRA の bf16 の積の足し方の違いで細かい効きがずれる可能性は残る

## 即時監査（agent・2026-10-11）

判定: 「公式 FP8 ＋ vLLM の LoRA は adapter を（GDN の層も含め）PEFT と同じ形で適用し、丸暗記の効きを保つ」は数字も機構も残る。重大 1・中 2 を受け入れて本文を直した。

| 指摘 | 処置 |
|---|---|
| 主の計器（丸暗記）が飽和: 同じ run の held-out で adapter の効きの保持率は ~0.78（CI 0.74〜0.83）で線 0.8 の下。失う分は NF4 → bf16 で出る | 受け入れ → 「自然な本での効きの移り方」に書き直し、判定を限定。RFT の評価は Kaggle の経路で測る（handoff・results にも）。小さい lr・自然な本の adapter での保持率は RFT の評価の run で直接見る |
| 「adapter だけ持ち込めばよい」は本番の起動設定（TP4・prefix caching・同時 16・sm_89・MTP）を越えている | 受け入れ → 未測定に列挙。L4 の commit で本番の引数 ＋ `--enable-lora` の保持率と tok/s を測る（ideas） |
| GDN の LoRA の根拠がログの 1 行・lora_noop は部分適用を検出しない | 受け入れ → 根拠を位置ごとの一致（相関 0.9999 / 0.998）とキーの数に差し替えた |
| ④ と bf16 の差を「FP8 の重みのぶん」とするのは GEMM の経路も違う 1 回ずつの比較 | 受け入れ → 限定 |
| results の「マージは小さい ΔW に向かない」「不要」は証拠を超える（要素が変わらない ≠ 効きが消える・SOFT と再開条件が無い） | 受け入れ → 本文を SNR の低下に直し、再開条件を付けた。results も「未測定」に |
| ③ の失敗はメモリリーク（`_mods`・`m` がグローバルに残る） | 維持（推定のまま・再実行で未確認） |
