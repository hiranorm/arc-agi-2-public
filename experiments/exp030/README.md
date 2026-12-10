# exp030 — 27B（Qwen3.8-27B）に LoRA を付けて、長い 1 本（8k〜61k トークン）の学習の 1 歩が Colab の 1 GPU で回るか（スモーク・bf16 LoRA / QLoRA）【完了・**GO**（QLoRA の腕で）: NF4 ＋ LoRA は合計 61,440 トークン（プロンプト 3,216 込み・思考 ~58k）の 1 歩まで通り（ピーク 90.6 GiB）・28k の学習 933 tok/s・fla の kernel が実行時に呼ばれ・検算と過学習が通った。bf16 の腕は環境（torchao 0.10）で LoRA を付ける前に落ちて未測定】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [method/budgeted-inference](../../wiki/method/budgeted-inference.md)・[AN009](../../wiki/analysis/AN009-2026-10-10-light-arms-under-budget.md)（L4 で効くのは「トークンあたりの精度」・直答 32k は 61k の 1/3 の精度で損）・[exp008](../exp008/RESULT.md)（Flash-Next が training 190 タスク中 151 で正解のプログラム）

## 背景と目的

- ユーザー（2026-10-10）「RL での LoRA の方向性も考えて行こうかな。QLoRA とかでも 27B の学習は厳しい？」→ 提案: オンライン RL（GRPO）は生成が律速で 3 週間に収まらない見込み → **RFT（棄却サンプリングで正解の本だけを集めて SFT・1 段の expert iteration）**で「短い思考で 61k 並みに当てる」を狙う。最初の一手はスモーク →「スモークの事前登録と notebook を作って進めて」
- 問い: **27B の LoRA 学習が、長い本（思考込みで 1 本 2.8 万トークン前後）で Colab の 1 GPU（G4 96 GB）に載り、実用の速さで回るか**。載らない・遅いなら RFT の設計（本の長さ・場所 = DGX Spark / H100）を変える
- 見込み（未測定）: bf16 の重み 51.8 GiB ＋ 層の境の保存（64 層 × 2.8 万 × 5,120 × 2 B ≈ 17 GiB）＋ 層の中の作り直し（MLP 17,408 幅で ~3 GiB）＋ CE の 1 chunk の一時領域（1,024 で ~3.5 GiB）＋ LoRA の fp32 の入力キャスト（down_proj の入力で ~2 GiB）≈ 77 GiB → G4 で 28k まで載る見込み・QLoRA（重み ~17 GB）は 61k まで。学習の速さは 1 歩 2.8 万トークンで数十秒（~200 TFLOPS 実効なら）
- 未確認の点（このスモークで潰す）: Qwen3.8 は Gated DeltaNet の hybrid（64 層のうち 48 が linear attention・16 が full attention）で、transformers の学習の経路が速い kernel（fla）を使うか。使わないと torch の参照実装で 1 桁以上遅い（transformers のコメント）

## 設計（notebook `notebooks/exp030_lora_smoke_v1.ipynb`・生成器 [build_smoke.py](build_smoke.py)・中身 [lora_core.py](lora_core.py)）

- 重み: HF `Qwen/Qwen3.8-27B`（bf16・55.6 GB・commit `1d4bf0f2`・`Qwen3_5ForConditionalGeneration`・transformers の config は 5.8.0.dev0）。Kaggle の推論は公式の FP8 の重み（同じモデル）
- 環境: Colab G4（RTX PRO 6000 96 GB）。pip の版を固定: transformers 5.17.0（qwen3_5 を含むことを wheel で確認）・peft 0.21.0・accelerate 1.15.0・bitsandbytes 0.50.2・flash-linear-attention 0.5.2（transformers より先に入れる —— import の時に fla を探す）。causal-conv1d は入れない（無ければ torch の conv1d・軽い）
- **腕**（同じセッションで順に）: ①bf16 の重み ＋ LoRA ②4-bit NF4（bitsandbytes・double quant・vision / lm_head は量子化しない・mtp はそもそも読み込まれない）＋ LoRA。LoRA は r 16・alpha 32・dropout 0（adapter は PEFT の既定で fp32）・言語モデルの線形層だけ（q / k / v / o・in_proj_qkv / in_proj_z / out_proj・gate / up / down —— vision・mtp・lm_head には付けない）。gradient checkpointing（non-reentrant）・attention は SDPA（INSTALL の小テストで通った速い backend だけに限る —— math に落ちると 28k で ~75 GB になり OOM の原因が区別できない）・AdamW lr 1e-4
- **loss**: 語彙 248k × 2.8 万の logits（bf16 で ~14 GB・fp32 で ~28 GB）を作らないよう、最後の hidden を 1,024 ずつ lm_head → CE を checkpoint で（`chunked_ce`・CPU テストで普通の CE と値・勾配が一致）
- **データ（負荷を作るための 1 本）**: training の 1 タスク（exp008 の Flash-Next の思考が一番長いもの）のプロンプト（exp007 の 1 回書きの形・chat template・思考あり）＋ その思考の本 4 本を繋いで繰り返し、狙った長さで切る ＋ 本文 ＋ `<|im_end|>`。ラベルはプロンプト部分を -100。中身の質は問わない
- **重みを落とす前の確認**（INSTALL）: fla の `chunk_gated_delta_rule` をランダムなテンソルで fwd ＋ bwd（失敗なら止める）・SDPA（GQA・head_dim 256・8k）の fwd ＋ bwd がどの速い backend で通るか・`kernels` パッケージの有無
- **手順**（腕ごと）: 読み込み（時間・メモリ）→ LoRA が付いた層の数と、言語モデルの外に付いていないこと → **検算**（選ばれるタスクのプロンプトが 3.2k・固定部分 4.1k なので 6,144 以上で、chunk の境目を含む）: 普通の CE 対 chunk の CE・LoRA の初期値（B = 0）で素のモデルと一致 → **fla が実行時に呼ばれたか**（forward 1 回を profiler で取り、GPU の kernel 名に fla の Triton kernel が出るか）→ **過学習**（まっさらな adapter で、走査の前に、8k の同じ 1 本に 10 歩・lr 1e-3 —— 配線の確認）→ **長さの走査** 8k → 16k → 28k → 40k → 61k（optimizer を作り直す。1 歩 = forward ＋ backward ＋ optimizer。最初の OOM（cuBLAS の確保の失敗も含む）か 1 歩 > 900 s で止める）→ adapter の保存（大きさ）
- 記録: 1 歩ごとに Drive の `runs/colab/lora_smoke_q27b_v1/smoke.<session>.json`（ピークのメモリ・時間・tok/s・勾配の有無と有限）・fla の速い経路が選ばれたか（transformers の wrapper の中の印）・pip の版
- 想定: ダウンロード ~10〜20 分・読み込み ~5〜10 分 × 2・走査と過学習 ~20〜40 分 → **~1.5h（MAX_HOURS 2.5 で watchdog）・~14 units**
- CPU テスト: [test_exp030.py](test_exp030.py)（51・chunk の CE の値と勾配・1 本の組み立て・LoRA の正規表現・notebook の構文と定義前の名前）

## 事前登録（2026-10-10・回す前）

> 既存記録の grep（`grep -rln -i -E "LoRA|QLoRA|RFT|GRPO|強化学習|SFT|蒸留" wiki/ experiments/*/README.md <memory>/`）: ideas（Flash-Next を教師にした蒸留・LoRA の学習データの思考の長さ・sorokin 4B の continued SFT・NVARC の TTT）・exp008（LoRA 用の正解データ作り・Flash-Next で 151 / 190）・guardrails（NVARC の LoRA r / lr は差が出ない・TTT を重くすると LB が下がる）。27B に LoRA を付けて学習した記録は無い

- **主の指標**: 腕ごとの「1 歩が回った最大の長さ」と、28k の 1 歩の学習 tok/s
- **判定**（notebook の最後のセルが同じ式で計算して `verdict` に残す）:
  - 「健全」な腕 = 検算 2 つ（普通の CE と chunk の CE の差 ≤ 1e-2・LoRA の初期値と素のモデルの差 ≤ 1e-3）・勾配: LoRA の B は全歩で全部非ゼロ・A は optimizer が 1 歩以上進んだ後の歩で全部非ゼロ（B = 0 の初期値では最初の 1 歩の A の勾配は構造的に 0）・全部有限・過学習（まっさらな adapter・lr 1e-3・10 歩）で loss が 10% 以上下がる（実施前レビューで改訂: 初版は「A も全歩で非ゼロ」で必ず NO-GO になり、過学習は走査の後に前歴つきで始まっていた。10% は配線の確認の線で、効果量の根拠は弱い —— 落ちたら曲線を見て判断を README に書く）
  - **GO（RFT のデータ生成の設計へ）**: 健全な腕が 28,672 トークンの 1 歩を通し、fla の kernel が使われ（実行時の profiler に fla の kernel 名が出る。出ない環境に備え、`kernels` パッケージが無いときは import 時の印でも可 —— どちらで判定したかを残す）、28k の学習が ≥ 185 tok/s（28k は 2 歩回し、2 歩目の時間で —— 初回の autotune と確保を除く）（1,000 万トークン ≤ 15h —— 300 タスク × 本 ~3 万の学習が G4 で半日）
  - **条件つき GO**: 健全な腕が 16,384 は通る（28k は OOM か、速い経路が無い・遅い）→ 思考 ≤ 16k の本で学習する設計（「短い思考で当てる」狙いとは同じ向き）。速い経路が無ければ速度を見て判断
  - **NO-GO**: 健全な腕が無い、または 16k も通らない → 原因（OOM の場所・kernel・ライブラリ）を書いて、DGX Spark（128 GB・遅い）/ H100 / 本の短縮で再設計
- **副（判定に使わない）**: 読み込みの時間とメモリ・腕ごとのピークのメモリの伸び方（長さに比例か）・40k / 61k が通るか（直答の 61k の本をそのまま学習できるか）・QLoRA と bf16 の速度比・adapter の大きさ・LoRA の付いた層の数
- **この計器に写らないこと**: 学習が「効く」か（中身は質を問わない 1 本・過学習は配線の確認だけ）・Kaggle の L4 での推論（LoRA を bf16 にマージして FP8 化する経路・公式 FP8 との差）・データ生成の費用（RFT の本体の律速）・複数本のバッチ・packing

## 実施前レビュー（pre-run-reviewer・2026-10-10）

判定「修正後に投入」・🔴 2・🟡 6・🟢 3 → 全部直した（CPU テスト 39 → 51）。差分が大きいので再レビューに出す。

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🔴 | 検算の長さ 2,048 が、選ばれるタスク（00dbd492）のプロンプト 3,216 トークン・固定部分 4,097 より短く、SAMPLES で例外 → 55 GB を落とした直後に解放 | PARITY_LEN 6,144・足りなければ「固定部分 ＋ 1,024」に伸ばす（`fixed_len`）。chunk の境目を 2 つ以上含む |
| 🔴 | LoRA の B = 0 の初期値では最初の 1 歩の A の勾配が構造的に 0 → 「全部非ゼロ」の判定で必ず NO-GO | A / B を分けて記録し、A は optimizer が 1 歩以上進んだ後の歩だけで判定（`lora_grad_split`・FINISH の `grads_ok` を CPU テスト） |
| 🟡 | 過学習が走査の後に前歴つき・30% の根拠なし | まっさらな adapter で走査の前に・lr 1e-3・10% に（配線の確認） |
| 🟡 | fla の印は import 時だけ・`kernels` があると読めない | 実行時に profiler で fla の kernel 名を数える・`kernels` の有無を記録 |
| 🟡 | CE の chunk 4,096 の一時領域 ~12〜15 GiB が最大長を左右 | 1,024 に・EN の見積もりに入れた |
| 🟡 | SDPA が math に落ちると 28k で ~75 GB・OOM の原因が区別できない | 重みを落とす前に backend ごとの小テスト → 通った速い backend だけに限って回す |
| 🟡 | cuBLAS / CUDA の確保の失敗（RuntimeError）を OOM として捕まえない | `is_oom` で捕まえる |
| 🟡 | fla の kernel が G4 で動かないと 55 GB を落とした後に分かる | INSTALL の直後にランダムなテンソルで fwd ＋ bwd・失敗なら止める |
| 🟢 | adapter は fp32（docstring と違う）・8k の 1 歩目に JIT・except の中の解放が効かない | dtype を記録・過学習が先なので走査の 8k は JIT の後・解放は except の外へ |

### 2 回目（pre-run-reviewer・2026-10-10）

判定「投入可」（🔴 なし・🟡 3・🟢 6）。前回の 🔴 2・🟡 6 の処置は、CPU の小さい `Qwen3_5ForConditionalGeneration`（transformers 5.17.0 ＋ peft 0.21.0）と実トークナイザでの再現で効いていることを確かめた（検算の差 0.0・1 歩目の A = 0 / 2 歩目で非ゼロ・PARITY_LEN 6,144・プロンプト 3,216）。安い指摘は投入前に入れた（CPU テスト 55）:

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🟡 | CORE（sha の確認）が DOWNLOAD の後 → Drive の同期の遅れで 55 GB を落とした後に止まる | CORE と入力（training の json・思考の本）の確認を ENV_PROBE の直後へ |
| 🟡 | allocator の断片化で 28k / 40k の境が早めに OOM 側へ | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を torch の import より前に（記録にも） |
| 🟡 | 28k の tok/s が初回の 1 歩だけ（autotune・確保が入る） | 28k は 2 歩・2 歩目で判定 |
| 🟢 | bnb の除外は頭からの照合で "visual" が効かない | "model.visual" に |
| 🟢 | SDPA の小テストが値を見ない・LoRA の層の数が「> 0」だけ・save の取り合い・pip が torch を入れ替えうる・本文の黙った fallback・GPU 名が verdict に無い・min / max | math との最大誤差（1k）で backend を選ぶ・config の layer_types から期待値（q/k/v/o 16・線形 48・MLP 64）で assert・Lock・torch の版の一致を assert・本文が無ければ止める・verdict に GPU 名・min に |
| — | 確かめられなかった: 実機での pip の解決・bnb 0.50.2 の sm_120・profiler に Triton の kernel 名が出るか・メモリと時間の見積もり・lr 1e-3 の過学習 | 実行で見る（profiler に出ない場合は import 時の印で判定し、どちらかを残す） |

## 結果（2026-10-11・`runs/colab/lora_smoke_q27b_v1/smoke.1791642884.json`・run.log）

- 環境: G4（RTX PRO 6000 Blackwell Server Edition・95 GiB・sm_120）・torch 2.11.0+cu130（pip は入れ替えていない）・Python 3.13・transformers 5.17.0・peft 0.21.0・bitsandbytes 0.50.2・fla 0.5.2・triton 3.6.0。**セッション全体で 0.18h**（ダウンロード 160 s・読み込み 5〜6 s —— 見込みの ~1.5h より大幅に短い）
- 重みを落とす前の確認: fla の小テスト OK・SDPA は FLASH_ATTENTION だけが通った（math との最大誤差 0.008・cuDNN と EFFICIENT は「No available kernel」）→ 走査は flash に限って回した。`kernels` パッケージ無し・causal-conv1d 無し（torch の conv1d）
- **bf16 の腕: 未測定**。重みは読めた（50.96 GiB・5 s）が、`get_peft_model` で peft の torchao の dispatcher が Colab の torchao 0.10.0 を「0.16 未満は非対応」として ImportError（`peft/tuners/lora/torchao.py:160`）→ LoRA を付ける前に止まった。NF4 の層は bnb の dispatcher が先に取るので当たらない。環境の問題で、次に bf16 を測るなら `pip uninstall -y torchao`（または 0.16 以上）を INSTALL に入れる
- **NF4 ＋ LoRA（QLoRA）の腕**:
  - 読み込み 6 s・17.31 GiB。LoRA の付いた層は期待どおり（q / k / v / o 16・in_proj_qkv / in_proj_z / out_proj 48・gate / up / down 64）・学習するパラメータ 1.09 億（adapter は fp32・保存 415 MB）
  - 検算（6,144 トークン）: 普通の CE 0.336620 対 chunk の CE 0.336620（差 3e−8）・LoRA の初期値と素のモデルの差 0.0
  - fla: 実行時の profiler で fla の kernel 名が 6 種（上位 15 には cutlass の GEMM・bnb の dequant・flash の fwd が並ぶ）
  - 過学習（まっさらな adapter・8k・lr 1e-3・10 歩）: 0.405 → 0.0099（−97.6%）。勾配は 1 歩目 A 0 / 400・B 400 / 400、2 歩目 A 400 / 400（構造どおり）・全部有限
  - 長さの走査（1 歩 = forward ＋ backward ＋ AdamW）:

| 長さ | 1 歩の時間 | 学習 tok/s | ピーク（確保） | 予約 |
|---|---|---|---|---|
| 8,192 | 8.2 s | 999 | 27.3 GiB | 29.5 GiB |
| 16,384 | 29.3 s | 560 | 37.8 GiB | 40.1 GiB |
| 28,672（1 歩目） | 43.4 s | 660 | 52.2 GiB | 55.3 GiB |
| **28,672（2 歩目・判定に使う）** | **30.7 s** | **933** | 52.2 GiB | 55.3 GiB |
| 40,960 | 58.8 s | 696 | 66.6 GiB | 70.0 GiB |
| 61,440 | 86.3 s | 712 | **90.6 GiB** | 93.5 GiB |

- **判定（事前登録・notebook の最後のセルの計算）: GO（RFT のデータ生成の設計へ）** —— 健全な腕（NF4）が 28,672 を通り・fla が実行時に呼ばれ・28k の 2 歩目が 933 tok/s（線 185 の 5 倍）
- 副（記述）: メモリは長さに比例する（16k 以降の各区間で 1.173 GiB / 1,000 トークン・切片 ≈ 重みの 17 GiB）。事前の見込み（活性 28k で ~25 GiB）に対し実測は ~35 GiB で 4 割の過小評価（内訳は測っていない —— fp32 の LoRA の入力キャストは推測）。合計 61,440 は 95 GiB の G4 でぎりぎり（予約 93.5）。16k の 1 歩目が遅い（560）理由は未検証（28k も 1 歩目 660 → 2 歩目 933 で、初回の autotune / 確保の向きと見るが、16k を 2 歩回していない）
- 計器の弱いところ（即時監査）: fla の hits は kernel 名の数で、名前を保存していない・forward（no_grad）だけ（ただし 28k で 933 tok/s は torch の参照実装の速さではない）。「LoRA の初期値と素のモデルの差 0」は B = 0 から構造上そうなる。chunk の CE の検算は eval・no_grad でだけ（学習の経路の checkpoint つきは CPU テストだけ）。読み込み 5〜6 s は落とした直後の page cache が温かい値

## 読み

- **27B の QLoRA の学習は G4 1 枚で、合計 61,440 トークン（プロンプト込み）の 1 本まで回せて、速い**。思考の上限 61k の直答の本はプロンプト（平均 5.3k・最大 16.5k）を足すと合計 64〜78k になり、メモリの傾き 1.17 GiB / 1k と予約 93.5 / 95 GiB からは大きいプロンプトのタスクで載らない見込み（外挿・未測定）
- 学習の速さ: 28k の 2 歩目 933 tok/s → 1,000 万トークン ~3h。長さが変わった最初の歩（560〜712）の速さなら ~4〜5h → **~3〜5h**（長さが毎回変わる RFT で最初の歩の上乗せが毎回かかるかは未測定・n = 1）
- RFT の律速: データ生成（27B の推論・G4 の vLLM の同時 32 本の合計で 445〜613 tok/s・exp022）。1 エポック・受理率 p < 1 なら、生成 1e7 / (p × ~500) が学習 1e7 / 933 より長い。数エポック回し p が高ければ同じ桁になりうる
- bf16 の LoRA は未測定。NF4 の重み 17 GiB を bf16 の 51 GiB に置き換えると +34 GiB → 28k で ~86 GiB（載りうる）・40k 以上は載らない見込み（推定・未測定）。思考の長い本（40〜61k）を学習するなら QLoRA
- 次の問い（このスモークに写らないこと）: ①**QLoRA で学習した adapter を、Kaggle の推論（公式の FP8 の重み・vLLM）に載せたときに効きが残るか**（NF4 の誤差を補うように学習した adapter を、bf16 にマージして FP8 化する経路・または vLLM の LoRA）②学習が「短い思考で当てる」方向に効くか（RFT の本体）③データ生成の費用

## 即時監査（agent・2026-10-11・結果）

GO は一次データから再計算しても成り立つ。指摘の処置:

| 重大度 | 指摘 | 処置 |
|---|---|---|
| 🟡 | 「61k の本まで」は合計 61,440（プロンプト込み）で、思考 61k の本（合計 64〜78k）ではない | 受け入れ → ヘッダ・読み・results・handoff を「合計 61,440 まで」に。思考 61k の本は大きいプロンプトで載らない見込み（外挿）と書いた。RFT の設計に渡す前提 |
| 🟡 | 「~3h」は最良の 1 点 | 受け入れ → ~3〜5h の幅に |
| 🟡 | データ生成 ~530 tok/s の出典なし・律速の条件 | 受け入れ → exp022 の 445〜613 を出典に・「1 エポック・受理率 < 1 のとき」と条件を書いた |
| 🟡 | 16k の 1 歩目が遅い理由は未検証 | 受け入れ → 未検証と書いた |
| 🟢 | fla の hits の名前が残らない・backward を見ていない・B = 0 の検算は構造上・メモリの帰属は推測・読み込み時間は温かい | 受け入れ → 計器の弱いところとして書いた。次の学習のコードで名前を保存し、backward を含めて profile する |
| — | 確かめられなかった: 61,440 を超える OOM の境・28k の tok/s のばらつき・bf16 の腕・NF4 で学習した adapter が FP8 の base に移るか | 未検証。最後の 1 つは exp033（推論の経路の確認）で |
