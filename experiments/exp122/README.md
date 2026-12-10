# exp122 — Spark-X2.6-4B の学習の器: 長い本（~80k）の LoRA の SFT（RFT）を載せる【10-24 実装・CPU テスト 14 ＋ 15 passed・スモークの事前登録 → 実施前レビュー「投入可」（🔴 0・🟡 8 を直した・見直しも投入可）→ **スモーク（10-24・RTX PRO 6000）: 関門 1〜4 すべて通過**（eager との差 2.4e-4・NLL 0.17〜0.44・最長 79.4k の 1 歩の山 59.4 GiB = 62.5%・merged 16 ファイル）→ 段 2 は exp110 の LB 待ち】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp115](../exp115/README.md)（Spark の学習データの池・段 2 の見通しの「🔴 長い本はそのままでは学習できない」「template の食い違い」）・[exp110](../exp110/README.md)（Spark の hidden の 1 本・LB ≥ 20 で学習の軸を開ける事前登録）・[exp053](../exp053/README.md)（27B の QLoRA の SFT は h1 で検出できなかった）
> 方向: ユーザー（10-24）「いずれにせよ学習はするだろうから、27B の正解集めとかしとくか？」→ 勧め「律速は器（eager 固定で 74k が載らない）・器を先に・空いた Colab で Spark の k1」→「その順で良いので進めて」（見送った案は ideas の 10-24）
> 既存記録の grep（`grep -rln "exp122\|spark_fast\|学習の器" wiki/ experiments/*/README.md <memory>/`）: exp115 の「学習の器」の節・ideas の 10-24 の行 = 器の実装は初めて

## 目的

exp110 の LB が事前登録の線（≥ 20）を越えたら、すぐ Spark の段 2（RFT）を回せるよう、**長い本を載せる学習の器を先に作って確かめる**。器の正しさ（数式が元と同じ）と、80 GB の GPU に最長の本が載るかを、学習の前に測る

## 器（`experiments/exp122/`）

- `hf_src/`: HF の `XHToken/Spark-X2.6-4B` @ `2f1d811` の `modeling_spark.py`・`configuration_spark.py`・`config.json` の写し（Apache 2.0・変えない）
- `spark_fast.py`: 計算の置き方だけを替える（数式は元と同じ）
  - attention: full の 9 層 = 因果の SDPA（GQA）・sliding の 27 層 = query を塊（1,024）に切り、各塊が見るキー (q − 512, q] だけを SDPA に（HF の `sliding_window_overlay` = `kv_idx > q_idx − W` と同じ。推論の vLLM の plugin も `per_layer_sliding_window = 512` で同じ窓）。projection・rotary（partial）・head ごとの gate・out_proj は元と同じ式
  - マスク: 層ごとの dict（None）を渡し、L × L のマスク（74k で 1 枚 ~22 GB）を作らせない（1 本・パディングなし）。マスクを渡さずに呼ぶと止まる
  - 損失: labels のある位置だけを 4,096 ずつ logits（語彙 131,072）にして CE の和 → 本ごとの平均（塊ごとに checkpoint = logits を保存しない）。HF の loss と同じ値
- `build_data.py`: exp115 の run の raw（最後の試行の reasoning / content）から系列を作る。採る本 = 当たり・自然に終えた（思考 < 0.99 × 61,440）・やり直しなし。プロンプトは直答のプロンプト（images なし）を **repo の chat_template.jinja**（enable_thinking・reasoning_effort high = 推論と同じ 2 行の system）で描く → `<|Bot|><think>` の後ろに reasoning ＋ `</think>` ＋ content ＋ eos。loss は assistant の側だけ
  - **検算**: 描いたプロンプトのトークン数が記録の `prompt_tokens` と **175 / 175 で一致**（template の食い違いは無い）・assistant の側は記録の completion_tokens と 170 / 175 で一致・5 本が ±4 以内（生成のトークン列と文字列の切り直しの差）
  - データ: `data/poolA_train_v1.jsonl.gz` = training の 156 本（系列の中央 36.1k・最大 73.0k・計 587 万トークン）・`data/poolB_evalnoh1_v1.jsonl.gz` = eval − h1 の 19 本（中央 45.6k・最大 79.4k）。h1 は入っていない
- `train_spark.py`: LoRA（既定 r 16・α 32・全 linear = q_k_v_proj / g_proj / out_proj / gate_proj / up_proj / down_proj・dropout 0）・bf16・勾配 checkpoint（非 reentrant）・1 歩 = 1 本・`--accum` 本ごとに AdamW（既定 lr 5e-5・cosine・warmup 5%・clip 1.0）・本を等しく重み付け。表示の loss の分母は足した本の数・LoRA のノルムを canary に記録。終わりに adapter と merged（safetensors）を保存。max_len を超える本は止める（黙って切らない）
- `build_nb.py` → `notebooks/exp122_spark_smoke_colab_v1.ipynb`（Colab・80 GB 以上の GPU・transformers 4.57.1 / peft 0.17.1 / accelerate 1.15.0 を pin・重みは HF の同じ revision を落として小さいファイルの sha を exp110 と照合）

## CPU テスト（手元・torch 2.14・transformers 4.57.1）

- `test_spark_fast.py`（**14 passed**）: 小さい乱数の Spark（本物と同じ modeling・層の種類・partial rotary・gate・窓 8）で、元の forward（eager ＋ マスク）と差し替えの logits の最大差 1e-5 程度（窓より短い / ちょうど / 長い系列・塊が割り切れない場合）・**窓を 1 ずらすと差が 7.1 出る**（検査が窓に効く）・loss の差 4.8e-7・全 50 パラメータの勾配の相対差 7e-6（勾配 checkpoint なし / あり）・bf16 では差し替えのほうが fp32 の正解に近い（平均の距離 0.0475 対 元の eager 0.0512）・マスクを渡さずに呼ぶと止まる
- `test_train_cpu.py`（**15 passed**・実施前レビューの後）: train_spark.py を小さいモデル・6 本で端から端まで（--device cpu）: スモーク（最長 2 ＋ 最短 1・LoRA のノルムが動く・merge の前後で同じ loss・学習の前の eager との一致 9.5e-7）・通常（3 回の更新 × 2 本・表示の分母・merged を読み直すと素と loss が違う）・max_len を超えると止まる

## スモークの事前登録（10-24・Colab で回す前）

run: `spark_smoke_v1`（notebook `notebooks/exp122_spark_smoke_colab_v1.ipynb`・H100 か RTX PRO 6000・データは poolA ＋ poolB → 最長 2 本（79.4k・73.0k）＋ 最短 1 本（8.5k）で 3 回の更新）。費用の見込み: 重みの DL ~1 分 ＋ 3 本 × 1〜5 分 → **~0.3〜0.5h・~4〜7 units**

**関門**（全部通れば段 2 の学習の notebook を作る）:
1. **本物の重みでの一致**: 最短の本で、元の経路（eager ＋ マスク・HF の loss）と差し替えの loss の差 < 0.01（bf16）
2. **自分の本の NLL が低い**: 3 本の loss（1 トークンの平均の NLL）がどれも < 1.5（モデル自身が T 1.0 で書いた本なので、器が本物の重みで壊れていれば大きく出る。値の大きさ自体は記述）
3. **載る**: 最長 79.4k の本の 1 歩のメモリの山 ≤ GPU の 90%・例外なし
4. LoRA のノルムが動く・merged を exp110 の形で保存できる（元の重み以外のファイル ＋ manifest が揃う）
- 記述（関門にしない・実施前レビュー 🟡 で格下げ）: merge の保持率 = (merged − base) / (lora − base)（短い 2 本）。lr 5e-5 で 3 歩の ΔW（~1e-5）は bf16 の重みの丸めで大半が消える見込み（レビューの模擬: 出力の cos 0.55）→ スモークでは検出力が無い。段 2 の lr と歩数で保持率が ~1 に戻るかを本番の merge_check で見る
- 記述: SDPA の kernel の試験（full / sliding × flash / efficient / cuDNN / math の fwd ＋ bwd が通るか・どれに乗るか）・メモリの山は allocated と reserved の両方
- 記述: 1 本の秒数（→ 175 本 × epoch の時間の見積もり = 段 2 の費用）・メモリの山の系列長への伸び（2 点 ＋ 短い 1 点）
- **この計器に負けうる経路は写るか**（関門 1〜3 は上のまま）: 写る（器の数式の誤り → 1・2・載らない → 3・LoRA が効かない → 4）。**写らない**: 学習が h1 で効くか（段 2）・merged を vLLM の plugin で読めるか（段 2 の評価の前に確かめる）・lr / r / epoch の良し悪し

## スモークの結果（`runs/colab/spark_smoke_v1/`・10-24）

GPU: RTX PRO 6000 Blackwell Server Edition（95.0 GiB）・torch 2.11.0+cu130・transformers 4.57.1・peft 0.17.1。学習のセルの wall 130 s（rc 0）。一次データ: `smoke.json`・`train_log.jsonl`・`run.log`・`env.json`

| 関門 | 線 | 実測 | 判定 |
|---|---|---|---|
| 1. 本物の重みでの一致（最短 8,547 トークン・bf16） | 差 < 0.01 | eager ＋ HF の loss 0.44033 対 差し替え 0.44057 = **差 2.4e-4** | 通過（**実証は 8.5k まで**・それより先の位置は関門 2 の緩い傍証だけ = 即時監査） |
| 2. 自分の本の NLL | どれも < 1.5 | 79,420: **0.170**・72,956: **0.338**（1 歩の後）・8,547: **0.440**（2 歩の後・学習の前は 0.44057）| 通過（本は T 1.0・top_p 0.95・top_k 20 の切り詰めた分布から引いたので、低い NLL の一部はそれで説明がつく。線は大きく壊れたときだけ写る） |
| 3. 載る | 最長の 1 歩の山 ≤ 90% | 79,420 の 1 歩: allocated **56.6** / reserved **59.0** GiB（3 歩の通しの reserved の最大 59.41 = **62.5%**）・例外なし | 通過 |
| 4. LoRA が動く・merged の保存 | ノルムが動く・元の重み以外のファイル ＋ manifest | ノルム 33.94517 → 33.94858（3 歩・grad norm 0.035 / 0.055 / 0.144）・学習するパラメータ 32,449,536 = 36 層 × 6 モジュール × r16 の理論値と一致・merged 16 ファイル（tokenizer・template・*.py など 8 つを写した・save_merged の assert を通過） | 通過（**「exp110 の形」はファイルの集合の意味まで**: config.json / generation_config.json は save_pretrained の書き直しで、use_cache=False が入り、exp110 の FILE_SHA の照合は必ず外れる = 即時監査） |

記述:
- **SDPA の kernel**（Blackwell・head_dim 256）: full は **FLASH だけが通る**（EFFICIENT・cuDNN は "No available kernel"・MATH は通る）・sliding は **EFFICIENT だけ**（FLASH はマスク付きを受けない・cuDNN 不可）。本番の制限（full = flash / efficient・sliding = efficient）で両方 ok（`used:*`）= math に落ちていない
- **merge の保持率**（短い 2 本）: 0.744（8.5k: base 0.44057 → lora 0.43911 → merged 0.43948）・0.687（73.0k: 0.33784 → 0.33690 → 0.33720）。レビューの模擬（~0.55）より高い。分母は 1.5e-3 / 9.4e-4 で、学習の前に同じ経路で 2 回測った base の loss（関門 1 の差し替え側と、merge の検算用の base）がどちらも 0.4405650 で一致 = 評価の再現の揺れは 1e-7 未満で、分母はその床より 4 桁上（ただし bf16 の丸めの床は別で、これは測っていない）。**< 1 の原因は確かめていない**（bf16 の重みの丸めは候補の 1 つ・CPU の fp32 では ≈ 1 = merge の論理は合う・本物の重みでの fp32 merge の対照は無い）。exp033 の「adapter の効きは bf16 / FP8 で ~0.78」と同じ帯。段 2 の lr と歩数で ~1 に戻るかを本番の merge_check で見る（スモークでは関門にしない）
- **秒数**: 79,420 → 38.0 s・72,956 → 33.7 s・8,547 → 2.6 s。sec = a·L ＋ b·L²（a 0.281 ms・b 2.48e-9）で 3 点が合う → **1 epoch の見積もり: poolA 156 本 ~38 分・poolB 19 本 ~6 分**（RTX PRO 6000）。2 epoch の A ＋ B で ~1.5 h ＋ 読み込み・merge・保存（3 点に 2 パラメータ = 自由度 1・線形だけで置くと poolA 30〜47 分 → 段 2 の最初の数十歩で較正）
- メモリ: 8,547 の 1 歩は allocated 17.2 GiB。H100（~79.2 GiB）に移すと reserved 59.4 は 75%（**外挿**・H100 では kernel もメモリも測っていない。full の EFFICIENT は enable_gqa で通らないので、flash が通らない GPU では例外で止まる = 安全側）
- 守り: 同じ RUN_ID でもう一度回すと冒頭の assert で止まる（ユーザーが 2 回目を回して確かめた・run.log も追記されていない）。adapter と merged は Colab の /content に置いたままで、Drive には写していない（スモークでは不要・段 2 は Models に上げる）
- run.log の警告: kernel の試験で落ちた backend の理由（想定どおり）・TF の cudart の表示・`float(loss)` の requires_grad の警告（表示のための値で、勾配には効かない）

**この計器で写らなかったもの**（事前登録どおり）: 学習が h1 で効くか・merged を vLLM の plugin で起動できるか・lr / r / epoch の良し悪し

## 段 2 の見通し（決めていない）

- **段 2 の notebook に入れる（即時監査 10-24）**: ①長い位置の一致 = 79.4k の本の先頭 16〜24k を eager と差し替えで比べる（no_grad）か、位置帯ごと（< 8.5k / > 8.5k）の NLL を出す ②merged の config.json / generation_config.json を元と diff して Drive に写す（use_cache を戻す・exp110 の照合を derived 用に分ける = 2 回目のレビューの宿題と同じ箇所）③merge_check で fp32 merge か ‖W_merged − W_base − sBA‖ / ‖sBA‖ をモジュールごとに ④H100 に回すなら冒頭で probe と最長の 1 歩

- 学習を開ける条件は exp110 の LB（≥ 20・早くて 10-26）。段 2 の前に h1 の効果量を事前登録する（exp115 の即時監査: 下限は exp053 の検出力・2 本平均で ±2）
- 腕の候補: A = poolA（training 156 本）・B = A ＋ poolB（eval − h1 の 19 本）＋ exp115 の k1 の弱点の帯の本（走行中）・27B の本の蒸留（帯を覆う 29 / 21〜37 キー）
- 評価: merged を Kaggle Models に上げ、exp110 の kernel の重みを差し替える（同じ経路）／ h1 は Colab の exp106 の形（Spark の直答 × 2〜4 本）

## 実施前レビュー（`pre-run-reviewer`・10-24）

判定「投入可」・🔴 0・🟡 8・🟢 3。🟡 は全部直した（CPU テスト 14 ＋ 12 → 14 ＋ 15 passed）。差分の見直し（2 回目）も「投入可」・🔴 0。新しい 🟡 1 = manifest の revision は元の rev のままで、exp110 の check_model は学習済みと素の重みを区別しない → **段 2 で exp110 側に derived と adapter の識別子の照合を足し、Models の slug も分ける**（スモークには影響なし）。🟢: probe を本番の内側の塊の形（1,024 × 1,535）に・full の kernel を flash / efficient に絞った（cuDNN を外す）・保持率は分母が雑音の床を超えているかを先に見る・unassign は最後のセルだけ（手前のセルで落ちたら手で止める）

| 指摘 | 処置 |
|---|---|
| 🟡 SDPA がどの kernel に落ちたか残らない・cuda で math に落ちると full は 1 本目で OOM・sliding は ~27 GiB 増える | 直した → cuda では full = flash / efficient / cuDNN・sliding = efficient に限る（math に黙って落ちない）・sliding は k / v を塊の中で繰り返して GQA を渡さない・スモークの冒頭で backend ごとの試験を smoke.json に |
| 🟡 merge の検算に検出力が無い（3 歩の ΔW は bf16 の丸めで消える）・本番に検算が無い | 直した → 短い 2 本で base / lora / merged の loss と保持率を、スモークと本番の両方で記録。関門 4 から外して記述に |
| 🟡 subprocess の出力を Drive に残していない | 直した → run.log に 1 行ずつ |
| 🟡 runtime.unassign() が無い | 直した → 最後のセルを try/finally |
| 🟡 merged に tokenizer・template・*.py・manifest が無い = exp110 の kernel で止まる | 直した → save_merged（元の重み以外のファイル ＋ exp110_manifest.json）・CPU テストでファイルの集合を assert |
| 🟡 長さのばらつく本で allocator の断片化（スモークは最長が先で有利） | 直した → expandable_segments・メモリの山は reserved も |
| 🟡 from_pretrained の missing / unexpected を見ていない | 直した → assert（missing ⊆ {lm_head.weight}） |
| 🟡 採る本に finish = stop が無い | 直した（データは同じ 156 ＋ 19 本でバイト一致） |
| 🟢 本を等しく重み付け（短い本を強く学ぶ・トークン重みの対照なし）・学習の残差は fp32 / 推論は bf16・ログの追記 | 記録（段 2 の EN に書く）・ログは既にあれば止める |
| レビューが確かめられなかった: kernel の選択・実際のメモリと秒数（見積もり 58〜70 GiB = H100 の 90% すれすれ・RTX PRO 6000 なら余裕）・merged を vLLM で起動できるか・poolB に h1 が混ざるか | スモークで測る（kernel・メモリ・秒数）／ **h1 は池に 0 タスクと確かめた**／vLLM での起動は段 2 の評価の前 |

- GPU の選び方: レビューの見積もりで H100（80 GB）は 90% の線すれすれ → **RTX PRO 6000（96 GB）を先に**（Colab で取れなければ H100）

## 即時監査（agent・2026-10-24）

判定: 関門 1〜4 の通過は一次データと一致して維持・致命的 0・重大 2（長い位置の正しさ・merged の config）。

| 指摘 | 処置 |
|---|---|
| 関門 1 の一致は 8.5k だけ・80k の正しさは NLL < 1.5 の緩い傍証 | 受け入れ → 表に「実証は 8.5k まで」・段 2 に長い位置の一致を入れる |
| merged の config / generation_config は書き直し（use_cache=False が入る・exp110 の FILE_SHA が外れる）・Drive に無い | 受け入れ → 表を「ファイルの集合まで」に・段 2 で diff と写し |
| 保持率 < 1 を bf16 の丸めに帰すのは根拠不足 | 受け入れ → 「原因は未確認」に・段 2 で fp32 merge の対照 |
| H100 の 75% は外挿 | 受け入れ → 本文に外挿と書いた |
| 時間のモデルは自由度 1 | 受け入れ → 幅（30〜47 分）を併記・段 2 で較正 |
| NLL の 2・3 本目は更新の後・本は切り詰めた分布から | 受け入れ → 表に注記 |
| テスト数 12 → 15（README・results・handoff）・中央 36.3k → 36.1k | 受け入れ → 直した |
| 監査が確かめられなかった: CPU テストの再実行・merged の実ファイル・79k の eager 一致・vLLM での起動・H100 | 未検証のまま（段 2 の項目に入れた） |
