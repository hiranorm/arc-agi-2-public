# exp127 — exp068（LB 41.39）に exp126 の adapter（DeepSeek の本の SFT）を vLLM の LoRA で載せて提出する（L4×4・commit → Submit）【10-25 生成（`build_lora.py`）・CPU テスト all ok・事前登録 → 実施前レビュー「修正後に投入」（🔴 1・🟡 4 を直した / 記録）→ dataset `hiranorm/arc2-exp126-sft126-adapter` 作成（10-25 13:22 UTC）→ 10-25 15:21 UTC push（version 1）→ 16:5x COMPLETE → **commit v1: 関門 1〜5 すべて通過**（LoRA ＋ MTP 2 が variant 0 で併用できた・tok/s 364.6 は線 290 を大きく上回る・main の本で思考の上限に当たる率 0.65 → 0.33・トークン −10.6%）→ **10-26 00:03 UTC Submit（57646173・採点待ち）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp126](../exp126/README.md)（adapter sha 59b22adf0ecc・h1 の直答で平均 20.58 対 素 18.25・p 0.14 = 事前登録の k3 / k4 の帯・同じ LoRA の経路の sft53 との差 +0.75）・[exp068](../exp068/README.md)（土台・LB 41.39 / 41.67・3 本目 57619018 は採点待ち）・[exp033](../exp033/README.md)（公式 FP8 ＋ vLLM の LoRA は adapter を PEFT と同じ形で適用・自然な本での効きは ~0.78 残る）
> 方向: ユーザー（10-25）「分散するなら提出してみたら良くないか」→「exp127 作り始めて」
> 既存記録の grep（`grep -rln "enable-lora\|LoRA を Kaggle\|lora-modules" wiki/ <memory>/ experiments/*/README.md`）: exp033（Colab の FP8 ＋ LoRA の保持率）・exp034 / exp057 / exp126（Colab の評価で LoRA）・ideas 211 / 215（本番の起動設定での LoRA・MTP との併用は未検証）= **Kaggle の kernel で LoRA を載せるのは初めて**

## 目的と仮説

Colab の h1（33 タスク）は帰無の sd 2.05 で、+2.3 の効きを 2 本では読めない。**本番の経路（hidden・12h・L4×4・FP8 ＋ LoRA・MTP 2・事実のブロック・rescue・fill）に載せたときに LB が動くか**を提出で確かめる。Colab で測っていない因子が乗る: ①プロンプト（adapter は事実のブロック無しの直答で学習・exp068 は `labels_objects_v1` のブロック付き）②LoRA の配信の重さ（Colab で素より tok/s 0.87 倍）③MTP 2 の draft は adapter を学習していない（受理率が落ちうる）④FP8 ＋ TP4

## 設計（[build_lora.py](build_lora.py) → `notebooks/exp127_lora_sft126_l4.ipynb`・kernel `hiranorm/arc-agi2-exp127-lora-sft126-l4`）

- **土台は提出した exp068 の notebook のファイルそのもの**（Kaggle の version 1 と 15 セルとも一致を 10-25 に `kernels pull` で確かめた）。今の生成器で exp068 を作り直すと direct.py が後の版（v51〜v56）になる → 使わない
- 差分は 4 セル（テストで確かめた）:
  1. `game_submit_main.start_server`: `--served-model-name "q27b"` → `cfg.get("served_model_name", "q27b")`
  2. main: adapter を `/kaggle/input` から探す（1 つだけ・safetensors の sha1 と rft_meta の sha が 59b22adf0ecc・complete）→ **無い / 違うなら止める**（素へ黙って落ちると LB が素を測る）。`CFG["served_model_name"] = "q27b_base"`・4 つの server variant すべての extra の末尾に `--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules q27b=<adapter>` → **要求の model "q27b"（直答・rescue・fill・smoke）は全部 adapter を通る**（要求の側のコードは触らない）
  3. commit だけ: サーバが上がったら、いちばん短い test のプロンプト（事実のブロック込み）の**先頭 256 トークン**で ①prompt_logprobs の和を `q27b_base` → `q27b` → `q27b_base`（2 回目 = 雑音の床）②温度 0・32 トークンの生成を同じ 3 回（decode と MTP の経路も通る）→ `lora_preflight.json`（ids と位置ごとの logprob も残す = Colab の TP1 で後から照合できる）。3 つの測りは別々の try（1 つの失敗で他が消えない）
  4. metrics の poller に `vllm:lora_requests_info` の行（走っている adapter の名前）
- adapter の dataset: `hiranorm/arc2-exp126-sft126-adapter`（private・`adapter_config.json`・`adapter_model.safetensors` 415 MiB・`rft_meta.json`）
- CFG（締切・rescue・fill・事実のブロック・sampling・MTP 2・同時 21）・docker image・wheelhouse（vLLM 0.30.0）・model は exp068 と同じ
- CPU テスト [test_exp127.py](test_exp127.py): **all ok**（exp068 との差は 4 セルだけ・各セルの差は意図した置き換えだけ・全セル compile・metadata・偽の /kaggle/input で adapter の発見と 4 variant への引数・adapter が無い / 2 つ / sha 違いで止まる・偽の vLLM で preflight の lp_diff）

## 事前登録（2026-10-25・push の前）

### commit の関門（全部満たせば Submit）

1. サーバが **variant 0（MTP 2・同時 21）で LoRA 付きで上がる**・再起動 0・`direct_l4_log.json` の `lora.sha` = 59b22adf0ecc・`cfg.served_model_name` = q27b_base・`cfg.direct.images` = `labels_objects_v1`・tail / rescue が入る（exp068 の関門 1 と同じ）
2. **LoRA が効いている**: `lora_preflight.json` で |lp_diff|（adapter − 素）≥ max(10, 5 × |lp_floor|)（床 = 素 − 素・同時に走る batch の構成で FP8 の数値が揺れる分）、または生成が素と adapter で違い素と素で同じ・metrics の `lora_info` のラベルに q27b。prompt_logprobs が拒否されたら（prefix caching ＋ 投機で未確認）生成の比較だけで読む
3. smoke（短い / 長い）と rescue（exp068 の関門 2 と同じ）・本番の要求で error 0（関門 3）・`rescue.STATS["short_room"]` 0・error に 400 / context length が無い（LoRA のモデルのカードに max_model_len が無く、rescue の窓の検査が既定の 3072 に固定される = exp068 と分岐が変わる・実施前レビュー 🟡）
4. **速度**: running ≥ 16 の生成 tok/s の中央値 **≥ 290**（exp068 の commit 359.5 の 0.8 倍・Colab の LoRA の比 0.87 より少し緩い）・試行の単位の解析率 ≥ 0.70（**adapter が学習していない 52 タスクの試行で判定**: commit の rest88 のうち 36 タスクは adapter の学習の本に入っている = in-sample）
5. fill（exp068 の関門 5 と同じ）

関門 1 が variant 1 以降（MTP なし）で上がったら = **LoRA と MTP が vLLM 0.30 で併用できない** → 提出しない。MTP なしの速度で出すかは別に決める（exp068 の MTP 2 は速さの柱）

記録（関門にしない）: **commit の当たりは in-sample と分けて読む**（per_key を trained 36 / untrained 52 のタスクに分ける・exp068 の commit との当たりの差を効きとして読まない）・KV の容量（vLLM log の `GPU KV cache size` / `Available KV cache memory` を exp068 の 1.19M トークン・11.5 GiB と並べる）・MTP の受理率（`spec_decode_num_accepted_tokens_total / num_draft_tokens_total`・exp068 の commit と比べる）・1 試行のトークン・思考の上限に当たった率（exp068 の commit と同じキーで）・起動の秒・KV の最大・preempt

### LB の読み（基準 B は exp068 の 3 本目の結果で決まる: ≥ 39.5 なら 41.5・≤ 37.5 なら 3 本の平均と 10-20 以降の本の平均を併記・間なら 3 本の平均 ＝ exp068 の README の事前登録）

- **B は決まった（10-26）: exp068 の 3 本目 38.61 = 間 → B = 3 本の平均 40.56** → 採用 ≥ 44.56・害 ≤ 36.56
- **結果（10-27 回収・台帳 57646173）: LB 44.86**（public の自己最高・exp068 の最高 41.67 を +3.19）→ **B に +4.30 ≥ +4 = 事前登録どおり採用: adapter の経路を final の候補に**（SOFT: 単発・1 本の std ~2.7 で差の SD ~3.1 = ~1.4σ・線を 0.3 越えただけ）。同じ向きの証拠が 3 つ（Colab の h1 +2.33・p 0.14／commit の思考の上限 15 → 8 / 23／トークン −10.6%）= 単発の LB だけに頼った採用ではない。exp068 の 3 本の最小 38.61 との差 +6.25・最大 41.67 との差 +3.19
- **LB − B ≥ +4** → adapter の経路を final の候補に（学習を足した adapter に差し替えて伸ばす）
- **−4 < LB − B < +4** → 読まない（単発の分解能の下・SOFT）。Colab の +2.3 の × 0.78 ≒ +1.8 はこの帯の中 = **この帯が最もありそう**
- **LB − B ≤ −4** → 本番の経路で害（速さ・プロンプトのずれ・MTP の受理率）→ commit の記録で原因を分ける
- この計器に負けうる経路は写るか: 写る（遅くなって本数が減る・事実のブロックで崩れる・LoRA の起動失敗は LB の下向きに出る）。写らないもの: 単発で ±4 未満の効き・Colab の h1 との対応（プロンプトが違う）

## 実施前レビュー（`pre-run-reviewer`・10-25）

判定「修正後に投入」・🔴 1・🟡 4・🟢 3 → 🔴 と 🟡 2 を直した（テスト all ok）・🟡 2 は関門と記録に反映

| 指摘 | 処置 |
|---|---|
| 🔴 preflight がいちばん短いプロンプト全体（~1.5〜3k トークン）に prompt_logprobs を取る → 各 rank で全語彙の logits の一時確保 ~3 GB が vLLM の profile の外（exp068 の commit で空き 1.76 GiB）→ OOM で EngineCore が死に、restart で variant 1（MTP なし）に移ると関門 1 が「LoRA と MTP は併用できない」と誤って帰属する | 直した → 先頭 256 トークンに切る・温度 0・32 トークンの生成の比較を足す（decode と MTP の経路）・3 つの測りを別々の try に |
| 🟡 対照が無い（同じモデルでも batch の構成で FP8 の数値が揺れる → lp_diff ≠ 0 は十分条件でない） | 直した → 素を 2 回目にも取って床を同じ JSON に・関門 2 を床の 5 倍で読む |
| 🟡 TP4 で LoRA の分割を誤ると「変わるが間違う」も関門 2 を通る（Colab の実例は TP1） | 直した → ids と位置ごとの logprob を残す（後で Colab の TP1 で同じ ids を流して照合できる） |
| 🟡 commit の rest88 のうち 36 タスクは adapter の学習に入っている（in-sample） | 関門 4 の解析率は untrained の 52 タスクで判定・当たりは分けて読む（記録） |
| 🟡 LoRA のカードに max_model_len が無い → rescue の窓の検査が 3072 固定（窓の算術上は 400 にならない見込み） | 関門 3 に short_room 0・400 なしを足した |
| 🟢 rerun で adapter の照合に失敗すると submission.json が書かれない（意図どおり）・dataset の処理が終わってから push | 手順に入れる |
| 🟢 LoRA の buffer の分 KV が減る | 記録に入れた |
| 🟢 lora_info は最後の行で上書き・値はタイムスタンプ | ラベルで読む |
| 確かめられなかった: LoRA と MTP の併用・prefix caching ＋ 投機での prompt_logprobs・TP4 の分割の正しさ・LoRA の tok/s と受理率 | commit で測る（関門 1・2・4 と記録） |

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| commit v1 | 上の設計（exp068 の commit と同じ締切: 新規停止 0.8h・見捨て 1.5h） | 10-25 13:23 UTC に push → GPU の同時 2 本の上限で拒否 → 15:21 UTC に push（version 1・ユーザー「進めて良い」「Kaggle GPU 一つ空いた」）→ 結果は `runs/commit_v1/` |

## commit の結果（2026-10-25・`runs/commit_v1/`・L4×4・variant 0 = MTP 2 ＋ LoRA・同時 21・壁時計 ~1.5h）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. variant 0 で LoRA 付き・再起動 0・log | variant 0・**起動 550 s**（exp068 450 s）・launches 1・restarts 0・`lora.sha` 59b22adf0ecc（`/kaggle/input/arc2-exp126-sft126-adapter`）・`cfg.served_model_name` q27b_base・`cfg.direct.images` labels_objects_v1・`tail.disabled` None | 通過 |
| 2. LoRA が効いている | `lora_preflight.json`（いちばん短い test 00576224・先頭 256 / 1,342 トークン）: lp の和 素 −984.95 → adapter −880.49 → 素 −984.95 = **lp_diff +104.5・床 0.0**（≥ max(10, 5 × 床)）・温度 0 の生成も素 = 素・素 ≠ adapter・metrics の `lora_info` に `running_lora_adapters="q27b"` | 通過 |
| 3. smoke・rescue・error | smoke 短い 7c66cb00#0（prefix 19,891 → stop・解析 ✓）・長い d59b0160#0（48,309 → stop・解析 ✓）・本番の発火 2 本（f560132c#0・3a25b0d8#1）とも `prefix − prompt − 思考` = **8**・rescue の error 0・**short_room 0**・`stats.errors` 0・vLLM のログのエラー行は既知の 2 種だけ（wrapt の sitecustomize ×7・NVIDIA artifactory の警告 ×1）・400 / context length なし | 通過 |
| 4. 速度・解析率 | running ≥ 16 の生成 tok/s の中央値 **364.6**（線 290・exp068 の commit を同じ式で 358.6）・解析率 **untrained 20 / 20**（全体 32 / 32） | 通過 |
| 5. fill | 新規停止の後に **8 本**投げ 8 本とも見捨ての前に終わり・cap 17,232〜31,938 < 65,536・思考の予算 = cap − 4,096（2 段とも）・fill の errors 0・2 ターン目 0 | 通過 |

- **判定: 関門 1〜5 すべて通過 → Submit の候補**（`--set <id> kernel=arc-agi2-exp127-lora-sft126-l4 baseline_id=57376106`）。submission.json は exp068 の commit とバイト一致（commit は fallback）
- **LoRA と MTP 2 は vLLM 0.30（TP4・FP8・prefix caching）で併用できた**: 受理率 0.683（exp068 0.668）・関門の tok/s は線を大きく上回る。ただし「LoRA の配信は重くない」とは言わない（日をまたいだ commit 1 対・gen_busy_median では 382.8 → 367.5 = −4%・思考が短く文脈が軽い分の交絡・同じ日の素の対照なし）。併用の**正しさ**（TP4 での LoRA の分割・MTP の draft 側）は未検証（preflight の ids を Colab の TP1 で照合する余地）

記録（関門にしない・1 本の commit・効果は読まない）:

| | exp068 commit v1 | exp127 commit v1 |
|---|---|---|
| 終わったキー（main / fill） | 25（23 / 2） | 32（24 / 8） |
| 1 試行のトークン（main だけ） | 55,883 | **50,010（−10.5%）** |
| 思考の上限に当たった率（main だけ・予算 61,439） | 15 / 23 = 0.65 | **8 / 24 = 0.33** |
| 同じ 23 の main キー: 上限 / トークン | 15 / 1,285,318 | **8 / 1,148,508（−10.6%・17 / 23 で減る・上限の食い違い 7 対 0・p ≈ 0.016）** |
| 当たり（全体） | 7 / 25 | 6 / 32 |
| 当たり（adapter が学習した 36 タスク / 学習していない 52 タスクのキー） | 6 / 11・1 / 14 | 3 / 12・3 / 20 |
| 同じ 25 キー | 当たり 7・上限 15・トークン 1,318,750 | 当たり 5・上限 8・トークン 1,210,319 |
| KV の容量 | 1,194,372 トークン | 1,097,313（−8%・LoRA の buffer と推定・内訳は分けていない） |
| preempt（vllm:num_preemptions_total）・kv_max・stall_frac | 68・100.0・0.026 | 1・99.3・0.015 |
| MTP の受理率 | 0.668 | 0.683 |

- 同じ 25 キーで exp068 だけ当てた 4（b5ca7ac4#0・d35bdbdc#1・d35bdbdc#2・f931b4a8#0 = 4 つとも**学習したタスク**）・exp127 だけ当てた 2（88bcf3b4#1・d59b0160#0）。1 キー 1 本のサンプリングの揺れの範囲（exp058 と exp068 の commit の同じ 23 キーで食い違い 3）だが、**学習したタスクで事実ありのプロンプトだと外す**向きは記録しておく（事実なしで学んだ本の写しが事実ありで効かない／崩れる経路の候補 → LB と exp128 で見る）。学習したタスクでの食い違いは 4 対 1（p ≈ 0.375）・外した 4 本のうち 2 本は思考が短くなっている（53,482 → 51,596・49,770 → 33,356）=「事実ありで崩れる」と「早く止まる」は分けられない
- **思考が短くなる・上限に当たる率が下がる**は Colab の h1（上限 28 → 20 / 92・トークン −11%）と同じ向き・同じ大きさで、本番のプロンプト（事実あり）でも出た（同じ 23 の main キーで上限 15 → 8）。経路は両側: 12h の本数が増える得と、早く止まって長い思考の当たりを失う損（guardrails の exp034「短い正解だけの RFT は本番の上限で負ける」）。同じ 23 キーの当たりは 7 → 5 で、本数の得が当たりに移る証拠はまだ無い → LB で見る
- 表の初版（10-25）は fill 込みの平均で「トークン −18%・上限 0.60 → 0.25・キー 25 → 32」と書いた → 即時監査で main だけの値に訂正（fill の本数 2 対 8 と cap の違いが混ざっていた・think_cut_rate は分母に fill を入れ分子に入れない定義）

## 即時監査（agent・2026-10-25・commit v1）

| 指摘 | 処置 |
|---|---|
| 関門 1〜5 の通過・Submit の候補・submission.json のバイト一致は一次データで再現 | 維持 |
| **記録の主要 3 行（トークン −18%・上限 0.60 → 0.25・キー 25 → 32）は fill の本数の差（2 対 8・cap も違う）を混ぜている**・think_cut_rate は分母に fill を入れ分子に入れない | 受け入れ → main だけの値（−10.5% / 同じ 23 キーで −10.6%・0.65 → 0.33・main 23 → 24）に直した・表題・results も |
| 「速さも落ちない」は日をまたいだ 1 対・gen_busy_median では −4%・文脈長の交絡 | 受け入れ → 「関門の線は大きく上回る・LoRA の重さは分けていない」に弱めた |
| 関門 2 は「adapter が出力を変える」の証明で TP4 の適用の正しさではない・床がビットで 0 なのは prefix cache か batch 不変か不明 | 受け入れ → 本文に未検証と明記（TP1 の照合は余地として残す） |
| 「学習したタスクで事実ありだと外す」は 4 対 1（p ≈ 0.375）・短く止まった交絡 | 受け入れ → 本文に追記 |
| 「12h の本数が増える経路」は片側だけ（早く止まる損 = exp034 の SOFT） | 受け入れ → 両側を書いた |
| preempt 68 → 1 が未記載 | 受け入れ → 表に足した |
