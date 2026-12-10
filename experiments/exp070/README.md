# exp070 — L4×4 の 1 本で ①27B の gpu-memory-utilization 0.92 / 0.95 / 0.98 ②Flash-Next（Intel W4A16）に PLE の patch を当てて起動・速度・rand30 の直答【10-17 v1 COMPLETE: **A = 0.95 は起動時の CUDA graph の取り込みで OOM → 0.92（現行）のまま** / **B = patch で組み立ては通り、試した 3 組のうち窓 65,536・eager だけが起動・生成 ~12 tok/s（1 本 ~6 tok/s・同時 2）→ V ≈ 0.05〜0.09 → L4×4 では 27B のまま（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp010](../exp010/README.md)（Flash-Next は PLE × INCConfig で組み立ての前に落ちた・27B の FP8 KV）・[ideas](../../wiki/experiments/ideas.md) の「Flash-Next を L4×4 で起動させ直す」（10-16 のソースの読み）と「vLLM の起動設定を L4×4 で詰める」・[AN018](../../wiki/analysis/AN018-2026-10-15-rerun-schedule-idle.md)（本番は KV が律速の時間がある・本数が律速）・[exp069](../exp069/README.md)（同じ rand30 で 27B の一様の k = 4）

## 背景と目的

- ユーザー決定（10-16）: 土曜 10-17 のクォータのリセット後に、L4×4 の 1 本で Flash-Next の起動と vLLM の設定を。10-17 に範囲を「両方で組む」と決定（見送った案は ideas の見送った選択肢 10-17）
- **27B の util**: 本番（util 0.92）の KV は 1 枚 11.5 GiB・1,157,090 トークンで、使用率が 99.9% に張り付く時間がある（ideas の 10-16 の実測）。util を上げると KV が増える（計算の見込み: 0.95 で ~+6%・0.98 で ~+12%）。**危険は util の外のメモリ**（CUDA graph・NCCL・活性化の山）で、OOM なら本番の 12h を失う → 起動と負荷で落ちないかを先に L4 で確かめる。スループットへの効きは 15 分の窓では KV 律速の局面に届かない（exp010）ので、ここでは測らず、**KV 容量を AN018 の模擬に入れて CPU で出す**
- **Flash-Next**: exp010 は `Qwen4Exp PLE embedding does not support quantization config INCConfig` で落ちた。10-16 のソースの読みで、分岐は量子化 config の型の許可リストで、ModelOpt 系は PLE を量子化なしの方式（素の embedding）に落とす → 「INCConfig → 量子化なし」の 1 分岐で ARC3（NVFP4）と同じ経路に乗る見込み。10-17 に確かめたこと（CPU）: ①Intel の checkpoint の PLE は BF16（`extra_config` の `.*ple.*` が bits 16）②Kaggle 版（dfranzen）は PLE を `model-ple-*` 22 本に分け直しているが、テンソル名は `…ple.ple_embedding.ngram_embedding.shard_N.weight` で、vLLM の `load_weights` は shard を形式に依らず `weight_loader` で読む ③量子化なしの方式は params_dtype（BF16）の param を作る → 形式は合う。**次の壁（Triton の起動・KV・速度・INT4 の精度）は未知**

## 設計（`build_exp070.py` → `notebooks/exp070_util_fnext_l4.ipynb`・kernel `hiranorm/arc-agi2-exp070-util-fnext-l4`・commit だけ）

- 本番の部品（synth / runner / submit_main / game / game_submit_main / direct / direct_submit_main・metrics の poller）は **exp068 の生成済み notebook のセルをそのまま写す**（テストで一致を確認）。CFG の `prod` も exp068 の main のセルから取る。image・wheelhouse（vLLM 0.30.0）・L4 は exp068 と同じ
- **段 A（27B・T0 + 1.4h まで）**: 本番の variant 0（FP8 KV・MTP 2・同時 21・`--chat-template-content-format openai`）を窓 131,072（本番の上限）で、`gpu_util` だけを 0.92 → 0.95 → 0.98 と変えて起動し直す（`gsm.start_server` をそのまま）
  - 記録: 起動の可否・起動の秒・KV のトークン・窓での同時本数・KV に回ったメモリ（GiB）・OOM の文字列・GPU / ホストのメモリ
  - 負荷: 本番のプロンプト（lbl ＋ 事実）で**文字数の長い順の 63 キー**を同時 21 本で 6 分（思考 3,072 / 1 要求 4,096 で返す → 長い prefill の山が繰り返し来る・止めた後の待ちは 300 秒まで）。起動の前に GPU の used < 200 MiB まで待つ。10 秒ごとに GPU のメモリの山・KV の使用率・`/health`。落ちたら（OOM・死）それより高い util は試さない
- **段 B（Flash-Next・T0 + 3.0h まで・走っている分は 15 分まで待つ）**: install した vLLM の `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` の `from_quant_config` の Fp8Config の判定の前に `if type(quant_config).__name__ == "INCConfig": return Qwen4ExpPLEUnquantizedEmbeddingMethod()` を足す（1 か所を確認・2 回目は何もしない・`__pycache__` を消す）
  - 起動: exp010 と同じ形（TP4 + EP4・`VLLM_PLE_CPU_OFFLOAD=1`・BF16 KV・prefix caching）で variant を順に: ①FULL_DECODE_ONLY・util 0.93 ②eager・util 0.95 ③eager・窓 65,536。窓は rand30 の本番の窓（**106,496**）。1 variant の起動待ちは 40 分まで
  - 起動したら: 短い確かめ 1 本（思考 2,048・prompt_tokens と template の先頭を記録）。**通信エラー・生成 0・prompt_tokens < 0.1 × 文字数（list の content が template で落ちた）なら生成に進まず終える** → **rand30（exp069 と同じ無作為 30 タスク・46 キー）を本番の直答の設定**（xhigh・思考 61,440・1 要求 65,536・lbl ＋ 事実・解析のやり直し 2）で周 k = 0, 1, 2, 3 と締切まで。同時本数 = 窓での同時本数 × 1.6（2〜16）
  - 停滞の監視: 生成トークンが 10 分ごとに 2 回続けて増えなければサーバを止める（exp010 と同じ）
  - 本番との差: rescue・tail は入れない（exp069 の Colab と同じ条件）
  - 記録: 試行の行（正誤・解析・トークン・その要求の思考の予算）・走っている / 見捨てた試行の (key, k, 開始)・生成 tok/s（/metrics）・1 時間あたりの試行数・30 秒ごとの metrics の系列
- CPU テスト: `python3 experiments/exp070/test_exp070.py` → **25 passed / 0 failed**（セルの一致・未定義の名前・PLE の patch を vLLM 0.30.0 の実物に当てる（位置・compile・冪等）・偽の `vllm serve` で段 A（0.98 の OOM で止まる・util ごとに別のログ）と段 B（FULL_DECODE_ONLY の打ち切り → eager・rand30 の行と集計））
  - テストで見つけて直した: 段 A で `SERVER` を消すと起動回数の通し番号も消え、**3 回の vLLM のログが同じ名前に上書きされる**
- 費用: wall ~3.2h（段 A ~40 分・段 B の起動は未知）→ **クォータ ~6.5h**（L4×4 は 2 倍速）。今週は exp068 で ~3h 使った

## 事前登録（2026-10-17・push の前）

> 既存記録の grep（`grep -rln -i "gpu-memory-utilization\|PLE.*INCConfig\|util 0.9[58]" wiki/ <memory>/`）: handoff・ideas（10-16 の 2 件）・flash-next-on-4xl4・results・history。util を 0.92 から動かした L4 の記録は無い

**段 A（27B の util）**
- **採る条件**（util ごと）: 起動する ∧ 負荷の後も `/health` が生きている ∧ OOM の文字列なし ∧ 通信エラー 0 ∧ KV のトークンが 0.92 の +4% 以上。通った最も高い util を**本番の候補**にする
- 候補の効きは CPU で: AN018 の模擬（または同じ作りの式）の KV 容量だけを差し替えて、12h の完了キー数と点の差を出す。**提出に入れるのは、その util で回した commit（関門つき）を通した版だけ**（検証した状態そのものを出す）
- この計器に負けうる経路は写るか: 起動と 6 分の負荷の OOM は写る。**写らないもの**: hidden の最長プロンプト（public eval より長ければ活性化の山が上）・**1 本の長い文脈**（負荷は 1 本 ≲ 37k 文字 ＋ 4k・本番は ~106k まで伸びる → 文脈長に比例する実行時の確保は写らない）・KV 使用率は 21 本で ~半分まで（本番は 100% に張り付く）・12h の断片化・長い生成の後半の preemption→ 候補を本番に入れる commit で KV のピークと preemption を見る

**段 B（Flash-Next）**
- 可否: patch が当たったか・どの variant で起動したか（落ちたら落ちた段とログ）。**起動しない → 「vLLM 0.30.0 × Intel W4A16 × patch では L4×4 に載らない」（SOFT・落ちた所を残す）**
- 起動したら（主）: 1 試行あたりの正解の率 p_fn（rand30）。**周 0 も揃わない公算が大きい**（46 キー × ~50k トークン）ので、締切までに終わった行だけの p は短い（易しい）試行に偏る → **見捨てた / 走っていた試行を外れとした下限 p_lo と当たりとした上限 p_hi の区間で読み、V も両端で出す。判定（≥ 1.5 / ≤ 0.7）は両端が同じ側にあるときだけ**（間にまたがれば判定不能）。27B の側も exp069 の同じキーでと 1 時間あたりの試行数 S_fn を、27B の p_27（exp069 の同じ 30 タスクの pass@1）と S_27（本番の L4 の実測 = AN018・exp068 の commit の生成 tok/s ÷ 1 本のトークン）と比べる。**価値の比 V = (p_fn × S_fn) / (p_27 × S_27)**
  - **V ≥ 1.5 → Flash-Next を本番の土台の候補にする**設計（v2: 12h の運用点・プロンプト・rescue との組み合わせ）に進む
  - **V ≤ 0.7 → L4×4 では 27B のまま**（SOFT・この版の重み・この vLLM・この設定で）
  - 間 → 判定不能（試行を増やす追試か、速度の設定を先に）
  - 分解能: 3h の生成で試行は ~数十本の見込み → p_fn の SE は ~0.05〜0.07。p の比が 1.5 倍を超えるか割るかの大きい効果だけを拾う線。V は速度で大きく動くので、S の比が先に読める
- 副: 思考が reasoning に分かれるか・`reasoning_effort` の段（extras_idx）・思考の上限に当たる率・解析の率・1 本のトークン（exp008 の Flash-Next の medium 24k は 1 本 9.7k）
- 予想: patch で組み立ては通る（70%）。次に落ちるなら重みの読み込み（名前の対応）か KV（窓 106k で 1 本も入らない）。起動すれば S_fn は 27B の 1/3〜1 倍（KV が 1 枚 2〜3 GiB で同時本数が縛られる）

## 実施前レビュー（pre-run-reviewer・2026-10-17）

- 判定「修正後に投入」・🔴 0・🟡 7・🟢 4 → 🟡 は全部直し、テストは 25 passed
- 🟡 → 直した: ①短い確かめの結果で分岐せず・停滞の監視が無い（生成が進まないと最大 ~2h 空回り）→ 確かめの関門と停滞の監視 ②事前登録の「揃った周の p」は出ない公算・締切までの行だけの p は短い本に偏る → 下限・上限の区間で読む（事前登録を直した）・開始の記録 ③思考の上限の判定が 61,440 固定（窓 65,536 の variant では常に 0）→ その要求の予算で ④Flash-Next の template が list の content を落としても黙って進む → prompt_tokens の関門と template の先頭を記録 ⑤Flash-Next の起動に LIBRARY_PATH（libcuda のリンク）が無い → 足した ⑥段 A の待ちが長いと 0.98 が時間切れ → 待ちを 300 秒で打ち切り・a_end 1.4h ⑦段 A の記録が段の終わりまで REPORT に入らない → 先に入れた
- 🟡 → EN に書いた: 負荷の範囲（1 本の長い文脈・KV 100% は写らない）。合成の長いプロンプトを混ぜる案は採らなかった（本番の候補に入れる前の commit で KV のピークと長い文脈を見る）
- 🟢 → 直した: 起動前の GPU の残り・/health を 2 回・dsm.TRIES の書き出し・窓の中の試行数
- 確かめられなかった点（未検証）: patch の後に INC の経路が先へ進むか・PLE の pinned メモリが ETP で分割されるか（されなければホスト 95 GiB × 4 で cgroup 173 GiB を超える）・template が list の content を扱うか・`reasoning_effort` と予算が効くか・wheelhouse の vLLM のファイルが fixture と一致するか（違えば patch は「印が 0 箇所」で段 B を飛ばすだけ）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp070-util-fnext-l4` v1 | 上の設計 | 10-17 03:57 UTC push（ユーザー確認済み）→ 04:09〜07:24 UTC に実行・COMPLETE（wall ~3.3h ≈ クォータ ~6.6h）・出力 `runs/v1/` |

## 結果（v1・2026-10-17）

一次データ: `runs/v1/exp070.json`（events・段 A の記録・段 B の集計）・`vllm_0_1.log`（0.92）・`vllm_0_2.log`（0.95）・`vllm_fnext_{0,1,2}.log`・`fnext_rand30/{rows,tries,started_open}.json`・`metrics_series.json`・kernel log

### 段 A（27B の util）

| util | 起動 | KV のトークン（窓 131,072 での同時本数） | 負荷（**実際は最長 21 キー × 1 波**・同時 21・~8 分 —— 下の注） | 判定 |
|---|---|---|---|---|
| 0.92（現行） | 450 s | 1,235,423（9.43） | 21 / 21 が 200・transport 0・`/health` 生存・KV 使用率の山 0.55・GPU の山 21,869 MiB | 通過（現行の確認） |
| 0.95 | **失敗**（150 s） | （profile の時点で 1,324,663 = +7.2%・10.11 と出たが、その後に落ちた） | — | **OOM**: `compile_or_warm_up_model` の CUDA graph の取り込み（`capture_end`）で `CUDA error: out of memory` |
| 0.98 | 試さず（事前登録どおり 0.95 で落ちたので打ち切り） | — | — | — |

- **読み（事前登録）: 通った最も高い util は 0.92 = 現行 → 本番の候補なし。util を上げる手は「0.95 では起動しない」（SOFT・vLLM 0.30.0・本番の variant 0（MTP 2・同時 21・FP8 KV）・窓 131,072 で）**
- 0.93 / 0.94 は測っていない（KV の上乗せは最大でも +7% 未満）。**OOM の機序は特定していない**（即時監査で訂正: 0.92 のログでは graph の見積もり 0.86 GiB に対し実際の取り込みは 0.09 GiB で、「見積もりが足りない」とは逆向き。0.95 で残る物理的な余白 ~1.1 GiB から CUDA の context・NCCL を引くと尽きた可能性もある・n = 1）。打ち手は 0.93 / 0.94・`--kv-cache-memory` の明示（~12.0 GiB ≈ +4%）・graph のサイズで、どれも起動と負荷つきの commit で確かめる必要がある
- **負荷の範囲（即時監査）**: 送ったのは 21 本だけ（63 キーを繰り返す設計のつもりが 1 波で、20 本は思考 3,072 で length）・長い prefill の山は 1 回。GPU の山 21,869 MiB は idle の 21,865 とほぼ同じ（事前確保なので活性化の山はこの計器に写らない）

### 段 B（Flash-Next）

| variant | 結果 | 原因（ログ） |
|---|---|---|
| ① FULL_DECODE_ONLY・util 0.93・窓 106,496 | 失敗（858 s） | `ValueError: … 1.38 GiB KV cache is needed, … available KV cache memory (0.59 GiB)` |
| ② eager・util 0.95・窓 106,496 | 失敗（546 s） | 同じ（使える KV 1.26 GiB < 1.38 GiB） |
| ③ eager・util 0.95・窓 65,536 | **起動**（585 s）。**graph × 0.95 × 65k は試していない**（計算上は KV ~1.13 GiB > 必要 ~0.85 GiB で起動する見込み） | 重み 18.62 GiB / GPU・KV 1.27 GiB = **93,723 トークン（65,536 で同時 1.43 本）** |

- **patch は効いた**: PLE は `Qwen4ExpPLEUnquantizedEmbeddingMethod`・BF16 で組み立てられ、exp010 の `INCConfig` の例外は出ない。重み 168.75 GiB の読み込みは 422 s。**次の壁は KV**（重みが 1 枚 18.6 GiB を取り、L4 の 22 GiB に KV がほぼ残らない）
- 短い確かめ: prompt_tokens 4,286 / 6,138 文字（template は list の content を読む）・思考は reasoning に分かれる（2,047 で予算の強制）・`extras_idx` 0（`reasoning_effort` を受け付ける）→ 関門は通過
- **生成**: 同時 2 本（1.43 × 1.6 → 2）で **生成 ~12 tok/s（1 本 ~6 tok/s）**（vLLM のログの 3 分 20 秒ごとの値が 05:13〜 一貫して 12.0〜12.2）。2.2h で終わった試行は **2 本だけ**（4c3d4a41 の 2 キー・k 0・どちらも正解・41.9k と 46.9k トークン・1 本 6,938 s / 7,784 s）。3 本目（13e47133）は見捨て
- p_fn = 2 / 2 → 区間 **p_lo 0.667・p_hi 1.0**（見捨ての 1 本を外れ / 当たり）。S_fn = **0.91 本 / h**（窓の中 0.51）
- 27B の側: S_27 ≈ 本番の生成 408.7 tok/s（exp068 の commit の ≤ 2,000 s の序盤 = 楽観側。本番は停止区間 18〜24%）÷ 1 本 53〜55k（AN018 の材料 53.3k・exp069 の rand30 55.1k）≈ **27〜28 本 / h**。p_27 = **exp069 の確定値（30 タスク）pass@1 0.408**（タスク平均・キーの重みつきは 0.375）。~~途中集計の 0.325~~ は exp069 自身が判定に使わないとした値だった（即時監査で訂正）
- **V = (p_fn × S_fn) / (p_27 × S_27)**: 上端 = 1.0 × 0.91 / (0.408 × 27〜28) ≈ **0.08**・下端 ≈ **0.05**（p_27 0.375 なら 0.09）。**両端とも ≤ 0.7 → 事前登録の「L4×4 では 27B のまま」**（V ≥ 0.7 には p_27 ≤ 0.05 が要る）。p_lo / p_hi は始まった 3 本だけの区間で rand30 の p_fn の区間ではないが、**p_fn = 1 と置いても判定は変わらない**
- **読み: Flash-Next（Intel W4A16・vLLM 0.30.0 ＋ PLE の patch）は L4×4 で起動はするが、KV が 9.4 万トークンしか取れず同時 ~2 本・eager で 1 本 ~6 tok/s → 27B の ~1/30 の本数（SOFT・この重み・この vLLM・この設定で）**。正解の 2 本は易しいタスク（exp069 の 27B で pass@1 0.625）で、p の比較には使えない
  - 遅さの内訳は分けていない（eager・PLE の CPU offload（`EngramConfig(cpu_offload=True)`）・EP4 の通信のどれか）。**総量は同時本数（KV）が縛っている**: 1 → 2 本で 6 → 12 tok/s とほぼ線形・2 本で KV 使用率 97%・preemption 0
  - ~~KV の天井は速度の設定では動かない・1 本が 27B の ~20 倍~~（即時監査で訂正）: V = 0.7 に要る総量は p_fn = p_27 で ~230〜240 tok/s（**今の ~20 倍**・1 本あたり ~120 tok/s = 27B の 1 本 ~19.5 の ~6 倍）、p_fn = 1 でも ~75〜99 tok/s（今の ~8 倍）。KV は動かせる余地がある: このリグは **BF16 KV**（`--kv-cache-dtype auto`）で FP8 KV なら ~×2・vLLM は `--kv-cache-memory` 1.88 GiB を提案（今 1.27）・graph（×~2 の見込み）。**全部当てた試算でも p_fn = 1 のまま V ≈ 0.25〜0.5**（同時 ~6 本・線形が続く・graph ×2 を仮定）→ 判定は残る
  - **再開条件**: 1 枚あたりの重みが ~12 GiB 以下になる版、または「FP8 KV × `--kv-cache-memory` × graph」で 1 本 tok/s と同時本数が上の試算を大きく超えると示されたとき（起動 ＋ 15 分の測定で足りる）
- **記録の漏れ（即時監査）**: ①窓 65,536 のため、要求は思考 54,8xx / 1 要求 58,9xx で走った（事前登録の 61,440 / 65,536 と違う。S_fn は上振れの向き）②起動後のホストのメモリが cgroup_used 172.34 / 上限 173.0 GiB に張り付いていた（page cache の割合は不明・実施前レビューの未検証点「PLE の pinned × 4 が cgroup を超えるか」への答えに近い）③短い確かめでは予算で思考を切った後も content 側で推論を続けて答えを出していない（本 run の 2 本は予算に当たらず影響なし・予算に当たる試行は丸ごと外れになる経路）④予想（S_fn は 27B の 1/3〜1 倍）は ~1/30 で 10 倍外れた —— KV の残り（重み 18.6 GiB / 枚）を見積もっていなかった

## 即時監査（agent・2026-10-17）

| 指摘 | 処置 |
|---|---|
| 「eager でだけ起動」は言えない（graph × 0.95 × 65k は未試行・計算上は起動する） | 受け入れ → 表題・表・results の行を「試した 3 組のうち」に |
| 「KV の天井は動かない」「27B の ~20 倍」は誤り（BF16 KV・kv-cache-memory・graph の軸が未試行・比べる相手の取り違え） | 受け入れ → 本文を直し、再開条件に足した。試算でも V ≲ 0.5 で判定は残る |
| p_27 = 0.325 は判定に使わないとした途中集計 | 受け入れ → 確定値 0.408 で V を再計算（0.05〜0.09） |
| OOM の機序（見積もり不足）はログと逆 | 受け入れ → 「特定していない」に |
| S_27 は序盤の楽観値 | 受け入れ → 併記（判定に効かない） |
| 負荷は 21 本 × 1 波（見出しと違う） | 受け入れ → 見出しと注を直した |
| 要求の予算の差・cgroup の張り付き・予算後の content・予想の外れが未記載 | 受け入れ → 記録の漏れとして本文に |
| p_lo / p_hi は始まった 3 本だけ | 受け入れ → 本文に注記（p_fn = 1 でも判定は変わらない） |
| ideas の背景の 0.92 の KV（1,157,090）と本 run（1,235,423）の差 | 保留 → 窓（106k / 131k）の差と思われる・ideas の行に本 run の値を足した |
