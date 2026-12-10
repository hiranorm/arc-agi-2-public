# 小型モデルを学習し直す案・続編：Colab H100 / G4 と DGX Spark で何が回せるか（ARC Prize 2026 ARC-AGI-2）

> 関連: [small-model-candidates-2026-10](small-model-candidates-2026-10.md)（前回・2026-10-01）· [research](../index.md) · [arc-prize-2025-solutions](arc-prize-2025-solutions.md) · [AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md) · [ST001](../../strategy/ST001-2026-10-02.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-04

表記ルール: **[事実]** = 一次情報の記載、または自分で取得・計測した値（URL と取得日／投稿日つき）。**[解釈]** = 事実からの推論。**[未検証]** = 確認できていない、または伝聞。
特記がない限り、URL の取得日はすべて 2026-10-04。

**前提（ユーザー申告・2026-10-04）**: 学習の主力は **Colab Pro+ の単体 GPU**（H100 80GB ≈ 9 units/h、G4 = RTX PRO 6000 Blackwell 96GB ≈ 8.9 units/h）。この線に使えるのは **200〜400 units ≈ 20〜45 GPU 時間**で、他の実験と共用する。session は約 24h で切れることがあるので、checkpoint と resume が必須。DGX Spark（GB10・128GB）は 1 台あるが、連続して長く使えるとは限らないので**副**として扱う。

---

## 0. TL;DR（結論）

- **[解釈] 新しい base（Qwen3.5-4B/9B、Gemma 4 E4B、Granite 4.2 8B）で NVARC 規模の SFT をやり直す案は、Colab 20〜45 H100 時間では成立しない。** NVARC の SFT は約 115 億 token。単体 H100 で 4B を full SFT すると約 8.5〜12k tok/s なので、266〜376 H100 時間かかる。予算で回せるのは全体の 5〜15%（4B）、8B 級なら 3〜6% にとどまる。前回の結論（Kaggle quota では無理）が、Colab に替えても変わらない。
- **[解釈] 8B 級は推論側でも成立しない。** Kaggle の 4×L4・12h・240 タスクで、TTT と DFS の時間はおよそ 1.7〜2.5 倍になる。L4 24GB に NVARC の TTT 設定（LoRA r=256、gradient checkpointing なし）が載らないので、checkpointing を戻す分さらに遅くなる。NVARC 4B 単体ですでに予算の約 104% を使っているため、8B にすると 1 タスクあたりの計算を 40〜55% まで削る必要がある。そこまで削っても 8B が勝つという証拠はない（§3.2）。しかも [ST001](../../strategy/ST001-2026-10-02.md) の 27B プログラム合成に回す時間も消える。
- **[事実] 2B と 4B の比較（NVARC 論文 Table 2）。** 同じ 3.2M サンプルで学習して、eval 120 では 25 → 30、public LB では 22.22 → 29.72。実行時間は 6h10m → 12h。4B を 10h で打ち切った版は 27.22 だった。
  **[解釈]** 大きさを 2 倍にすると、計算を全部使えるなら +5〜7pt 程度。ただし計算を削ると、その分だけ失う。
- **推奨: sorokin 4B の continued SFT を、Colab H100 で 2 段階に分けて行う。** 新しい base は使わない。理由は、モデルの形が変わらないので Kaggle 側の時間（104%）も ST001 の配分も一切動かないこと。
  - **段 A（約 7〜10 H100 時間）**: 難しい subset 0.15B token と、同じ token 数のランダム subset（対照）を比べる。
  - **段 B（約 8〜15 H100 時間）**: 段 A が通った場合だけ、処理側を合計 0.5〜0.6B token まで延ばす。
  - **go の線**: ローカル eval（層化 32 タスク）で、oracle と top-2 の**両方**が sorokin 素の状態から **+2 タスク以上**。かつ、ランダム対照も上回ること。
  - **期待効果（[解釈]）**: LB で 0〜+3pt。単独では金との差（下記）を埋められない。ST001 の hybrid（+3.3pt と推定）に足し算で効く場合にだけ、金に届く可能性がある。
- **[事実] 金の線が上がった。** 2026-10-04 11:08 UTC の LB CSV では 2,407 チーム、14 位が 35.69（10 位 + 0.2% の規則で金は 14 位まで **[解釈]**）。我々は 30.56 で 583 位。**差は 5.1pt（120 タスク中およそ 6 タスク）。** 依頼時点の「金 33.9」はすでに古い。
- **[解釈] DGX Spark は Colab の 1/6〜1/7 程度の速さ**（Qwen3.5-4B の LoRA で実測 1,712 tok/s）。学習の主力にはならない。向いているのは、止めても困らない forward だけの仕事（sorokin の loss で難しいサンプルを選ぶ採点）。ただし 10-04 現在は exp008 の vLLM サーバとして使用中（[RESULT.md](../../../experiments/exp008/RESULT.md)）。

---

## 1. 前回ノートとの差分

| 項目 | 前回（[small-model-candidates-2026-10](small-model-candidates-2026-10.md)） | 今回の追加・変更 |
|---|---|---|
| 学習の計算資源 | Kaggle quota（約 135 L4 時間）と外部 H100 の概算 | **Colab 単体 H100 / G4 で 20〜45 時間**、DGX Spark の実測値、G4 は H100 の約 0.4 倍 |
| NVARC の SFT 規模・16-token vocab・データの license | 詳述あり | 繰り返さない（§1 を参照）。HF 上の NVARC mirror と、系譜の列を追加（§2.4） |
| 候補 base の構成 | 表あり | **non-embedding params を config から自分で計算**し、L4 での TTT のメモリと DFS の 1 step を見積もり（§3.1） |
| 2B と 4B | Table 2 の数字のみ | **10h 打ち切り版（27.22）**、「4B が上限」という論文の記述、他の論文の size 比較（§3.2） |
| DFS と hybrid cache | 「未確認」 | **transformers の issue #49036（Cache.crop が recurrent state を戻さない、open）**と、NVARC の DFS が rewind できる理由（§4.1） |
| 2026 年の事例 | rushkiller・Ravindra ほか | **xCalibur（sorokin から 500 サンプル continued SFT、LB 29.31）**、**Hansen/rushkiller（Qwen3.5 G0、LB 0.00）**（§5） |
| 推奨 | 案 D（continued SFT）と、外部 GPU を確保できた場合の新 base | **Colab の予算での具体案**（token 数・対照・go/no-go・日程）（§6） |

---

## 2. 学習側：何 token 回せるか

### 2.1 スループットの根拠

| 根拠 | 値 | 種別 |
|---|---|---|
| NeMo AutoModel、Llama3 8B LoRA、DGX-H100 1 GPU、BF16、seq 4096、mock data | **12,473 tok/s/GPU（402 TFLOPS）** | [事実] https://docs.nvidia.com/nemo/automodel/latest/performance-summary.html （2025-10-02 版） |
| NVARC の実績（Qwen3-4B full SFT、Megatron TP8 CP2、4 node × 8 H100 × 27h、約 115 億 token） | 約 3.7k tok/s/GPU 相当（MFU 約 9%） | [事実] 論文 §3.1 https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf 、token 数は前回ノートの自己計測、tok/s は [解釈・自計算] |
| H100 SXM と H200 の BF16 tensor | どちらも 1,979 TFLOPS（sparse）、つまり dense 989。H200 は 141GB・4.8TB/s | [事実] https://www.nvidia.com/en-us/data-center/h200/ |
| RTX PRO 6000 Blackwell（Max-Q）と H100 SXM5、Unsloth で Qwen3-32B を fine-tune | 11,000 対 27,000 samples/h（平均 117 token）、3,600 対 9,200（平均 861 token）。**PRO 6000 は H100 の 0.39〜0.41 倍**。peak BF16 は 877.9 対 1,978.9（sparse） | [事実] https://blog.us.fixstars.com/evaluating-llm-fine-tuning-efficiency-on-nvidia-rtx-6000-blackwell-max-q/ （2026-02-04） |
| DGX Spark（GB10）の BF16 matmul 実測 | MAMF 99.8 TFLOPS、帯域 273 GB/s | [事実] https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops （2025-10-14） |
| DGX Spark、Unsloth を最適化したもの（fla + causal-conv1d、packing 5,376、NGC 26.03） | Qwen3.5 の LoRA r=128: **0.8B 5,650 / 2B 3,461 / 4B 1,712 / 9B 1,095 tok/s**。2B の full FT は 3,173 tok/s。素の Unsloth では 2B LoRA が 451 tok/s | [事実] https://github.com/albond/DGX_Spark_Unsloth_Lossless_Speedup （2026-05） |
| DGX Spark、NVIDIA の公称値 | Llama 3.2 3B の full FT が 82,739 tok/s、Llama 3.1 8B の LoRA が 53,658 tok/s（seq 2048） | [事実] https://developer.nvidia.com/blog/how-nvidia-dgx-sparks-performance-enables-intensive-ai-tasks （2025-10-24） |
| 上の公称値の再現報告 | 3B で約 11k、8B で約 9k tok/s。「最大 8 倍遅い」。NVIDIA は engineering に回したと回答 | [事実] https://forums.developer.nvidia.com/t/dgx-spark-pytorch-llm-training-throughput-up-to-8x-slower-than-expected/357880 （2026-01-18、回答 2026-02-10） |

- **[解釈]** NVIDIA の公称値（3B の full FT で 82,739 tok/s）は、6N × tok/s で計算すると約 1.4 PFLOPS になり、BF16 の実測 99.8 TFLOPS では物理的に出せない。再現報告の 11k tok/s でさえ MAMF を超える。token の数え方が違う可能性がある。そこでこのノートでは、**Spark の値は albond の Qwen3.5 実測（約 30 TFLOPS 相当）を採る。**
- **[解釈]** Colab の G4 は Server Edition（600W）なので、Max-Q（300W）より速い可能性はある。それでも dense BF16 の peak は H100 の半分程度。**学習に使う units は H100 に寄せる**（同じ units で約 2 倍進む）。G4 の 96GB は、27B の推論（exp007）に回す方が合う。

### 2.2 FLOPs/token と候補の大きさ（[解釈・自計算]、HF の `config.json` から 2026-10-04 に計算）

16-token vocab に削ったあとの non-embedding params N（attention、MLP、DeltaNet の射影の合計）:

| Model | 層 | N（自計算） | sorokin 4B 比 | 備考 |
|---|---|---|---|---|
| sorokin Qwen3-4B | 36（すべて full attention、KV 8×128） | **3.63B** | 1.00 | — |
| Qwen3.5-4B-Base | 32（DeltaNet 24 + full 8、full は KV 4×256） | 3.57B | 0.98 | tied |
| Gemma 4 E4B | 42（SWA 512 が 35 + global 7、KV 2×256、`num_kv_shared_layers` 18） | 約 3.9B | 約 1.07 | PLE 表 262,144×42×256 ≒ 2.8B は lookup なので FLOPs には入らない |
| Qwen3.5-9B-Base | 32（DeltaNet 24 + full 8） | **6.9B** | 1.9 | untied、`safetensors.total` は 9.65B |
| Granite 4.2 8B | 40（dense、GQA 32/8、MLP 12,800） | **8.0B** | 2.2 | untied、`safetensors.total` は 8.79B。HF repo の作成は 2026-08-07、card の release 日は 2026-08-25 |

- full SFT の FLOPs/token ≒ 6N + attention（seq 8k で causal なら +20〜30%）。4B 級は約 2.9e10、8B 級は約 5.6e10。
- 単体 H100 の実効を MFU 25〜35%（250〜350 TFLOPS）と置く。NeMo の 402 TFLOPS は mock data と最適化済み構成での値なので、HF/Unsloth で packing ありの実データなら、これより下と見る。

### 2.3 Colab 20〜45 GPU 時間で回せる量

| 案 | tok/s（H100 1 枚） | M tok/h | **20〜45 H100 時間で回せる量** | NVARC 全量（115 億）に対して | 判定 |
|---|---|---|---|---|---|
| 4B 級（Qwen3.5-4B / Gemma 4 E4B）を full SFT で一から | 8.5〜12k | 31〜43 | 0.6〜1.9B token | 5〜17%（全量なら 266〜376 h） | ✗ |
| 4B 級を LoRA で一から | 9〜15k（理論上は full の 1.3 倍。実測では albond の 2B が full とほぼ同速） | 32〜54 | 0.6〜2.4B | 5〜21% | ✗ |
| 8〜9B 級（Qwen3.5-9B / Granite 4.2 8B）を full SFT | 4.4〜7.9k | 16〜28 | 0.3〜1.3B | 3〜11% | ✗（さらに、AdamW fp32 だと 9B × 16 B ≒ 144GB で 80GB に載らない。8-bit Adam と checkpointing が要る） |
| 8〜9B 級を LoRA | 5〜9k | 18〜32 | 0.4〜1.5B | 3〜13% | ✗ |
| **sorokin 4B の continued SFT（full、lr 低め）** | 8.5〜12k | 31〜43 | **0.15B token が 3.5〜5 時間。0.5〜0.6B token が 12〜19 時間** | —（全量で学習済みの重みに足す） | **○** |
| sorokin 4B のデータ採点（forward のみで per-sample loss） | 約 40〜50k | 約 150〜180 | 1B token が 5.5〜7 時間 | — | △（Spark に回せる。§2.5） |
| G4（RTX PRO 6000）で上と同じ作業 | H100 の約 0.4〜0.5 倍 | — | 同じ units で H100 の半分以下 | — | 学習には使わない |

- **[解釈] 前回ノートの rushkiller の結果（Qwen3.5-4B を LoRA r=16 で学習、eval exact@1 約 10%）を見ると、全量の 5〜20% しか学習していない新しい base は、sorokin（全量 1 epoch）に届かない見込みが高い。** 学習量を上回るほどの base の世代差を示す証拠は、2026 年の公開事例の中に見つからなかった（§5）。
- **[解釈]** 参考: 8×H100 の DGX であれば、4B の全量 SFT は 1.1〜4.5 日、8B 級は 2.3〜10 日で計算量としては収まる。ただしユーザーの機材は Spark だったので、この表からは外す。

### 2.4 データ（前回 §1.6 に追加する分だけ）

| Dataset | 内容 | 大きさ | license | 種別 |
|---|---|---|---|---|
| [ccde/nvarc-artifacts-puzzles](https://huggingface.co/datasets/ccde/nvarc-artifacts-puzzles)（HF、2026-07-26 作成） | Kaggle `sorokin/nvarc-artifacts-puzzles` の mirror と見られる。`inputs` config は 193,793 行（prompt / reasoning / completion） | 47.5GB（`usedStorage`） | card に記載なし | [事実] HF API（2026-10-04） |
| 同上の列 | `mix_name, summary_name1, summary_name2, puzzle_name1, puzzle_name2, model_name` | — | — | [事実] README の `dataset_info` |
| [open-athena/nemotron-gym-arc-agi-transductive](https://huggingface.co/datasets/open-athena/nemotron-gym-arc-agi-transductive)（2026-09-04） | 中身は未確認 | 35MB | apache-2.0 | [事実] HF API。内容は [未検証] |
| nvidia/Nemotron-SFT-ARC-AGI-v1 | 前回と同じ | — | metadata は 2026-10-04 時点でも `pending-legal-review` | [事実] HF API |

- **[解釈] 系譜（`puzzle_name1/2`）の列があるので、「eval puzzle の要約から作った mix」を除外できる。** NVARC は eval 120 の説明を合成データに入れている（29 件は手で labelling、91 件は LLM で要約。論文 §2 と §3.5 の "we 'leaked' the descriptions"）。そのため sorokin 4B の public eval のスコアは汚染されている。continued SFT のデータにも eval 系譜が混ざると、ローカル eval の伸びが hidden に転移しない上げ底になる。**学習データからは eval 系譜を除くのを既定にする。**
- **[事実]** 合成データの元になる SDG は、gpt-oss-120b を 8×H100 1 node で動かして 15k tok/s（論文 §2）。DGX Spark で gpt-oss-120b を動かすと、1 本あたり 59〜69 tok/s、並列で合計 300〜860 tok/s（https://github.com/luka-loehr/gptoss-spark 、https://dendro-logic.com/engineering/nvidia-dgx-spark-concurrency-benchmark/ ）。
  **[解釈]** 新しい puzzle を自分で SDG するのは、残り 4 週間の Spark でも Colab でも量が出ない。手持ちの NVARC データの選び直しが現実的な線になる。

### 2.5 DGX Spark（副）

- **[解釈]** 実効は約 30 TFLOPS（§2.1 の albond の実測を逆算）。1 Spark 日 ≒ 3.5〜4 H100 時間。4B の LoRA で 1 日に約 1.5 億 token、full FT でも同程度。
- メモリは 128GB の unified memory。4B の full FT（AdamW fp32 で約 64GB）は載る。9B の full FT は 8-bit Adam でないと載らない **[解釈]**。
- Unsloth は sm_121 向けに triton / xformers の source build が要る。素の image だと 7〜8 倍遅い（https://unsloth.ai/docs/blog/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth 、albond）**[事実]**。
- **向いている仕事 [解釈]**: (1) sorokin 4B で NVARC データの per-sample loss を採点する。forward だけなので 1 日に 0.5〜0.9B token 進み、途中で止めても続きから再開できる。(2) 段 B の予備の長い run。**向かない仕事**: 期限のある本線の学習（連続して使えるとは限らない）、SDG（遅い）。
- 推論の速さは L4 1 枚と同程度（帯域が 273 対 300 GB/s）**[解釈]**。ローカル eval の作業場としても速くはない。

---

## 3. 推論側：Kaggle 4×L4・12h・240 タスク

### 3.1 8B 級にすると時間とメモリはどうなるか（[解釈・自計算]）

| | sorokin 4B | Qwen3.5-9B | Granite 4.2 8B |
|---|---|---|---|
| bf16 の重み（16-token vocab 後） | 約 7.3GB | 約 13.8GB | 約 16.0GB |
| DFS の 1 step で重みを読む下限（L4 300GB/s、memory-bound） | 約 24ms | 約 46ms | 約 53ms |
| TTT の LoRA r=256（全 linear）の params | 約 0.53B | 約 0.65B | 約 0.79B |
| 同じく bf16 重み + grad + Adam fp32 の合計（約 12 B/param） | 約 6.3GB | 約 7.8GB | 約 9.5GB |
| 重み + LoRA 一式（activation を除く） | 約 14GB | 約 22GB | **約 25.5GB（24GB 超）** |
| NVARC の TTT 設定（r=256、checkpointing なし）が L4 に載るか | ○（実績あり） | ✗（r を下げる、または checkpointing を戻す） | ✗ |

- **[事実]** NVARC 論文: 「12 hours with 4 L4 GPUs for solving 240 tasks. As a result we had to use small models (4B at most)」（§1）。Unsloth の bf16 LoRA の VRAM 目安は Qwen3.5-9B で 22GB（https://unsloth.ai/docs/models/qwen3.5/fine-tune ）。
- **[事実]** NVARC の 2B と 4B: N の比は約 0.39（Qwen3-VL-2B の LLM 部分 約 1.4B と 3.6B **[解釈・自計算]**）に対して、時間の比は 6h10m / 12h = 0.51。時間は N に対して比例より緩く伸びる（固定の overhead がある）。
- **[解釈] 8B 級の時間は 4B の約 1.7〜2.5 倍**（N 比 1.9〜2.2 を上の緩い伸びで割り引き、checkpointing の +20〜30% を足した値）。NVARC 4B ですでに 104%（[AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md)）なので、**8B を素の設定で回すと予算の約 180〜260% になる。** 全タスクを処理するには、TTT の step 数・DFS の幅・re-score の aug を 40〜55% に削るしかない。
- **[解釈]** Qwen3.5 は 32 層中 24 層が O(1) の state なので、長い prompt では attention の費用が小さい。ただし L4（sm_89）での fla Triton kernel の速さは測った例がない **[未検証]**。

### 3.2 大きい base は「削った分」を払えるか — 証拠の一覧

| 比較 | 結果 | 計算をそろえているか | 出典 |
|---|---|---|---|
| NVARC: Qwen3-VL-2B 対 Qwen3-4B（同じ 3.2M サンプル、同じ notebook） | eval 120 で 25 対 30、LB 22.22 対 29.72、時間 6h10m 対 12h | **そろえていない**（4B は 2 倍の時間を使っている） | [事実] 論文 Table 2 |
| NVARC: 4B を 10h で打ち切り | 27.22（12h 版は 29.72）。再実行で 1〜2pt 揺れる | 4B の中で時間だけを 17% 削った例 | [事実] 論文 §4 と §3.5 |
| ARChitects 2024（ARC-AGI-1 eval）: Llama-3.2-3B 対 NeMo-Minitron-8B | 全部入り（TTT + aug + PoE + DFS）で 61.4 対 71.6。TTT のみなら 40.9 対 44.5 | そろえていない | [事実] https://arxiv.org/html/2505.07859 Table 2 |
| Akyürek ほか 2024（ARC-AGI-1 の 80 タスク）: 1B / 3B / 8B | 「the final performance of the 1B and 3B models is identical after TTT」（§4.4、Fig. 6）。8B が最も高い | そろえていない | [事実] https://arxiv.org/html/2411.07279v2 。各 size の数値は図の読み取りなので [未検証] |
| ARC Prize 2025（ARC-AGI-2）: ARChitects 2024 系の 8B fork と NVARC 4B | 8B fork は private 4〜7%（Lonnie 6.67、rxe 6.11）。NVARC 4B は 24% 前後 | — | [事実] [arc-prize-2025-solutions](arc-prize-2025-solutions.md) |

- **[解釈]** 計算を全部使えるなら、size を 2 倍にして +5〜10pt。ただしこれは「size」と「計算時間」が交絡した値で、計算をそろえた比較は 1 つも見つからなかった。手元にある唯一の削減データ（17% 削って −2.5pt、ノイズ込み）を 50〜60% の削減に外挿するのは、規則で禁じている「測った点の外への外挿」に当たる。
- **[解釈]** 2025 年の結果は「8B（データが弱い）< 4B（データが強い）」。size より SFT データの方が効いていた。
- **[解釈] 結論: 8B 級に差し替えたときの期待値は「0 ± 7pt」程度で、分散が大きい。** そのうえ新しい base の全量 SFT（§2.3 で不可能）が前提になる。金との差（5.1pt）を埋める打ち手として、確度が低すぎる。

---

## 4. NVARC pipeline との互換性

### 4.1 Qwen3.5（Gated DeltaNet hybrid）と DFS

- **[事実] NVARC の `turbo_dfs` の作り。** 再帰で、兄弟の分岐が親の `cache` をそのまま再利用し、`position_ids=pos` で書き込む（手元のコピー `experiments/exp007/runs/crosscheck_b/arc_solver.py` の 98〜165 行）。
  **[解釈]** KV cache なら、位置 pos より前の要素を子が書き換えないので、巻き戻しは自動で正しくなる。
- **[解釈] DeltaNet の recurrent state（層ごとに 32 head × 128×128）は、1 step ごとに上書きされる 1 個の tensor。** 子の部分木を探索した後では親の state が残っていないため、同じコードのままだと**兄弟の logits が黙って誤る。**
- **[事実] transformers issue #49036（2026-09-23 起票、v5.16.1、open）:** `Cache.crop()` は linear attention の `conv_states` は切り戻すが、`recurrent_states` には触れない。そのため Qwen3.5 の speculative / block verification が lossless にならない（27B で argmax が 3〜11% の位置で変わった）。修正 PR #49043 は未完了（https://github.com/huggingface/transformers/issues/49036 ）。
- **[事実] vLLM は GDN の prefix caching（'all' mode）を PR で実装中**（https://github.com/vllm-project/vllm/pull/36649 ）。ただし NVARC の DFS は vLLM を使っていない。
- **[解釈] 回避策は 2 つ。** (a) 分岐点でだけ DeltaNet の state を snapshot する（1 系列あたり fp32 で約 50MB、深さ 900 の全段を持つと約 45GB なので、全段は無理）。(b) prompt の末尾の state を 1 個だけ持ち、戻るたびに生成済みの path を prefill し直す。どちらも書けるが、**Unsloth の高速推論の経路は Qwen3.5 に使えない**（Unsloth の docs は RL 時に `fast_inference=False` を要求している **[事実]** https://unsloth.ai/docs/models/qwen3.5/fine-tune ）。HF の素の forward で DFS を回すことになる。速さは **[未検証]**。
- **[解釈]** LoRA の target は、前回指摘したとおり `linear_attn.in_proj_qkv / in_proj_z / out_proj` を足す必要がある。

### 4.2 Gemma 4 E4B（SWA 512・PLE・KV 共有）

- **[事実]** config は `sliding_window` 512 の層が 35、full が 7、`num_kv_shared_layers` 18、`hidden_size_per_layer_input` 256、`vocab_size_per_layer_input` 262,144（https://huggingface.co/google/gemma-4-E4B/raw/main/config.json ）。
- **[解釈] PLE は 16-token vocab に削れる。** PLE の表も token id で引くので、embed と同じように 16 行に `index_select` すればよい。2.8B 分が消え、重みは約 7.8GB になる。
- **[解釈・未検証] DFS で問題になる点。** HF の sliding window cache は窓の外を捨てる実装なので、巻き戻しが窓をまたぐと捨てた要素を戻せない。full の cache に mask をかける形に替える必要がある。KV 共有（後半 18 層が前半の KV を使う）も、Qwen3 用の cache 処理とは構造が違う。
- **[解釈・未検証]** 前回と同じ懸念も残る。35 層は直前の 512 token しか見えないので、30×30 grid（約 930 token）の例を跨いで参照するには global の 7 層に頼るしかない。
- **[事実]** Unsloth の E4B LoRA は約 17〜18GB（https://unsloth.ai/docs/models/gemma-4/train ）。

### 4.3 Granite 4.2 8B（dense）

- **[事実]** `GraniteForCausalLM`、40 層、GQA 32/8、vocab 100,352、untied。scalar の `attention_multiplier` 0.0078125（その他の multiplier は 1.0）、`rope_theta` 1e7（config.json）。
- **[事実]** Unsloth は Granite-4.1（dense、3B/8B/30B）の fine-tune に対応している（https://unsloth.ai/docs/models/ibm-granite-4.1 ）。4.2 での動作は **[未検証]**。
- **[解釈]** KV cache の DFS はそのまま動く。untied なので、vocab を削るときは `lm_head` も別に 16 行へ切る必要がある。互換性の点では最も楽。ただし §3.1 の時間とメモリで落ちる。

---

## 5. 2026-10-01 以降の新しい証拠

| 誰が | 何をしたか | 結果 | 出典 |
|---|---|---|---|
| Pranshu Bahadur（チーム名 xCalibur） | **sorokin 4B から continued SFT。** 検証済みの ARC training の応答 500 件（"GPT-6 Astra"）、1 epoch、63 update、peak lr 2e-6、BF16 compute で FP32 の params と AdamW state | チームの LB best は **29.31**（2026-10-03 提出、3 件）。この checkpoint がその提出に使われたかは **[未検証]**。いずれにせよ NVARC 素の揺れ（25.97〜32.22）の内側 | [事実] model [pranshubahadur/xcalibur-aa2-sft-500](https://www.kaggle.com/models/pranshubahadur/xcalibur-aa2-sft-500)（2026-10-02 作成、Kaggle CLI `models get`）、[discussion/744237](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/744237)（コメント 2026-10-02）、LB CSV |
| Hansen（rushkiller） | Qwen3.5-4B の G0（LoRA r=16）で提出 | チームの LB は **0.00**（2 件、最終 2026-09-29）。失敗か無得点か、原因は **[未検証]**。`g0-arc2026-submission` は 10-02 にも実行されている | [事実] LB CSV（2026-10-04）、Kaggle CLI `kernels list` |
| OmerZalman | 「みんな自分で fine-tune している？何 B を使っている？」 | 回答なし | [discussion/745081](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/745081)（2026-10-02） |
| LavanBth99 ほか | 学習用の無料 compute を探している | 「sponsor に compute を頼んだが誰も返事をくれない」（Laureano Arcanio） | [discussion/742074](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/742074)（2026-09-19〜20） |
| LB 上位 | 新しいチーム `_hans` が 60.42 で 4 位に入った。上位 3 は 83.61 / 80.56 / 76.67 | — | [事実] LB CSV（2026-10-04 11:08 UTC） |

- **[事実]** Kaggle CLI で kernels / models を検索した範囲（"qwen3.5"、"gemma-4"、"granite"、"9b"、"nvarc"、"sft"、"grids15"、2026-10-04）では、Qwen3.5 / Gemma 4 / Granite 4.2 で NVARC 型の SFT と TTT を行い、LB を報告した例は見つからなかった（granite は 0 件）。web 検索でも見つからなかった。
- **[解釈]** 「sorokin からの continued SFT」を公開で試したのは xCalibur の 1 件だけで、規模も小さい（500 件・63 update）。LB は判別できる差ではない。前回の Ravindra の報告（「データが易しすぎて効かない」、2026-08-11）と合わせても、**効くという証拠も、効かないという証拠も、まだない。**

---

## 6. 推奨（残り 4 週間・Colab 20〜45 H100 時間）

### 6.1 何をするか

- **モデル**: `sorokin/qwen3_4b_grids15_sft139` に full fine-tune で continued SFT。
  - **[解釈] 新しい base を使わない理由。** (1) §2.3 の予算では全量の 5〜20% しか学習できない。(2) 推論側の時間とメモリ（§3.1）。(3) DFS の作り直し（§4.1）。(4) 計算をそろえた証拠がない（§3.2）。(5) そして最大の理由として、**形が同じなので Kaggle の時間予算と ST001 の 27B の配分が動かない。**
- **データ**: NVARC augmented（`sorokin/nvarc-augmented-puzzles`）から、次の 2 本を作る。
  - **処理側**: eval 系譜を除いたうえで、sorokin の per-sample loss が上位の「難しい」subset。
  - **対照**: eval 系譜を除いた、同じ token 数のランダム subset。1 因子の対照で、「難しさ」の効果と「もう 1 epoch 追加したこと」の効果を分ける。
  - loss の採点は、NVARC データから 0.5〜1B token を抜き出して行う。Spark が空いていれば Spark で（1〜2 日、止めても続きから再開できる）、空いていなければ H100 で 3〜6 時間。
  - eval 系譜を除けない augmented subset（系譜の列がない）は、artifacts の `puzzle_name` と結合して判定する。結合できなければ、`nvarc_training` 系だけを使う **[解釈]**。
- **ハイパーパラメータ（[解釈]）**:
  - lr は NVARC の 1e-4 の 1/10 程度（1e-5、warmup 50〜100、0 まで decay）。NVARC は 1e-7 まで decay して終わっているので、大きく再 warmup すると忘却が起きる。
  - batch は NVARC と同じ 256 サンプル（約 0.9M token）。
  - 0.15B token で約 165 step。
  - checkpoint は 30 分ごと。Colab の切断に備えて optimizer state も保存する。
- **token 数と予算**:

| 段 | 内容 | token | H100 時間 | units |
|---|---|---|---|---|
| 0 | loss 採点（Spark に回せれば 0） | 0.5〜1B（forward のみ） | 0〜6 | 0〜55 |
| A | 処理（難しい subset）と対照（ランダム）の 2 本 | 各 0.15B | 約 7〜10（1 本 3.5〜5） | 約 65〜90 |
| A-eval | ローカル eval 32 タスク × 3 系（素・処理・対照）。既存の Colab リグ | — | G4 か Kaggle | 既存の運用で |
| B（A が go の場合のみ） | 処理側を合計 0.5〜0.6B に延長（A の checkpoint から続ける） | +0.35〜0.45B | 約 8〜15 | 約 75〜135 |
| 合計 | | | **約 15〜31** | **約 140〜280** |

### 6.2 期待効果と go/no-go

- **[解釈] 期待効果は LB で 0〜+3pt。** NVARC 論文の Fig.1 では、データを部分から全量に増やすと 17.50 → 27.64 と伸びており、全量 1 epoch の時点で飽和していた形跡はない。ただし今回やるのは「同じデータの 2 周目（難しい部分だけ）」で、新しいデータを足すのとは違う。効きは小さい側に見積もる。
- **[解釈] 金との差 5.1pt に対しては、単独では足りない。** ST001 の hybrid（public eval で +3.9 タスク ≒ +3.3pt、SOFT）と**足し算で効く場合にだけ**金の線に届く。両者は別の段（NVARC の重み と 27B の候補）に効くので、加法性はある程度期待できる。ただし未検証。
- **go の線（段 A → B）:**
  1. ローカル eval（層化 32 タスク、exp004 と同じ選抜）で、処理側の **oracle と top-2 の両方**が sorokin 素から **+2 タスク以上**（arc2.md の規則）。
  2. 同じ eval で、処理側が対照（ランダム）以上であること。対照も同じだけ伸びたなら、効いたのは「難しさ」ではなく「もう 1 周」なので、段 B ではデータを増やす方向に振る。
  3. 学習データから除いた held-out の val loss（eval 系譜を除外したもの）が悪化していないこと。忘却の検出が目的。
- **no-go**: 段 A で 1 か 2 を満たさなければ、この線は止める。残りの units は ST001（27B のプログラム合成）に回す。**新しい base に乗り換えることはしない**（§3.2、§4）。
- **LB での確認**: 形が同じなので、時間の再較正は不要。go の checkpoint を Kaggle Models に上げ（約 7.3GB）、提出 1 本で検算する。1 本では 4pt 未満の差を判定しない（arc2.md）。

### 6.3 日程（[解釈]）

| 日付 | 作業 |
|---|---|
| 10-05〜07 | 系譜による除外、loss 採点、学習コード（resume 込み）。学習コードは投入前に `pre-run-reviewer` を通す（review-and-audit.md） |
| 10-08〜10 | 段 A（2 本）を学習 |
| 10-11〜14 | 段 A の eval と go/no-go |
| 10-15〜20 | 段 B と eval |
| 10-21〜25 | Kaggle で LB を検算し、ST001 の hybrid に組み込む |

entry 締切（10-26）は参加登録の期限で、final は 11-02。日程には余裕がある。

### 6.4 見送る案（ideas に転記する候補）

- **8B 級（Qwen3.5-9B、Granite 4.2 8B）への差し替え**: 学習では全量の 3〜13% しか回せない。推論は予算の約 180〜260% になり、L4 に TTT 設定が載らない。再開の条件: 4×L4 で 8B 級の TTT と DFS が 1 タスク 12 分/GPU 以内に収まる実装が出て、かつ全量 SFT 済みの 8B が公開されたとき。
- **Qwen3.5-4B / Gemma 4 E4B を新しい base にする案**: 計算量は 4B と同じだが、学習量が足りず、DFS の作り直しが要る。再開の条件: 全量 SFT 済みの重みが公開され、かつ hybrid cache の rewind（#49036）が解決したとき。
- **2B に縮めて 27B の時間を空ける案**（`sorokin/qwen3_2b_grids15_sft141` がすでにある。6h10m で 22.22）: 学習は要らないが、−7.5pt を 27B で取り返す必要がある。ST001 で「27B に使う時間 × net」の曲線が測れてから判断する。

---

## 7. 最大の不確実性

1. **ローカル eval の汚染。** sorokin は eval 120 の要約から作ったデータで学習済み。continued SFT は、この汚染の「忘却」や「強化」を通じて、ローカル eval を hidden と違う向きに動かしうる。対照（ランダム）を置くのはこのため。転移の有無は LB でしか確かめられない。
2. **「難しいサンプルの 2 周目」が効くかどうか。** 直接の証拠はない。Ravindra は効かなかったと報告し、xCalibur の結果は判別できない差だった。
3. **Colab の実効 tok/s。** H100 の MFU を 25〜35% と仮定している。sorokin の 16-token vocab と packing を Unsloth / HF でどこまで出せるかは未計測。段 A の最初の 10 分で実測し、表を較正し直す。
4. **G4 の学習速度。** Max-Q での実測（H100 の 0.4 倍）から推している。Server Edition の値は未計測。
5. **DGX Spark の空き。** exp008 の vLLM サーバと共用している。

## 8. 主な一次ソース（2026-10-04 取得）

- NVARC 論文 `nvarc_2025.pdf`（§1、§3.1、§3.5、Table 2、§4）: https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf
- ARChitects 2024 Table 2: https://arxiv.org/html/2505.07859 ／ Akyürek ほか §4.4: https://arxiv.org/html/2411.07279v2
- HF の config: https://huggingface.co/Qwen/Qwen3.5-4B-Base 、https://huggingface.co/Qwen/Qwen3.5-9B-Base 、https://huggingface.co/google/gemma-4-E4B 、https://huggingface.co/ibm-granite/granite-4.2-8b （`raw/main/config.json` と HF API の `createdAt` / `safetensors.total`）
- transformers issue #49036: https://github.com/huggingface/transformers/issues/49036 ／ vLLM PR #36649: https://github.com/vllm-project/vllm/pull/36649
- Unsloth docs: https://unsloth.ai/docs/models/qwen3.5/fine-tune 、https://unsloth.ai/docs/models/gemma-4/train 、https://unsloth.ai/docs/models/ibm-granite-4.1 、https://unsloth.ai/docs/blog/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth
- スループット: https://docs.nvidia.com/nemo/automodel/latest/performance-summary.html 、https://blog.us.fixstars.com/evaluating-llm-fine-tuning-efficiency-on-nvidia-rtx-6000-blackwell-max-q/ 、https://www.nvidia.com/en-us/data-center/h200/
- DGX Spark: https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops 、https://github.com/albond/DGX_Spark_Unsloth_Lossless_Speedup 、https://developer.nvidia.com/blog/how-nvidia-dgx-sparks-performance-enables-intensive-ai-tasks 、https://forums.developer.nvidia.com/t/dgx-spark-pytorch-llm-training-throughput-up-to-8x-slower-than-expected/357880 、https://github.com/luka-loehr/gptoss-spark
- Kaggle: LB CSV（`kaggle competitions leaderboard -d`、2026-10-04 11:08 UTC）、`kaggle competitions topics list/show`（744237、745081、742074、743880）、`kaggle kernels list` / `kaggle models list` / `kaggle models get pranshubahadur/xcalibur-aa2-sft-500`
- HF datasets: https://huggingface.co/datasets/ccde/nvarc-artifacts-puzzles 、https://huggingface.co/datasets/open-athena/nemotron-gym-arc-agi-transductive 、https://huggingface.co/datasets/nvidia/Nemotron-SFT-ARC-AGI-v1
