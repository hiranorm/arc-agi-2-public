# NVARC レシピを新しい小型 base model で再実行する案の調査（ARC Prize 2026 ARC-AGI-2）

> 関連: [research](../index.md) · [sota-models](sota-models.md) · [landscape-2026-10](landscape-2026-10.md) · [baseline-repo](baseline-repo.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-01


表記ルール: **[事実]** = 一次情報の記載または自分で取得・計測した値（URL と取得日／投稿日つき）。**[解釈]** = 事実からの推論。**[未検証]** = 確認できていない、または伝聞。
特記がない限り、URL の取得日はすべて 2026-10-01。

---

## 0. TL;DR（結論）

- **[解釈] 新しい base model で NVARC 規模の SFT をやり直すのは、残り約 1 か月・Kaggle quota の範囲では現実的でない。** NVARC の SFT は約 115 億 token・1 epoch・H100 864 GPU 時間（下記 1.3）。Kaggle quota（L4 換算でおよそ 60 L4-GPU 時間/週）でまかなえるのは、4B LoRA でその 10〜15% 程度にとどまる。
- **[事実] 2026 年の Qwen3.5-4B 系の公開 SFT で、sorokin 4B を上回ったものは見つからなかった。** 例として rushkiller の Qwen3.5-4B LoRA r=16 は、eval 98 ケースで exact@1 が 9〜10（[N100 notebook](https://www.kaggle.com/code/rushkiller/n100-g0-rule-beam-and-ttt-ablation)、2026-09-08）。NVARC 4B は eval 120 puzzle で 30（paper Table 2）。
- **[事実] 現在の LB の状況。** 上位 4 チームは 55〜83%（Tufa Labs 83.06 / rabbithole 79.72 / nvbanana 75.42 / Yi-Chia Chen 55.14）。NVARC 系統のチームは 33〜37% に集まっている（`kaggle competitions leaderboard`、2026-10-01 取得）。**[解釈]** base model を差し替えても、上位との差（約 40 pt）は埋まらない見込みが高い。同じ notebook でも再実行ごとの揺れが 25.97〜32.22 あり（[Beiciccc repo](https://github.com/Beiciccc/arc-prize-2026-arc-agi-2-experiments)）、+2〜3 pt の改善は LB 上で判別しにくい。
- **[解釈] 実行するなら、期待値とコストのバランスが最も良いのは「sorokin 4B を出発点にした continued SFT」。** 新しい base 自体には期待しにくい。新しい base は、外部 GPU（H100 で 250〜900 時間、目安 $600〜2,500）を借りる場合に限って検討に値する。

---

## 1. NVARC の学習レシピ（一次情報）

主な出典:
- 論文 `nvarc_2025.pdf`: https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf （2025-11）
- repo: https://github.com/1ytic/NVARC （最終 push 2026-01-15、GitHub API で `license: null`、つまり LICENSE ファイルなし）
- Kaggle writeup: https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc

### 1.1 合成データ（SDG）[事実: paper §2]

| 段階 | 内容 | 規模 | 使用 LLM |
|---|---|---|---|
| Seed | H-ARC の人手説明と BARC の 160 件を ARC-AGI-2 training 716 puzzle 分の説明に整形。加えて eval 29 件を手動で labelling、さらに eval 91 件と training 1000 件を LLM で要約 | summary 合計 3,268 件（716×3+29+91+1000） | claude-opus-4-20250514、claude-sonnet-4-5-20250929、gpt-oss-120b |
| Mix | 2 つの summary を混ぜて、より複雑な puzzle を作る（INSTRUCT-SKILLMIX 方式） | 266,593 summary | gpt-oss-120b のみ |
| Input program | input grid 生成コードと unit test を生成。30 個以上の unique grid を出し、すべての test に通るものだけを残す | 126,901 programs（通過率は easy で約 70%、eval mix で約 50%） | gpt-oss-120b |
| Output program | 1 つの input program につき output program を約 20 本生成し、30 grid すべてで出力が一致するものを残す | **103,253 puzzles**（1 puzzle あたり I/O 約 30 対） | gpt-oss-120b |

- gpt-oss-120b は NeMo-Skills 上で動かし、8×H100 1 node で 15k tokens/s。

### 1.2 SFT（"pretraining" stage）[事実: paper §3.1、`ARChitects/run_sft_4b.sh`、`sft_mg.yaml`]

- データ: 3,255,481 サンプル（各サンプル最大 7 I/O pair）。内訳は NVARC full 54.9%、NVARC training 34.8%、ARC-AGI-2 training 4.8%、RE-ARC 3.2%、ConceptARC 1.3%、MINI-ARC 1.2%（paper Table 1）。BARC は試したが外した（Fig.1 で LB 12.92%）。
- base: `Qwen3-4B-Thinking-2507`。embedding を 16 行に切り詰めた `-16t` 版を使用（`ARChitects/cut_tokenizer.ipynb`）。
- Framework は NeMo-RL（Megatron backend）。TP=8、CP=2、activation checkpointing、sequence packing（`train_mb_tokens=256000`）。
- `max_num_epochs=1`、`max_num_steps=12716`、`train_global_batch_size=256`（12716×256 ≒ 3.255M なので、ちょうど 1 epoch）。lr 1e-4、warmup 200、linear decay で min 1e-7。Adam（β2=0.98）、wd 0.1、clip 0.5。
- **Hardware: full fine-tuning を 8×H100 × 4 node で 27 時間、つまり 864 H100-GPU 時間**（paper §3.1）。
- **[事実・自分で計測] token 数の見積もり。** Kaggle `sorokin/nvarc-augmented-puzzles` の arrow 合計は 11.96 GB（file listing より）。小さい subset で 1 サンプルあたりの token 数を実測すると、arc2_evaluation6 が平均 3,359 token（720 行）、mini が平均 299 token（37,632 行）。arrow の bytes と token 数はおおむね 1:1（行あたりの overhead は約 130 B）。
  **[解釈]** ここから総量は **約 115 億 token、平均約 3.5k token/サンプル** と推定。誤差は ±20% 程度とみている。
- **[解釈] 実効スループット。** 6×3.6B（non-embedding）×11.5B tokens ≒ 2.5〜3e20 FLOPs を 864 H100 時間で処理しているので、1 GPU あたり約 90 TFLOPS、MFU にして約 9% と低い。TP=8 の影響と思われる。単一 node の FSDP であれば、H100 で 250〜300 時間程度まで縮む可能性がある **[未検証]**。

### 1.3 16-token vocab の仕組み [事実: paper §3.1、`ARChitects/qwen3_configs/vocab.json`]

- Qwen3 の chat template をそのまま使い、`<|im_start|>user\n123\n456<|im_end|>` → `<|im_start|>assistant\n...` の形式にする。
- 使う token は数字 10 個、`\n`、`user`、`assistant`、`<|im_start|>`、`<|im_end|>`、pad 用 `<|endoftext|>` の計 16 個。
- `cut_tokenizer.ipynb` で使用する token id を集め、`embed_tokens` の該当行を `index_select` して新しい 16 行の embedding を作る。Qwen3-4B は tie_word_embeddings なので、lm_head も同時に 16 行になる。
- **[解釈] 効果。** 151,936×2,560 ≒ 3.9 億 params の embedding と softmax が実質なくなる。1 grid cell = 1 token、行区切り = 1 token なので sequence が短く、TTT や DFS も速くなる。この手法は Qwen3.5 / Gemma 4 / Granite にもそのまま移植できる（tied か untied かの違いに注意。Qwen3.5-9B は untied）。

### 1.4 TTT と decoding [事実: paper §3.2–3.4]

- 各 puzzle ごとに独立して LoRA TTT を行う（r=256、alpha=32、bf16、gradient checkpointing なし、4bit 化なし、Unsloth + FA2）。
- batch 版の DFS を使う。batch-invariant 版は 17% 遅いため、最終提出では不採用。
- 8 種の augmentation で re-score。選択は `score_agg = DFS での出現回数 + 平均 log-prob`。

### 1.5 SFT と TTT の寄与 [事実と解釈]

- **[事実]** 同じ notebook（TTT あり）で SFT model だけを差し替えた結果: +BARC で 12.92%、NVARC データの一部で 13.75 / 15.83 / 17.50%、全量（BARC なし）で **27.64%**（paper Fig.1）。
- **[事実]** 同じデータで base を変えた結果: Qwen3-VL-2B（LLM 部分のみ）は eval 25/120、LB 22.22（6h10m）。Qwen3-4B-Thinking-2507 は eval 30/120、LB 29.72（12h）（paper Table 2）。
- **[事実]** NVARC 自体の「TTT なし」スコアは公開されていない。参考として ARChitects 2024（ARC-AGI-1）では、TTT によって Llama-3.2-3B が 14.9→40.9%、NeMo-Minitron-8B が 18.3→44.5% になった（https://arxiv.org/html/2505.07859 Table 2）。
- **[解釈]** TTT を固定したまま SFT データの量・質を変えると LB が 10〜15 pt 動いている。スコアの主な源泉は SFT データで、TTT は前提条件と見るのが妥当。2026 年に入っても、per-puzzle の TTT loss はすぐ頭打ちになり、TTT を長く回してもスコアは伸びないと報告されている（Adarsh、[discussion/729743](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/729743)、2026-07-26）。

### 1.6 データの入手先とライセンス [事実: Kaggle CLI の `datasets metadata`／`datasets list`]

| Dataset | 内容 | サイズ | license 欄 |
|---|---|---|---|
| [sorokin/nvarc-synthetic-puzzles](https://www.kaggle.com/datasets/sorokin/nvarc-synthetic-puzzles) | 103k puzzles（json） | 338 MB | **unknown** |
| [sorokin/nvarc-augmented-puzzles](https://www.kaggle.com/datasets/sorokin/nvarc-augmented-puzzles) | SFT にそのまま使える 3.2M サンプル（HF datasets arrow、subset 7 個） | 1.32 GB（zip）、展開後の arrow 約 12 GB | **unknown** |
| [sorokin/nvarc-artifacts-puzzles](https://www.kaggle.com/datasets/sorokin/nvarc-artifacts-puzzles) | summaries / mixtures / inputs / outputs（prompt / completion / reasoning） | 42 GB | **unknown** |
| [nvidia/Nemotron-SFT-ARC-AGI-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-ARC-AGI-v1)（HF、2026-05-26 作成） | NVARC augmented などを seed にした、agent の reasoning と tool trace 67.5k / 207.6k 件。grid 直接生成形式ではない | 6.1 GB / 13 GB | 本文は CC BY 4.0、metadata は `license_name: pending-legal-review` |

- **[事実]** sorokin の model は当初「not fine-tunable」に設定されていた。CPMP が 4B を 2026-08-13 に、2B を 2026-08-25 に tunable へ変更（[discussion/735058](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/735058)）。Kaggle Models の instance license は Apache 2.0（Kaggle API `model_get`、2026-10-01）。
- **[解釈・未検証]** synthetic data の license が "unknown" で、一部は Claude の出力から作られている。prize の open source 要件（Rules §2.5）との関係は不明確。関連する質問スレッド: [discussion/740268](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/740268)（2026-09-08、未回答）。

---

## 2. 置き換え候補の base model（≤約 9B、2026 年リリースを中心に）

アーキテクチャの値は HF の `config.json`、params は HF API の `safetensors.total`（いずれも 2026-10-01 取得）。

| Model | リリース | 総 params（HF） | 構成（TTT 速度に関係する点） | License | Kaggle での入手 | ARC 実績 |
|---|---|---|---|---|---|---|
| **Qwen3-4B-Thinking-2507**（NVARC の base） | 2025-08 | 4.02B | 36 層すべて full attention、GQA 32/8、head 128、vocab 152k tied | Apache 2.0 | `qwen-lm/qwen-3` に 4b あり。sorokin の SFT 済み版あり | LB 29.72（2025）。2026 年の fork は 28〜33.9 |
| Qwen3.5-0.8B-Base | 2026-02-28（HF）／発表 2026-03-02 | 0.87B（vision 込み） | 24 層: **Gated DeltaNet 18 + full attention 6**、hidden 1024、head 256、vocab 248k tied | Apache 2.0 | 公式は見つからず（Kaggle API で 403）。HF からアップロードが必要 | 公開例なし |
| Qwen3.5-2B-Base | 同上 | 2.27B（vision 込み） | 24 層: DeltaNet 18 + full 6、hidden 2048 | Apache 2.0 | 同上 | omrisap が NVARC **summary（テキスト）** で SFT（[HF](https://huggingface.co/omrisap/qwen35-2b-nvarc-summary-sft-b8)、2026-09-17）。grid での成績は不明 |
| **Qwen3.5-4B-Base** | 2026-02-27 | 4.66B（vision 込み）。text の non-embedding は約 3.6B **[解釈・自計算]** | 32 層: **DeltaNet 24 + full 8**、hidden 2560、gated attention、head 256、vocab 248k tied、MTP head あり | Apache 2.0 | 有志の mirror あり: `limamateus/qwen3-5-4b`、`rushkiller/qwen3-5-4b-arc2026-base` | rushkiller の LoRA r=16（G0）が eval 98 ケース中 exact@1 9〜10（次節）。sorokin 4B 未満 |
| Qwen3.5-9B-Base | 2026-02-26 | 9.65B | 32 層: DeltaNet 24 + full 8、hidden 4096、**untied** | Apache 2.0 | 有志の mirror のみ | [quarkliu notebook](https://www.kaggle.com/code/quarkliu/arc2-qwen35-9b-best-replay-public-20260828)（2026-08-29）。中身はスコアの replay で、成績は不明 |
| Qwen3.8 | 2026-08 | 27B dense / Flash-Next（MoE）/ 2.4T のみ | — | Apache 2.0 | 27B の mirror は多数 | **≤9B の dense モデルは存在しない**（HF の Qwen 組織一覧、2026-10-01）。Qwen3.8 ベースの agent は LB 13.75（Gladstone025、[discussion/742796](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/742796)、2026-09-24） |
| Gemma 4 E2B | 2026-04-02 発表（[Simon Willison](https://simonwillison.net/2026/Apr/2/gemma-4/)） | 5.12B（PLE 込み）、実効 2.3B | 35 層: **sliding window 512 が 28 層 + global 7**、KV head 1、per-layer embedding（PLE）、vocab 262k | Apache 2.0 | **公式** `google/gemma-4`（e2b / e4b、base と it） | 公開例なし |
| **Gemma 4 E4B** | 同上 | 8.0B（PLE と multimodal 込み）、実効 4.5B | 42 層: **SWA 512 が 35 層 + global 7**、KV head 2、head 256、PLE | Apache 2.0 | 公式 `google/gemma-4/transformers/gemma-4-e4b` | [denizeryilmaz の E4B grid reasoner](https://www.kaggle.com/code/denizeryilmaz/arc2-gemma-4-e4b-grid-reasoner-v1)（2026-08-10）は vLLM で生成するだけで SFT なし。成績は不明 |
| Nemotron-3-Nano-4B | 2026-03-16 | 3.97B | Mamba-2 主体 + **attention 4 層のみ**（42 層）。Nano-9B-v2 から Elastic で圧縮 | **NVIDIA Nemotron Open Model License**（Apache ではない） | 公式は見つからず | 公開例なし |
| Granite 4.2-3B / 8B | 2026-08-07 | 3.66B / 8.79B | **通常の dense Transformer**（GraniteForCausalLM）、40 層、GQA、vocab 100k untied | Apache 2.0 | 公式は見つからず | 公開例なし |
| LFM2.5-2.6B-Base | 2026-08-01 | 2.70B | conv 22 層 + attention 8 層 | LFM Open License（`other`、売上制限あり） | 有志の mirror のみ | 公開例なし |
| SmolLM3-3B / Phi-4-mini / Olmo-3-7B | 2025-07 / 2025-02 / 2025-11 | 3B / 3.8B / 7B | dense | Apache / MIT / Apache（Olmo は data も公開されており OSAID に完全準拠） | 一部あり | 2026 年の新モデルではない。公開例なし |
| （参考）Gemma 4 12B | 2026-05-23 | 12B | — | Apache 2.0 | 公式あり | 9B 超。TTT を 12h 以内に収めるのは厳しい **[解釈]** |

> 訂正（10-22・[flint-2026-10](flint-2026-10.md)）: Qwen3.8 の行のライセンス一括「Apache 2.0」は 27B だけ。Flash-Next は Qwen Community License 1.0

出典: Qwen3.5 small のリリースは [MarkTechPost 2026-03-02](https://www.marktechpost.com/2026/03/02/alibaba-just-released-qwen-3-5-small-models-a-family-of-0-8b-to-9b-parameters-built-for-on-device-applications/)。Gemma 4 の PLE と実効 params は [InfoQ 2026-04](https://www.infoq.com/news/2026/04/google-gemm4/) と Gemma 4 Technical Report https://arxiv.org/pdf/2607.02770。Nemotron-3-Nano-4B の model card は https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16。

### 2.1 Gated DeltaNet / hybrid 構成と L4 での TTT

- **[事実]** Unsloth は Qwen3.5 の 0.8B〜9B の LoRA に対応している。bf16 LoRA の VRAM は 4B で 10GB、9B で 22GB。**QLoRA は非推奨**。transformers v5 が必須。既定の target_modules は q/k/v/o/gate/up/down のみ。Mamba 用 Triton kernel のため T4 ではコンパイルが遅い（https://unsloth.ai/docs/models/qwen3.5/fine-tune）。
- **[事実]** Qwen3.5 の linear attention 層のパラメータ名は `linear_attn.in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / out_proj / conv1d / A_log / dt_bias`（`Qwen3.5-4B-Base` の `model.safetensors.index.json`）。
- **[解釈]** 既定の target_modules のままだと、LoRA が DeltaNet 24 層の token-mixing を学習しない（MLP と full attention 8 層だけになる）。rushkiller の adapter はまさにこの設定だった（`target_modules` の正規表現が `self_attn|mlp` のみ）。`in_proj_qkv/z`、`out_proj` を明示的に追加すべき。
- **[解釈・未検証] DFS が最大の実装リスク。** NVARC の `turbo_dfs` は KV cache の prefix を分岐・巻き戻す前提で書かれている。hybrid モデル（DeltaNet / Mamba）では、分岐のたびに recurrent state と conv state を複製する実装が必要になる。HF の hybrid cache が crop や reorder にどこまで対応しているかは確認できていない。sorokin の "unsloth flash patch" も Qwen3 専用。
- **[解釈・未検証] Gemma 4 E4B の SWA 512 について。** ARC の prompt は 1k〜8k token あり、30×30 grid は 1 枚で 930 token になる。そのため 42 層中 35 層では、直前の example grid 全体すら参照できない。cross-example の参照は global 7 層に頼ることになり、ARC の in-context 推論には不利と考える（実測データなし）。
- **[解釈]** Granite 4.2 は Llama 系の素直な dense 構造なので、NVARC のコード（Unsloth と KV cache の DFS）にそのまま差し込みやすい。ただし ARC での実績も、Qwen3 に対する優位性の根拠もない。

---

## 3. 2026 年に NVARC 型 SFT を新しい base でやり直した事例

| 誰が | 何をしたか | 結果 | 出典 |
|---|---|---|---|
| rushkiller（Hansen / Russell Kirk と思われる **[未検証]**） | Qwen3.5-4B に **LoRA r=16**（self_attn と mlp のみ）で "G0" SFT を 1200 step（adapter 85MB）。T4 で学習（base path が `arc2026-t4-gpu`）。beam8 + 8-view PoE で提出 | eval 98 ケースで **exact@1 = 9〜10**、exact-in-pool 最大 20。per-task TTT（48 step）では改善せず（9〜10 / pool 13）。LB は不明 | [model](https://www.kaggle.com/models/rushkiller/qwen3-5-4b-arc2026-g0-1200)（2026-09-11）、[N100 notebook](https://www.kaggle.com/code/rushkiller/n100-g0-rule-beam-and-ttt-ablation)（2026-09-08）、[G0 submission](https://www.kaggle.com/code/rushkiller/g0-arc2026-submission)（2026-09-30） |
| boristown（暗黒AGI） | NVARC の TTT pipeline（r=256、embed と lm_head も対象）を **SFT していない Qwen3.5-4B** で回す互換性実験 | 成績の記載なし | [notebook](https://www.kaggle.com/code/boristown/agi-arc-route-2-qwen3-5-4b-lora-compat)（2026-06-26、21 votes） |
| trnguynminhdoan | **Qwen3-4B-Base**（3.5 ではない）に LoRA r=16（q/k/v/o のみ）、28,448 records、max_seq 16384、889 step | 成績は不明 | [model arc2sfttra](https://www.kaggle.com/models/trnguynminhdoan/arc2sfttra)（2026-09-30）の `checkpoint_metadata.json` |
| nisshokuitsuki | Qwen3-8B を Nemotron の grid-direct trace 77,272 件で full SFT。TTT なし | 成績は不明 | [model](https://www.kaggle.com/models/nisshokuitsuki/qwen3-8b-nemotron77k-grid-direct)（2026-08-22） |
| omrisap | Qwen3.5-2B を NVARC の summary テキストで SFT（32k examples） | 成績は不明。grid 解答モデルではない | [HF](https://huggingface.co/omrisap/qwen35-2b-nvarc-summary-sft-b8)（2026-09-17） |
| Nabidnur | sorokin 4B をそのまま使い、offline SFT 用の script を同梱（128k SFT sequences） | 新しい base ではない | [HF](https://huggingface.co/Nabidnur/arc-agi-2-solver-qwen3-4b)（2026-09-22） |
| Ravindra | **sorokin 4B から追加 SFT** | 「データが易しすぎて、難しい ARC-AGI-2 タスクはほとんど改善しない」 | [discussion/733930](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/733930)（2026-08-11） |
| Koushik Rudra | NVARC の再学習を繰り返したと主張 | 「期待したスコアが出ない」（同じ設定の notebook でも 28〜29 止まり） | 同上（2026-08-09） |
| Adarsh (madarshbb) | (1) sorokin 4B を追加の合成データで学習、(2) 4B を小型 model に distill、を計画中 | 結果は未報告。「スコアを大きく上げる唯一の道は、合成データを増やして NVARC Qwen3 を追加学習すること」と発言 | [discussion/729743](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/729743)（2026-07-26） |
| Dominic | Qwen3.5-MoE 35B 系の post-train（Nex-N2-mini / Aquila-mini）を TTT なしで実行 | eval **0/64** | [discussion/732723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/732723)（2026-08-04） |
| nvbanana（CPMP / NVARC 本人のチーム） | 不明（「different weights」という推測あり） | LB 75.42（2026-09-30）。中身は締切まで非公開 | [discussion/729509](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/729509)、[discussion/724647](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/724647) |

- **[事実]** CPMP の発言: 「simple tweaks to our last year winning solution won't be enough to win this time」（[discussion/691081](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/691081)、2026-04-24）。
- **[事実]** cm391 によると、NVIDIA は Nemotron-SFT-ARC-AGI-v1（agent と tool の trace）で Nemotron Ultra を学習済み。nvbanana も agent / harness 系の SFT ではないかと推測している（[discussion/724647](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/724647)、2026-08-06）。**[未検証]**
- **[事実]** 公開された Qwen3.5 / Gemma 4 / Nemotron Nano / Granite 4.2 で、NVARC 規模（約 100 億 token 級）の grid SFT を行い、LB を報告したものは見つからなかった（Kaggle CLI の models / kernels 検索、HF の "arc" 検索、2026-10-01）。

---

## 4. 残り約 4 週間での実現可能性（compute 見積もり）

前提:
- **[事実]** L4 の bf16 dense peak は約 121 TFLOPS（sparsity ありで 242）。Kaggle の L4×4 は quota を 2 倍の速さで消費する（T4×4 での実測報告 [discussion/696364](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/696364)、公式説明は overview/upgraded-accelerators）。
- **[事実]** 2026-09-27〜29 には L4×4 の commit が数時間〜17 時間 queue に詰まった（[discussion/743927](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/743927)）。

**[解釈] 計算の前提:**
- quota 30h/週 → L4×4 の wall time で 15h/週 → **60 L4-GPU 時間/週**。
- 10/1〜11/2 で約 4.5 週 → 計 **約 270 L4-h**。提出用の dev 実行を差し引くと、学習に使えるのは **約 120〜150 L4-h**。
- 実効スループットは L4 1 枚あたり約 45 TFLOPS（MFU 約 37%、Unsloth bf16 LoRA を想定、**[未検証]**）。
- LoRA の FLOPs ≒ 4N/token、full FT ≒ 6N/token（N は non-embedding params）。

| 案 | 必要な FLOPs（概算） | L4-h（@45TF） | Kaggle 残 quota（約 135 L4-h）に収まるか | H100 換算（@約 350TF、MFU 35%） |
|---|---|---|---|---|
| A. Qwen3.5-4B に NVARC 全量 11.5B tok を LoRA | 4×3.6e9×1.15e10 ≒ 1.7e20 | **約 1,000** | ✗（約 13% 分まで） | 約 130 H100-h |
| A'. 同じく full FT（NVARC と同条件） | 約 2.5〜3e20 | 約 1,700 | ✗ | 約 230 H100-h（NVARC の実績は 864） |
| B. Qwen3.5-2B（non-embed 約 1.4B）に全量 LoRA | 約 6.4e19 | 約 400 | ✗（約 35% 分まで） | 約 50 H100-h |
| C. Qwen3.5-0.8B（non-embed 約 0.5B）に全量 LoRA | 約 2.3e19 | 約 140 | △（ほぼ全 quota を使う） | 約 18 H100-h |
| D. sorokin 4B に continued SFT（新規・難しめデータ 0.5〜1B tok、LoRA r=64〜256） | 0.7〜1.4e19 | 45〜90 | ○ | 6〜11 H100-h |
| E. 4B→小型への distill（logit KD、1〜2B tok） | 4B の forward + 生徒の学習 ≒ 2〜4e19 | 120〜250 | △〜✗ | 15〜30 H100-h |

補足:
- **[解釈]** 案 C は token 量なら quota に収まる。ただし NVARC の結果は 2B で 22.22、4B で 29.72 と model size が効いており、0.8B が 4B を超える見込みは薄い。
- **[解釈]** Kaggle は 1 session が 12h 上限なので、resume 可能な checkpointing が必須。queue の混雑で wall time はさらに読めない。
- **[未検証]** Colab Pro+ の A100/H100 は compute units の上限と可用性次第。H100 のクラウド価格を $2〜3/h とすると、案 A は $300〜400、案 A' は $500〜700（NVARC と同じ非効率な構成なら $1,700〜2,600）。お金で解決できる規模ではある。ただし実装（DFS の hybrid cache 対応、Megatron/FSDP 環境の構築）と検証に 1〜2 週間かかり、LB で効果を確認できる回数は 1 日 1 提出 × 残り数日しかない。

**[解釈] まとめ:** Kaggle quota だけで新しい base の 4B に NVARC 相当の SFT をするのは不可能。可能なのは「小さすぎる base に全量」か「4B に 10〜15% 分」のどちらかで、いずれも sorokin 4B（NVARC 全量で学習済み）に勝つ見込みは低い。

---

## 5. 推奨（期待値とコストの順）

1. **【推奨・低コスト】sorokin 4B を出発点に continued SFT（案 D）**
   - 理由: すでに 115 億 token 学習済みの重みを引き継げる。16t vocab、DFS、Unsloth の pipeline がそのまま動く。Adarsh の分析（TTT や推論の調整では頭打ち、データしか効かない）とも整合する。
   - リスク: Ravindra の報告どおり、易しいデータでは効かない。難しい puzzle（eval mix 系、ARC-AGI-2 eval の summary 由来）を選んで使う必要がある。NVARC の LR は 1e-7 まで decay しているので、再 warmup の設定に注意。
   - データ源: `nvarc-artifacts-puzzles` に含まれる未使用の program（126,901 から 103,253 を引いた差分は、整合性フィルタで落ちたものなので質が低い可能性あり）。自前で SDG を回す（gpt-oss-120b なら 15k tok/s/node が目安）。ARC-GEN-100K 等。
2. **【条件付き】Qwen3.5-4B で NVARC 全量を full FT（案 A')。外部 GPU 250 時間以上と 2 週間以上を確保できる場合のみ。**
   - 期待できる上乗せは不明。base の世代差より model size の差の方が効いた実績はある（2B → 4B で +7.5pt）が、同じ size で世代だけ変えた比較は存在しない。
   - DeltaNet を考慮した LoRA target、hybrid cache を使った DFS の作り直しが必要。
3. **【低】Qwen3.5-0.8B/2B に全量（案 B/C）、Granite 4.2-3B、Gemma 4 E4B**
   - 小型版は capacity 不足の見込み。Gemma は SWA と PLE の扱い、Nemotron Nano と LFM は license 上の不確実性がある。
4. **【低】distill（案 E）**
   - 速度は現状のボトルネックではない（Adarsh: 時間が余っても score が伸びない）。

**参考 [解釈]:** 上位 4 チーム（55〜83%）は、NVARC 系の knob 調整とは別のアプローチと推測されている（agent / reasoning、"different weights"）。上位を狙うなら、base 差し替えより、そちらの方向（Nemotron-SFT-ARC-AGI-v1 のような trace SFT）の調査に時間を使う方が期待値は大きい可能性がある。ただし 1 か月で再現できる根拠はない。

### 5.1 1 日で判断する go/no-go probe の例（Kaggle L4×4 を 1 session、quota 約 12〜16h）

**目的:** (a) 新しい base は同じ token 量で学習したとき val loss が良いか、(b) 新しい base で TTT と DFS が時間内に回るか、の 2 点を 1 日で判定する。

1. **データ:** `nvarc-augmented-puzzles` の nvarc_full と nvarc_training から shuffle して約 5,000 万 token（約 1.4 万サンプル）。val は NVARC と同じ `arc2_evaluation6`（NVARC は val loss と LB の相関が良好だったと報告、paper §3.5）。
2. **3 本を同条件で学習（各 約 1.5〜2h、1 本あたり L4×4 を DDP で使用）:**
   - (i) `Qwen3-4B-Thinking-2507-16t`（NVARC と同じ base）
   - (ii) `Qwen3.5-4B-Base-16t`（text のみ抽出。target に `linear_attn.in_proj_qkv/in_proj_z/out_proj` を追加）
   - (iii) sorokin 4B の continued SFT（同じデータ）を参考値として
   - いずれも LoRA r=64、同じ lr、seq 8192、bf16。
3. **計測:** 同じ token 数のときの val loss 曲線、tokens/s（学習）、prefill と decode の tok/s。
4. **TTT と DFS のスモークテスト:** (ii) について eval 10 puzzle で per-task TTT（NVARC 設定）→ DFS → re-score を通す。puzzle あたりの所要時間を NVARC 4B（12h / 240 タスク × 4GPU ≒ 1 タスク 12 分/GPU）と比べる。
5. **Go 条件（すべて満たす場合）:**
   - (ii) の val loss が (i) より明確に低い（目安で 5% 以上、seed 差を超える）
   - (ii) の TTT と DFS が puzzle あたり 12 分/GPU 以内に収まる
   - 全量学習用の外部 GPU（H100 で 150 時間以上）を確保できる

   **No-go の場合:** 新しい base は打ち切り、(iii) の continued SFT を「難しい subset」で本格化させる（案 D）。

---

## 6. 未検証・不明点のまとめ

- NVARC の TTT なしスコア。SFT と TTT の寄与を直接切り分けた ablation は公開されていない。
- `nvarc-*` dataset の license（unknown）。Claude の出力を含むデータを使って prize の対象になるか。
- Qwen3.5 / Nemotron Nano の hybrid cache で DFS の分岐・巻き戻しが実装できるか、およびその速度。
- Gemma 4 E4B の SWA 512 が ARC の性能に与える影響。
- L4 で Unsloth LoRA を使ったときの実効 MFU（ここでは 37% と仮定）。
- rushkiller G0 の LB スコア（eval exact@1 約 10% から推定すると、LB は 10% 前後か）。
- Kaggle の submission 実行が weekly quota を消費するかどうか（この調査では確認していない）。
- nvbanana と Tufa Labs の手法（締切後の writeup 待ち）。

## 7. 主な一次ソース一覧（すべて 2026-10-01 取得）

- NVARC paper / repo: https://github.com/1ytic/NVARC （`nvarc_2025.pdf`、`ARChitects/run_sft_4b.sh`、`ARChitects/sft_mg.yaml`、`ARChitects/cut_tokenizer.ipynb`、`ARChitects/qwen3_configs/vocab.json`）
- NVARC Kaggle writeup: https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc ／ Trelis による解説（2025-12-09）: https://trelis.substack.com/p/nvarc-2025-arc-prize-winners
- ARChitects 2024 paper: https://arxiv.org/html/2505.07859
- Kaggle datasets: sorokin/nvarc-synthetic-puzzles, nvarc-augmented-puzzles, nvarc-artifacts-puzzles（CLI の `datasets metadata` / `files`）
- Kaggle models: sorokin/qwen3_4b_grids15_sft139（7.27GB、2025-11-02）、sorokin/qwen3_2b_grids15_sft141（2.82GB、2025-11-02）、rushkiller/*、trnguynminhdoan/arc2sfttra、nisshokuitsuki/qwen3-8b-nemotron77k-grid-direct
- Kaggle discussions（arc-prize-2026-arc-agi-2）: 685142, 691081, 696364, 724647, 729509, 729743, 732723, 733930, 735058, 740268, 742796, 743880, 743927（取得には Kaggle web の内部 API `discussions.DiscussionsService/GetForumTopicById` を使用）
- LB: `kaggle competitions leaderboard arc-prize-2026-arc-agi-2 -s`
- HF: Qwen/Qwen3.5-{0.8B,2B,4B,9B}-Base、google/gemma-4-{E2B,E4B}、nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16、ibm-granite/granite-4.2-{3b,8b}、LiquidAI/LFM2.5-2.6B-Base の `config.json` と API、nvidia/Nemotron-SFT-ARC-AGI-v1 の README
- Unsloth Qwen3.5 fine-tune guide: https://unsloth.ai/docs/models/qwen3.5/fine-tune

## 追記 2026-10-28: LFM3-1.7B（Liquid AI・10-27 公開）

- 出典: https://www.liquid.ai/blog/lfm3 （ユーザーの共有「X で湧いていた・ベンチ特化では？」）
- 構造: 24 層 = gated short conv 13（kernel 7）＋ SWA 5（窓 256）＋ global attention 6・head ごとの gate・語彙 128K（Qwen の id 空間とは別）・文脈 256K。事前学習 22T ＋ mid 3.5T（agent の trace）→ SFT 1.75T → 長さの罰つきの RL → 6 本の専門 RL 教師から on-policy 蒸留 → agent RL
- 表（ブログの自社表・23 項目）: 平均 49.37 で Qwen3.5-9B（47.24）を上回るが、**項目の大半が agent / tool / 指示追従**（BFCL・WebArena・AutomationBench など）。**推論・知識の項では Qwen3.5-4B に負ける**（GPQA-D 63.4 対 75.8・HLE 道具なし 7.2 対 12.8・RULER 128K 65.6 対 84.6）。**数学・ARC の点は無い**・license の名前もブログに無い（LFM2.5 は売上制限つきの LFM Open License）
- この競技への含意: 回さない（SOFT）。①器の見込み: exp119 で Qwen3.5-9B 系 3 本が h1 の raw ~2・LFM3 は推論の項で Qwen3.5-4B より下 → 直答の器にならない ②NVARC 型（合成 SFT ＋ TTT）の器にするには全量の SFT のやり直しが要る（上の 10-01 の結論と同じ・期限に収まらない）。SWA 256 は 30×30 の盤（~1k トークン）を見渡せない層が 5 層ある ③新しい構造で vLLM 0.30 / 0.32 の対応は未確認。**再開の条件**: 1〜2B 級で ARC-AGI-2 か推論パズルの点が公表され、sorokin 4B（NVARC）に並ぶとき
