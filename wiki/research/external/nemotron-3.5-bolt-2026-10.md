# Nemotron 3.5 Bolt 74B-A9B 24GB（NVIDIA・2026-10-15）

> 調査 2026-10-16（ユーザー「NVIDIA から新しいモデルが発表されていたので、Colab で直答と 1 回書きを試してみれるようにしたい。期待しているのは、精度が若干下がって、速度が上がること」）。関連: [exp066](../../../experiments/exp066/README.md)（Colab の測定）・[base-model-candidates-30b-2026-10](base-model-candidates-30b-2026-10.md)（Gemma 4 31B・Muse Glimmer-30B）・[exp027](../../../experiments/exp027/README.md)（A3B / A4B の MoE）・[landscape-2026-10](landscape-2026-10.md)（Nemotron の ARC データ）・[dflash2-2026-10](dflash2-2026-10.md)

**要点（2026-10-16 時点）**
- **何か**: Nemotron 3.5 Super VL（120B-A12B）を Star Elastic で 74B-A9B に縮め、experts を 2 bit（IQ2_XXS）にして 24 GB に収めた**ローカル用**のモデル。Mamba-2 ＋ MoE ＋ attention の hybrid・画像と動画の入力つき
- **速度の公表値は batch 1 の手元の機械の値**（RTX Spark・llama.cpp）。Qwen3.8-27B（Q4 ＋ DFlash）の 28 TPS に対して 84 TPS（~3 倍）だが、Qwen3.6-35B-A3B（97）・Gemma 4 26B-A4B（101）より遅い。同時 20〜30 本の私たちの運用点の値は無い
- **精度の公表値に ARC・AIME・LiveCodeBench が無い**。GPQA Diamond 86.43（Qwen3.6-35B-A3B 83.40・Gemma 4 26B-A4B 79.61）・HLE 25.30 など agent 系が中心。**公表値は ARC の直答の当たりを予測しない**（Gemma 4 31B は AIME 2026 0.892 で ARC は 27B の 1/5・A3B の MoE は速度 1.7〜1.8 倍で当たりが 27B の 1/12〜1/24 —— exp027 / exp049）
- **L4（sm_89）にはそのままでは載らない**: 24GB 版の vLLM の経路は b12x の kernel（**SM120 / SM121 = Blackwell の RTX 系だけ**）。Colab の G4（RTX PRO 6000・sm_120）では動く公算・H100（sm_90）と Kaggle の L4 では動かない。L4 の経路は未確認（下の「L4×4 に載せるなら」）
- **public eval の汚染の疑い（未確認）**: NVIDIA の `Nemotron-RL-ARC-AGI-v1` は train の半分が public eval の task id 由来（[ideas](../../experiments/ideas.md) の RFT の節）。Bolt / Super 3.5 の RL の環境にこれが入ったかは書かれていない → ローカル eval の当たりが hidden より高く出うる

## 重み・版

- `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`（vLLM 用・ModelOpt の書き出し）: revision **c6cc2e8**（作成 2026-10-07・最終更新 2026-10-15）・safetensors 90 ファイル **24.1 GB**・gated ではない・ライセンス OpenMDW-1.1
- 同じ系列: `-24GB-GGUF`（llama.cpp / Ollama 用・IQ2_XXS 22 GB）・`-BF16`（量子化前・~148 GB）・`-24GB-LiLiCorr`（投機的デコードの drafter・revision 4c6a561・NVFP4 ~1 GB）・`-24GB-LiLiCorr-GGUF`・親は `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B`（BF16 / NVFP4）
- 学習の期間 2025-12〜2026-05（post-training のデータは 2026-05 まで）・Bolt の学習のトークン 80B

## 構造（config.json・`llm_config`）

- model_type `nemotron_h_puzzle`（architectures `NemotronH_Omni_Reasoning_V3`・`--trust-remote-code` の config）。**88 ブロック = Mamba-2 40・MoE 40・attention 8**
- hidden 4,096・attention は 32 head / **KV head 2 × 128**・**全 8 層が全体の attention**（sliding window なし）・vocab 131,072・max position 262,144（card は 256K。Unsloth の docs は 128K）
- MoE: 層ごとに experts 数（240 / 304 / 432）と中間の幅（1,536〜2,560）が違う（Star Elastic の router が予算で選んだ）・**top-k 9**（親は 22）・shared expert 1（5,376）・latent MoE（1,024）・sigmoid の router
- Mamba-2: 128 head × 64・state 128・groups 8・conv 4
- **KV は非常に軽い見込み**: 1 トークン = 8 層 × K/V × 2 head × 128 × 1 B（FP8）≈ **4 KB**（27B の直答で窓 ~8.6 万 × 同時 32 でも ~11 GB）。Mamba の状態は 1 本 ~84 MB（bf16・長さによらない）。実容量は exp066 の系列で測る（報告値でなく —— 30B 級の手順）
- 量子化（技術報告 表 2）: routed / shared experts = IQ2_XXS（2.0625 bit・17.5 GB）・Mamba の入出力の射影 = NVFP4（W4A16・2.47 GB）・attention・latent MoE・embedding・lm_head = Q8_0・router は F32。**重みだけの量子化**（Spark は重みの帯域が律速という前提）。2 bit の QAD（量子化を意識した蒸留・Jaccard の損失・26B トークン）で精度を戻した。報告自身が「意図的に強く損をする量子化・BF16 の精度に近づけるのが目的ではない」と書く

## 思考と出力の形式

- chat template（`<|im_start|>` 形式）: `enable_thinking`（既定 True）で生成の頭が `<|im_start|>assistant\n<think>\n`・False で `<think></think>`。**effort の knob は `medium_effort` だけ**（True で最後の user の発話の末尾に `{reasoning effort: efficient}` を足す）。xhigh に当たる物は無い（既定 = 最大）
- `<think>` = id 12・`</think>` = id 13（1 トークン）・EOS は `<|im_end|>`（11）と `</s>`（2）
- reasoning parser は repo の plugin `ultra_v3_reasoning_parser.py`（vLLM の `deepseek_r1` の派生・`--reasoning-parser-plugin` で読み `--reasoning-parser ultra_v3`）。`enable_thinking` False のときは全部を content に・`force_nonempty_content` で思考が閉じずに切れた本を content に回せる
- **思考の予算の knob は無い**（思考と答えが max_tokens を共有・例は 16,384）。vLLM の `thinking_token_budget` が ultra_v3 で効くかは exp066 の preflight で確かめる（Muse Glimmer は parser の都合で 400 だった）
- sampling: 温度 1.0・top_p 0.95（Super 3.5 VL の client の既定・top_k なし）

## vLLM で動かす（model card）

- vLLM は **nightly**（docker image `vllm/vllm-openai:nightly-77154ca6…`・wheel `0.32.0rc1.dev100+g77154ca61`・cu130・torch 2.13.0・flashinfer 0.7.0.post1）＋ `pip install b12x`（wheel の extra `[b12x]` で b12x 1.5.1）＋ `vllm download-kernels`・環境変数 `VLLM_USE_V2_MODEL_RUNNER=1`
- 主な引数: `--kv-cache-dtype fp8 --linear-backend b12x --moe-backend b12x --attention-backend FLASHINFER --mamba-backend flashinfer --mamba-ssm-cache-dtype bfloat16 --mamba-cache-dtype bfloat16 --mamba-cache-mode align --enable-chunked-prefill`・card の例は `--max-num-seqs 1`・TP 1
- 関係する PR（いずれも main に merge 済み）: #59604「ModelOpt の IQ2_XS / IQ2_XXS / Q8_0 を b12x で」（10-13・**SM120 / SM121 の GPU で**）・#57934「LiLiCorr の drafter」（09-25）・#37803「NemotronHPuzzle を有効に」
- **b12x**（PyPI 1.5.1）: 「DGX Spark・RTX Spark・Blackwell の RTX（RTX 6000 Pro・RTX 5090）向けの SM120 / SM121 の CuTe DSL と Triton の kernel 集。データセンター向けではない」。torch ≥ 2.12・nvidia-cutlass-dsl 4.8.0
- 技術報告の経緯: vLLM の GGUF の経路（`vllm-gguf-plugin`）でも本体の実行は llama.cpp と同等だったが、投機的デコードが 70% 遅かった → b12x に SM12x 向けの IQ2_XXS / Q8_0 の kernel を足した
- **投機的デコード** = LiLiCorr（DFlash の骨格 ＋ 候補の格子を並べ替える頭・1.13B・5 層・SWA 1,024・draft 7）。SPEED-Bench の受理長は同時 64・温度 1 で **4.25**（greedy 4.68）・数学 4.46・reasoning 4.45。MTP の層は無い（`num_nextn_predict_layers` 0）

## 公表値

技術報告 表 7（BF16 の Bolt と 24GB 版の差が量子化の損）:

| ベンチ | Super 3.5 120B-A12B | Bolt BF16 | **Bolt 24GB** | Qwen3.6-35B-A3B | Gemma 4 26B-A4B | Lightning 30B-A3B |
|---|---|---|---|---|---|---|
| GPQA Diamond | 90.78 | 88.83 | **86.43** | 83.40 | 79.61 | 75.57 |
| HLE（道具なし） | 31.84 | 28.73 | **25.30** | 19.56 | 17.42 | 10.47 |
| SciCode | 47.27 | 44.49 | **41.02** | 35.33 | 40.28 | 31.38 |
| AA-LCR | 68.81 | 67.38 | **64.06** | 61.06 | 57.56 | 49.19 |
| Terminal-Bench 2.1 | 61.94 | 53.93 | **50.98** | 44.38 | 37.22 | 23.46 |
| IFBench | 73.04 | 68.71 | **66.17** | 63.71 | 77.25 | 72.88 |
| GDPVal-AA-V2 | 34.48 | 31.13 | **28.47** | 25.75 | 15.33 | 18.26 |

- 2 bit の損（BF16 → 24GB）: GPQA −2.4・HLE −3.4・SciCode −3.5。**推論の重いベンチほど落ちる向き**
- 私たちの土台の Qwen3.8-27B はこの表に無い（速度の表にだけある）
- 速度（表 8・RTX Spark・llama.cpp・batch 1）: SPEED-Bench-Coding の TPS は Bolt（＋ LiLiCorr）83.99・Qwen3.6-35B-A3B（Q4 ＋ MTP）96.63・Gemma 4 26B-A4B（Q4 ＋ MTP）100.56・**Qwen3.8-27B（Q4 ＋ DFlash）28.26**。AA AgentPerf の再生の時間は 600.8 / 454.0 / 480.7 / 1,043.3 秒

## 私たちの運用点での見込み（未測定）

- **精度**: 公表値からは読めない。A9B は exp027 の A3B / A4B（直答の 120 推定 4.0 / 2.0・27B 47.3）より active が 3 倍で、GPQA も上だが、2 bit の量子化と「agent・道具・画像」に寄せた学習がどちらに効くかは不明 → exp066 で h1 の 33 タスクの直答と 1 回書きを測る
- **G4 の速度**: active 9B は 27B dense の 1/3 の計算・KV は 27B より軽い・ただし experts は 2 bit の重みをその場で戻す kernel で、batch 32 で計算が律速になると利得は縮む。exp027 の A3B は G4 で 27B の ~1.7〜1.8 倍（局面を揃えた値）
- **思考の長さ**: 「token efficiency」を QAD の第 2 段で狙っている（短い思考の向き）—— 当たりのトークンあたりの効率も記録する（Gemma 4 31B は思考が短く切れて負けた）

## L4×4 に載せるなら（未確認・exp066 で精度が見合ってから）

1. **GGUF ＋ `vllm-gguf-plugin`**（vLLM の GGUF の IQ2_XXS の kernel は従来から sm_89 でも動く経路）: hybrid（Mamba ＋ latent MoE）の GGUF を vLLM が読めるか・TP 4 で割れるか・速度は未確認
2. **llama.cpp の server**（CUDA・sm_89 可・4 枚に層で分割・連続バッチング）: 同時 20〜30 本の総スループットは vLLM より低い見込み・Kaggle の offline のビルドが要る
3. **BF16 → FP8 を自前で**（~74 GB）: L4×4（96 GB）に載るが残りは ~5 GB / 枚・量子化の前の重み 148 GB を Colab で扱う手間
4. 次の版の vLLM で b12x 以外の IQ2 の経路（Ada / Hopper）が入るのを待つ —— card の Model Summary は「Ampere・Hopper・Blackwell」と書くが、Software Integration は「Blackwell SM120 & SM121」だけで食い違う

## 出典（2026-10-16 取得）

- Model card: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB （API: https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB ・config / chat template / parser は repo の raw）
- 技術報告（PDF・2026-10-15）: https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf
- Research page: https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/
- NVIDIA blog（Super VL と Bolt の発表・2026-10-15）: https://blogs.nvidia.com/blog/nemotron-3-5-super-vl/ ・技術ブログ: https://developer.nvidia.com/blog/nvidia-nemotron-3-5-super-vl-powers-specialized-agents-with-multimodal-reasoning/
- Unsloth の docs（GGUF・必要メモリ）: https://unsloth.ai/docs/models/nemotron-3.5-bolt
- LiLiCorr の drafter: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr ・論文 https://arxiv.org/abs/2608.20530
- Star Elastic: https://arxiv.org/abs/2605.07182 ・QAD: https://arxiv.org/abs/2601.20088
- vLLM nightly wheel: https://wheels.vllm.ai/77154ca6116ae34cbfe314beef1016bde9b63989/vllm/ ・PR #59604: https://github.com/vllm-project/vllm/pull/59604 ・PR #57934: https://github.com/vllm-project/vllm/pull/57934 ・vllm-gguf-plugin: https://github.com/vllm-project/vllm-gguf-plugin
- b12x: https://pypi.org/project/b12x/ ・https://github.com/local-inference-lab/b12x
