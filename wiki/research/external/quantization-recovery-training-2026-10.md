# 量子化の精度を戻す学習（QAT・QAD・回復アダプタ）— 仕組みと、L4×4 の直答で効くか（2026-10）

> 調査 2026-10-16（ユーザー「量子化精度回復学習というのも気になるワードなので調べたい。なんしか精度を落とさず早くしたいよね」）。文献の調査は agent（general-purpose）・**本番の構成の確認（kernel・KV）は手元の L4 のログで**（exp060 の `server_M2.head.log`）。関連: [qwen38-27b-lowbit-2026-10](qwen38-27b-lowbit-2026-10.md)（Saluki・Bonsai 2・ISTA の GSQ）・[nemotron-3.5-bolt-2026-10](nemotron-3.5-bolt-2026-10.md)（2 bit の QAD）・[exp015](../../../experiments/exp015/README.md)（INT4 W4A16 の実測）・[exp036](../../../experiments/exp036/README.md)（L4 の直答の速度）

**要点**
- 「量子化精度回復学習」は 1 つの手法ではなく、**量子化で落ちた精度を、重み（か補助の重み）を学習し直して戻す**手法の総称。大きく ①丸め方・格子だけを学ぶ PTQ（学習は軽い）②QAT（量子化した状態で重みを学習・正解ラベルの CE）③**QAD = 量子化を意識した蒸留**（全精度の自分を教師にして、量子化した自分の出力分布を寄せる）④回復アダプタ（量子化した重みは凍結、LoRA だけ学習）
- 推論モデル（RL 済み）では **CE の QAT は PTQ より悪くなることがあり、蒸留（KL）が効く**（NVIDIA の QAD の論文: AceReason 7B の NVFP4 で AIME25 BF16 63.5 / PTQ 58.7 / **QAT 46.1** / QAD 62.0）
- **4 bit では学習なしの PTQ で 27B〜32B 級はほぼ損なし**が文献の相場（R1-Distill の W4A16: Qwen-32B 99.5%）。回復学習が要るのは 3 bit 以下 —— ただし私たちの側に **vLLM で sm_89 の 2〜3 bit を速く回す kernel が無い**（下）
- **私たちの L4×4 で効く上限は小さい**: 本番は同時 ~21 本・長い文脈で、1 歩に読む量の半分は KV（帯域の見積もり）。重みを FP8 → 4 bit にしても**上限 ~1.2〜1.25 倍**、3 bit で ~1.4 倍。前例の exp015 の INT4（PTQ）は G4 で 1.05 倍・ゲームの top-2 −4.33
- **本番の構成（L4 のログで確認）**: FP8 の重みは `MarlinFP8ScaledMMLinearKernel` = **重みだけ FP8・計算は bf16**（L4 に FP8 の演算を使わない経路）・KV は FP8（**scale 未校正の 1.0** の警告が出ている）。→ INT4 の W4A16 は**同じ Marlin の系統**で、重みを読む量だけが半分になる比べ方になる

## 1. 手法の地図

| 系統 | 何を学ぶか | データ・量 | 損失 | 代表の数字 |
|---|---|---|---|---|
| **PTQ（丸め・格子を学ぶ）** GPTQ・AWQ・GSQ・AQLM・QuIP# | 重みは更新しない。丸め・scale・格子の割り当てを層ごとに | 校正 128〜1k 例（GSQ-RCO の imatrix は 1,000 × 4,096 トークン） | 層の出力の再構成誤差 | ISTA の GSQ-RCO IQ3_S（3.5 bpw）で Qwen3.8-27B の AIME25 / LCB が全精度と同じ（[qwen38-27b-lowbit](qwen38-27b-lowbit-2026-10.md)） |
| **回転** QuaRot・SpinQuant | Hadamard 回転（固定か学習）で外れ値を均してから量子化 | 校正だけ | — | Bonsai 2 は固定のブロック 1,024 の Hadamard |
| **QAT** LLM-QAT・EfficientQAT・ParetoQ | 偽の量子化を入れ、STE で重み（か scale）を学習 | ParetoQ: 3〜4 bit は ~10B トークン・2 bit 以下は ~30B で飽和。EfficientQAT は 70B の 2 bit を A100 1 枚 41h | CE（ラベル） | Llama-3-8B の 5 タスク平均 FP 74.6 → 2 bit 71.2 / 3 値 69.0（ParetoQ） |
| **QAD（量子化を意識した蒸留）** NVIDIA | 量子化した生徒の全重みを、BF16 の教師との KL（T = 1）で | 0.3〜6B トークン（Super V1 ~0.3B・Nano 9B V2 ~6B）・LR 1e-6〜1e-5・データは SFT か、RL のプロンプトで教師に生成させた物 | logit の KL | NVFP4 の AIME25: Nemotron 3 Nano BF16 89.1 / PTQ 85.0 / QAT 83.3 / **QAD 87.9**。Bolt の 2 bit もこれ（26B トークン・Jaccard の損失 —— [nemotron-3.5-bolt](nemotron-3.5-bolt-2026-10.md)） |
| **on-policy の蒸留** | 量子化した生徒が自分で生成した列に、教師がトークンごとの KL を返す（検証器の報酬も） | 未確認 | KL ＋ 報酬 | 2.79 / 1.88 bit で MATH-500 の保持率 35% → 70%。**QAD だけだと長い生成でループしやすい**（量子化で増幅した exposure bias） |
| **PV-Tuning** | ベクトル量子化の符号（離散）と連続の値を交互に | — | KD | Llama-2 の 2 bit で初の Pareto 最適 |
| **回復アダプタ** | 量子化した重みは凍結・LoRA だけ | Recover-LoRA: 合成 ~10k 例の logit 蒸留で 12 ベンチ中 9 で 80〜95% 回復。Apple の「quality recovery adapters」。torchao の QAT ＋ LoRA で Gemma3-4B の GPQA の劣化の 66.9% 回復 | KD / CE | vLLM で LoRA のまま回すと重い → int4 に merge して量子化し直すのが前提 |
| **Gemma 3 の QAT** | ~5,000 歩・量子化前の確率分布を目標に（実質は蒸留） | — | soft target | Q4_0 の perplexity の劣化を 54% 減 |
| **3 値の蒸留** BitDistill | SubLN ＋ attention の蒸留 ＋ 継続の事前学習 → 3 値に | 未確認 | attention 分布 ＋ logit の KD | タスク別で FP と同等の主張 |

推論モデルに固有の知見（文献）:
- **難しいほど落ちる**: W4A16（AWQ / GPTQ）は 32B 級でほぼ損なし（QwQ-32B で −0.8〜−0.9）。**W3 は 32B でも −3.9〜−6.9・Qwen3-8B で −13〜−14.5**。KV は 4 bit でほぼ損なし・3 bit で −2.4〜−7.4。**W3 や W4A4KV4 では出力が長くなる**（arXiv 2504.04823）
- **PTQ は考えすぎを増やす**: 3 bit の AWQ の 1.5B で、外れ 265 のうち 139 が「推論の途中で正解が出ていたのに最終の答えにしなかった」（2606.00206）—— 私たちの直答の「思考の上限に当たる率」が上がる向き
- 低ビットで QAT を効かせる条件: KD を目的関数に・PTQ から初期化・校正のドメインを学習データに揃える（2601.14888）。FP4 の誤差は数字・演算子など**エントロピーの低いトークンに集中**（ReQAT・2606.15682）—— ARC の直答の答え（数字のグリッド）がまさにこれ
- 校正データのドメインが効く: 3 bit の 1.5B で WikiText → Numina-Math に替えただけで +9.8（2504.04823）

## 2. Qwen3.8-27B 周りの 2026 年の版（詳細は [qwen38-27b-lowbit](qwen38-27b-lowbit-2026-10.md)）

- **Ternary Bonsai 2 27B**（Prism ML・09 月）: 3 値 ＋ Hadamard。**学習の方法は白書に書かれていない**（QAT か蒸留か・トークン数・データとも未確認）。xhigh では AIME25 96.67 → 95.00 とほぼ損なし、**medium にすると差が開く**（agent の白書の読み: AIME25 86.25 → 74.58・GPQA 84.34 → 75.56 —— 量子化の損は長い思考の予算に隠れやすい）
- **ISTA の GSQ-RCO**: 学習なしの PTQ（格子は勾配で学ぶが重みは更新しない）。IQ3_S で全精度並み・vLLM 用の 3Bit-GSQ もある
- **Underdog Saluki**: GSQ-RCO の上に道具の呼び出しを保つ校正。学習の有無は未確認・数学は 82〜85% に落ちる
- **Nemotron 3.5 Bolt**: 2 bit の QAD（26B トークン・Jaccard）
- Qwen 公式の QAT の checkpoint は見つからない（未確認）。私たちの重み `mikedan7/qwen3-8-27b-fp8-official` は公式の FP8 の写し

## 3. L4×4 の直答で効くか（いちばん大事）

**本番の構成（exp060 の `server_M2.head.log`・vLLM 0.30・L4・MTP 2）**:
- `Selected MarlinFP8ScaledMMLinearKernel for Fp8LinearMethod` ＋ 警告「GPU に FP8 の演算の native の対応が無い → **重みだけ FP8 の Marlin**」→ 計算は bf16・重みを読む量だけ FP8 の利得
- KV: `kv_cache_dtype=torch.float8_e4m3fn`・FlashInfer・**「KV の scale 1.0（未校正）」「q / prob の scale 1.0 で精度に問題が出うる」**の警告
- （agent の報告の「sm_89 では block-128 の FP8 が Triton に落ちる」は**私たちの経路には当たらない** —— 実際は Marlin）

**1 歩に 1 枚が読む量（帯域だけの見積もり・未測定）**: Qwen3.8-27B は 64 層 = linear attention（GDN）48 ＋ 全 attention 16・KV head 4 × 256。TP4・同時 21〜25 本・平均の文脈 3〜4 万で
- 重み: FP8 ~6.7 GB（W4A16 なら ~3.8 GB・3 bit ~2.6 GB）
- KV（FP8）: 8 KB / トークン / 枚 × 文脈 × 本数 ≈ **~6〜7 GB**（BF16 KV ならその倍）
- GDN の状態: ~0.15 GB / 本（fp32）÷ 4 × 本数 × 読み書き ≈ ~1〜2 GB
- → 計 ~14〜15 GB / 歩。**重みを 4 bit にして ~0.8 倍（上限 ~1.2〜1.25 倍の速さ）・3 bit で上限 ~1.4 倍**。実際の歩は帯域のモデルより遅い（計算・prefill の割り込み・通信）ので利得はさらに小さい
- **KV はすでに FP8**（agent の「先に KV を FP8 に」は済み）。残る KV の手は sub-4-bit の KV（文献で 4 bit はほぼ損なし・3 bit で −2〜7）か、KV の scale の校正（未校正の 1.0 の警告 —— 精度の側の手）

**kernel の手持ち（vLLM 0.30・sm_89）**:
- W4A16: **Marlin**（同じ系統・batch 16〜32 まで FP16 比 ~4 倍の性能を保つ kernel・64〜128 で下がる）。MTP 2 の検証は実効の batch が 本数 × 3 ≈ 60 になり伸びが鈍る（推論）。L4 での W4A16 対 FP8 Marlin の実測は無い（exp015 は G4）
- 3 bit: ISTA の 3Bit-GSQ は vLLM 0.27.1 ＋ パッチで serve できる（card）。sm_89 でどの kernel に乗るかは未確認
- 2 bit・3 値（GGUF の IQ2・Bonsai の PTQ1_0）: vLLM の GGUF は「highly experimental」（削除の RFC も）・Bonsai は llama.cpp の fork だけ → **私たちの経路では回せない**
- **空いたメモリ**: FP8 → W4A16 で 1 枚 ~3 GB（4 枚で ~12 GB）が KV に回る（FP8 KV で ~39 万トークン分・30〜60k の要求で 6〜13 本分）。ただし本数を増やすと KV を読む量も比例して増えるので、総スループットの伸びは 1 割強（agent の見積もり）

## 4. この予算でできるレシピ（Colab H100 / G4 で数十 GPU 時間）

- **PTQ（学習なし）**: llm-compressor の GPTQ / AWQ の W4A16。27B は H100 1 枚で数時間の見込み（未確認）。**校正データは推論の領域に揃える**（自分の直答の思考の列が候補）。既製の `RedHatAI/Qwen3.8-27B-INT4`（AWQ ＋ GPTQ・exp015 で使用）もある
- **QAD の費用**（agent の計算）: 1 トークン ≈ 8N FLOP（生徒の forward ＋ backward 6N ＋ 教師の forward 2N）→ 27B で 0.3B トークンは H100（MFU 40%）で **~45 GPU 時間**。数十 GPU 時間の予算では 0.1〜0.3B トークンが上限（NVIDIA の実績の下端）。全パラメータの QAD は Adam ＋ 教師で ~430 GB → GPU 1 枚に載らない。載る形は ①教師の top-k の logit を先にオフラインで計算 → LoRA-QAT（torchao / Unsloth）②EfficientQAT の Block-AP（ブロック単位・1 枚で回る）③ModelOpt の QAD（複数 GPU 前提）
- **データ**: 全精度の自分が生成した推論の列（QAD・Recover-LoRA・on-policy の蒸留で共通）。長い生成のループを抑えるには on-policy が要る。RL 済みの Qwen3.8 には CE の QAT より KD
- **hybrid と MTP の罠**:
  - GDN の `in_proj_a` / `in_proj_b`（出力 48 次元）・`conv1d`・`A_log`・`dt_bias`・norm は量子化しない（Bonsai も多くの有志の版も全精度で残す）。linear_attn 全体を BF16 で残す版もある
  - **MTP の head は ignore に入れ BF16 で付け直す**（量子化したり落としたりすると受理率 0% で MTP なしより遅い —— ISTA の 3Bit-GSQ は MTP を外している）。私たちの本番は MTP 2 込みで速度を稼いでいる
  - LoRA の回復アダプタは merge してから量子化し直す（vLLM で LoRA のまま回すと遅い）

## 私たちにとっての意味（確度つき）

1. **重みを 4 bit にしても直答の速度の上限は ~1.2 倍**（帯域の見積もり・未測定・確度 中）。KV はすでに FP8。「精度を落とさず速く」の大きな塊は重みの量子化には無い
2. **4 bit なら回復学習は要らない公算**（27B〜32B の W4A16 の PTQ で 99% 前後・確度 中）—— ただし exp015 で既製の INT4 がゲームで −4.33 だった。**直答で INT4 を測った記録は無い** → まず「既製の INT4 の直答の当たり（Colab h1）× L4 の速度（exp062 のリグ・Marlin 同士）」を測るのが安い。損が出たら初めて回復学習を考える
3. **3 bit 以下の回復学習は、vLLM の sm_89 で速く回す経路が無いので速度として回収できない**（確度 高・vLLM の対応の状況について）。例外の候補は ISTA の 3Bit-GSQ（vLLM で読めるが kernel と MTP なしの速度が未確認）
4. **量子化の損は長い思考の予算に隠れやすい**（Bonsai の xhigh ≈ 損なし・medium で −12）。私たちの本番は 12h の打ち切りで思考を縮める運用（強制回答）なので、**本番の運用点の予算で測る**こと（確度 中）
5. **回復学習をするなら**: 自分の直答の列を教師の出力として KL（QAD）・LR 1e-6〜1e-5・0.1〜0.3B トークン（~15〜45 H100 時間）・長い生成には on-policy の蒸留を足す。予算には収まるが、得られる速度の上限は 1. で決まる（確度 中・費用は推定）
6. **KV の scale の校正**（vLLM の未校正の警告）は速度ではなく精度の手。FP8 KV の損が直答に出ているかは測っていない（Qwen3.5-27B で AIME25 などの劣化は最大 0.7 —— vLLM のブログ）

## 出典（2026-10-16 取得・日付が分かる物は付記）

- QAD（NVIDIA・2026-01-27）: https://arxiv.org/html/2601.20088v1 ・ModelOpt の QAT / QAD: https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html
- GSQ（2026-04-20）: https://arxiv.org/abs/2604.18556 ・ParetoQ: https://arxiv.org/html/2502.02631v2 ・EfficientQAT: https://arxiv.org/abs/2407.11062 ・PV-Tuning: https://arxiv.org/abs/2405.14852 ・BitDistill: https://arxiv.org/abs/2510.13998
- on-policy の蒸留（2026-09-22）: https://arxiv.org/abs/2609.26708 ・QAH（2026-08-21）: https://arxiv.org/abs/2608.20953 ・Reasoning-QAT（2026-01-21）: https://arxiv.org/abs/2601.14888 ・ReQAT（2026-06-14）: https://arxiv.org/abs/2606.15682 ・Recover-LoRA（2026-06-02）: https://arxiv.org/abs/2606.04238 ・考えすぎ（2026-05-29）: https://www.alphaxiv.org/abs/2606.00206
- Quantization Hurts Reasoning?: https://arxiv.org/html/2504.04823v2 ・Give Me BF16 or Give Me Death: https://arxiv.org/html/2411.02355v3 ・Marlin: https://arxiv.org/abs/2408.11743
- Apple の回復アダプタ: https://arxiv.org/pdf/2507.13575 ・Gemma 3 の QAT: https://developers.googleblog.com/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/ ・torchao の QAT（2026-03-04）: https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/ ・Unsloth の QAT: https://unsloth.ai/docs/blog/quantization-aware-training-qat
- vLLM の FP8 KV のブログ（2026-04-22）: https://vllm.ai/blog/2026-04-22-fp8-kvcache ・vLLM の GGUF の docs: https://docs.vllm.ai/en/v0.23.0/features/quantization/gguf/
- Qwen3.8-27B の config: https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json ・公式 FP8: https://huggingface.co/Qwen/Qwen3.8-27B-FP8
- 有志の版の注意（MTP・GDN の層）: https://huggingface.co/sakamakismile/Qwen3.8-27B-MTP-NVFP4 ・https://huggingface.co/Avesed/Qwen3.8-27B-INT4-W4A16
- 本番の構成の確認: `experiments/exp060/runs/commit_v1/server_M2.head.log`（2026-10-14・vLLM 0.30.0・L4）
