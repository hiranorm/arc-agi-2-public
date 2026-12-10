# 30B 級の土台モデルの候補 — Gemma 4 31B と Muse Glimmer-30B（2026-10-13）

> 調査 2026-10-13（ユーザー「RedHat が出していた gemma-4-31B-it-FP8-block を試すのはどうか」→ exp049 →「AIME 2026 で同じくらいの規模の Muse-Glimmer-30B」→ exp050 →「調査したモデルの内容を research に資料作成しておいて」）。関連: [exp049](../../../experiments/exp049/README.md)・[exp050](../../../experiments/exp050/README.md)・[exp027](../../../experiments/exp027/README.md)（Gemma 4 26B-A4B・Qwen3.6-35B-A3B）・[landscape-2026-10](landscape-2026-10.md)・[dflash2-2026-10](dflash2-2026-10.md)

**結論（2026-10-13 時点）**: Gemma 4 31B は h1 の 33 タスクで直答 raw 3.33（27B 18.0）→ 見送り（SOFT・exp049）。Muse Glimmer-30B は公表値が Qwen3.6-27B と並び KV が軽い構造だが、**exp050 で h1 の直答 raw 5.5（27B 18.0）→ 見送り（SOFT・10-14）**。G4 の速度は 27B の ~1.5 倍（局面を揃えた比）・KV 使用率 2 割（実容量 ~11M）と軽さは実測で確かめたが、この運用点（xhigh・61k）では当たりの差を埋めない（損の主経路は 61k に収まらない本）。**AIME などの公表値は ARC の直答の当たりを予測しない**（Gemma 4 31B は AIME 2026 0.892 でも ARC は 27B の 1/5）—— 候補は必ず h1 で測る

## 比べた物差し（AIME 2026・llm-stats・2026-10-13 取得）

| モデル | AIME 2026 | 規模 | 備考 |
|---|---|---|---|
| Muse Glimmer-30B（Meta） | 0.947 | 30B（dense） | 9 位 |
| Qwen3.6-27B | 0.941 | 28B | 12 位 |
| Qwen3.6-35B-A3B | 0.927 | 35B（MoE） | exp027 で直答 120 推定 4.0 |
| Gemma 4 31B | 0.892 | 31B（dense） | exp049 で raw 3.33 / 33 |
| Gemma 4 26B-A4B | 0.883 | 25B（MoE） | exp027 で直答 120 推定 2.0 |

- 私たちの土台の **Qwen3.8-27B はこの表に無い**（同じ物差しで比べられない）
- 上位は GLM-5.2（0.992）・Inkling（0.971）など 300B〜1T 級。ARC-AGI-2 の値はどのモデルにも載っていない

## Gemma 4 31B（`RedHatAI/gemma-4-31B-it-FP8-block`）

- **重み**: Google の gemma-4-31B-it（2026-04-02 発表・Apache 2.0）を RedHat が LLM Compressor で量子化（FP8_BLOCK: 重み 128×128 ブロック・活性は 128 のグループで動的）。31.3B（FP8 29.3B ＋ BF16 2.0B = 画像の tower・embedding・出力の head）。repo の作成 2026-04-03・最終更新 2026-08-13（revision d7242548）
- **公表値**（RedHat のカード・thinking あり・量子化後）: GPQA Diamond 86.87・AIME 2025 87.50・MATH-500 88.07・MMLU-Pro 87.01（元のモデルの 100% 前後を保つ）。thinking なし の LiveCodeBench v6 73.52
- **構造**（config）: 60 層 = sliding window 1,024 が 50 層 ＋ 全体 10 層（5:1 の繰り返し）。sliding の層は KV head 16 × 256・全体の層は KV head 4 × 512（`attention_k_eq_v`）。vocab 262,144・max position 262,144
- **思考**: chat template の `enable_thinking`（system の先頭に `<|think|>` を入れる）の **ON / OFF だけ**。Google の公式文書は "high / low" の固定のパラメタを置かない方針で、低くしたいときは system の指示（"LOW" の例・思考 ~20% 減）。Bedrock の `reasoning.effort`（low / medium / high）はプラットフォーム側の機能の公算（中身は未確認）。vLLM は `--reasoning-parser gemma4`
- **chat template**: Google の 31B の HF の最新（842da37・2026-07-20）は、exp027 で使った 26B-A4B の版と同じ中身（sha 一致）。RedHat の repo の版は 1 バイト違い
- **exp049 の実測**（h1 の 33 タスク・直答・思考 61k・G4）: raw 3.33（27B 18.0・Gemma だけの当たり 0）。1 要求の思考は中央値 11.4k・最大 16.5k で上限に一度も届かず、**検討の途中で思考が終わる本が多い**（原因がモデル自身か vLLM の thinking budget × gemma4 parser かは未分離）。トークンあたりの当たりは 27B の ~0.68 倍。G4 の速度は局面を揃えて 27B の ~0.8 倍。KV は vLLM の報告値 445k だが、系列で測った実容量 ~1.5M（27B と同程度 —— 報告値は sliding window の解放を見込まない最悪値）
- 外部の利用: ARC-AGI-3 Milestone 1 の 2・3 位が Gemma-4-31B の VLM 系（1 位は Qwen 3.6 27B）—— [landscape-2026-10](landscape-2026-10.md)

## Muse Glimmer-30B（`meta-models/Muse-Glimmer-30B`）

- **重み**: Meta（Superintelligence Lab）が 2026-08-10 に公開・Apache 2.0。上位の Muse Spark からの蒸留。29.8B（BF16・59.6 GB）= 画像の encoder（ViT-G/14・~1.8B）＋ text の decoder（~28B）。repo の revision a4e59da（2026-08-11）
- **量子化の版**: `RedHatAI/Muse-Glimmer-30B-FP8-block`（32.8 GB・重み・活性とも FP8・画像の tower と embedding は BF16・revision 1deb4641・2026-09-18）・NVFP4（Blackwell 専用）・Meta 公式の 4-bit（K-Quant・GGUF / ExecuTorch）。**RedHat の repo の chat template は古い版**（effort の言い換え・日付の kwargs が無い）
- **構造**（config）: dense・52 層・hidden 6,656・FFN 19,968・attention 32 head / **KV head 2 × 128**・[local, local, local, global] の繰り返し = sliding window 2,048 が 39 層 ＋ 全体 13 層（全体の層は RoPE なし = iRoPE）・vocab 202,048・max position 131,072 → **長い文脈の KV は全体の 13 層 × KV head 2 だけで、27B より軽い見込み**（実測は exp050）
- **思考**: system の「Reasoning strength: low / medium / high / xhigh.」。template（Meta の最新）は kwargs `reasoning_strength`（既定 high）を受け、system に書かれた "Reasoning effort" を "Reasoning strength" に言い換える。既定で今日の日付を system に入れる（`current_date` で固定できる）。出力は ATEM の形式（思考 = `<|start|>assistant to=self<|message|>…<|eom|>`・答え = `<|start|>assistant<|message|>…<|eot|>`）
- **vLLM**: PR #51655（2026-08-14 に main へ merge）で model・`muse_glimmer` の reasoning parser と tool parser・DFlash の drafter。0.29.0 のリリースノートに "fixes for Muse-Glimmer" → **手元の 0.30 で動く公算**（Kaggle の wheelhouse も 0.30）。recipe: reasoning parser と tool parser は**一緒に**使う（parser が skip_special_tokens を切る —— 切らないと印が消えて思考と答えが混ざる）・`--generation-config auto`・sampling は温度 1.0・top_p 0.95・top_k 64（greedy は避ける）・max_tokens は大きめに（最後の channel が閉じる前に切れると content が空）
- **投機的デコード**: DFlash の drafter（`meta-models/Muse-Glimmer-30B-assistant`・5 層・block 16・`num_speculative_tokens` 15）。RTX 5090 で 74.9 → 233.4 tok/s（3.1 倍・単一要求の値）。L4×4 の同時 20〜30 本で効くかは未測定（DFlash2 の調査では同時が多いと効きにくい見込み —— [dflash2-2026-10](dflash2-2026-10.md)）
- **公表値**（Meta の自己申告・High・Gemma4-31B / Qwen3.6-27B と並べた表）: AIME 2026 94.7 / 89.2 / 94.1・GPQA Diamond（AA）83.5 / 85.7 / 84.2・SWE-Bench Verified 76.0 / 66.6 / 77.2・HLE Text 22.0 / 23.6 / 23.1・AA-LCR 80.0 / 68.3 / 73.3・IFBench 77.0 / 76.0 / 70.8。第三者の再現は未確認
- **L4×4 での見込み**（未測定）: FP8-block 32.8 GB は TP4 で 1 枚 ~8 GB・残りは KV。dense 28B の計算は 27B と同じ桁で、MTP は無い（DFlash の drafter はある）
- **exp050**: h1 の 33 タスク・直答・reasoning_strength xhigh・思考 61k で **raw 5.5**（27B 18.0）→ 見送り（SOFT）。**vLLM 0.30 の thinking_token_budget は muse_glimmer の parser で使えない**（budget つきの要求は 400）→ /v1/completions の 2 段で強制を自前で書いた（exp050 の mgforce）。**答えの channel は `<|start|>assistant to=user<|message|>`**（template どおり・`to=` なしではない）。`<|eom|>` は EOS に入っていない。思考は 52% が 61k の上限まで（27B 39%）・G4 の生成は局面を揃えて 27B の ~1.5 倍・同時 32 で KV 使用率の最大 19.5%（系列で測った実容量 ~11M = 報告値 5.2M の ~2 倍）。再開するなら reasoning_strength を下げるか上限を延ばす

## 次に候補を探すときの手順（この 2 本から）

1. 公表値（AIME・GPQA）は足切りに使わない・上げる理由にもしない —— h1 の 33 タスクの直答（~5〜15 units）で測る
2. vLLM 0.30 の対応（model と reasoning parser）・思考の強さの knob・thinking budget が parser で効くか（preflight の予算 64）を先に確かめる
3. 思考の長さの分布と**終わり方**（まとめで終わるか・途中で切れるか）を必ず見る（exp049 の即時監査）
4. KV は vLLM の起動時の報告値でなく、系列（生成の積分 ÷ 使用率の増分）で実容量を測る

## 出典

- RedHatAI/gemma-4-31B-it-FP8-block: https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block （API: https://huggingface.co/api/models/RedHatAI/gemma-4-31B-it-FP8-block ）
- google/gemma-4-31B-it config: https://huggingface.co/google/gemma-4-31B-it/raw/main/config.json
- Gemma 4 Prompt Formatting（思考の ON / OFF・LOW の指示）: https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4
- Introducing Gemma 4 models on Amazon Bedrock（effort low / medium / high）: https://aws.amazon.com/jp/blogs/machine-learning/introducing-gemma-4-models-on-amazon-bedrock/
- Gemma 4 31B のベンチマーク（DataLearner・Artificial Analysis）: https://www.datalearner.com/en/ai-models/pretrained-models/google-gemma-4-31b/analysis ・ https://artificialanalysis.ai/ja/models/gemma-4-31b
- AIME 2026 leaderboard（llm-stats・2026-10-13 更新）: https://llm-stats.com/benchmarks/aime-2026
- meta-models/Muse-Glimmer-30B（model card・config・template）: https://huggingface.co/meta-models/Muse-Glimmer-30B ・ https://huggingface.co/meta-models/Muse-Glimmer-30B/raw/main/config.json
- RedHatAI/Muse-Glimmer-30B-FP8-block: https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block
- vLLM recipe: https://recipes.vllm.ai/meta-models/Muse-Glimmer-30B
- vLLM PR #51655: https://github.com/vllm-project/vllm/pull/51655 ・ v0.29.0: https://github.com/vllm-project/vllm/releases/tag/v0.29.0 ・ v0.30.0: https://github.com/vllm-project/vllm/releases/tag/v0.30.0
- vLLM docs（muse_glimmer）: https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/muse_glimmer/
- 二次の報道: https://aiweekly.co/alerts/meta-releases-muse-glimmer-30b-open-weights-for-local-agents
