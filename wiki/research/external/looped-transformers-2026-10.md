# Looped Transformer（重み共有の反復・recurrent depth）を ARC-AGI-2 に使えるか（2026-10）

> 関連: [research](../index.md) · [landscape-2026-10](landscape-2026-10.md) · [arc-prize-2025-solutions](arc-prize-2025-solutions.md) · [small-model-candidates-2026-10](small-model-candidates-2026-10.md) · [sota-models](sota-models.md) · [papers](../papers/index.md) · [AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-04（subagent による Web 調査。arXiv の abstract / HTML、GitHub API、arcprize.org の `v2.json`・`models.json` を直接取得した。原文は保存していない）

表記: **[事実]** = 一次情報で確認できたもの（URL と日付つき）。**[解釈]** = 筆者の推論・概算。**[未検証]** = 確認できていない、または伝聞。
前提（依頼時点）: 我々は NVARC（Qwen3-4B・16 token 語彙・full SFT・タスクごとの LoRA TTT・DFS）を fork しており、public LB は約 30%。金線は約 33.9%（+4pt ≒ 120 問中 5 問）。hidden の rerun は 240 タスクを 4×L4・12h で処理し、NVARC だけで予算の約 104% を使う（[AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md)）。2 本目の生成器として Qwen3.8-27B による program synthesis（PS）を組み込み中。

---

## 0. TL;DR

1. **[解釈] この大会（final 2026-11-02）の LB を伸ばす手段としては、looped / recursive モデルを見送る（SOFT）。** 理由は次の 3 つで、どれも 2025 年の TRM の結論（[arc-prize-2025-solutions §4.1](arc-prize-2025-solutions.md)）を 2026 年の新しいモデルが覆していない。
   - (a) 小型 looped モデルの最良値でも、public eval で 24〜25%。しかもこれは eval の demo を学習に混ぜ、1000 aug で投票した条件での値。TRM はこの条件の public eval 22% が Kaggle で 10.83% に落ちた。
   - (b) NVARC と同じ「transduction + TTT + aug 投票」の系統なので、NVARC が外すタスクと当てるタスクが重なりやすい。2025〜26 年の実測では、NVARC への上乗せは 0〜2 問だった。
   - (c) 4×L4 の時間に空きがない。NVARC が ~104%、27B の PS が 6〜8h を取り合っている。
2. **[事実] 2026 年に出た ARC 向け looped モデル**（いずれも public eval・pass@2・TTT あり。hidden での検証はない）。
   - DRM 14M: ARC-AGI-2 で 24.9%（NVARC の合成データで事前学習）。https://arxiv.org/abs/2604.18839 （2026-04-20）
   - TraceViT 18M: 24.3%。https://arxiv.org/abs/2607.29586 （2026-07-31）
   - LoopViT 18M: 14.2%。https://arxiv.org/abs/2602.02156 （2026-02-02）
   - URM: pass@1 で 16.0%。https://arxiv.org/abs/2512.14693 （2025-12-16）
   - DRM の論文では、同じ表の NVARC 4B が 22.6% だった。
   - ARC Prize の verified（semi-private）にある looped 系は、TRM の 6.25% と HRM の 2% だけ（arcprize.org `v2.json`、generatedAt 2026-10-01）。
3. **[事実] ノートにあった未検証の主張を確認した結果:**
   - **ARCANA の「48M で 32.5%」は論文の HTML に実際に書かれている。** ただし ARCANA は looped モデルではなく、小さな neural 部品を組み合わせた multi-agent の program synthesis。さらに次の不審点がある。**採否の根拠には使わない。**
     - semi-private に何で到達したのかが書かれていない。
     - NVARC を「660M・24.0%」と誤記している。
     - 32.5% と 35.8% が食い違っている。
     - コードを公開していない。
   - **PTRM は ARC-AGI-2 で pass@2 が 9.72% → 9.72% と動いていない。** pass@1 は 7.36 → 8.47 に上がった。
4. **[解釈] 大型の looped LM（Ouro 1.4B / 2.6B）を NVARC の base に差し替える案は、Kaggle の推論時間を悪くする。** looped モデルが減らすのはパラメータ（メモリ）で、FLOPs ではない。Ouro-1.4B は 4 回ループするので、token あたりの計算は Qwen3-4B の約 1.4 倍、Ouro-2.6B では約 2.8 倍になる。そのうえ ARC で使った実績がなく、語彙の縮小・SFT（8×H100 で 6〜13 日）・DFS の書き直しが要る。
5. **[解釈] DGX Spark（GB10）しかない場合は、学習系の案をすべて見送る。** TRM 級の事前学習（H100 で 190〜290 時間）でも、Spark では数か月かかる計算になる。8×H100 があり、かつ本線と並行して空いている場合に限り、§5.2 の DRM 試験（約 1 週間、ゴー/ノーゴーの線つき）を副次的な賭けとして置ける。成功確率は低い（[解釈] 10〜15%）。
6. **最大の不確実性**
   - looped 系の public eval → hidden の落ち方は、TRM の 1 点（22 → 10.83）しか実測がない。DRM / TraceViT でも同じように落ちるかは分からない。
   - looped 系が大きな grid（NVARC が時間切れになる領域）で当たるかどうかのデータはない。

---

## 1. 既存ノートとの差分（新しく分かったこと）

既存ノートで扱っている内容:
- [landscape-2026-10](landscape-2026-10.md): TRM の LB は約 10%。CPMP が「他の recursive model も TRM を超えなかった」と発言。Adarsh の実測で上乗せは 1〜2 問。
- [arc-prize-2025-solutions](arc-prize-2025-solutions.md): NVARC の TRM の unique solve は 2〜3 問で、選択で拾えたのは約 1 問。McGovern の TTA は semi-private 6.67%。
- [papers/index](../papers/index.md): PTRM・What Limits・ARCANA を abstract レベルで記載。

このノートで新しく加えたもの:
- **looped 系の分類**（§2）。小型の再帰 solver（TRM 系）と、大型の looped LM（Ouro / Huginn 系）は別物として扱う必要がある。
- **2026 年の ARC 向け looped モデルの数値と評価条件**（§3）: DRM・TraceViT・LoopViT・URM。加えて「public eval の数字がどこまで水増しされているか」（eval の demo を共同学習に入れていること、1000 aug 投票、ACT の反復回数）を整理した。
- **未検証だった主張の確定**: ARCANA（数値は実在するが信頼性が低く、そもそも looped ではない）、PTRM（pass@2 は不変）。
- **ARC-GEN の generator と public eval 120 の重なりが 0 であることを実測**（§3.3）。TraceViT の 24.3% は、少なくとも ARC-GEN 経由の eval 混入ではない。
- **Ouro / Huginn / 後付け loop の計算量**と、4×L4 の時間予算での損得（§4）。
- **3 つの変形案の期待値と、最初の 1 手の線引き**（§5・§6）。

---

## 2. 2025〜2026 年の「Looped Transformer」は何を指すか（Q1）

共通する考え方は「**同じ重みのブロックを何回も適用して、パラメータを増やさずに実効の深さを増やす**」こと。何をループさせるか、何を事前学習しているかで、次の 3 つの系統に分かれる。

### 2.1 系統と代表

| 系統 | 代表（年） | ループの単位 | 事前学習 | 公開物・ライセンス |
|---|---|---|---|---|
| 理論・合成タスクの looped TF | Giannou ほか "Looped Transformers as Programmable Computers"（2023、https://arxiv.org/abs/2301.13196 ）／Yang ほか "Looped Transformers are Better at Learning Learning Algorithms"（ICLR 2024、https://arxiv.org/abs/2311.12424 ）／Saunshi ほか "Reasoning with Latent Thoughts"（ICLR 2025、https://arxiv.org/abs/2502.17416 ） | 数層のブロック全体を L 回 | なし（合成タスクで学習） | 研究コードのみ。**[事実]** Saunshi らは「k 層を L 回ループすると kL 層の非ループ TF にほぼ並ぶ」と報告 |
| Universal Transformer（UT） | Dehghani ほか（2018） → URM（Ubiquant、2025-12、https://arxiv.org/abs/2512.14693 ） | 全層を共有し、ACT で停止 | なし（ARC を直接学習） | URM のコードは https://github.com/UbiquantAI/URM 。**[事実]** GitHub API 上で license は null（2026-10-04 取得） |
| 小型の再帰 solver（「refinement loop」） | HRM（Sapient、2025-06）・TRM（Samsung SAIL、2025-10、https://arxiv.org/abs/2510.04871 ）・DRM（2026-04）・LoopViT（2026-02）・TraceViT（2026-07） | 2〜4 層の小さなネットで、latent と回答を交互に更新（TRM）。ViT ブロックを反復（LoopViT） | ARC の train と合成データ（RE-ARC / ARC-GEN / NVARC 合成）で事前学習してから、**eval タスクの demo で TTT** | **[事実]** TRM は MIT（https://github.com/SamsungSAILMontreal/TinyRecursiveModels ）、HRM は Apache-2.0、DRM は MIT、VARC は MIT。LoopViT は license が null。**いずれも ARC の学習済み重みは配布されていない**（README と GitHub に記載なし、2026-10-04） |
| 事前学習済みの looped LM（recurrent depth） | Huginn-0125（Geiping ほか、2025-02、https://arxiv.org/abs/2502.05171 ）／Ouro（ByteDance Seed ほか、2025-10、https://arxiv.org/abs/2510.25741 ）／Loopie（Ubiquant、2026-07、https://arxiv.org/abs/2607.16051 ） | Huginn は prelude → **recurrent block を 4〜64 回** → coda。Ouro は 24 層（1.4B）または 48 層（2.6B）の stack 全体を 4 回 | 大規模な LM 事前学習（Huginn は 800B token、Ouro は 7.7T token） | **[事実]** 次の表を参照 |
| 並列化した looped LM | Parallel Loop Transformer（ByteDance、2025-10-28、https://arxiv.org/abs/2510.24824 ） | 異なる token の異なるループ段を 1 回の forward で並列に処理し、KV は 1 段目のものを共有 | LM 事前学習 | **[事実]** abstract に重み公開の記載なし |
| 既存 LM への後付けループ | Retrofitted recurrence（McLeish・Geiping ほか、2025-11-10、https://arxiv.org/abs/2511.07384 ）／Training-Free Looped Transformers（2026-05-22、https://arxiv.org/abs/2605.23872 ） | 既存 checkpoint の中間層ブロックをループさせる | 既存の重みをそのまま使う（前者は curriculum で追加学習、後者は学習なし） | **[事実]** 後者は Qwen3-4B-Instruct を学習なしでループさせ、MMLU-Pro +2.64pp |
| 事前学習なし（参考） | CompressARC（Liao・Gu、2025-03 → arXiv 2025-12-05、https://arxiv.org/abs/2512.06104 ） | ループではない。76K パラメータのネットを**タスクごとにゼロから**学習し、記述長（MDL）を最小化 | なし | MIT。**[事実]** looped ではないが「小さいモデルを推論時に学習する」という同じ問題意識の系譜にあたる |

### 2.2 事前学習済みの looped LM の仕様（[事実]）

| モデル | 総パラメータ | 構造 | 学習 token | ライセンス | 推論上の注意 |
|---|---|---|---|---|---|
| Ouro-1.4B | 1.4B | 24 層・hidden 2048・MHA（GQA なし）・**4 回ループ**・語彙 49,152・文脈 4K（64K まで拡張可） | 7.7T | Apache-2.0 | `transformers<4.56`（4.54.1 推奨）。vLLM は adaptive exit 非対応で、常に全ステップを実行。Thinking 版あり（SFT 830 万件） |
| Ouro-2.6B | 2.6B | 48 層・hidden 2048・4 回ループ（1.4B の stack を倍にして継続学習） | 7.7T | Apache-2.0 | 同上 |
| Huginn-0125 | 3.5B | prelude + coda 約 1.5B、recurrent 約 1.5B、embedding 約 0.5B | 800B | Apache-2.0 | 専用の `HuginnDynamicCache` が必要。推奨は num_steps 4〜64 |
| Loopie | 20B-A2B / 6B-A0.6B（MoE） | abstract の記述のみ | 不明 | **[未検証]** 重みの公開・ライセンスとも未確認 |

出典: https://huggingface.co/ByteDance/Ouro-1.4B 、https://huggingface.co/ByteDance/Ouro-2.6B 、https://arxiv.org/html/2510.25741v2 （§アーキテクチャ表）、https://huggingface.co/tomg-group-umd/huginn-0125 （いずれも 2026-10-04 取得）。

- **[事実] Ouro の KV cache の扱い。** prefill では 4 ステップ分の KV が別々に必要。decode では「最終ステップの KV だけを再利用」しても GSM8K は 78.85 対 78.92 でほぼ変わらず、メモリは 4 分の 1 になる（https://arxiv.org/html/2510.25741v2 ）。
- **[事実] Ouro の主張。** 1.4B が 4B 級、2.6B が 8B 級の dense に並ぶ。利得の源は「知識量の増加ではなく、知識の操作（manipulation）の向上」（abstract）。**ARC の評価はない**（"Ouro" と "ARC-AGI" で検索し、2026-10-04 時点で 0 件）。

### 2.3 違いの要点

- **[解釈] 小型の再帰 solver（TRM 系）は、言語モデルではなく「タスクごとに eval demo で学習する 7〜18M の grid→grid 変換器」。** ループは回答の反復修正に使われる。ARC での性能は、ループそのものより「puzzle embedding による eval タスクの暗記」と「aug 投票」から来ているという分析が 2 本ある。
  - **[事実] HRM の分析**（ARC Prize による検証、https://arcprize.org/blog/hrm-analysis 、2025-08）: 階層構造の寄与は小さく、効いているのは outer loop（refinement）と、評価タスクそのものでの学習だった。
  - **[事実] TRM の分析**（https://arxiv.org/abs/2512.11847 、2025-12）: puzzle ID を空や乱数に置き換えると精度が 0 になる。最終精度の大半は最初の再帰ステップで決まる。1000 サンプル投票の寄与は約 11pt（いずれも ARC-AGI-1）。
- **[解釈] 大型の looped LM（Ouro / Huginn）は、NVARC の base（Qwen3-4B）と同じ枠に入る「汎用 LM」。** 節約できるのはパラメータ数（メモリと重みのサイズ）で、**token あたりの計算は減らない**（ループ回数ぶん増える）。
- **[解釈] Parallel Loop Transformer は、この「ループぶん遅くなる」問題への対策。** ただし ARC 向けの重みはなく、検証もない。

---

## 3. ARC での報告値（Q2）

### 3.1 一覧（評価条件つき）

| 手法 | パラメータ | ARC-AGI-1 | ARC-AGI-2 | 評価条件 | 出典（日付） |
|---|---|---|---|---|---|
| HRM | 27M | 32%（semi-private） | **2%（semi-private、verified）**、$1.68/task | ARC Prize が hidden で検証 | `v2.json`（ID `hrm-2-2508`）、https://arcprize.org/blog/hrm-analysis （2025-08） |
| TRM | 7M | 45%（public eval）・40%（semi-private） | 論文値 8%（public eval、pass@2）。**verified semi-private 6.25%**、$2.10/task | 論文値は eval demo を共同学習に含め、1000 aug で投票 | https://arxiv.org/abs/2510.04871 （2025-10-06）、`v2.json`（ID `trm-2025-10-07`、取得 2026-10-04） |
| TRM（NVARC 版） | 7M + embedding | — | Kaggle 単独 7.5% → 締切後 10.0%。CPMP の長期学習版は public eval 18.05% → **Kaggle submit 10.83%** | Kaggle の 4×L4・12h 条件 | [arc-prize-2025-solutions](arc-prize-2025-solutions.md)、[landscape §3.1](landscape-2026-10.md)（discussion/697859） |
| TRM + TTA（McGovern） | 7M | — | public eval 約 10%・**semi-private 6.67%** | Kaggle で 12,500 step の full FT。事前学習は 4×H100 で 48h | https://arxiv.org/abs/2511.02886 （2025-11） |
| URM | 4 層・hidden 512（総数の記載なし） | 53.8%（pass@1） | **16.0%（pass@1）**。同条件での比較は TRM 4.6%・HRM 5.4%（pass@1） | TRM / HRM と同じ protocol（eval demo を学習に含める・aug-1000）。hidden での検証なし | https://arxiv.org/abs/2512.14693 （2025-12-16）、README の `aug-1000` |
| LoopViT-Large | 18M | 65.8% | **14.2%（pass@2）**。Medium 11.2M は 11.5%、Small 3.8M は 10.0% | public eval。RE-ARC で事前学習し、タスクごとに TTT | https://arxiv.org/abs/2602.02156 （2026-02-02） |
| VARC（非ループの比較対象） | 18M（ensemble 73M） | 54.5%（ensemble 60.4%） | 8.3%（ensemble 11.1%） | pass@2・510 view 投票・TTT 約 100 epoch（H100 で 0.7s/epoch） | https://arxiv.org/abs/2511.14761 （CVPR 2026） |
| **DRM** | 7M / **14M** | — | 7M: 9.6%（事前学習なし）/ 14.7%（+reARC）/ **16.7%（+NVARC）**。14M: 13.3% / 21.0% / **24.9%**。同じ表の TRM 14M は 21.8%、**NVARC 4B は 13.8% / 15.6% / 22.6%** | **public eval・pass@2・1000 aug 投票・保存した全 checkpoint を集約**。**ARC2-Train と ARC2-Eval の demo を共同で 300K epoch fine-tune**（transductive） | https://arxiv.org/abs/2604.18839 （2026-04-20）、コードは https://github.com/wwwwwwwwz/DenoisingRecursionModels （MIT）。計算量の記載なし |
| **TraceViT-Large** | 18M | 67.8%（pass@2） | **24.3%（pass@2）** | タスクごとに TTT 100 epoch・51 view。学習データは ARC-GEN 500 タスク + RE-ARC 391 タスク（約 88 万件）+ プログラムの変換チェーン。8×A100 で学習（時間の記載なし）。LoopViT / VARC の数値は各論文からの引用 | https://arxiv.org/abs/2607.29586 （2026-07-31） |
| What Limits RRMs | 13.6M | **59.5%（pass@2）** | 記載なし | — | https://arxiv.org/abs/2609.39967 （2026-09-30） |
| PTRM | 7M | — | TRM 7.36 → **8.47%（pass@1）**。**pass@2 は 9.72 → 9.72（不変）**。pass@100 は 14.31 → 15.97 | K=25 rollouts・σ=0.2 | https://arxiv.org/html/2605.19943 （2026-05-19） |
| CompressARC（事前学習なし） | 76K | 約 20%（public eval） | **約 4%** | RTX 4070 で約 20 分/puzzle | https://arcprize.org/blog/arc-prize-2025-results-analysis （2025-12-05）、https://arxiv.org/abs/2512.06104 |
| Ouro / Huginn / Loopie / PLT | 1.4B〜20B | — | **報告なし** | — | §2.2 |
| GRAM（Generative Recursive Reasoning） | — | — | abstract に ARC なし | — | https://arxiv.org/abs/2605.19376 （2026-05-19） |
| DeepLoop | GPT-2 規模 | abstract に ARC なし | — | — | https://arxiv.org/abs/2607.13491 （2026-07-15） |

### 3.2 数字の読み方（[解釈]）

- **TRM 系の論文値と Kaggle の値は直接比べられない。**
  - TRM 系の public eval 値は、eval 120 タスクの demo を数十万 epoch 共同学習し、1000 aug で投票し、checkpoint も集約した値。
  - Kaggle の 4×L4・12h では、240 タスクぶんの TTT をこの規模で回す時間がない。
  - 実測は 2 点ある。TRM は public eval 22% → Kaggle 10.83%（CPMP）、verified の論文値 8% → 6.25%。**約 0.5 倍が目安**だが、点が少なく揺れは大きい。
- **DRM の「14M で NVARC 4B を超えた」（24.9 対 22.6）は、NVARC 側も同じ public eval protocol で測った値。** これは NVARC 論文の Kaggle 値ではない。
  - NVARC の verified は 27.64%（`v2.json`）。DRM の表の NVARC 22.6% はそれより低く、DRM 側が NVARC をどう回したか（自前で回したのか）は本文で確認できなかった（**[未検証]**）。
  - DRM の付録には「DRM だけが解いた 16 タスク / TRM だけが解いた 8 タスク」がある。これは DRM と TRM の差分で、**NVARC との重なりは分析されていない**。
- **TraceViT 24.3% はこの系統の最良値。** ただし hidden での検証はなく、時間あたりのコストも書かれていない。

### 3.3 未検証だった主張の確認結果

| 主張 | 結果 | 根拠 |
|---|---|---|
| ARCANA「48M で 32.5%」 | **[事実] 論文の HTML に実際に記載がある**（"With only 48M parameters, ARCANA reaches 32.5% accuracy"、semi-private 120 タスク、4×L4・12h・offline、$0.16/task）。**[解釈] ただし信頼性は低く、採否の根拠にしない。** | https://arxiv.org/html/2607.09059 （2026-07-10 投稿、2026-10-04 取得）。不審点: ① semi-private に何で到達したか（Kaggle 提出か、ARC Prize の検証か）が書かれていない。② 比較表の NVARC が「660M・24.0%」（実際は 4B で、verified は 27.64%）。③ 本表の 32.5% とアブレーション表の full model 35.8% が食い違う。④ 学習データとコード公開の記載がない。⑤ 32.5% は 2026 年の public LB で 1,000 位圏の水準だが、それに相当する公開 notebook・LB 上の記録は見当たらない（**[未検証]**）。また **looped モデルではなく** multi-agent の program synthesis（Transformer / VAE / GRU の部品と共有 blackboard） |
| PTRM の ARC 数値 | **[事実]** 検索要約にあった「7.8 → 8.47」は不正確で、正しくは pass@1 7.36 → 8.47。**pass@2 は 9.72 → 9.72 で不変**。Kaggle の採点（pass@2 相当）では効果 0 | https://arxiv.org/html/2605.19943 |
| 2026 年の looped モデルの ARC 結果 | **[事実]** LoopViT・DRM・TraceViT・What Limits（ARC-AGI-1 のみ）がある。**hidden（semi-private / Kaggle）で検証されたものは 1 つもない**。ARC Prize の verified に載っている looped / recursive 系は TRM と HRM だけ | `v2.json`・`models.json`（generatedAt 2026-10-01） |
| TraceViT の学習データに eval が混入していないか | **[事実] ARC-GEN の `tasks/` にある 900 個の task ID と、public eval 120 の重なりは 0**（GitHub API の tree と `data/inputs/arc-agi_evaluation_challenges.json` を照合、2026-10-04）。RE-ARC は ARC-AGI-1 由来。ARC-GEN 経由の混入は否定できる。ただし TTT で eval の demo を使うことは標準の protocol | https://github.com/google/ARC-GEN |

---

## 4. 我々にとっての実現性（Q3）

### 4.1 学習コスト（[解釈]、公称値と既知の実測からの概算）

演算性能の比較（公称値・**[未検証]**、今回は仕様ページを直接取得していない）:
- H100 SXM: BF16 dense 約 989 TFLOPS
- L4: BF16 dense 約 121 TFLOPS。4×L4 で H100 の約 0.5 枚分
- DGX Spark（GB10）: BF16 dense 約 125 TFLOPS（FP32 累積では半分という説あり）、メモリ帯域 273 GB/s。**H100 の 1/8〜1/16 相当**

| 学習対象 | 既知の実測 | 8×H100 で 3 週間（約 4,000 H100 時間） | DGX Spark で 3 週間（約 500 h） |
|---|---|---|---|
| TRM 7M（ARC-AGI-2 の事前学習） | **[事実]** README に「4×H100 で約 3 日」（約 290 H100 時間）。NVARC 版は 8×H100 で 24h（約 190 H100 時間）。McGovern 版は 4×H100 で 48h | 1 run あたり 1〜1.5 日。3 週間で数 run できる | 190〜290 H100 時間 × 8〜16 = **1,500〜4,600 時間 → 不可** |
| DRM 14M（NVARC 合成データで事前学習 → 300K epoch fine-tune） | 計算量の記載なし。**[解釈]** 14M なので TRM の 2 倍前後と見て 400〜600 H100 時間 | 2〜3 日。可 | 不可 |
| TraceViT 18M | 8×A100（時間の記載なし） | 可（推定） | 不可 |
| Ouro-1.4B を NVARC 流に full SFT | NVARC の Qwen3-4B SFT は 864 H100 時間（[small-model-candidates §1.3](small-model-candidates-2026-10.md)）。Ouro-1.4B は 4 ループで token あたり約 1.4 倍 → **約 1,200 H100 時間** | **6〜7 日**。語彙の縮小と DFS の書き直しに別途数日 | 不可 |
| Ouro-2.6B を同様に | 約 2.8 倍 → **約 2,400 H100 時間** | 12〜13 日。締切に対して実質不可 | 不可 |

- **[解釈] DGX Spark の 128GB は、学習ではなく推論や実験に向く。** 例えば 27B PS の LoRA や推論の評価（[exp007](../../../experiments/exp007/README.md)）。looped 系の学習には使えない。
- **[解釈] DGX の機種が分からない現状では、8×H100 を前提にした案はすべて条件付き。**

### 4.2 Kaggle の 4×L4・12h での推論と TTT のコスト（[解釈]）

- **前提: 空き時間はほぼない。**
  - NVARC だけで約 104%（[AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md)）。
  - 27B の PS は 240 タスク × 1 本で 6〜8h（[handoff](../../handoff.md)）。
  - looped モデルを入れるには、**NVARC か PS の時間を削るか、NVARC が時間切れになるタスクだけに回す**しかない。
- **TRM 系の実行時間。**
  - **[事実]** NVARC の TRM は Kaggle で約 2h の TTT、締切後版は 4h 未満（[arc-prize-2025-solutions](arc-prize-2025-solutions.md)）。
  - **[解釈]** 240 タスク全体で 2〜4h の 4×L4。これは 12h の 17〜33%。
  - DRM / TraceViT 流（タスクごとに 100 epoch・51 view・1000 aug 投票）を L4 で回すと、VARC の「H100 で 0.7s/epoch × 100」を L4 に換算して **1 タスク数分**かかる。240 タスクでは 4×L4 で 4〜6h になり、さらに重い。
- **TRM 系の時間は grid の大きさにほぼ依存しない。** 30×30 の canvas（900 位置）で固定長のため。
  - NVARC の DFS は出力面積とともに重くなる。そのため「NVARC が時間切れになる大きな grid のタスクだけに TRM 系を当てる」という配置は、時間の構造としては合う。
  - **ただし大きな grid での TRM 系の正答率のデータはない（[未検証]）。**
- **Ouro を base にすると遅くなる。**
  - 1.4B × 4 ループの token あたり計算は Qwen3-4B の約 1.4 倍。decode でも重みを 4 回読むので、メモリ帯域の律速でも同程度遅い。
  - MHA なので KV も大きい。1 ループあたり 24 層 × 2 × 2048 × 2 byte ≒ 192 KiB/token、prefill では 4 ループぶんで ≒ 768 KiB/token。Qwen3-4B（36 層・KV 8 head × 128）は ≒ 144 KiB/token。
  - 現状 104% の NVARC が **140% 前後**になり、TTT か aug を削らないと収まらない。
  - **ループを減らして（T=2）計算を合わせると、Ouro の利点（深さ）を捨てることになる。**
- **後付けループ（Qwen3-4B の中間層をループ、2605.23872）も同じ。** ループさせた層のぶんだけ計算が増える。

### 4.3 補完性: NVARC や PS と別のタスクを解くか（[事実] と [解釈]）

- **[事実] 補完性の実測は 2 件あり、どちらも小さい。**
  - NVARC の TRM: Qwen が外して TRM が当てたのは 120 問中 2〜3 問、選択で拾えたのは約 1 問。LB は 4B で ±0、2B で +1 問強。
  - Adarsh（2026）: TRM を candidate に足して 1〜2 問。
  - CPMP: 他の recursive model も TRM を超えなかった。
  - （[landscape §3](landscape-2026-10.md)、[arc-prize-2025-solutions §4.1](arc-prize-2025-solutions.md)）
- **[解釈] 機構の面からも、重なりが大きいと予想する。**
  - TRM 系は「eval の demo で学習し、aug で投票する transduction」で、NVARC の LoRA TTT + aug 再スコアと同じ帰納バイアスの族に属する。
  - HRM / TRM の分析では、性能は「評価タスクでの学習と aug 投票」から来ている（§2.3）。外し方も似る可能性が高い。
  - 一方 PS には「train pair を全部通る」という独立の検証信号がある。我々の exp007 では、PS を足した hybrid が NVARC に +3.9 問上乗せした。
- **[事実・依頼者提示] 我々のデータでは、PS は大きな grid で、NVARC は小さな grid で勝っている**（このノートでは元データを照合していない）。
  - **[解釈]** TRM 系が入り込める余地は「NVARC が時間切れになる大きな grid」だが、そこはすでに PS の得意領域と重なる。
  - looped 系が足せるのは「NVARC 外し ∩ PS 外し ∩ TRM 系当たり」で、**3 者の重なりを測らないと正の値は主張できない**。
- **[解釈] 2025 年の教訓は今も有効。** 追加の生成器の価値は「unique solve の数 × 選択で拾える率」で決まる。TRM 系には PS のような独立の検証信号がない。TRM の Q head（停止判定）や投票数を使うことになるが、NVARC のスコアと比べて拾える保証はない。

---

## 5. 問題を増やしうる変形案と期待値（Q4）

金線との差は約 +4pt ≒ public 120 問中 5 問。期待値は「hidden で何問増えるか」で書く（いずれも [解釈]）。

### 5.1 looped LM（Ouro 1.4B / 2.6B）を NVARC の base にして SFT + TTT

- **必要な作業**
  - 語彙を 16 token に縮小する（NVARC と同じ処理）。
  - NVARC 合成データで full SFT（8×H100 で 6〜13 日）。
  - unsloth の flash patch（Qwen3 専用）と DFS の KV 処理を Ouro 用に書き直す。`transformers<4.56`、ループごとの cache が必要。
- **時間の損得**: Kaggle で約 1.4〜2.8 倍遅い（§4.2）。
- **利得の根拠**: Ouro の「1.4B ≒ 4B」は一般ベンチの話で、ARC での実績はない。NVARC の 2B → 4B の差（LB で約 6pt）は「同じ計算量で規模を上げた」効果で、Ouro が 4B と同等なら利得はほぼ 0。そのうえ遅くなるぶん負ける。
- **期待値**: 締切までに完成する確率は 10〜20%。完成しても −3〜+2 問で、**期待値は 0 以下**。
- **却下理由**（[planning-and-records](../../../.claude/rules/planning-and-records.md) の 4 条件のうち 2 つ）: 「資源と時間が期限に収まらない」「負ける（時間）」。

### 5.2 TTA を強化した TRM 系（DRM / TraceViT 流）を、追加の candidate 生成器にする

- **天井**: public eval で 24〜25%（論文の protocol）。hidden ではその約 0.5 倍の 10〜13% と見る（TRM の 1 点からの外挿で、根拠は弱い）。
- **補完性**: NVARC の TRM では unique が 2〜3。DRM は TRM より 3〜4pt 強いので、unique は 3〜6 程度と見る。選択で拾えるのは 1/3〜1/2、hidden への転移を約 0.5 倍とすると、**hidden で +0.5〜1.5 問**。
- **時間**: 2〜6h が必要。NVARC か PS の時間を削ることになり、PS の net（+3.9 問、public）の一部を失う。**時間を差し引いた net は 0 前後**。
- **期待値**: 金線との差の 0〜30%。**単独では金に届かない。**

### 5.3 looped モデルを verifier / ranker に使う

- **天井**: 「生成していたのに選ばれなかった」候補の数。
  - exp007 の hybrid の gross のうち 1.5 問は、NVARC の選抜の取りこぼしだった（[handoff](../../handoff.md)）。
  - NVARC の oracle と top-2 の差は、既存の dump から CPU で測れる。
- **looped である必然性がない**: ranker の性能を決めるのは学習信号（正例と負例）。ループ構造には ARC の ranker としての証拠がない。PTRM が Q head で選び直しても、pass@2 は動かなかった（§3.3）。
- **期待値**: 天井は 1〜2 問。looped で作る利点は確認できない。**取りこぼしを拾う ranker は looped と無関係の別件**として ideas で扱うべき。

### 5.4 まとめ

| 案 | 天井（hidden、問） | 締切までの完成確率 | Kaggle 時間 | 期待値 / 金線との差 5 問 | 判定 |
|---|---|---|---|---|---|
| 5.1 Ouro base | 不明（ARC での実績なし） | 10〜20% | 悪化（1.4〜2.8 倍） | ≤ 0 | 見送り（SOFT） |
| 5.2 TRM 系の生成器 | 1〜2 | 8×H100 なら 50%、Spark なら 0% | 2〜6h 必要（空きなし） | 0〜1.5 問（時間を差し引くと 0 前後） | 本線から外す。8×H100 が空いているときだけ副次の賭け |
| 5.3 looped ranker | 1〜2（選抜の取りこぼし） | — | 小 | ほぼ 0（looped の利点なし） | looped としては見送り。ranker 自体は別件 |

---

## 6. 推奨（Q5）

### 6.1 判定: 見送り（SOFT）

- **適用範囲**: ARC Prize 2026 ARC-AGI-2 の Kaggle LB（final 2026-11-02）に向けて、looped / recursive モデルを学習・導入すること。
- **根拠**
  - §4.3: 補完性の実測は 0〜2 問。
  - §4.2: 4×L4 の時間に空きがない。
  - §3.2: TRM 系の public eval 値は hidden で約半分になる（1 点の実測）。
  - §4.1: DGX Spark では学習が期限に収まらない。
- **HARD ではない理由**
  - DRM / TraceViT 級の補完性は測っていない。
  - 大きな grid での TRM 系の性能も測っていない。
  - 公開の転移データは TRM の 1 点だけ。
- **再開条件（SOFT の反証になる観測）**
  - (a) DRM / TraceViT 系の Kaggle LB（または verified semi-private）が 18% 以上と公開される。
  - (b) 誰かが「NVARC + 新しい recursive model で +3 問以上」を Kaggle で報告する。
  - (c) NVARC か PS の高速化で、12h のうち 3h 以上が空く。
  - (d) DGX が 8×H100 と分かり、かつ本線（PS hybrid）の GPU を奪わない。

### 6.2 それでも試すなら: 最初の 1 手（8×H100 の場合のみ。Kaggle quota は使わない）

**DRM-14M を NVARC の合成データで再現し、public eval 120 で「NVARC 外し ∩ DRM 当たり」を数える。**

- **手順**
  1. https://github.com/wwwwwwwwz/DenoisingRecursionModels （MIT）の 14M 設定で、reARC → NVARC 合成データの順に事前学習する（論文どおり）。
  2. 次に、**Kaggle で回せる予算に縮めた TTT** で public eval 120 を解く。予算は 240 タスクで 4×L4 ×2h 相当、H100 換算で約 1 GPU 時間。論文の 300K epoch・1000 aug ではなく、この縮小版も測る。
  3. 既存の NVARC の per-task 結果と、exp007 の PS の結果と突き合わせる。
- **事前に決める指標**
  - 主: **public eval 120 で NVARC 外し ∩ DRM の top-2 当たりの数（縮小 TTT 版）**
  - 副: 上記のうち PS も外したもの（3 者の差集合）、論文 protocol の版の値、全 240 タスクの推定 wall time
- **ゴー/ノーゴーの線**（結果の前に固定する）
  - **go**: 縮小 TTT 版で unique が 8 以上（hidden で 0.5 倍して 4 以上 ≒ 金線との差の大半）、かつ 3 者の差集合が 4 以上、かつ推定 wall が 2h（4×L4）以下。
  - **no-go**: unique が 5 未満。または 3 者の差集合が 2 未満。またはこの段階が 10-11 までに終わらない（統合と提出の検算に 3 週間を残すため）。
- **コスト**: 8×H100 で約 2〜3 日（400〜600 H100 時間）、加えて実装と評価で 2〜3 日。人手は 1 週間弱。
- **成功確率**: [解釈] 10〜15%（TRM の unique 2〜3 と DRM の +3〜4pt から見て、8 問は上側の裾）。
- **DGX Spark の場合**: この実験も見送る。Spark は 27B の PS（本線）の推論・LoRA 実験に回すほうが期待値が高い（[解釈]）。
- **副産物**: Paper Track（締切 11-08、コードの点数は不問）で「補完性の測定」として使える可能性がある（[landscape §1.5](landscape-2026-10.md)）。

### 6.3 学習なしで今すぐ測れる「looped」的な検算（任意・[未検証]の思いつき）

- **後付けループ（2605.23872）**: sorokin 4B の中間ブロック（例: 36 層中 12 層）を 2 回ループさせ、TTT と推論をそのまま回す。Colab で rep32 の対照つき比較ができる。
  - 計算は約 1.33 倍になる。104% の現状では、**ローカルで 2 タスク以上動かない限り出せない**。
  - LoRA TTT がループに適応するか、DFS の KV 処理が壊れないかは未確認。
  - 優先度は低い。ideas への転記は Claude 本体の判断に任せる。

---

## 7. 未検証・不確実な点

- **public eval → hidden の落ち方**: TRM の 1 点（22 → 10.83、8 → 6.25）しかない。DRM / TraceViT / URM / LoopViT は hidden で一度も検証されていない。
- **DRM の表の NVARC 22.6% の出どころ**（自前で回したのか、条件はどうか）。本文で確認できなかった。
- **大きな grid での TRM 系の正答率**。データなし。
- **「PS は大きな grid、NVARC は小さな grid で勝つ」**: 依頼者提示の我々のデータ。このノートでは元データを照合していない。
- **Loopie（20B-A2B / 6B-A0.6B）の重み公開とライセンス**。Parallel Loop Transformer の重み公開。
- **DGX Spark の BF16 実効性能**（125 TFLOPS か、その半分か）。DGX の実際の機種。
- **ARCANA の 32.5% の到達経路**。Kaggle LB 上の対応する記録の有無。
- **URM と LoopViT のライセンス**（GitHub API で null。LICENSE ファイルなし）。
- **Ouro の token あたり計算 1.4 倍・2.8 倍、KV の大きさ**: 公開 config からの概算で、実測ではない。

## 追記（2026-10-31・ユーザー「Ouro / Huginn は学習が要るから無理か・LoopUS（Looped Depth Up-Scaling）はどうか」）

- **LoopUS**（arXiv 2605.11011・2026-05・https://www.opentrain.ai/papers/loopus-recasting-pretrained-llms-into-looped-latent-refinement-models--arxiv-2605.11011/ ）: 学習済み LLM を encoder・ループする推論ブロック・decoder に分け、入力依存のゲート・random deep supervision・早期終了の confidence head を**後学習**する。公開の checkpoint は phi-4 と Qwen3-1.7B だけ（https://huggingface.co/Thrillcrazyer/Phi4_LoopUS ）。数値は第三者のまとめで、論文本体では未確認
- 本番（Qwen3.8-27B・L4×4・vLLM 0.32）に当てない理由（SOFT・期限に収まらない ＋ 負ける）: ①64 層中 48 層が GDN（層ごとの線形の状態）で、層を繰り返すと状態の更新の意味が変わる（論文は素の Transformer）②vLLM に層を繰り返す構成が無く、自作すると MTP・prefix cache・LoRA・CUDA graph を失う ③ループした層の分だけ 1 トークンの計算が増える。被覆が律速の運用点で 1h ≈ +2.3 点（AN037）→ 16 / 64 層を 1 回多く回すと decode ~25% 遅く ~−6 点相当。それを上回る精度の得の根拠が無い
- Ouro / Huginn: §0 の 4 のまま（学習が要る・計算は減らない・ARC の実績なし）
