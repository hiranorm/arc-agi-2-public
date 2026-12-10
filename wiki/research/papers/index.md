# papers/ — 論文

> 関連: [research](../index.md) · [prior-art](../external/prior-art.md) · [sota-models](../external/sota-models.md) · [method](../../method/index.md) · [ideas](../../experiments/ideas.md)

読んだ論文を **1 本 1 ページ**（`papers/{短縮名}.md`、例: `papers/agentless.md`）で残し、ここに一覧を置く。
結果の数字を `external/` や `method/` で使うときは、ここへリンクする。

## 一覧

| ページ | 論文（arXiv ID / 年） | 1 行要約 | このコンペへの転用 | 読んだ深さ |
|---|---|---|---|---|
| [step-back-prompting](step-back-prompting.md) | Take a Step Back（arXiv:2310.06117・2023-10 / v2 2024-03・Google DeepMind） | 先に一段抽象的な問い / 原理を答えさせ、それを足場に解く 2 段のプロンプト。PaLM-2L で MMLU 物理 66.4 → 73.2・TimeQA 41.5 → 68.7（RAG 込み）・GSM8K は差なし・GPT-4 ＋ CoT の上乗せ +0.3〜1.6。残りの誤りの 90% 超は推論の段 | **中〜低**: 思考なしの 2023 年のモデルの結果。AN027 では正しい規則が思考に出ていたキーが 76% で、原理の段は少数派。当たりうるのは「test が train に無い場合」（間違った一般化）7 / 29。写しミスには 2 呼び出し（新しい文脈）でしか当たらず、思考を捨てる側には exp039・exp080（要約で新しい文脈 −0.064）の負の前例・薄まり自体も exp079 の recall で「平ら」 | skim |
| [heart-means-recursion](heart-means-recursion.md) | A Heart Means Recursion: Visual Meaning and Communication in VLMs（arXiv:2610.36449・2026-10・Google DeepMind） | 無関係な色つき図形の画像を先頭に置くと、frontier VLM のコーディング戦略（再帰 / 反復）の選択が 0 → 1.0 まで動く。思考の記述は不忠実。正解率は測っていない | **低**: 戦略の向きを動かすだけで、正しさの証拠が無い。盤の画像は exp041 で上乗せ無し（−0.5）。本番は image:0 で、画像を通すとメモリの余地（~0.66 GiB / 枚）を食う | 通読 |
| [self-backtracking](self-backtracking.md) | Step Back to Leap Forward: Self-Backtracking（arXiv:2502.04404・2025-02・南京大学） | `<backtrack>` を SFT で学ばせ、N 本 → 戻して展開 → 負の perplexity で選ぶ。Llama3.2-1B の Countdown で SFT 28.6 → 73.5 | **低（機構）/ 中（切り口）**: 学習手法でプロンプトの腕は無い。私たちの外れは「誤って戻る」側（自分の写しとの照合で正しい案を捨てる）で向きが逆 → 「捨てる前に元の盤で読み直す」は exp093 と同じ問い。尤度で 2 枠を選ぶのは生成なしで測れる | skim |
| — | Multi-Perspective Transformers in ARC-AGI-2 Challenge（arXiv:2605.01154）（2026-05-01） | TinyLM + TTT + Product of Experts。ARC-AGI-2: public eval 21.7%（train 96.1%）。計算量の記載なし。コード: 記載なし | **低**: 我々の aug-score re-ranking と同系統。NVARC 4B より弱い | abstract |
| — | Probabilistic TRM（arXiv:2605.19943）（2026-05-19） | TRM の深い再帰ステップに Gaussian noise を注入し、並列 trajectory で探索する。再学習不要。ARC-AGI-2: Sudoku-Extreme 87.4→98.75%。ARC では 7.8→8.47% pass@1 という記述が検索要約にあるが **[未検証]**。コード: 不明 | **低**: TRM 自体が LB 約 10.8%（CPMP の実測、discussion/697859）なので寄与が小さい。ただし「noise で candidate を多様化する」という発想は参考になる | abstract |
| — | Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models（arXiv:2605.25230、ICML'26 WS）（2026-05-24） | 再帰モデルに確率的摂動を加え、label なしで成功を予測する診断指標を提案。ARC-AGI-2: ARC の数値なし。コード: 不明 | 低 | abstract |
| — | DiARC（arXiv:2606.26530）（2026-06-25） | near-miss な負例（出力の変形、DSL rule の反転、rule の編集）で preference pair を作り、LLM の ARC 推論を強化。ARC-AGI-2: 要旨に ARC-AGI-2 の数値なし。コード: あり（URL は要確認） | **中〜低**: NVARC の SFT/TTT に DPO 型の負例を足すアイデアとして使える。ただし 1 か月での再学習コストは大きい | abstract |
| — | Modality-Driven Search with Holistic Trace Judging for ARC-AGI-2（arXiv:2606.31543、Johan Land）（2026-06-30） | text / image / code の各 modality を独立した探索 operator として扱い、全 candidate を 1 つの長文脈で同時に judge する。ARC-AGI-2: **semi-private 72.9%（$38.99/task）**、public eval 76.1%。frontier API 前提。コード: https://github.com/beetree/ARC-AGI | **中（概念）**: 「生成器の多様化で oracle coverage を上げ、選択は別系統で行う」という構図は我々の課題と同じ。ただしそのままでは Kaggle で動かない | abstract |
| — | Cost-Effective Agent Harnesses ... on ARC-AGI-1（arXiv:2607.06764）（2026-07-07） | Explorer-Definer / Reflective Orchestrator の 2 種類の harness。ARC-AGI-2: ARC-AGI-1 で 67.25% pass@2（$0.62/task、DeepSeek V3.2）。ARC-AGI-2 の数値なし。コード: 記載なし | 低〜中: 小型 LLM agent を作る場合の harness 設計の参考になる（think tool を外すと -5.75pt） | abstract |
| — | ARCANA（arXiv:2607.09059）（2026-07-10） | blackboard 型の multi-agent program synthesis。ARC-AGI-2: 「48M params で 32.5%」という検索要約があるが、arXiv の abstract ページでは確認できず **[未検証]**。コード: 不明 | 未判定 | abstract |
| — | Test-Time Augmentation for LLMs（arXiv:2608.09351）（2026-08-10） | 計算量を揃えると、入力の多様化（rephrase など）が self-consistency（出力側の多様化）を Pareto 支配する。ARC-AGI-2: ARC の評価なし。コード: AWS samples | **中（示唆）**: 「augmentation で入力を変えるほうが、同じ入力から多くサンプルするより効率的」という一般結果。NVARC の DFS×augmentation の配分見直しを後押しする | abstract |
| — | Steering Recurrent Reasoners with Readout Feedback（arXiv:2608.24136）（2026-08-25） | TRM などの潜在ダイナミクスに中間予測をフィードバックする。ARC-AGI-2: Sudoku / Maze のみ。コード: 不明 | 低 | abstract |
| — | What Limits Recursive Reasoning Models（arXiv:2609.39967）（2026-09-30） | HRM / TRM / URM の差の多くは最適化で説明できる。中程度の gradient horizon、大きな batch、recurrent state の更新制御が効く。ARC-AGI-2: 13.6M で **ARC-AGI-1 59.5% pass@2**。ARC-AGI-2 の数値は要旨にない。コード: 記載なし | 低（今月中に再学習するのは非現実的） | abstract |
| — | ARC-AGI-3 系（PRO-LONG 2607.20064、Tycho 2607.28287、Twin 2608.14490）（07〜08 月） | ARC-AGI-3 の agent 用 memory や world model。ARC-AGI-2: ARC-AGI-2 の数値なし。コード: 一部あり | なし | abstract |

- 2026-10-01 の外部調査（[landscape-2026-10](../external/landscape-2026-10.md)）で拾った 2026-05〜09 の論文。**どれも要旨・検索要約レベル**で、個別ページはまだ無い。それ以前の論文（NVARC・TRM・CompressARC・arXiv:2603.06590 など）は [sota-models](../external/sota-models.md) にある。
- 2026-10-10 の調査（RFT・短い正解の SFT・長さ制御 RL・自己蒸留・ARC の RL 事例、約 60 本）は [rl-short-trace-training-2026-10](../external/rl-short-trace-training-2026-10.md) にまとめた（個別ページは無い・読んだ深さは同ページに付記）。

- **転用**: 高 / 中 / 低 と一言の理由。
- **読んだ深さ**: `abstract`（要旨だけ）/ `skim`（手法と主要表）/ `full`（アブレーション・付録まで）。数字を根拠に使うのは `skim` 以上。

## 1 ページの型

```markdown
# {短縮名}: {論文タイトル}

> 関連: [papers](index.md) · ...

- **出典**: arXiv {ID}（{年}）/ 著者 / コード URL
- **読んだ深さ・日付**: skim / YYYY-MM-DD

## 一言で

## 何をしたか（手法）

## 主要な数字（表・条件つき）
- 数字には比較条件（モデル・ベンチマーク・scaffold・予算）を必ず添える。

## 効いた要素 / 効かなかった要素（アブレーション）

## このコンペへの転用
- そのまま使えるもの / 条件が違って使えないもの（このコンペの制約と照らす）

## 未確認・疑問
```

- 事実（論文に書いてあること）と解釈（このコンペへの示唆）を分ける。解釈には「示唆:」を付ける。
- 論文から出たアイデアは [ideas](../../experiments/ideas.md) へ転記する。
