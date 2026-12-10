# SOTA モデル・論文リファレンス

> 関連: [overview](../competition/overview.md) · [prior-art](prior-art.md) · [baseline-repo](baseline-repo.md) · [ideas](../../experiments/ideas.md) · [index](../../index.md)

> **2026-10-01 更新**: 下の表は 2026-04 時点。最新の公式 verified LB（frontier API 89〜95%、open-weight 最高 76.8%）・Kaggle LB 上位（75〜83%）・4×L4 に載る open model の候補は [landscape-2026-10](landscape-2026-10.md) の §1.3・§4。

## 現在の SOTA（ARC-AGI-2）

| 手法 | ARC-AGI-2 スコア | コスト/タスク | パラメータ数 | 備考 |
|------|-----------------|-------------|-------------|------|
| Gemini 3 Pro (Poetiq) | 54% | $30 | - | 商用モデル、反復改善 |
| Opus 4.5 (Thinking) | 37.6% | $2.20 | - | 商用モデル |
| **NVARC (Kaggle 1 位)** | 24.03% | <$0.42 | - | 2025 Kaggle 優勝・OSS |
| the ARChitects | 16.53% | - | - | 2024 からの継続チーム |
| TRM | 8% | - | 7M | 再帰的改善、論文 1 位 |
| o3-preview-low | 4% | $200 | - | OpenAI 推論モデル |
| CompressARC | - | - | 76K | MDL 原理、事前学習なし |

## 主要論文・手法

### 1. Tiny Recursive Model (TRM)
- "Less is More: Recursive Reasoning with Tiny Networks"（2025 Paper Track 1 位、A. Jolicoeur-Martineau）。
- 7M パラメータが予測出力を最大 16 ステップ再帰的に改善。ARC-AGI-1 45%, ARC-AGI-2 8%。

### 2. CompressARC
- "ARC-AGI Without Pretraining"（2025 Paper Track 3 位、Liao & Gu）。
- MDL 原理の 76K パラメータ。事前学習なし、勾配降下のみ。ARC-AGI-1 eval 20%。

### 3. Self-Improving Language Models for Evolutionary Program Synthesis
- 2025 Paper Track 2 位（Pourcel, Colas, Oudeyer）。LM の自己改善による進化的プログラム合成。

### 4. Combining Induction and Transduction for Abstract Reasoning
- 2024 Paper Track 1 位（Li et al.）。帰納（ルール発見）と転導（直接変換）の組み合わせ。

### 5. Test-Time Training (TTT)
- "The Surprising Effectiveness of Test-Time Training for Abstract Reasoning"（2024 Paper Track 2 位、Akyürek et al.）。
- テスト時にデモペアでファインチューニング、データ拡張で訓練信号を増幅。

### 6. Searching Latent Program Spaces
- 2024 Paper Track 3 位（Bonnet & Macfarlane）。潜在プログラム空間の探索。

## アプローチの分類

### A. プログラム合成系
DSL 探索 / LLM ガイド生成 / 進化的合成。**強み**: 解釈可能・効率的・汎化しやすい。**弱み**: DSL の表現力制約・探索空間が巨大。

### B. ニューラル直接予測系
TTT / 再帰的改善 (TRM) / 事前学習なし (CompressARC)。**強み**: エンドツーエンド・柔軟。**弱み**: ピクセル完全一致が困難・汎化に課題。

### C. ハイブリッド系
プログラム合成 + ニューラル予測のアンサンブル / LLM 推論 + 検証ループ。**強み**: 異なるタスクタイプをカバー。**弱み**: 複雑・計算コスト。

## 2026 年に向けた有望な方向性
1. 反復的改善ループの深化（TRM の発展）。
2. 効率的プログラム合成（進化的手法 + LLM ガイド）。
3. 小規模モデルの活用（$50 予算下の効率性重視）。
4. アンサンブル戦略の高度化。
5. テスト時適応の改善（TTT + データ拡張）。
6. 知識と推論の分離（ARC-AGI-2 の核心課題）。

## 参考リンク
- [ARC Prize 2025 結果・分析](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [ARC Prize 2024 技術レポート](https://arcprize.org/blog/arc-prize-2024-winners-technical-report)
- [ARC-AGI-2 ベンチマーク詳細](https://arcprize.org/arc-agi-2)
- [ARC-AGI GitHub](https://github.com/fchollet/ARC-AGI)
