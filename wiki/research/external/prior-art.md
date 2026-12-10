# 過去の優勝アプローチ・有効/無効手法

> 関連: [overview](../competition/overview.md) · [sota-models](sota-models.md) · [baseline-repo](baseline-repo.md) · [guardrails](../../experiments/guardrails.md) · [index](../../index.md)

## ARC Prize 2025（ARC-AGI-2）

→ public/private LB の全体・shake-up・上位 10 チームの手法と ablation は [arc-prize-2025-solutions](arc-prize-2025-solutions.md)（2026-10-02）。

### Kaggle リーダーボード上位

| 順位 | チーム | Private LB | 賞金 |
|------|--------|-----------|------|
| 1 | **NVARC** | 24.03% | $25k |
| 2 | the ARChitects | 16.53% | $10k |
| 3 | MindsAI | 12.64% | $5k |
| 4 | Lonnie | 6.67% | $5k |
| 5 | Guillermo Barbadillo | 6.53% | $5k |

NVARC はオープンソース化済み（[baseline-repo](baseline-repo.md)）→ exp003 の再現ベース。

### 論文トラック受賞

1. **A. Jolicoeur-Martineau** ($50k): "Less is More: Recursive Reasoning with Tiny Networks"
   - TRM (Tiny Recursive Model): **7M パラメータ**で ARC-AGI-1 45%, ARC-AGI-2 8%。出力グリッドを最大 16 ステップ再帰改善。
2. **Pourcel, Colas, Oudeyer** ($20k): "Self-Improving Language Models for Evolutionary Program Synthesis"
3. **Liao & Gu** ($5k): "ARC-AGI Without Pretraining"
   - CompressARC: **76K パラメータ**、最小記述長（MDL）原理、勾配降下のみ、ARC-AGI-1 eval 20%。

### 2025 年の中心テーマ: 反復的改善ループ
- 進化的テスト時計算（J. Berman）: 自然言語プログラムの進化。
- 進化的プログラム合成（E. Pang）: 動的抽象化ライブラリによる Python ベースの合成。
- 探索・検証サイクルでプログラムを反復的に洗練。

## ARC Prize 2024（ARC-AGI-1）

### Kaggle リーダーボード上位

| 順位 | チーム | Private LB | 賞金 |
|------|--------|-----------|------|
| 1 | the ARChitects | 53.5% | $25k |
| 2 | Guillermo Barbadillo | 40% | $10k |
| 3 | alijs | 40% | $5k |
| 4 | William Wu | 37% | $5k |
| 5 | PoohAI | 37% | $5k |

※ MindsAI は 55.5% を達成したがオープンソース化しなかったため失格（OSS 化は必須 → [evaluation-metric](../competition/evaluation-metric.md)）。

### 論文トラック受賞
1. **Li et al.** ($50k): "Combining Induction and Transduction for Abstract Reasoning"
2. **Akyürek et al.** ($20k): "The Surprising Effectiveness of Test-Time Training for Abstract Reasoning"
3. **Bonnet & Macfarlane** ($5k): "Searching Latent Program Spaces"

### 3 つのブレイクスルーアプローチ（2024）
1. **深層学習ガイド付きプログラム合成** — 特殊コード LLM でタスク解法プログラムを生成（総当たり DSL 探索を超える）。
2. **テスト時訓練（TTT）** — テスト時にデモペアで LLM をファインチューニング。データ拡張（回転・色置換）で訓練信号を増幅。
3. **ハイブリッド手法** — 異なるアプローチが異なるタスクカテゴリを解く → **アンサンブルが決定的に重要**。

## OpenAI o3 の ARC-AGI-1 性能（参考）
- Semi-private eval: **75.7%**（高効率）〜 **87.5%**（低効率、172 倍の計算量）。
- コスト: 高計算量で ~$26/タスク。「トークン空間内での自然言語プログラム探索と実行」と特徴づけ。

## 有効 / 無効 手法まとめ

### 効いたもの
- **アンサンブル**（最重要）: 異なるアプローチの組み合わせ。
- **テスト時データ拡張**: 回転・反射・色置換。
- **テスト時訓練 (TTT)**: タスク固有のファインチューニング。
- **プログラム合成**: DSL 探索 + LLM ガイド。
- **反復的改善**: 出力を再帰的に洗練。
- **小規模モデル**: 7M〜76K パラメータでも有効（効率性重要）。

### 効かなかったもの / 注意点（→ [guardrails](../../experiments/guardrails.md) に転記）
- **純粋な LLM プロンプティング**: ARC-AGI-2 では 0%。
- **知識の過学習**: フロンティアモデルは ARC 固有知識の汚染懸念。
- **計算量の無制限使用**: $50 予算制約あり。
- **単一アプローチ依存**: タスクの多様性に対応できない。

## 参考リンク
- [ARC Prize 2024 結果](https://arcprize.org/blog/arc-prize-2024-winners-technical-report)
- [ARC Prize 2025 結果](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [o3 ブレイクスルー分析](https://arcprize.org/blog/oai-o3-pub-breakthrough)
