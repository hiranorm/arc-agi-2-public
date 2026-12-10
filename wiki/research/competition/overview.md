# コンペ概要 — ARC Prize 2026 / ARC-AGI-2

> 関連: [data-format](data-format.md) · [evaluation-metric](evaluation-metric.md) · [prior-art](../external/prior-art.md) · [sota-models](../external/sota-models.md) · [baseline-repo](../external/baseline-repo.md) · [index](../../index.md)

URL: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2

## 基本情報

| 項目 | 詳細 |
|------|------|
| コンペ名 | ARC Prize 2026 - ARC-AGI-2 |
| カテゴリ | **Featured**（メダル付与対象） |
| 賞金 | **$700,000**（ARC-AGI-2 Competition 単独） |
| 締切 | 2026-11-02 |
| Paper Track 締切 | 2026-11-09 |
| 主催 | ARC Prize Foundation（François Chollet & Mike Knoop） |

## ARC Prize 2026 の 3 トラック

| トラック | 賞金 | 内容 |
|----------|------|------|
| ARC-AGI-2 Competition (Kaggle) | $700,000 | 静的グリッド推論ベンチマーク（本コンペ） |
| ARC-AGI-3 Competition (Kaggle) | $850,000 | インタラクティブ / エージェント型推論 |
| ARC-AGI-2 Paper Track | $450,000 | 論文トラック（最優秀オープンソース解法） |

合計賞金: **$2,000,000+**。自身の配分は三兄弟戦略 70:30:0（AGI-2 本命 / AGI-3 遊び / Paper Track 見送り）。

## ARC-AGI-2 ベンチマークとは

「流動性知能（fluid intelligence）」を測定するベンチマーク。AI が新しい状況に適応し、暗記した知識に頼らず推論できるかをテストする。人間には簡単だが AI には極めて困難なタスク群。タスク形式・データセット構成は [data-format](data-format.md)、評価方法は [evaluation-metric](evaluation-metric.md) を参照。

### AI の 3 つの弱点（ARC-AGI-2 が突く）
1. **記号的解釈**: 視覚パターンを超えた意味の付与
2. **構成的推論**: 複数の相互作用するルールの同時適用
3. **文脈依存ルール適用**: パターンマッチングではなく文脈に基づくルール適応

## 現在の AI 性能（ARC-AGI-2）

| モデル / 手法 | スコア | コスト/タスク |
|------------|--------|-------------|
| 純粋 LLM | 0% | - |
| o3-preview-low (OpenAI) | 4% | $200 |
| ARChitects (2024 優勝システム) | 3% | $0.25 |
| Opus 4.5 (Thinking, 64k) | 37.6% | $2.20 |
| Gemini 3 Pro (Poetiq refinement) | 54% | $30 |
| 人間 | ~100% | ~$17 |

詳細な手法比較は [sota-models](../external/sota-models.md)。

## ARC-AGI-1 → ARC-AGI-2 の変更点

| 観点 | ARC-AGI-1 | ARC-AGI-2 |
|------|-----------|-----------|
| 訓練タスク数 | 400 | 1,000 |
| 評価タスク数 | 400 | 120 / split |
| 難易度 | 中（SOTA 55.5%） | 高（SOTA ~24%） |
| 総当たり攻撃可能タスク | あり | 除去 |
| 人間校正 | 非公式 | 400 人以上で公式校正 |
| 効率性追跡 | なし | あり |

## タイムライン

- 2026-03-25 — ARC Prize 2026 開始
- 2026-11-02 — ARC-AGI-2 & ARC-AGI-3 締切
- 2026-11-09 — Paper Track 締切

## 参考リンク

- [ARC Prize 公式サイト](https://arcprize.org/)
- [ARC-AGI-2 ベンチマーク詳細](https://arcprize.org/arc-agi-2)
- [技術ガイド](https://arcprize.org/guide/1)
- [ARC-AGI-2 GitHub](https://github.com/arcprize/ARC-AGI-2)
- [ARC Prize 2025 結果分析](https://arcprize.org/blog/arc-prize-2025-results-analysis)
