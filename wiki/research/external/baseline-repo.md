# ベースライン repo・実行環境の障壁

> **2026-10-01 注記**: 本文の backlog TASK-001 と `scripts/upload_exp_to_kaggle.sh` は `_archive/` へ退避済み（[_archive/README](../../../_archive/README.md)）。本文は当時のまま。

> 関連: [prior-art](prior-art.md) · [sota-models](sota-models.md) · [results](../../experiments/results.md) · [decisions](../../index.md#主要な設計決定) · [index](../../index.md)

NVARC 再現（exp003）と offline pip パイプライン復旧（backlog TASK-001）の起点となる外部リソース・既知の障壁をまとめる。

## 再利用する外部リソース

| リソース | URL | 用途 |
|----------|-----|------|
| NVARC GitHub | https://github.com/1ytic/NVARC | 2025 1 位（24.03%）の OSS 実装。exp003 の再現ベース |
| sorokin NB | https://www.kaggle.com/code/sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue | L4×4 offline pip / Qwen3 Unsloth Flash LoRA の参照 |
| ARC-AGI-2 GitHub | https://github.com/arcprize/ARC-AGI-2 | 公式データ・タスク定義 |
| ARC Prize Guide | https://arcprize.org/guide/1 | 技術ガイド |
| 2025 結果分析 | https://arcprize.org/blog/arc-prize-2025-results-analysis | 上位解法のメタ分析 |

## ★ 既知の障壁: L4×4 が internet=off 固定

| 問題 | 詳細 | 対応策候補 |
|------|------|-----------|
| **L4×4 インターネット不可** | Kaggle の L4×4 アクセラレータは internet=off 固定。`pip install` 不可 | Kaggle Dataset にホイールを事前パッケージングして **offline インストール**（sorokin NB の手法を抽出） |
| 同問題が nemotron でも発生 | `old/nvidia-nemotron-...tar.gz` でも同じ理由で停止した構造的障壁 | nemotron 復活時も同じ解決策が必要 |

→ これが exp002（LLM プログラム合成）の停止理由。コード自体は完成済みで、offline pip が解ければ即提出可能（[results](../../experiments/results.md)）。

## 復旧の段取り（backlog TASK-001）
1. sorokin NB を fork し、L4×4 で wheel を Dataset 経由 offline install するパターンを抽出。
2. exp002 コードを `scripts/upload_exp_to_kaggle.sh EXP002` でアップロード（`hiranorm/arc-agi2-exp002`）。
3. infer.ipynb を Kaggle にアップロードして初回提出。
4. 確立後、exp003（NVARC: Qwen3-4B + LoRA + TTT）へ。
