# 評価指標・提出制約

> 関連: [overview](overview.md) · [data-format](data-format.md) · [results](../../experiments/results.md) · [guardrails](../../experiments/guardrails.md) · [index](../../index.md)

## 評価指標

- **ピクセル完全一致**: 出力グリッドの**全セル**が正解と完全一致して初めて加点。
- 出力グリッドの**サイズ（行数・列数）も正しく特定**する必要がある。
- ~~テスト入力ごとに **最大 3 回の提出**が可能（1 つでも一致すれば正解）。~~ → **2 回（`attempt_1` / `attempt_2`）が正**（2026-10-01 訂正。公式 Evaluation ページ、`data/inputs/kaggle/2026-10-01/.../pages/evaluation.md`）。
- 副次指標: ピクセル正答率（正しく特定されたピクセルの割合）。
- **効率性**: タスクあたりのコスト（$/task）も追跡される。

## 提出制約

- Kaggle 上で実行。**$50 の計算予算で 120 評価タスク**を処理する（1 タスクあたり ~$0.42 が目安）。
- 解法は**オープンソース化が必須**（賞金受領条件）。
- 実行環境の制約（L4×4 の internet=off 等）は [baseline-repo](../external/baseline-repo.md) を参照。

## Kaggle 上の実際の制約（2026-10-01 追記・公式ページより）

- 提出は `submission.json`。全 task_id について各 test output に `attempt_1` / `attempt_2` の両方が必要。
- **L4×4**（96GB）が使えるが、**GPU クォータを T4×2 / P100 の 2 倍の速さで消費する**（今後さらに上げる可能性ありと明記）。L4 は internet off 必須・このコンペに attach した notebook 限定（`pages/upgraded-accelerators.md`）。
- 実行時間・採点の分母（タスク単位の部分点か test output 単位か）は [AN001](../../analysis/AN001-2026-07-29-public-nb-improvement.md) (0) の実測（刻み 1/720 = タスク単位の部分点の平均と整合）を参照。公式文面は「test output 単位の平均」とも読めるので、確定扱いにはしない。

## 方針への含意

- ピクセル完全一致 × 2 attempts（旧記載の 3 は誤り）→ **train 全例ピクセル一致を検証できる手法（プログラム合成）は最優先採用**できる（[results](../../experiments/results.md) の exp002）。
- $50 予算 → 小規模モデル・効率的探索が有利（[sota-models](../external/sota-models.md)）。
- 純粋 LLM プロンプティングのみ・TTT なし静的単体は不可（[guardrails](../../experiments/guardrails.md)）。
