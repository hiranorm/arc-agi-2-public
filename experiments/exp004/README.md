# exp004 — 本家 NVARC/sorokin パイプラインの計測リグ（層化 32 タスク・3h）

> 実験ノート（EN）。実験をまたぐ一覧は [wiki/experiments/results.md](../../wiki/experiments/results.md)、提出と LB の数字は [submissions.csv](../../wiki/experiments/submissions.csv) が正。
> 2026-10-01 の新レイアウト移行時に、旧 `notebooks/eval_timing_3h.ipynb` から起こした（当時の記録は [AN001](../../wiki/analysis/AN001-2026-07-29-public-nb-improvement.md) の「更新 (2026-07-29 夜)」）。

- **起点**: 本家 public NB `koushikrudra/failed-in-aimo`（NVARC / sorokin 系統、`sorokin/qwen3_4b_grids15_sft139`）。**パイプラインは変えず**、計測だけ足した
- **関連**: [AN001](../../wiki/analysis/AN001-2026-07-29-public-nb-improvement.md) · [guardrails](../../wiki/experiments/guardrails.md)

## 事前仮説

- 「このパイプラインは時間律速（間に合わないタスクが `[[0]]` のまま提出される）」が正しいかを、per-task の wall と打ち切り率で判定する
- 壁が生成側（正解が候補プールに無い）か選抜側（プールにあるのに top-2 で拾えない）かを oracle と top-2 の差で判定する

## 設定

- public eval 120 タスクから作業量（TTT 系列長）で層化抽出した **32 タスク**（以降の exp005 / exp006 も同じ 32 タスク）
- 本家のまま: `max_score = -log(0.2)`、per-task 上限 1200s、DFS 540s。足したのは ①3h 安全弁 ②層化 32 タスク ③per-task の wall / TTT / decode / 打ち切りフラグの JSONL ④oracle@k と選抜アルゴ比較
- Kaggle: `hiranorm/arc-agi2-eval-timing-3h`（L4×4・internet off・提出枠を使わない commit 実行）

## 実行（runs）

| run_id | 環境 | 何をしたか | 指標 | 成果物 |
|---|---|---|---|---|
| 2026-07-29_1 | Kaggle L4×4 | 層化 32 タスクを本家設定で | kernel の出力ログ | Kaggle kernel output |

## 結果

| 指標 | 値 |
|---|---|
| wall 中央値 / 平均 | 535s / 680s |
| 打ち切り（1200s） | 2 / 32 |
| 隠しセット 120 タスク換算の GPU 予算充足率 | 208.9% |
| 候補プール（test input あたり） | 中央値 8 |
| oracle | 34.9% |
| top-2（`score_full_probmul_3` / `score_kgmon`） | 33.3% / 33.3%（完全同点） |

## 採否と考察

> **→ [AN002](../../wiki/analysis/AN002-2026-10-01-rerun-240-tasks.md) で訂正（2026-10-01）**: rerun は 240 タスク。充足率は ~104% で、下の「時間律速説は棄却」は 120 タスク前提の結論。


- **時間律速説は棄却**（打ち切り 6.3%、予算は半分しか使っていない）
- **壁は生成側**: 正解がプールに無いタスクが 65%。選抜の伸びしろ（0.50 タスク）は n=31 で 1 タスク = 3.2% の測定限界以下 → 選抜改善は打ち止め（[guardrails](../../wiki/experiments/guardrails.md)）
- 次: 余っている GPU 予算を生成幅に振る → [exp005](../exp005/README.md)
