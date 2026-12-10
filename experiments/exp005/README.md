# exp005 — 生成幅（`max_score`）スイープ（1 run で p=0.20〜0.10 の oracle 曲線）

> 実験ノート（EN）。実験をまたぐ一覧は [wiki/experiments/results.md](../../wiki/experiments/results.md)、提出と LB の数字は [submissions.csv](../../wiki/experiments/submissions.csv) が正。
> 2026-10-01 の新レイアウト移行時に、旧 `notebooks/eval_gen_sweep.ipynb` から起こした（当時の記録は [AN001](../../wiki/analysis/AN001-2026-07-29-public-nb-improvement.md) の (0-4)）。

- **起点**: [exp004](../exp004/README.md) から生成幅だけを広げた（`GEN_MAX_P` 0.20 → 0.10、それに合わせて per-task 上限 1200 → 2400s、DFS 540 → 900s）
- **関連**: [AN001](../../wiki/analysis/AN001-2026-07-29-public-nb-improvement.md)

## 事前仮説

- exp004 で壁は生成側と分かった。DFS の打ち切り閾値 `max_score = -log(p)` を緩めて候補プールを広げれば oracle が上がるか。top-2 が追随するか（選抜が破綻しないか）
- 設計: p=0.10 で 1 回走らせ、復号結果を保存して **閾値を後から切り直す**ことで p=0.20〜0.10 の曲線を GPU なしで再構成する。判定は 2 タスク（6.7%）以上

## 設定

- 同じ層化 32 タスク。`GEN_MAX_P=0.10` / `TASK_CAP_SEC=2400` / `DFS_CAP_SEC=900`
- Kaggle: `hiranorm/arc-agi2-eval-gen-sweep`（L4×4）。復号結果は `decoded_outputs.tar.gz` として出力に残る（閾値の切り直し・選抜アルゴの追加は GPU なしで追試できる）

## 実行（runs）

| run_id | 環境 | 何をしたか | 指標 | 成果物 |
|---|---|---|---|---|
| 2026-07-29_1 | Kaggle L4×4 | p=0.10 で 1 run（8878s で COMPLETE） | kernel の出力ログ | Kaggle kernel output（`decoded_outputs.tar.gz`） |

## 結果

30 タスク / 42 test input（2400s 打ち切りの `8b7bacbf` を除外）。1 タスク = 3.3%。

| p | pool | oracle | top-1 | top-2 | cost |
|---|---|---|---|---|---|
| 0.200（本家） | 7.0 | 36.1% | 29.4% | 31.1% | 1.00x |
| 0.150 | 8.5 | 36.1% | 29.4% | 31.1% | 1.22x |
| 0.125 | 9.5 | 39.4% | 32.8% | 34.4% | 1.38x |
| 0.100 | 11.5 | 39.4% | 32.8% | 34.4% | 1.60x |

## 採否と考察

> **→ [AN002](../../wiki/analysis/AN002-2026-10-01-rerun-240-tasks.md) で訂正（2026-10-01）**: rerun は 240 タスク。下の「コストは払える」は誤りで、p=0.10 の充足率は ~86%（上限 1200s）/ ~70%（2400s）。


- oracle は p=0.125 で +1 タスク（+3.3%）上がって止まる。**+1 タスクは判定閾値（2 タスク）未満**なので「わずかに買えたかもしれない」止まり（SOFT）
- top-2 は oracle に 1:1 で追随（gap 5.0% で不変）→ プール 11.5 でも選抜は破綻しない
- コストは払える: p=0.10 で 120 タスク換算の充足率 172%（上限 1200s）/ 140%（2400s）
- 採用: 以降の幅は **p=0.125 に固定**。**生成幅（DFS 閾値）は効きが小さい** → 未検証の 2 ノブ（eval 側 augment 数・TTT 側 augment 数）へ → [exp006](../exp006/README.md)
- 本家条件（p=0.20）の oracle 36.1% / top-2 31.1% は exp004（34.9% / 33.3%）と同じタスク集合でずれている。タスク集合が 31 / 30 と違うので run 間ばらつきの実測にはなっていない
