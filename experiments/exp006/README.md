# exp006 — augment スイープ（a: eval 側 augment 16→32 / b: TTT 側 augment 16→32）

> 実験ノート（EN）。実験をまたぐ一覧は [wiki/experiments/results.md](../../wiki/experiments/results.md)、提出と LB の数字は [submissions.csv](../../wiki/experiments/submissions.csv) が正。
> **状態: リグは 2026-07-29 に完成・未投入**（Kaggle に push されていない）。2026-10-01 の新レイアウト移行で旧 `scripts/build_eval_aug_sweep.py` / `notebooks/eval_aug_sweep_{a,b}.ipynb` をここへ移した。

- **起点**: [exp005](../exp005/README.md) の生成幅を p=0.125 に固定し、augment 数だけを変える
- **関連**: [AN001](../../wiki/analysis/AN001-2026-07-29-public-nb-improvement.md) の (0-4) の「次アクション」

> **注意（2026-10-01・[AN002](../../wiki/analysis/AN002-2026-10-01-rerun-240-tasks.md)）**: rerun は 240 タスクで本家設定でも充足率 ~104%。この 2 本は**ローカルの計測としては有効**（同じ 32 タスクで oracle の差を読む）だが、効いても**同じ 12h に収める速度改善とセットでないと本番には載らない**。

## 事前仮説

- exp005 で生成幅（DFS 閾値）の効きは +1 タスクで頭打ち。プールを広げる別の軸として、
  - **a**: eval 側の augment（DFS をかけるビュー数）を本家 16 → 32 にすると oracle が 2 タスク以上上がるか
  - **b**: TTT 学習データの augment 量を 16 → 32 にすると oracle / top-2 が 2 タスク以上上がるか
- 判定は oracle と top-2 の両方、閾値は 2 タスク（6.7%）。oracle だけ上がって top-2 が追随しなければ、選抜がボトルネックに戻ったと読む

## 設定

`python experiments/exp006/build_eval_aug_sweep.py` が [exp005](../exp005/README.md) の notebook から 2 本を生成する（`starter.py` に触らないので層化 32 タスクの選抜がバイト一致し、exp004 / exp005 と直接比べられる）。

| run | Kaggle | `GEN_MAX_P` | `EVAL_AUG_GROUPS`（×16 通り） | `TTT_AUG_N` | per-task 上限 | 安全弁 |
|---|---|---|---|---|---|---|
| a | `hiranorm/arc-agi2-eval-aug-sweep-a` | 0.125 | 2（= 32 通り） | 16 | 3000s | 6.0h |
| b | `hiranorm/arc-agi2-eval-aug-sweep-b` | 0.125 | 1（= 16 通り） | 32 | 2400s | 4.5h |

- a は「group 0 = 本家と同じ seed とバッチ組み」なので、解析時に group 0 に絞れば同じ run の中で本家条件（16 通り）が厳密に再構成できる（exp005 と同じ「1 run で曲線」）
- b は LoRA 重みそのものが変わるのでオフライン再構成は効かない（1 run = 1 点）
- CPU 自己テスト: `~/ws/kaggle_workspace/.venv/bin/python experiments/exp006/test_eval_aug_sweep.py`（group 0 のサブキーとバッチ組みが本家と一致すること。2026-10-01 に 45 passed / 0 failed、移行後の再生成はバイト一致を確認）
- push: `scripts/kaggle_push_notebook.sh` ではなく、生成済みの `notebooks/eval_aug_sweep_{a,b}.kernel-metadata.json` を使う（`machine_shape: NvidiaL4` と docker image の pin 込み）。手順は [.claude/rules/arc2.md](../../.claude/rules/arc2.md)

## 実行（runs）

| run_id | 環境 | 何をしたか | 指標 | 成果物 |
|---|---|---|---|---|
| （未実行） | Kaggle L4×4 | | | |

## 結果

- 未実行

## 採否と考察

- 未実行
