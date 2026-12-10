# L4×4 offline-pip 提出 Runbook (TASK-001)

> **2026-10-01 注記**: 新レイアウト移行で、本書に出てくる `scripts/*`（harvest / install / upload）・`notebooks/*`・`EXP/*` は `_archive/` 配下へ退避した（[_archive/README](../../../_archive/README.md)）。Backlog.md も廃止（本文の `backlog task edit` は当時の手順）。いまの計測リグ（exp004〜006）は自前 wheel ではなく sorokin の `pip-install-unsloth-flash-patch` kernel を attach している。本文は当時のまま。

Kaggle の L4×4 アクセラレータは **internet=off 固定**で `pip install` ができない^1。
そのため wheel を Kaggle Dataset に事前パッケージ化し、`pip install --no-index --find-links=...`
でオフライン install する必要がある^2。この手順書は、その機構を EXP001（依存ゼロのルールベース）で
end-to-end 疎通させるまでの Kaggle 側オペレーションをまとめる。

コード成果物はリポジトリ側に実装済み:

| ファイル | 役割 |
|----------|------|
| `scripts/requirements-offline.txt` | harvest / install 共通の依存リスト（single source of truth） |
| `scripts/harvest_wheels_kaggle.py` | Kaggle internet-on NB で wheel を収集する本体（手動貼り付け版） |
| `notebooks/harvest_wheels.ipynb` | harvest を kernel push で自動実行するための NB |
| `scripts/install_offline_pip.sh` | internet-off NB で `--no-index` install する本体 |
| `scripts/kaggle_upload_dataset.sh` | 任意 dir/file を dataset 化する汎用ツール（create/version 自動判定） |
| `scripts/kaggle_push_notebook.sh` | ipynb を kernel push する汎用ツール（dataset/comp attach・gpu/internet） |
| `EXP/EXP000/infer.py` | offline install 疎通 smoke（import 検証 + identity submission） |
| `notebooks/infer.ipynb` | 提出ランナー（cell-1 で install、`EXP_NO` で実験切替） |

Kaggle 上の成果物（アップロード済み）:

| slug | 中身 |
|------|------|
| `hiranorm/arc-agi2-exp000` / `arc-agi2-exp001` | 各 EXP のコード |
| `hiranorm/arc-agi2-scripts` | `install_offline_pip.sh` + `requirements-offline.txt` |
| `hiranorm/arc-agi-2-packages` | harvest 済み wheel（正式 dataset に昇格）。mount: `/kaggle/input/datasets/hiranorm/arc-agi-2-packages/whls` |

---

## 前提

- Kaggle API 認証済み（`~/.kaggle/kaggle.json`、CLI は `~/.local/bin/kaggle`）。
- 命名規則: 実験 slug は小文字 `arc-agi2-{exp}`（大文字は Kaggle 上でパス不一致バグの元）^3。

## Step 0. コード / scripts dataset を作成（ローカル、実行済み）

```bash
./scripts/upload_exp_to_kaggle.sh EXP000   # 初回。2 回目以降は末尾に --update
./scripts/upload_exp_to_kaggle.sh EXP001 --update
./scripts/kaggle_upload_dataset.sh arc-agi2-scripts "ARC-AGI-2 offline scripts" \
    scripts/install_offline_pip.sh scripts/requirements-offline.txt
```

## Step 1. wheel を harvest（kernel push で自動実行）→ AC#1（実行済み）

`kaggle kernels push` は push 時にノートブックを実行するため、harvest を自動化できる:

```bash
./scripts/kaggle_push_notebook.sh notebooks/harvest_wheels.ipynb arc-agi-2-packages \
    "ARC-AGI-2 packages (wheels)" --internet --dataset hiranorm/arc-agi2-scripts
# 完了待ち: kaggle kernels status hiranorm/<slug>   （COMPLETE を確認）
# 出力確認: kaggle kernels output hiranorm/<slug> -p /tmp/harvest_out
```

実結果: kernel は title から slug が導出され `hiranorm/arc-agi-2-packages-wheels` として作成・完走し、
`whls/` に `bitsandbytes-0.49.2` + 依存（numpy / nvidia-cuda 系、manylinux cp312、Kaggle と一致、計 30 wheel）を収集。
その後 whls を正式 dataset **`hiranorm/arc-agi-2-packages`** に昇格（kernel output は他 NB の `dataset_sources` に
attach 不可のため。kernel output を使う場合は `kaggle_push_notebook.sh --kernel` で `kernel_sources` に入れる）。
→ **AC#1 完了**（`backlog task edit 001 --check-ac 1`）。

> EXP003（NVARC TTT）で Unsloth/FlashAttention が必要になったら、`requirements-offline.txt` の
> 該当行をアンコメントして Step 1 を再実行するだけで同じ機構に載る。
> 補足: 現 harvest は `bitsandbytes` の依存で torch/CUDA 一式まで取得し ~1.9GB。Kaggle は torch
> プリインストール済みのため、`pip download --no-deps` に切り替えれば大幅に軽量化できる（follow-up）。

## Step 2. EXP000 smoke で install 疎通を確認 → AC#2

1. `notebooks/infer.ipynb` を Kaggle にアップロード（提出ランナー）。
2. 以下の dataset / output を attach:
   - `hiranorm/arc-agi-2-packages`（Step 1 の wheel。`/kaggle/input/datasets/hiranorm/arc-agi-2-packages/whls`）
   - `hiranorm/arc-agi2-scripts`（install スクリプト）
   - `hiranorm/arc-agi2-exp000`（コード）
   - コンペデータ `arc-prize-2026-arc-agi-2`

   push ツールでも可（accelerator は UI で L4×4 を選択）:
   ```bash
   ./scripts/kaggle_push_notebook.sh notebooks/infer.ipynb arc-agi2-infer "ARC-AGI-2 infer" \
       --gpu --competition arc-prize-2026-arc-agi-2 \
       --dataset hiranorm/arc-agi-2-packages \
       --dataset hiranorm/arc-agi2-scripts --dataset hiranorm/arc-agi2-exp000
   ```
   > **重要な知見（実測）**: Kaggle は dataset の mount 先が run ごとに揺れる。同一 run 内でも
   > あるデータセットは `/kaggle/input/<slug>`、別のは `/kaggle/input/datasets/<user>/<slug>` に載る。
   > このため `install_offline_pip.sh` は `/kaggle/input` 配下から `*.whl` を自動探索し、
   > `infer.ipynb` cell-3 は `infer.py` を自動探索する（ハードコードパスに依存しない）。

3. cell-2 の `EXP_NO` を `'EXP000'` にして全実行。
   - cell-1: `install_offline_pip.sh` が走り `import bitsandbytes` が成功（install 疎通 OK）。
   - cell-4/6: identity の `submission.json` が生成され、`attempt_1`/`attempt_2` 形状 OK。
   - → **AC#2 完了**（`--check-ac 2`）。

## Step 3. EXP001 を新パイプラインで再提出 → AC#3

EXP001 のパイプライン実走は kernel `hiranorm/arc-agi2-submit-exp001` で検証済み（COMPLETE、
offline install 成功、240 タスクの valid submission 生成）。残るは競技への提出のみ:

1. Kaggle で `hiranorm/arc-agi2-submit-exp001`（または `EXP_NO='EXP001'` の infer NB）を開く。
2. **Submit to Competition**（code-competition のため提出は UI 操作必須。API 提出不可）。
3. LB が **0 から変動しない**ことを確認（ルールベースなのでスコアは 0 想定。パイプラインが
   壊れていない＝提出が有効に受理されることの確認が目的）。→ **AC#3 完了**（`--check-ac 3`）。

## 完了処理

```bash
backlog task edit 001 --final-summary "..." 
backlog task edit 001 -s Done
backlog board export --readme
```

---

## 参考文献

1. Kaggle L4×4 internet=off の制約と停止理由: `wiki/index.md`, `wiki/competition/baseline-repo.md`
2. sorokin NB（Qwen3 + Unsloth + Flash + LoRA、offline-pip 参照元） https://www.kaggle.com/code/sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue
   / wheel パッケージング手法 https://www.kaggle.com/code/xavierreyrobert/package-wheels-in-dataset-no-internet-pip-install
3. 命名規則（Kaggle パスは小文字）: `SETUP.md`「命名規則（重要）」

---

:::note info
このブロックには、ユーザーからの質問や人のメモ（ユーザー執筆）が入ることがあります。現時点で該当はありませんが、後から人が追記することがあります。
:::

Written by Claude Code.
