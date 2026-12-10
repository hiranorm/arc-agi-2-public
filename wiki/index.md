# Wiki — arc-prize-2026-arc-agi-2

> **担当**: 中期計画・進行管理は Claude。[strategy](strategy/index.md) が方針の正本。GPT/Codex は明示指示なしに方針・現在地・次の手を変更しない。独立した助言は **[advice](advice/index.md)** に、**ユーザーの明示依頼時だけ**作成・更新する。

このコンペのナレッジハブ。各ページは原子的なトピックに分割し、相対 Markdown リンクで相互参照する（LLM-wiki 方式）。

> **運用メモ**: 従来の `research/` + ルート `RESULTS/GUARDRAILS/IDEAS.md`（+ `MEMORY.md`）を廃止し、本 wiki に集約する方式。
> LB スコア報告時などに更新する記録は **[experiments/results](experiments/results.md) / [experiments/guardrails](experiments/guardrails.md) / [experiments/ideas](experiments/ideas.md)**。
> 既存レポートの主張を反対側から攻撃した記録は **[experiments/vs-notes](experiments/vs-notes/index.md)**（項番 `VN{NNN}`。改訂はこちらが正）。
> 本ページは**地図**。会話の開始時にまず読むのは [handoff.md](handoff.md)（現在地・次の手）。

## 現在地・次の手 → [handoff.md](handoff.md)

> **現在地と次の 1〜3 手は [handoff.md](handoff.md)**（上書き運用・セッション終了時に書き直す・旧版は [history/](history/)）。
> このページは**地図**（ディレクトリの入口・設計決定・参考リンク）だけを持ち、**追記で伸ばさない**。
> 数値の正本は [experiments/submissions.csv](experiments/submissions.csv)（提出・LB）/ [results](experiments/results.md) / [analysis/](analysis/index.md) 側で、**同じ数字を 2 か所で管理しない**。
> （経緯: 前のコンペで index に「現在地」を積み続けた結果 370 KB になり、いちばん読まれるページがいちばん読めなくなった。）

## ページ一覧

- **[handoff.md](handoff.md)** — 現在地・次の 1〜3 手（上書き運用）。旧版は [history/](history/)。

### research/ — 調査（外の情報）

コンペそのものの調査も、技術調査も、外の様子の観測もすべてここに集約する。入口は **[research/index](research/index.md)**。情報源の種類で 3 つに分ける。

| ディレクトリ | 置くもの | 主なページ |
|---|---|---|
| `competition/` | このコンペの Kaggle 上の情報（`scripts/fetch_kaggle_pages.py`） | [overview](research/competition/overview.md) · [data-format](research/competition/data-format.md) · [evaluation-metric](research/competition/evaluation-metric.md) · [offline-pip-runbook](research/competition/offline-pip-runbook.md) · [discussion](research/competition/discussion.md) · [public-notebook](research/competition/public-notebook.md)（＝**何が飽和しているか**）· [leaderboard](research/competition/leaderboard.md)（＝**いまの金圏はどこか**） |
| `papers/` | 論文（1 本 1 ページ） | [papers/index](research/papers/index.md) |
| `external/` | 論文以外の外部情報源（過去コンペの writeup・GitHub・モデルカード・ライブラリ） | [baseline-repo](research/external/baseline-repo.md)（NVARC repo・sorokin NB）· [prior-art](research/external/prior-art.md) · [sota-models](research/external/sota-models.md) |

### strategy/ — 全体戦略

**目標との差をどう埋めるか**を、分析・実験・外部調査を横断して検討する。優先順位・資源配分・方針転換の条件を記録する。

- 運用・現行 ST・一覧: [strategy/index](strategy/index.md)
- 命名: `ST{NNN}-{YYYY-MM-DD}.md`（初回 `ST001`）。[雛形](strategy/TEMPLATE.md)を使う。
- 現行 ST が決まったら、[handoff.md](handoff.md) にリンクと次の 1〜3 手を反映する。

### analysis/ — EDA・分析

**手元のデータ・自分の予測**を見て分かったことを置く（外の情報は research/ 側）。運用ルールは [analysis/index](analysis/index.md)。

| ページ | 内容 |
|---|---|
| [eda-overview](analysis/eda-overview.md) | データの第一印象（exp000）。Evaluation グリッドが Training の約 2 倍 |
| [AN001](analysis/AN001-2026-07-29-public-nb-improvement.md) | 公開 NVARC/sorokin NB の改善方針と、その前提の崩れ（LB 刻み 1/720・run 間 std 1.6pt・壁は生成側） |
| [AN002](analysis/AN002-2026-10-01-rerun-240-tasks.md) | 採点 rerun は 240 タスク → GPU 予算の充足率は ~104%（AN001 の「半分余っている」を訂正） |

> テーマごとに `analysis/eda-{topic}.md` / `analysis/error-{topic}.md` を追加し、
> **どの script で出したか**を必ず明記する（例: `scripts/analyze_overview.py`）。図は `data/outputs/analysis/{topic}/` に出す。

### method/ — 手法の解説

**採用した / 候補になっている手法が何をやっているか**を書く（結果は書かない）。運用ルールは [method/index](method/index.md)。

- 1 手法 1 ページ（`method/{手法名}.md`）。仕組み・効く条件・**このコンペでどう効くはずか**・効かない条件・実装（config キー / コスト）。
- 手法を採用するとき、公開解法や論文から持ち込むとき、行き詰まったときに書く。
- **書いている途中で出たアイデアは [ideas](experiments/ideas.md) へ転記する**（説明を書くこと自体がアイデア生成の手段）。

### experiments/ — 実験記録
- [submissions.csv](experiments/submissions.csv) — **提出と LB の台帳**（1 提出 1 行・`scripts/sync_submissions_csv.py` が Kaggle CLI から同期。LB の数字はここが正）
- [results](experiments/results.md) — 実験の一覧（索引）と実験をまたぐ考察。各実験のノート（EN）は `experiments/exp{NNN}/README.md`（wiki の外、リポジトリ直下の `experiments/`）
- [vs-notes](experiments/vs-notes/index.md) — 敵対的監査（`VN{NNN}`）。1本あたり実験ノート最大5本。既存ノートの主張を攻撃する。数値・結論の改訂はこちらが正
- [guardrails](experiments/guardrails.md) — ダメだったこと（LB を下げた / 効かないパターン）
- [ideas](experiments/ideas.md) — 実験アイデア（着手前 brainstorm）

## 主要な設計決定

（旧 `wiki/experiments/decisions.md` を 2026-10-01 に統合。原本は `_archive/wiki/decisions.md`）

| 決定 | 理由 | 日付 |
|------|------|------|
| NVARC 再現をベースに採用 | 2025 年 1 位（24.03%）、コードが OSS 化済み（[NVARC GitHub](https://github.com/1ytic/NVARC)）、再現性が高い | 2026-04-23 |
| Qwen3 4B + LoRA | NVARC 実績あり、T4 16GB で 4bit 量子化なら動作可能 | 2026-04-23 |
| LLM プログラム合成を補完として追加 | train 全一致が保証されるため、確信度最高の予測として最優先採用できる | 2026-04-23 |
| 提出戦略: 上位 2 候補を提出 | 各 test output 2 attempts（旧記載の「最大 3 提出」は誤り）。プログラム合成優先 → TTT/TRM 補完 | 2026-04-23 |
| exp001（ルールベース）から着手 | まず提出パイプラインを確立してから高度な手法へ | 2026-04-23 |
| 三兄弟戦略 70:30:0 配分 | AGI-2 本命 / AGI-3 遊び / Paper Track 見送り | 2026-06-08 |
| 自前 NVARC 実装をやめ、公開 NVARC/sorokin NB の fork を土台にする | 公開 fork で LB ~28〜30 が出ており、自前再現（exp003）より早い | 2026-07 |
| 測定はローカル eval（層化 32 タスク）に一本化 | 単発提出の分解能 ±4.5pt では改変の効果が読めない（[AN001](analysis/AN001-2026-07-29-public-nb-improvement.md) (0-3)） | 2026-07-29 |
| Backlog.md を廃止し competition-template の運用（handoff / experiments / submissions.csv）へ移行 | ワークスペース共通の運用に揃える | 2026-10-01 |

## 参考リンク

- Kaggle コンペ: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2 （姉妹: arc-prize-2026-arc-agi-3 / arc-prize-2026-paper-track）
- 公式: https://arcprize.org
- ベース: NVARC https://github.com/1ytic/NVARC ・ sorokin NB https://www.kaggle.com/code/sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue ・ checkpoint https://www.kaggle.com/models/sorokin/qwen3_4b_grids15_sft139
- 関連論文: [papers/index](research/papers/index.md)
