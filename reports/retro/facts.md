# 振り返り用の事実表 — ARC Prize 2026 - ARC-AGI-2（終了・銀メダル）

作成 2026-12-09。出典はすべてプロジェクトのルートからの相対パス。数値は資料からの引用。台帳から自分で計算した値には「（この表で計算）」を付け、計算は `reports/retro/scripts/` の 2 本に置いた（`pub_priv.py` → `pub_priv.json`・`lb_table.py` → `lb_table.json`）。

- 主な一次資料: `wiki/experiments/submissions.csv`（以下「台帳」・public / private / verdict 列）・`data/inputs/kaggle/2026-12-09/`（以下「公式データ」: `private_leaderboard_with_medals.csv`・`my_submissions_with_private.csv`・`competition_meta.json`）・`wiki/experiments/results.md`・`wiki/experiments/guardrails.md`・`wiki/experiments/ideas.md`・`wiki/strategy/ST001-2026-10-02.md`・`wiki/strategy/ST002-2026-10-27.md`・`wiki/history/handoff-*.md`・`wiki/analysis/AN001`・`AN010`・`AN017`・`wiki/experiments/vs-notes/VN001-strat65-ruler.md`・`wiki/research/competition/writeups-synthesis-2026-11-05.md`・各 `experiments/expNNN/README.md`
- 台帳と公式データの照合: 採点済み 66 本の public / private は全件一致（不一致 0・片方だけの提出 0）（`pub_priv.json` の `api_check`）。
- 「読み」と書いた行は解釈。それ以外は資料の記述か計算の結果。

## 0. 前提（評価の仕組みと数え方）

- コンペ: 2026-03-25 公開・**2026-11-02 23:59 UTC 最終締切**・entry / team merger 10-26。notebook 提出のみ・GPU 720 分・1 日 1 本・final 2 本・賞金 $700,000（公式データ `competition_meta.json`）。
- 採点: Kaggle の L4×4 で hidden を **240 タスク（public 120 ＋ private 120）を 1 回の 12h の rerun で**処理する（`wiki/analysis/AN002-2026-10-01-rerun-240-tasks.md`・`competition_meta.json` の leaderboardPercentage 50）。public と private は**同じ実行**で付く。
- 点の刻み: 1/720（タスクの点 = 当たった test input の割合）。**1 タスク = 0.833pt**（`wiki/analysis/AN001-2026-07-29-public-nb-improvement.md` (0)）。以下 public・private とも pt（百分率）で書く。
- 採点にかかる時間: 18〜26h。host が 10-29 に「締切後に返っても final に選べる」を取り消し、final に選べるのは締切前に返った提出だけになった（`wiki/history/handoff-2026-10-31-am.md`）。

## 1. 基本の事実

| 項目 | 値 | 出典 |
|---|---|---|
| チーム | Hira Norm（1 人・hiranorm） | 公式データ `private_leaderboard_with_medals.csv` 94 行 |
| 参加チーム | 3,543（meta の totalTeams。private LB の csv は 3,544 行） | `competition_meta.json`・`pub_priv.json` |
| 結果 | **private 40.83・93 位・銀メダル**／public 50.56・69 位 | `private_leaderboard_with_medals.csv` |
| 採用された提出 | **57861092 = exp157 v2**（private と public の両方の採用 id が同じ） | 同上 |
| メダルの線（private） | 金 78.33（17 位まで）・銀 27.50（177 位まで）・銅 25.42（354 位まで） | `pub_priv.json` の `medal_lines`（この表で計算） |
| 1〜3 位（private） | 91.25（Yi-Chia Chen・public 2 位）・90.00（Tufa Labs・public 1 位）・87.22（I have an overfitting problem = 10 位 notebook の作者・public 10 位） | `private_leaderboard_with_medals.csv` |
| 金との差 | −37.50pt（≈ 45 タスク）（この表で計算） | — |
| public → private | 50.56 → 40.83（−9.73） | 台帳 57861092 |
| 提出数 | 台帳 67 行 = 採点済み 66（締切内 65・late 1）＋ 点なし 1（54247741・07-02）。Kaggle の SubmissionCount は 65（差の理由は**未確認**） | 台帳・`private_leaderboard_with_medals.csv` |
| 初提出 | 2026-04-23（51964992・0.00） | 台帳 |
| チームの結成 | 組まなかった（team merger の期限 10-26 を越えて 1 人） | `competition_meta.json`・台帳 |
| 前年（ARC Prize 2025・同じ ARC-AGI-2） | public 7.08（36 位タイ）→ private 5.28（13 位タイ） | `wiki/research/external/arc-prize-2025-solutions.md` 42 行 |

### final の 2 本

- **1 本目は exp157 v2（57861092）で確定**（公式の採用 id）。
- **exp161（57888294・private 46.25）は選ばれていない**: 選ばれていれば 2 本の max の 46.25 が採用されるはずで、採用は 40.83（公式データから確定）。
- 2 本目は **exp127（57646173・public 44.86 / private 37.92）**（**ユーザーが 2026-12-09 に Kaggle の My Submissions の画面で確認**。選択の欄を読む API は 401 で読めない）。段取りは「exp161 が締切前に返れば exp127（44.86）と public の高い方、返らなければ exp127」で、exp161 は 40.28 < 44.86 なので**どちらの分岐でも exp157 v2 ＋ exp127**（`wiki/history/handoff-2026-11-03.md` 20 行・`handoff-2026-11-05.md`）。締切後の記録は「確定はユーザーの操作で未確認」（`wiki/handoff.md`）だったが、12-09 に段取りどおりと確認した。公式データとも矛盾しない（2 本目の private 37.92 ≤ 40.83）。

## 2. 時系列（局面と決定）

日付は UTC（台帳の date_utc）。JST の記録は JST と書く。

| 時期 | 局面・土台 | 出来事・決定 | public → private | 出典 |
|---|---|---|---|---|
| 04-23〜05-03 | 公開 notebook の fork（2024 年 1 位の notebook → NVARC / sorokin 系 `arc2_qwen3_unsloth_flash_lora_batch4_queue 25-1st`） | 2024 年 1 位系は 5.42。NVARC 系の fork v1〜v6 で 24.72〜30.56 | 5.42 → 4.58 / 1.94、fork 24.72〜30.56 → 20.83〜26.53 | 台帳 |
| 05-03〜06-16 | （提出なし） | — | — | 台帳 |
| 06-16〜07-31 | NVARC 系の fork（Failed in AIMO・learned-from-aimo・Fork of ...flash_lora_batch） | 06-30 時点「exp002（LLM のプログラム合成）一時停止・L4×4 は internet off で pip 不可」・配分「AGI-2 / AGI-3 / Paper Track = 70:30:0」。07-03 exp002（Qwen3-4B zero-shot）は 0.00。**07-29 AN001: fork 22 本の std 1.63・単発の分解能 ±4.5pt → 「これまでの差は全部ノイズ読み」** | fork の最高 30.56 | `wiki/history/handoff-2026-06-30.md`・AN001 (0-3)・台帳 54280851 |
| 07-31〜09-30 | （空白 2 か月） | 09-30 に 1 本だけ（2024 年 1 位系・5.00） | 5.00 → 2.50 | `handoff-2026-10-01-1.md`・台帳 56711553 |
| 10-01 | 再開（優先度は低め） | competition-template の運用へ移行。public 30.56・534 / 2,282 位・金線 33.89。ARC Prize が 10-01 に Qwen3.8-27B の semi-private 42.4% を公表 | — | `handoff-2026-10-01-1.md`・`wiki/research/competition/lb-jump-2026-10-16.md` §0 |
| 10-02 | **本格参加・Colab Pro+ を使う**（ST001） | 主軸「NVARC に 27B の LLM プログラム合成を足す hybrid」。精度は Colab・時間は Kaggle | — | `wiki/strategy/ST001-2026-10-02.md` §1 |
| 10-03〜10-08 | 27B 単体・hybrid | 27B 1 回書き単体 6.11・hybrid v0 30.56 / 28.06・ゲームハーネス単体 16.11・hybrid v1 29.86 | 6.11 → 9.17 ほか | 台帳 56802670・56835218・56862787・56884234・56905663 |
| 10-08〜10-11 | **単体で土台を決める**（ユーザー 10-08: NVARC を混ぜると読めない） | SGLang ゲーム 15.00 / 17.50・1 回書き xhigh 14.86・**直答 xhigh 24.72 → 直答を単体の土台に**（10-11）。10-11 ユーザー: NVARC 側の continued SFT は見送り・Qwen に集中 | 24.72 → 18.61 | `handoff-2026-10-10.md`・`handoff-2026-10-11b.md`・台帳 57058253 |
| 10-11〜10-16 | 金線の急上昇 | 金線 41.81（10-11）→ 57.08（10-16）。「40〜70 の帯が 1 週間でできた」 | — | `handoff-2026-10-12.md`・`handoff-2026-10-17.md`・`lb-jump-2026-10-16.md` |
| 10-12〜10-19 | 直答に足していく | MTP 2・lbl（10-14 ユーザー「実験のベースは lbl」）・rescue・**事実のブロック 35.83（10-16・自己最高・61 位 = 銀圏）**・fill の **exp068 41.39 / 41.67** | 35.83 → 29.03・41.39 → 30.14 | `handoff-2026-10-14.md`・`handoff-2026-10-17.md`・台帳 |
| 10-15 | 揺れの見直し | exp037 と同じ物の rerun が 21.39 / 30.28（差 8.89）→ AN017「サンプリングだけで 1 本の std 2.3〜2.8」 | — | `wiki/analysis/AN017-2026-10-15-lb-sampling-variance.md` |
| 10-20〜10-25 | exp068 の派生が public で全部下 | サーバ設定・code3・MTP probabilistic・prefetch が 32〜38。host が 10-23 に「dataset の cache が一部の region で不安定だった・直した」。exp068 の 3 本目 38.61 | §5-3 | `handoff-2026-10-22d.md`・`handoff-2026-10-25.md`・台帳 |
| 10-23〜10-24 | 別の器を閉じる | Flash-Next の REAP ＋ L4×4（exp118: h1 で 27B と区別できない → 閉じる・SOFT）・9B（exp119）・4B | — | `handoff-2026-10-24.md`・`experiments/exp118/README.md` |
| 10-24〜10-30 | **DeepSeek-V4.1-Flash の本で 27B を蒸留（LoRA SFT）** | 10-24 ユーザー「生徒を 27B にしよう」。sft126 → **exp127 44.86（自己最高・57 位）**。sft128 / 132 / 138・vLLM 0.32 を LB で比較 | 44.86 → 37.92 | `experiments/exp126/README.md`・台帳 57646173〜57790993 |
| 10-27 | ST002 | 「金線（66.53）との差は 12h で投げきれるキーの数（被覆 ~72%）」。本線は 27B ＋ adapter、Spark 蒸留は条件付きの探索枠（10-28 に閉じる） | — | `wiki/strategy/ST002-2026-10-27.md` §1・§4 |
| 10-31〜11-02 | 速さの仕上げ | 10-31 ユーザー「新しいことはやめる。今の最善をギリギリまで」。見捨て 11.80h（exp155 39.31）→ A ＋ NCCL_BUFFSIZE（exp156）→ **LoRA を FP8 に焼き込み exp157 v2 = 50.56（11-01・自己最高）**→ exp161（見捨て +0.1h）40.28 | 50.56 → **40.83**・40.28 → 46.25 | `handoff-2026-11-01.md`・`handoff-2026-11-03.md`・台帳 |
| 11-02 23:59 | 締切 | final は §1 | — | — |
| 11-03〜11-06 | 締切後 | 上位 writeup の横断（11-05）。**exp162 = 10 位の公開 notebook を差分なしで late: 79.31**（11-05 提出）。exp163（自前 REAP の統計）は段 A まで。11-06 に Late Submission のボタンが非活性（ユーザー報告）→ 以後提出なし | 79.31 → **89.17** | `wiki/research/competition/writeups-synthesis-2026-11-05.md`・台帳 58015175・`wiki/handoff.md` |
| 12-09 | 結果の取得 | private 40.83・93 位・銀 | — | 公式データ |

### 金線と自分の public 順位の推移（当時の定点）

| 日付 | 金線（public） | 自分の public | 出典 |
|---|---|---|---|
| 10-01 | 33.89（14 位） | 30.56・534 / 2,282 位 | `handoff-2026-10-01-1.md` |
| 10-04 | 35.69 | 30.56 | `handoff-2026-10-05-1.md` |
| 10-11 | 41.81（15 位） | 30.56・660 位 | `handoff-2026-10-12.md` |
| 10-16 | 57.08 | 35.83・61 位 | `handoff-2026-10-17.md` |
| 10-22 | 66.53（16 位） | 41.67・55 位 | `handoff-2026-10-22d.md` |
| 10-27 | 69.44（16 位） | 44.86・57 位 | `handoff-2026-10-27.md` |
| 10-28 | 69.72（16 位） | 44.86・59 位 | `handoff-2026-10-30.md` |
| 最終 | （private の金 78.33） | 50.56・69 位（private 93 位） | 公式データ |

### 最終解法（exp157 v2）の中身

Qwen3.8-27B（公式 FP8・L4×4・vLLM 0.32）の**直答**（出力グリッドを直接答える・xhigh・思考 61k）＋ lbl（グリッドのサイズの列）＋ 事実のブロック ＋ MTP 2 ＋ rescue ＋ fill（= exp068）に、DeepSeek-V4.1-Flash の当たりの本 275 本で学習した LoRA（sft126・r16）を FP8 の重みに焼き込み、見捨ては PID 1 + 11.80h、use_local_argmax_reduction ＋ NCCL_BUFFSIZE（台帳 57861092・57824214・57646173・57291598 の verdict、`experiments/exp157/README.md`）。

## 3. LB に出した打ち手の表

### 「今から見た効果」の判定規則（この表で決めた規則・当時の判定とは別）

- **幅**: 同じ構成の再提出 5 組（exp068 ×3・exp017 ×2・exp117 ×2・exp009 ×2・exp037 / exp046）の pooled SD = **public 2.95・private 3.23（df 6）**（`pub_priv.json`・この表で計算）。参考: exp068 ×3 だけなら public 1.69 / private 1.16、ほぼ同じ構成の exp157 v2 / exp161 を足すと 3.87 / 3.32、AN017 のサンプリングだけの下限 2.3〜2.8（public）。
- 差 = 腕の平均 − 起点の平均。線 = 2 × SD × √(1/n腕 + 1/n起点)。1 本対 1 本なら public 8.3pt（≈ 10 タスク）・private 9.1pt。
- **あった（上げた / 下げた）**: public と private の両方で線の外・同じ向き。片方だけなら「あった（public のみ / private のみ）」。
- **なかった**: 腕が 2 本以上で、public・private とも腕の平均 ≤ 起点の平均（効果ゼロの証明ではない）。
- **区別できない**: それ以外。
- 起点は台帳の baseline_id か、事前登録で使った基準（exp068 ×3 の平均 = 「B」40.56 / 30.88）。計算は `lb_table.py`。
- 「当時の判定」は台帳 verdict の要約（public だけを見た読み）。

### 3-1. 10-01 以前（公開 notebook の fork の時期）

| 群 | 何を変えたか | public（提出順） | private（提出順） | 当時の判定 | 今から見た効果 |
|---|---|---|---|---|---|
| 説明なし・0 点 | 04-23（51964992）・07-01（54226488）・07-20（54842551） | 0.00 ×3 | 0.00 ×3 | — | —（中身は台帳に無い） |
| exp002 | Qwen3-4B zero-shot のプログラム合成 ＋ exp001 の fallback | 0.00 | 0.00 | 隠しセットで 0 解 | — |
| 2024 年 1 位系の notebook | そのまま / max_seq_length 8192→10000（09-30） | 5.42・5.42・5.00 | 4.58・1.94・2.50 | 09-30 「差 −0.42 はノイズ範囲」 | 区別できない |
| NVARC 系 fork（public ≥ 24 の 26 本） | 公開 notebook の版違い・per-task 上限・LoRA の設定など。中身の多くは未記録 | 24.72〜30.56（平均 28.32） | 18.47〜27.08（平均 23.27） | AN001 で「同系統の揺れ」 | 群の中で public と private は無相関（Pearson −0.19・§4） |
| 　うち v5 | LoRA r=64・lr 1e-4・fp32 LoRA・cpu_amp | 30.56 | 20.83 | 「分布の上端でノイズと区別できない」 | 区別できない（対 本家 29.72 ×5: +0.84 / −2.67） |
| 　うち learned-from-aimo v1 | per-task 上限 1200→1800 s | 30.56 | 22.22 | 「+1 タスク差 = ノイズ範囲」 | 区別できない（+0.84 / −1.28） |
| 　うち public 29.72 の 5 本 | 本家 notebook（v3・Failed in AIMO v1 / v2・2nd random・本家とバイト一致の v2） | 29.72 ×5 | 22.78・21.53・21.11・27.08・25.00 | 「29.72 = 本家系統 5 回目の同値」 | 同じ public で private は 21.11〜27.08（§4） |

### 3-2. 10-01 以降（自作の時期・締切内 32 本と late 1 本）

| exp | 何を変えたか（1 行） | 起点 | public（提出順） | private（提出順） | 当時の判定 | 今から見た効果（差 public / private） |
|---|---|---|---|---|---|---|
| （未記録） | 10-02 の 56776771（description「1st」） | — | 28.47 | 26.53 | — | —（中身は**未記録**） |
| exp007 | 27B 1 回書き単体（thinking 24k・NVARC なし） | — | 6.11 | 9.17 | 「混入で ~0 の仮説は否定」 | —（27B 単体の基準点） |
| exp009 | hybrid v0（NVARC → 残り時間で 27B → 統合） | NVARC 29.72 ×5 | 30.56・28.06 | 21.67・26.67 | 「net は +1〜−2 で揺れ、正とは言えない」 | 区別できない（−0.41 / +0.67） |
| exp012 | ゲームハーネス単体（REPL の道具・L4×4） | exp007 | 16.11 | 17.50 | 「≥ 10.6 で hidden にも移る」 | あった（public のみ・上げた）（+10.00 / +8.33） |
| exp014 | hybrid v1（NVARC 8 views ＋ ゲーム） | NVARC 29.72 ×5 | 29.86 | 24.58 | 「判定不能帯・識別力なし」 | 区別できない（+0.14 / +1.08） |
| exp017 | ゲーム単体の serving を SGLang に | exp012 | 15.00・17.50 | 14.58・22.08 | 「2 本の平均で差なし」 | 区別できない（+0.14 / +0.83） |
| exp024 | 1 回書きを xhigh に | exp007 | 14.86 | 15.42 | 「xhigh は hidden に移る・土台にはしない」 | あった（public のみ・上げた）（+8.75 / +6.25） |
| exp021 | **直答 xhigh 単体（思考 61k）** | exp012 | 24.72 | 18.61 | 「≥ 20.11 → 直答を単体の土台に」 | あった（public のみ・上げた）（+8.61 / +1.11） |
| exp037 / exp046 | 直答 ＋ MTP 2（同じ物を 2 回） | exp021 | 21.39・30.28 | 19.17・24.31 | 1 本目「読まない」→ 2 本目「同じ構成で 8.89 差・揺れの見積もりが小さすぎる」 | 区別できない（+1.12 / +3.13） |
| exp042 | ＋ lbl（グリッドのサイズの列） | exp037/046 | 28.19 | 21.11 | 「lbl を土台に」→ 2 本の平均で読み直して「+2.35・効いたとは言えない」 | 区別できない（+2.36 / −0.63） |
| exp054 | ＋ rescue | exp042 | 27.64 | 18.47 | 「±4 の帯で読まない」 | 区別できない（−0.55 / −2.64） |
| **exp058** | **＋ 事実のブロック（CPU で作った盤面の事実）** | exp042 と exp054 の平均 | 35.83 | 29.03 | 「Δ +7.92 → 土台に入れる（SOFT）」 | **あった（上げた）**（+7.91 / +9.24・この表の規則で両方線の外になった唯一の自作の手） |
| exp068 | ＋ fill（新規停止の後の空きで残りのジョブ）（同じ版 ×3） | exp058 | 41.39・41.67・38.61 | 30.14・32.22・30.28 | 「水準 ~41.5」→ 3 本目で基準 B = 40.56 | 区別できない（+4.73 / +1.85） |
| exp071 | rerun の並び（マス数の小さい順） | B | 39.03 | 37.78 | 「並びの上積みは LB では支持されない」 | 区別できない（−1.53 / +6.90） |
| exp088 | サーバ設定（util 0.94・prefix cache なし・graph 64） | B | 32.36 | 37.22 | 「害を疑う → 土台にしない」 | あった（public のみ・下げた）（−8.20 / **+6.34**） |
| exp082 | 強制回答を code3 に ＋ 答えの枠 +2,048 | B | 34.03 | 35.97 | 「final の候補から外す」 | 区別できない（−6.53 / +5.09） |
| exp103 | MTP の draft を probabilistic に | B | 36.53 | 35.69 | 「害とも無害とも言わない」 | 区別できない（−4.03 / +4.81） |
| exp117 | 重みの先読み ＋ 起動の待ち 5,400 s（同じ版 ×2） | B | 37.64・36.53 | 31.11・34.58 | 「修正の後も exp068 の水準に戻らない」 | 区別できない（−3.47 / +1.96） |
| exp127 | ＋ sft126 の LoRA（DeepSeek の本 275 本の蒸留） | B | 44.86 | 37.92 | 「≥ +4 → 採用・final の候補（SOFT）」 | 区別できない（+4.30 / +7.04・private は線 7.5 の手前） |
| exp130 | adapter を sft128 に | B | 44.44 | 29.31 | 「sft126 と区別できない」 | 区別できない（+3.88 / −1.57） |
| exp134 | adapter を sft132 に | B | 39.72 | 32.78 | 「読まない・sft132 が良い証拠なし」 | 区別できない（−0.84 / +1.90） |
| exp140 | vLLM 0.30 → 0.32 | exp134 | 42.50 | 33.61 | 「読まない・0.32 に害の証拠なし」 | 区別できない（+2.78 / +0.83） |
| exp144 | adapter を sft138（r32）に | exp140 | 35.69 | 37.78 | 「害の線を越えた → final は sft126 のまま」 | 区別できない（−6.81 / +4.17） |
| exp155 | 0.32 ＋ sft126 ＋ 見捨て 11.80h | exp127 | 39.31 | 40.14 | 「帯の下・原因は未分離」 | 区別できない（−5.55 / +2.22） |
| **exp157 v2** | LoRA を FP8 に焼き込み ＋ A ＋ BUFFSIZE（採用の提出） | exp127 | 50.56 | **40.83** | 「public の自己最高・final の 1 本目・原因は未分離」 | 区別できない（対 exp127: +5.70 / +2.91）。対 exp155 は public のみ（+11.25 / +0.69） |
| exp161 | exp157 v2 の見捨てを +0.1h（11.90h） | exp157 v2 | 40.28 | **46.25** | 「同じ経路の 2 本目 = 揺れの推定・50.56 は上振れ側の公算」 | あった（public のみ・下げた）（−10.28 / **+5.42**）。実質は同じ構成の揺れ |
| exp162（late） | **10 位の公開 notebook を差分なしで**（Flash-Next W4A16 ＋ REAP448 ＋ AZ-Focus） | exp157 v2 | 79.31 | **89.17** | 「事前登録の 72〜84 = 再現・土台は壊れていない」 | **あった（上げた）**（+28.75 / +48.34） |

- 補足（この表で計算）: adapter の経路 8 本（exp127〜exp161）を群で見ると、B に対して public +1.61（線 4.0）・private +6.45（線 4.4）で「あった（private のみ・上げた）」。
- 補足（この表で計算）: 自作の時期に「両方で線の外」になったのは exp058（事実のブロック）だけ。public のみで線の外は、系統の切り替え（ゲーム・1 回書き xhigh・直答）と、exp088・exp161（下げた向き・private は逆に上）。

## 4. public と private の関係

計算は `reports/retro/scripts/pub_priv.py`（出力 `pub_priv.json`）。

| 集合 | n | Pearson | Spearman | private − public の平均 |
|---|---|---|---|---|
| 締切内の採点済み全部 | 65 | 0.930 | 0.818 | −3.93 |
| 締切内・0/0 を除く | 61 | 0.892 | 0.780 | −4.19 |
| 〜09-30（fork の時期・0/0 を除く） | 29 | 0.927 | 0.108 | −4.77 |
| 〜09-30 の NVARC 系 fork（public ≥ 24） | 26 | **−0.192** | −0.238 | −5.05 |
| 10-01〜（再開後） | 32 | 0.857 | 0.817 | −3.66 |
| 10-11〜（直答の系統: exp021 以降） | 23 | 0.721 | 0.553 | −4.73 |
| 10-26〜（adapter の経路: exp127〜161） | 8 | **−0.031** | 0.095 | −4.84 |
| late を含む全部（0/0 を除く） | 62 | 0.922 | 0.791 | −3.96 |

- 全体の高い相関は系統の違い（5 点台・16 点台・25〜45 点台・79 点）が作る。**同じ系統の中（fork 26 本・adapter 8 本）では public は private の順を写さなかった**（Pearson −0.19・−0.03）（この表で計算）。
- 同じ構成の組（この表で計算）:

| 組 | public | private | public 最大の回が private も最大か |
|---|---|---|---|
| exp068 ×3 | 41.39・41.67・38.61（SD 1.69） | 30.14・32.22・30.28（SD 1.16） | はい |
| exp017 ×2 | 15.00・17.50 | 14.58・22.08 | はい |
| exp117 ×2 | 37.64・36.53 | 31.11・34.58 | いいえ |
| exp009 ×2 | 30.56・28.06 | 21.67・26.67 | いいえ |
| exp037 / exp046 | 21.39・30.28 | 19.17・24.31 | はい |
| exp157 v2 / exp161（見捨て +0.1h だけ違う） | 50.56・40.28 | 40.83・46.25 | **いいえ** |
| public 29.72 の 5 本（本家系統） | 29.72 ×5 | 21.11〜27.08（SD 2.51） | —（public が同点） |

- **public 最大の提出（exp157 v2・50.56）は private で自分の 2 番目（40.83）**。締切内の private 最大は exp161 の 46.25 で、public では自分の 7 番目（`pub_priv.json`）。
- 仮の選択（公式 private LB に入れた順位・同点は上下で幅・この表で計算）:

| 選び方 | 採用される private | private 順位 | メダル |
|---|---|---|---|
| 実際（exp157 v2 ＋ exp127） | 40.83 | 93（計算 92〜93） | 銀 |
| public 上位 2 本（exp157 v2 ＋ exp127） | 40.83 | 同上 | 銀 |
| exp157 v2 ＋ exp161 | 46.25 | **80** | 銀 |
| fork の時期の private 最高（27.08）を持っていた場合 | 27.08 | 184〜193 | 銅 |
| late の exp162 を仮に入れた場合 | 89.17 | **3** | 金（線 78.33） |

- 読み: 締切内のどの 2 本を選んでもメダルの色は銀のまま（private 最大 46.25 < 金線 78.33）。
- 「exp161 は exp157 v2 と同じ経路 = 相関が高く保険にならない」ことが exp127 を 2 本目に置く理由として記録されている（`handoff-2026-11-03.md` 20 行）。実測では同じ経路の 2 本の private は 40.83 と 46.25 で、差 5.42 は pooled SD 3.23 の 1.7 倍（この表で計算）。
- exp068 の派生 6 本（exp071・088・082・103・117 ×2）は public の平均 36.02 で exp068 ×3 の 40.56 より下（当時「派生は全部下」）だが、**private の平均 35.39 は exp068 ×3 の 30.88 より上**で、6 本中 5 本が exp068 ×3 の private の最大 32.22 より上、残る 1 本（exp117 の 1 本目 31.11）も平均 30.88 より上（`lb_table.json` の `exp068_derivs`）。

## 5. ローカルの計器（CV）は LB を予測したか

### 5-1. 計器の変遷

- **層化 32 タスク（exp004〜・NVARC の時期）**: 本家 NVARC の top-2 33.3% / oracle 34.9%（exp004）、p=0.125 で 34.4%（exp005）。results.md の Competition Status に「**LB との対応は未較正**」。CLAUDE.md の 4 に「ローカル eval が LB を予測するかはまだ確かめていない（SFT checkpoint への public eval 混入も未確認）」。この計器で LB に出した対の比較は無い → **未検証**（`wiki/experiments/results.md` 29〜33 行・`CLAUDE.md`）。
- 10-01 以降は 27B 用に計器を作り直した: rep32（プログラム合成で解けるタスクに偏った 32）・rest88（eval 120 − rep32）・層別 65 の h1（33 タスク）/ 層別 54・予算のモデル（被覆 × 精度）の「見込みの LB」・Kaggle の commit（L4×4・16〜29 タスク）（`results.md` exp011〜exp029・AN010）。
- ST001（10-02）: 「CV と LB の整合: LB を予測するかは未確認」「public eval は Qwen3.8 系の学習データに混入している可能性」（`ST001-2026-10-02.md` §2）。exp032: training の正解率 76% 対 eval 30%（ARC-AGI-1 由来の汚染と未分離）（`results.md` exp032）。

### 5-2. 対になった数字（この表で計算・`lb_table.json`）

予算のモデルの見込み（AN010 の中央の列）と LB:

| kernel | 見込み | public | private |
|---|---|---|---|
| exp012 ゲーム | 19.4 | 16.11 | 17.50 |
| exp007 1 回書き medium | 8.9 | 6.11 | 9.17 |
| exp024 1 回書き xhigh | 23.1 | 14.86 | 15.42 |
| exp021 直答 | 22.6 | 24.72 | 18.61 |

- 4 点で Pearson 0.83 / Spearman 0.40（public）・0.90 / 0.40（private）。見込みは public を平均 3.05 上回る（4 本中 3 本で見込み > LB）。AN010「2 本とも、どの s・H の組でも見込み > 実 LB」「残差は区間（±5〜8）の中」。VN001 で「直答の見込みは層の作りの分だけ中央 +2.9pt 高い側」（`AN010-2026-10-10-projection-vs-lb.md`・`VN001-strat65-ruler.md`）。
- 予測が大きく外れた例: exp024 は見込み 23.1 に対し 14.86（−8.2・台帳 57030854）。exp071 は「exp068 ＋ 模擬 +4〜+9.5 ≈ 45〜51」に対し 39.03（台帳 57337550）。exp014 は見込み ~31〜32 に対し 29.86（判定不能帯と事前に記録・台帳 56905663）。

adapter の h1（Colab・33 タスク・2 本の平均）と、その adapter を入れた提出の LB:

| adapter | h1 | public | private |
|---|---|---|---|
| 素（exp068 ×3） | 18.25 | 40.56 | 30.88 |
| sft126 → exp127 | 20.58 | 44.86 | 37.92 |
| sft128 → exp130 | 22.00 | 44.44 | 29.31 |
| sft132 → exp134 | 19.50 | 39.72 | 32.78 |
| sft138 → exp144（vLLM 0.32） | 20.50 | 35.69 | 37.78 |

- 5 点で Spearman 0.50（public）・0.00（private）。h1 で最も高かった sft128 は private で最も低い（29.31）（この表で計算・h1 は `experiments/exp126` / `exp128` / `exp132` / `exp138` の README の見出し）。
- h1 の分解能: 「h1 の関門（+3.3pt）は F 層の 1 タスク（6.3pt）で越える」（VN001）。exp053 の帰無の sd 2.03（`experiments/exp126/README.md`）。

### 5-3. 計器と LB の食い違いの記録

- exp068 の派生 4〜6 本が public で全部 exp068 より下（10-20〜10-24）→ 当時は「個々の害と環境のずれが分けられない」（台帳 57502665・57543620）。host が 10-23 に cache の不安定を認めた（`handoff-2026-10-25.md`）。private ではこの 6 本が exp068 ×3 より上（§4）。
- Kaggle の commit（1.5〜1.7h）は本番の 12h の時間の揺れを写さない（AN017 留保・台帳 57415100）。

## 6. LB の揺れの大きさ（推定の変遷）

| 時点 | 推定 | 出典 |
|---|---|---|
| 07-29 | NVARC 系 fork 22 本の std 1.63・単発 2 本の差の 95% ±4.5pt | AN001 (0-3) |
| 10-01〜 | 規則「提出 1 本で 4pt 未満の差を判定しない（同系統の run 間 std 1.6pt）」 | `.claude/rules/arc2.md` 6 行 |
| 10-11 | SGLang ゲームの同じ版で 15.00 / 17.50（差 2.50） | 台帳 57015059 |
| 10-15 | **サンプリングだけで 1 本の std 2.3〜2.8・2 本の差の SD 3.2〜4.0**。同じ構成の 21.39 / 30.28 は 2.2〜2.8σ | AN017 |
| 10-25 | exp068 ×3 の SD 1.69 | 台帳 57619018 |
| 11-02 | exp157 v2 / exp161 の差 10.28 →「AN017 の 8.89 と同じ桁」 | 台帳 57888294 |
| 11-05 | 他チーム: 4 位の同じ notebook 5 本は SD 4.29（レンジ 11.1）・NVARC 系は SD 1.23（60 位） | `writeups-synthesis-2026-11-05.md` 7 |
| 最終 | **同じ構成 5 組の pooled SD: public 2.95・private 3.23（df 6）**。exp157 / 161 を足すと 3.87 / 3.32 | `pub_priv.json`（この表で計算） |

## 7. 資源と数

| 項目 | 値 | 出典 |
|---|---|---|
| Kaggle の GPU | 毎週土曜に 30h（L4×4 は 2 倍消費 → 1 回あたり L4×4 で 15h）・10-03〜10-31 の 5 回。ARC2 は同時 1 本まで（ARC3・Gemma と共用） | ST001 §2・`handoff-2026-10-05-1.md` |
| Colab | Colab Pro+（10-02〜）・G4 = RTX PRO 6000・8.9 units/h。1 run の目安 ~15 units の規則（ideas 151 行）。**使った units の合計は未記録** | `handoff-2026-10-05-1.md`・`ideas.md` |
| 外部 API | DeepSeek-V4.1-Flash の本の池は DeepInfra で $4.10。10-25 にユーザーが $15 を追加 | `experiments/exp126/README.md` |
| 見送った学習の費用見積もり | 27B のオンライン GRPO ~600 units・27B の RFT / DPO ~150 units・TTT ~1,000 L4-h | `ideas.md` 554 行・ST002 §6 |
| 実験 | `experiments/` に exp004〜exp163 の 160 ディレクトリ・EN（README.md）158 本。exp000〜003 は旧構造（`wiki/history/results-2026-07-29.md`） | ディレクトリの数え上げ |
| 分析ノート | AN001〜AN039（39 本） | `wiki/analysis/` |
| 監査ノート | VN001 の 1 本 | `wiki/experiments/vs-notes/` |
| 戦略 | ST001（10-02）・ST002（10-27） | `wiki/strategy/` |
| handoff の退避 | 62 本（06-30・10-01〜11-06）＋ 現行 1 | `wiki/history/` |
| 提出 | 台帳 67 行（§1）。10-01〜締切の自作の時期は 32 本で、使った kernel は 26 系統 ＋ 未記録 1 | 台帳 |

## 8. 上位との差（事実のみ・詳細は別ノート）

詳細は並行で作成中の [final-results-and-top-writeups-2026-12-09.md](../../wiki/research/competition/final-results-and-top-writeups-2026-12-09.md) に置く（この表の作成時点では未作成）。

- **土台のモデル**: 上位の writeup（public 2・4・9・10・15・60 位）はすべて **Qwen3.8-Flash-Next**（MoE を剪定 / 量子化）。私たちは **Qwen3.8-27B**（dense）（`writeups-synthesis-2026-11-05.md` の横断の表）。1 位 Tufa Labs・3 位 nvbanana の writeup は 11-05 時点で未公開。nvbanana のコメントに「Qwen3 4B で 77.08・Flash-Next なしで 81.39」（同）。
- **私たちの Flash-Next の記録**: 10-05 exp010 は vLLM 0.30 で起動せず（Intel W4A16 の INCConfig 未対応）→ 10-17 exp070 は PLE の patch で起動したが窓 65,536・eager だけ・1 本 ~6 tok/s → 「L4×4 では 27B のまま（SOFT）」→ 10-23 exp118 は h1 で直答 19.5 対 27B 18.25（区別できない）→ 「REAP ＋ L4×4 の軸を閉じる（SOFT）」→ 11-03 に 15 位の writeup で再開条件が成立と追記（`results.md` exp010・`experiments/exp070/README.md`・`experiments/exp118/README.md`）。
- **KV の容量**: 私たちの 27B は 1.11M トークン、4 位 4.4M・9 位 4.7M・2 位 10.3M（host 込み）（`writeups-synthesis-2026-11-05.md`）。
- **exp162**: 10 位の notebook を差分なしで出すと public 79.31・**private 89.17**（作者チームの private 87.22・3 位より上。仮の順位 3 位）。exp157 v2 との差は +28.75 / +48.34（台帳 58015175・この表で計算）。
- 資源（申告）: 4 位は ~$350 で学習なし、「83 点台までは GPU 資源が律速ではなかった（4 位が反例）」（`writeups-synthesis-2026-11-05.md`）。

## 9. 未確認の一覧

- ~~final の 2 本目~~ → 12-09 にユーザーが確認: exp127（§1）。
- Kaggle の SubmissionCount 65 と台帳の締切内 66 行（採点済み 65 ＋ 点なし 1）の差の理由。
- 10-02 の 56776771（28.47 / 26.53）の中身。04-23・07-01・07-20 の 0 点の提出の中身。fork 26 本の多くの版の差分。
- 層化 32 タスクの計器が LB を予測したか（同じ計器で LB に出した対が無い）。public eval の Qwen3.8 への混入の有無。
- Colab の units と Kaggle のクォータの使用量の合計。
- 同じ構成の提出で public と private が「同じ実行」で付くこと自体は仕組みから確か（240 タスク 1 回の rerun）だが、同じ系統の中で public と private の順が無相関だった理由（タスクの難しさの違いか、12h の中の時間の揺れか）は未切り分け。
- exp157 v2 の 50.56 の原因（揺れ・速さ・焼き込みによる答えの分布の変化・A ＋ BUFFSIZE）は未分離（台帳 57861092）。exp058（事実のブロック）の効果は事実の中身とプロンプトの長さの package で分けていない（台帳 57247578）。
- 10-20〜10-24 の exp068 の派生の public の低さが、環境（host の cache）か派生の害か。private では逆向き（§4）。
- 1 位 Tufa Labs・3 位 nvbanana など未公開の writeup の中身。private の発表日。
- exp163（自前 REAP・K 384）は提出前に Late Submission のボタンが非活性になり、結果なし（`wiki/handoff.md`）。
