# ARC-AGI-2 の外部動向（2026-06〜10）

> 関連: [research](../index.md) · [sota-models](sota-models.md) · [prior-art](prior-art.md) · [papers](../papers/index.md) · [leaderboard](../competition/leaderboard.md) · [discussion](../competition/discussion.md) · [AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-01（subagent による Web / Kaggle CLI 調査。原文は保存していない。数字は各行の出典で確認すること）

対象: Kaggle "ARC Prize 2026 - ARC-AGI-2" に参加中のチーム（NVARC fork、public LB 約 30.5%、ボトルネックは candidate generation）。
表記: **[事実]** は出典で確認できたもの（URL と日付付き）、**[解釈]** は筆者の推論、**[未検証]** は出典を直接確認できなかったもの。

---

## 0. 要約（判断に関わる順）

1. **[事実] LB 上位 3 チームは 75〜83% に達している。旧来の NVARC 系は 33〜37% 付近で頭打ち。**
   2026-10-01 時点の public LB は 1 位 Tufa Labs 83.06、2 位 rabbithole 79.72、3 位 nvbanana（CPMP = NVARC 共著者 + darraghdog）75.42、4 位 Yi-Chia Chen 55.14、5〜11 位は 35.6〜37.5。賞金圏の 8 位は現在 36.94（Kaggle CLI で取得した LB CSV、2026-10-01T05:20 UTC）。
2. **[事実] rerun で採点されるのは 240 タスク**（public 120 + private 120 で、両方が同じ 12h の実行内で処理される）。「~120 hidden tasks」という前提は時間予算の計算上は誤り。
3. **[事実] 1 日 1 submission、final は 2 本選択。Entry / Team merger の締切は 2026-10-26、最終提出は 2026-11-02 23:59 UTC。** 9 月末には L4x4 のキューが詰まり、数時間〜17 時間待ちの報告があった（Kaggle 側が容量を追加済み）。
4. **[事実] NVARC 系の public notebook は 33.89（mikelou1 "minimal perfpatch"、2026-07-14）。** 同じコードでも実行ごとに 28〜33.5 とばらつく。原因の一つは `hash(str)` による seed の salt で、bf16 TTT の非決定性も効いている。**[解釈]** 我々の 30.5% は「NVARC public fork の中央値」の水準で、まだ public 最良を超えていない。
5. **[事実] nvbanana（NVARC チーム）は "different weights"（7 月の飛躍）で 67.5%、その後 75.42% に到達。** 手法は締切まで非公開と明言している。NVIDIA は 2026-03 に `nvidia/Nemotron-SFT-ARC-AGI-v1`（Python executor などのツールを使う multi-turn agent trace 207k 件、CC BY 4.0）と `Nemotron-RL-ARC-AGI-v1` を公開済み。**[解釈]** 上位勢は「推論 LLM + Python 実行（program synthesis / tool use）」へ移行した可能性が高い。
6. **[事実] 公式 verified leaderboard（ARC-AGI-2 semi-private）は frontier API がほぼ飽和**（GPT-6 Astra Max 95.0%、Claude Opus 5.5 High 93.3%）。open-weight の最高は Dots3-Note Preview 76.8%（280B MoE / 16B active）。ただし 4×L4（96GB）に載る規模の open model による ARC-AGI-2 公式スコアは見当たらない。
7. **[解釈] 残り 1 か月での期待値順:** (a) NVARC 実装の coverage と決定性の修正（低コスト、+1〜3pt 見込み）→ (b) 27B 級 open LLM による program synthesis を「追加の candidate 生成器」として hybrid 化（高リスク・高リターン。candidate pool 不足という我々の測定済みボトルネックに直接効く）→ (c) TRM / 論文系の手法（今月中の寄与は小さい）。

---

## 1. ARC Prize 2026 公式情報・ルール・リーダーボード

### 1.1 ルール / 計算資源（[事実]）

| 項目 | 内容 | 出典 |
|---|---|---|
| 賞金 | ARC-AGI-2 track 合計 $700k = Progress $275k（1 位 $75k … 7・8 位 各 $15k）+ Grand/Innovation（writeup 評価）$275k + Bonus $150k（private 85% 以上の最初の解。未達なら 2027 へ繰越） | https://arcprize.org/competitions/2026/arc-agi-2 （2026-10-01 閲覧）、Kaggle Overview（`kaggle competitions pages` で 2026-10-01 取得） |
| Bonus の判定基準 | 85% は **private test set** 上で判定（CPMP のコメント、2026-09-24）。public 83% でも未確定 | https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/742796 |
| タスク数 | 「rerun では `arc-agi_test_challenges.json` の **240 unseen tasks** で採点」。public LB = semi-private 120、private = 120（Greg Kamradt、2026-05-15） | Kaggle Data page（2026-10-01 取得）、discussion/699858、discussion/740422（CPMP、2026-09-13） |
| public LB のデータ | 2025 年の semi-private と同一で、arcprize.org の verified leaderboard と同じ（CPMP、2026-09-28） | https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/743880 |
| 実行環境 | 4×L4（96GB）、12h、internet off。L4x4 は GPU quota を 2 倍速で消費。runtime 表示には最大約 10 分のノイズが入る。環境は「2025 年と全く同じ」（CPMP、2026-04-20） | Kaggle Overview "Upgraded Accelerators"（2026-04-07 告知 discussion/689054）、discussion/691081 |
| 提出制限 | **1 日 1 submission**、final 2 本 | Kaggle Rules §2.2 |
| 日程 | Entry / Team merger 締切 2026-10-26、Final 2026-11-02、結果発表 2026-12-04、Paper 締切 2026-11-08 | Kaggle Timeline、https://arcprize.org/competitions/2026 |
| ライセンス | 入賞者は CC BY 4.0（Kaggle rules）。arcprize.org 側は "CC0 or MIT-0" と表記しており不一致。OSAID チェックリストと「互換性のない pretrained model は除外」条項の関係について、公式回答は未確認 | Kaggle Rules §2.5、discussion/740268（2026-09-08、回答 0 件） |
| AI coding assistant | 開発時の使用は可（Greg Kamradt、2026-05-18） | discussion/701528 |
| NVARC モデルの fine-tune 可否 | Kaggle Model `sorokin/qwen3_4b_grids15_sft139` は当初 "not fine-tunable" 設定だった。2026-08-13 に CPMP が tunable に変更（2B 版 sft141 も 2026-08-25 に変更） | discussion/735058 |
| GPU キュー | 2026-09-27〜29 に L4x4 の commit が数時間〜17h 待ちになった。2026-09-29 に Kaggle が容量を追加したが、締切前に再発する可能性あり | discussion/743927 |

### 1.2 Kaggle public LB（[事実]、2026-10-01T05:20 UTC の CSV、全 2,282 チーム）

| 順位 | チーム | Score | 最終提出 | メンバー |
|---|---|---|---|---|
| 1 | Tufa Labs | 83.06 | 09-30 | driessmit1, jeroencottaar, pressman1, stefano1283 |
| 2 | rabbithole | 79.72 | 09-30 | cookizesong, xiezejian, yuhuake240506 |
| 3 | nvbanana | 75.42 | 09-30 | cpmpml（Jean-François Puget）, darraghdog |
| 4 | Yi-Chia Chen | 55.14 | 09-15 | threerabbits |
| 5〜11 | Kha Vo / okiek / Junhua Yang / Nguyen / Anil Thomas / AI Winter / Dawid Kopiczko | 37.50〜35.56 | | |
| 12〜35 前後 | 多数 | 34.9〜33.06 | | |

- 分布: ≥50% は 4 チーム、≥35% は 11、≥33.47% は 21、≥30.5% は 649 チーム。30.14〜31.39 に数百チームが集中している（NVARC public fork の典型値）。
- 推移（https://arc3.huikang.dev/leaderboard/?comp=arc2 のバックエンド JSON。discussion/709522、2026-06-19 告知）:
  - nvbanana: 05-31 49.17 → 07-06 55.14 → **07-20 65.83** → 07-25 67.50 → 08-18 71.25 → 09-21 74.17 → 09-27 75.42。runtime は約 9〜10h。
  - rabbithole: 07-09 21.5 → 07-10 34.0 → 07-29 44.9 → **08-23 70.42** → 09-06 76.67 → 09-28 79.72。
  - Tufa Labs: **2026-08-22 初提出** → 08-24 32.50 → 08-29 40.83 → 09-15 58.33 → 09-16 71.11 → **09-22 83.06**。参入から 1 か月で到達。
  - Yi-Chia Chen: 04-16 30.97 →（9 月）39.0 → 48.9 → 09-15 55.14。
- 2026-05-16 時点の 1 位は 42.64（discussion/699858）。

### 1.3 arcprize.org verified leaderboard（ARC-AGI-2 semi-private）（[事実]）

出典: https://arcprize.org/media/data/leaderboard/v2.json（`generatedAt: 2026-09-30T13:12Z`）

| モデル | Score | $/task | リリース日 |
|---|---|---|---|
| GPT-6 Astra (Max) | 95.0% | 1.12 | 2026-09-02 |
| GPT-6.1 Sol (Max) | 94.2% | 0.25 | 2026-09-29 |
| Claude Opus 5.5 (High) | 93.3% | 0.41 | 2026-09-22 |
| GPT-5.6 Sol (Max) | 92.5% | 1.44 | 2026-07-09 |
| Claude Opus 5 (Max) | 90.4% | 2.06 | 2026-07-24 |
| Claude Fable 5.1 (Max) | 90.0% | 4.49 | 2026-09-01 |
| Gemini 3.8 Flash (High) | 89.2% | 0.40 | 2026-09-02 |
| **Dots3-Note Preview (Max)**（open, 280B-A16B） | **76.8%** | 0.077 | 2026-08-14（verified 09-21） |
| GPT-5.2 (Refine., Johan Land) | 72.9% | 38.99 | 2026-02-03 |
| Grok 4.6 (XHigh) | 67.1% | 0.76 | 2026-08-11 |
| **GLM-5.3-Flash (Max)**（open, 320B-A18B） | 65.8% | 0.093 | 2026-08-26 |
| **DeepSeek V4 Flash 0731 (Max)**（open, 284B-A13B） | 61.4% | 0.042 | 2026-07-31 |
| **Kimi K3 (Max)**（open） | 60.4% | 1.59 | 2026-07-16 |
| **Inkling Small (XHigh)**（open, 276B-A12B） | 40.1% | 0.23 | 2026-07-30 |
| NVARC（Kaggle 2025） | 27.6% | 0.20 | — |
| TRM | 6.2% | 2.10 | — |
| ARChitects（2024） | 2.5% | 0.20 | — |

- open-weight モデルのサイズとライセンス:
  - Dots3: https://arcprize.org/results/dots-studio-dots3-note-prev-max 、https://x.com/ModelScope2022/status/2088204028979138745 （280B MoE / 16B active、Apache 2.0、BF16 / FP8 配布）
    - 2026-10-17 追記（ユーザーの共有）: 公式の紹介ページ https://studio.dots.ai/dots/dots3-en.html （ARC-AGI-2 76.8% を格安の 1 タスク $0.077 で）。**このコンペでは優先度低**: 280B は 4×L4（96GB）に載らず、量子化して 68GB にしても Flash-Next よりずっと遅いという報告（discussion 746149・[leaderboard](../competition/leaderboard.md)）。open-weight でもここまで届くという上限の参照点として残す
  - GLM-5.3-Flash: 320B / 18B active、MIT、2026-08-25 公開（https://dev.to/shaam_ai/glm-53-flash-explained-the-320b-open-weight-model-with-an-18b-brain-and-a-1m-token-memory-2026-5cbl ）
  - DeepSeek V4 Flash: 284B / 13B active、MIT（https://www.spheron.network/blog/deploy-deepseek-v4-flash-gpu-cloud/ ）
  - Inkling-Small: 276B / 12B active、Apache 2.0、2026-07-30（https://explainx.ai/blog/inkling-small-thinking-machines-open-weights-july-2026 ）
- **[解釈]** いずれも INT4 でも 130GB 以上あり、4×L4 の 96GB に素直には載らない。Kaggle 上位勢が使っているのは、これらより小さいモデル（27〜35B dense/MoE、または 125B-A6B 級を W4A16 にしたもの）と推定する。

### 1.4 ARC-AGI-3 側の動き（ARC-AGI-2 に波及するもの）（[事実]）

- **ARC-AGI-3 Milestone #1（締切 2026-06-30、発表 2026-07-06）:** 1 位は Tufa Labs "The Duck"（Qwen 3.6 27B FP8 + Python REPL tool + context eviction、vLLM）、2・3 位は Gemma-4-31B の VLM 系。https://arcprize.org/blog/arc-prize-2026-milestone-1 、writeup は https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133 （2026-07-01）。ARC-AGI-3 の環境は RTX Pro 6000 96GB、9h。
- Milestone #2 の締切は 2026-09-30（結果は未発表）。Duck harness を土台にした Milestone 2 解法 repo が公開されている: https://github.com/tonghuikang/daniel-franzen-arc-agi-3 （2026-10-01 作成、SGLang serving）。Qwen3.8-27B の LoRA RL を Duck harness で回す repo もある: https://github.com/U4AR/qwen38-arc3-rl （2026-09-23）。
- GPT-6 Astra の ARC-AGI-3 結果: Standard harness 62.7%、Provider Adapter harness 99.9%（https://arcprize.org/blog/astra 、2026-09-03）。ARC-AGI-2 についての記述はない。
- **[解釈]** Tufa Labs は ARC-AGI-3 で作った「小型 open LLM + Python 実行」の基盤を ARC-AGI-2 に転用し、短期間で 83% に到達したと考えるのが最も自然。ただし本人たちの公開説明はない（**[未検証]**）。
- H100 は ARC-AGI-3 向けで、ARC-AGI-2 は 4×L4 のまま（Addison Howard、2026-04-07、discussion/689054）。

### 1.5 Paper track（[事実]）

- Top Paper は $50k / $20k / $5k、Outstanding Papers pool は $375k（4.5 点以上が対象）。**ARC-AGI-2 または ARC-AGI-3 の Kaggle code submission との紐付けが必須**だが、紐付けたコードが高得点である必要はない。評価軸は Accuracy / Universality / Progress / Theory / Completeness / Novelty。https://arcprize.org/competitions/2026/paper
- **[解釈]** 我々の「candidate 生成が律速（oracle coverage 約 40%）」という測定は、それ自体が Theory 軸の材料になる。low-cost な副次成果として paper を出す価値がある（締切 11-08）。

---

## 2. 新しい論文（2026-05〜09）

→ 一覧と転用可能性は [papers/index](../papers/index.md) に移した（同じ表を 2 か所に置かない）。要約: **この期間の学術論文から Kaggle LB を押し上げる決定的な手法は出ていない**（[解釈]）。

期間外だが、2026 年の議論で頻繁に参照されるもの:
- Imbue code evolution（2026-02-27）: Kimi K2.5 で ARC-AGI-2 を 12.1%→34.0%（$2.67/task）。https://imbue.com/research/2026-02-27-arc-agi-2-evolution/
- URM（arXiv:2512.14693）: ARC-AGI-2 16.0% pass@1。
- ARC-TGI（arXiv:2603.05099）: 461 個の generator（うち ARC-AGI-2 由来は 66 タスク）。
- ARC-GEN: 2026-03-25 に ARC-AGI-2 の 500 タスク分の generator を追加。https://github.com/google/ARC-GEN （最終 push 2026-04-18）

---

---

## 3. OSS / writeup / チーム情報

### 3.1 NVARC チーム（nvbanana）（[事実]）

- GitHub 1ytic/NVARC は最終 push が 2026-01-15。最新 commit は 2025-12-13 で、ARC-AGI-1 フォルダの追加（https://github.com/1ytic/NVARC ）。**2026 年版の公開はない。**
- CPMP の発言:
  - 「去年の解法を少しいじる程度では今年は勝てない」（2026-04-24、discussion/691081）
  - 「締切まで共有しない」（2026-08-02、discussion/724647）
  - 7 月の飛躍について問われ "We don't know ourselves! … Maybe we can reach the grand prize bar (85%)"（2026-07-26、discussion/729509）
  - 他の recursive model も試したが TRM を超えなかった（discussion/729743）
  - TRM は public eval 22% → submit 10.83%（discussion/697859）
  - 2025 年の private 23.33 と 2026 年 public 32.22 の差は "unlucky last year"（discussion/743880）
- 第三者による推測（cm391、2026-08-06）: HF の `nvidia/Nemotron-SFT-ARC-AGI-v1` から使われたツール（python executor / commit / augmenter）が推測でき、Nemotron Ultra はすでにこのデータで学習済みだという指摘。CPMP は「nvbanana の名前は nanobanana から」とだけ答え、それ以外はノーコメント（discussion/724647）。
- `nvidia/Nemotron-SFT-ARC-AGI-v1`（作成 2026-03-02、更新 03-22）: multi-turn agent trace で、deep blend 207,569 行、wide blend 67,529 行。生成元は Kimi-K2.5（44.8%）、Qwen3-235B（34.5%）、DeepSeek-V3 など open model 9 種。exact match したものだけを残している。ツールは Python executor / NL grid manipulator / submit。CC BY 4.0（一部 Apache / MIT）。seed は ARC-AGI-2 + NVARC Augmented Puzzles + arc-dataset-collection。https://huggingface.co/datasets/nvidia/Nemotron-SFT-ARC-AGI-v1
- `nvidia/Nemotron-RL-ARC-AGI-v1`: `transform` 関数を書かせる RL 用データ 10.5k 件（python_inductive / transductive）。**ライセンスは "Pending legal review"。** https://huggingface.co/datasets/nvidia/Nemotron-RL-ARC-AGI-v1
- **[解釈]** nvbanana は「推論・tool use 可能なより大きな open LLM（Nemotron 系または Qwen 系）を ARC agent trace で SFT/RL したもの」と「NVARC 型 TTT」を組み合わせている可能性が高い。ただし重みは公開されていない。

### 3.2 Tufa Labs / rabbithole / Yi-Chia Chen

- **[事実]** いずれも ARC-AGI-2 での手法は公開していない（discussion を検索、2026-10-01）。Greg Kamradt の X 投稿に "rabbithole putting together an interesting run" がある（https://x.com/GregKamradt/status/2082936322508116098 、日付 **[未検証]**）。
- **[事実]** Tufa Labs の ARC-AGI-3 harness（上記 1.4）は open source。設計方針は「harness は軽く、モデルに主導させる。改善は multimodal 化と base model の向上から得る」。
- **[事実] コミュニティの実験報告（いずれも単発・小規模）:**
  - Van-Phuc Huynh: 「LLM-agent が上位の鍵」（2026-09-23、discussion/742796）。
  - Russell Kirk: LLM agent で「local 30〜50%」（setup による）（同スレッド、**[未検証]**）。
  - Gladstone025: Qwen3.8 ベースの agent で **LB 13.75%**（同スレッド、2026-09-24）。
  - Dominic: Nex-N2-mini（Qwen3.5 系 35B-A3B MoE、vLLM 0.26 fp8、4×L4）で 2 段階生成（推論 → 回答強制）を試したところ eval で **0/64**。training split では W4A16 で 8/64。スループットは約 438 tok/s（discussion/732723、2026-08-04）。
  - 同じく Dominic: GPT-5.6-Sol で program synthesis 2/12 に対して plain reasoning 0/12。DeepSeek-V4-Flash の program synthesis は 0/12（discussion/733501、2026-08-07）。
  - **[解釈]** 「27〜35B open model を素のまま使う」だけでは ARC-AGI-2 eval をほぼ解けない。上位勢は ARC 特化の SFT/RL と、実行検証付きの program synthesis（または tool use）を組み合わせていると推定する。

### 3.3 NVARC fork 系の public notebook と実装知見（[事実]）

- `mikelou1/arc-agi2-lb33-89-minimal-perfpatch`（2026-07-14、LB 33.89）: 母体は `koushikrudra/failed-in-aimo`。変更は 2 か所だけ。
  1. `turbo_dfs` で full-vocab logits の正規化を GPU 上で行い、ARC 用 12 token だけを CPU に転送する。
  2. `calc_scores` で target token を GPU 上で gather し、不要な KV cache を無効化する。

  目的は「同じ 12h で処理を完了できるタスク数を増やす」こと。設定は TTT 128 aug、推論 16 aug、選択は `score_kgmon`、LoRA r=256 + rslora（embed / lm_head 込み）、DFS p≥0.2、1200s/puzzle（discussion/733930 の記述）。
- 再現性（discussion/742027、2026-09-19）:
  - scoring augmentation の seed が `hash(bk) % 1024**2` になっており、`PYTHONHASHSEED` が未設定なので run ごとに augmentation 集合が変わる。修正案は `zlib.crc32` に置き換え、タスクごとに reseed し、deterministic フラグを立てること。
  - 加えて、bf16 TTT の非決定性により **candidate pool 自体が run ごとに変わる**（ある run の pool には正解があり、別の run にはない）。
  - 同じ notebook でも LB は 28.06〜33.47 にばらつく。
- Adarsh の知見（discussion/729743、2026-07-26）:
  - batch-invariant ops と adapter cache で決定的な NVARC を作った（https://www.kaggle.com/code/madarshbb/reproduce-nvarc-2025-results ）。
  - 大きい puzzle から先に処理する queue の load balancing で高速化した。
  - 余った時間で再デコードや別 seed を回しても、NLL 閾値を変えても、選択法を変えても LB は動かなかった。
  - TRM を candidate に追加しても効果は 1〜2 タスク程度。
  - 結論は「伸ばすには synthetic data を増やして Qwen3-4B を追加学習するしかない」。
- CPMP: 2025 年の ARC-AGI-1 public eval では 95% 超だったが、これは ARC-AGI-1 eval の大半が ARC-AGI-2 train に含まれるリークによるもの（discussion/694698、2026-04-26）。
- ARC-AGI-2 eval と train の構造差（discussion/734068、2026-08-09）:
  - 出力面積の中央値: train 144 に対し eval 400
  - 入力に対称性があるタスク: 21.3% に対し 9.2%
  - shape rule が不一致なタスク: 4.9% に対し 11.7%
  - **[解釈]** train split で検証すると楽観的な結果になる。

### 3.4 その他の repo（[事実]）

- https://github.com/SalvaPiol45Tech/Fork-of-ARC-2026 （NVARC + TRM の fork）、https://github.com/SebAustin/arc-prize-2026-arc-agi-2 （DSL + TTT の骨組み。Kaggle での実スコアは記載なし）: どちらも参考程度。
- HF `NischayDnk/arc-agi2-2026-work`: 検索結果の要約によると、Qwen3.6-35B-A3B の SFT v4 が bench20 で 20.0%、dev-120 で 11.8%（8k thinking、pass@2）、offline の program synthesis agent。**[未検証]**（HF ページは 401 で直接確認できず）。

---

## 4. 2026 年に ARC で使われている open-weight モデル

### 4.1 ≤8B（[事実]）

| モデル | 公開 | ライセンス | Kaggle Models / HF | ARC での利用状況 |
|---|---|---|---|---|
| NVARC Qwen3-4B `sorokin/qwen3_4b_grids15_sft139` | 2025-11 | Apache 2.0（fine-tunable 化は 2026-08-13） | Kaggle Models | 2026 年もほぼ全 fork の基盤。単体の上限は約 33〜34 |
| NVARC Qwen3-2B `sorokin/qwen3_2b_grids15_sft141` | 2025-11-02 | Apache 2.0（2026-08-25 に tunable 化） | Kaggle Models | 2025 年の代替モデル |
| Qwen3.5-0.8B / 2B / 4B / 9B | 2026-02〜03 | Apache 2.0 | HF。Kaggle には `limamateus/qwen3-5-4b` などのミラーがある | `boristown/agi-arc-route-2-qwen3-5-4b-lora-compat`（2026-06-26）が NVARC モデルと併用。スコアは未公開 |
| Gemma 4 E2B / E4B（ほかに 26B MoE、31B dense） | 2026-04-02 | Apache 2.0 | Kaggle `google/gemma-4`、HF | ARC-AGI-2 での目立った結果は見当たらない。31B は ARC-AGI-3 Milestone 1 の 2・3 位で使用 |
| Lumi-v2-llm-jp-4-8b（9B） | — | — | HF | Nemotron-SFT-ARC で学習された唯一の下流モデルとして HF に掲載。ARC スコアは不明 |

**[解釈]** ≤8B で NVARC Qwen3-4B を明確に上回る ARC-AGI-2 の公開結果は見つからなかった。2026 年は、4×L4（96GB）を使って ≤8B の制約を外す方向に競争軸が移っている（Kaggle 側も「much larger models」を想定した告知をしている）。

### 4.2 4×L4 に載る 8B 超（参考、[事実]）

| モデル | 規模 | 公開 / ライセンス | Kaggle 上のミラー | ARC-AGI-2 の公式スコア |
|---|---|---|---|---|
| Qwen3.6-27B（dense）/ Qwen3.6-35B-A3B | 27B / 35B-A3B | 2026-04-22 / 04-16、Apache 2.0 | `raist321/qwen3-6-27b`、`yiyangzheng/qwen3-6-27b` | なし（Tufa Labs は ARC-AGI-3 で FP8 版を使用） |
| **Qwen3.8-27B**（dense、Gated DeltaNet ハイブリッド） | 27.8B、FP8 で約 29GB | 2026-08-14、Apache 2.0 | `mikedan7/qwen3-8-27b-fp8-official` | なし（Artificial Analysis の Intelligence Index は 52） |
| **Qwen3.8-Flash-Next**（MoE、Qwen4 の preview） | 125B（うち n-gram embedding 51B）/ 6B active | 2026-08-26、Qwen Community License 1.0 | `keithtyser/qwen3-8-flash-next-nvfp4`、`woochangsim/qwen38-flash-next-w4a16-autoround-4c67bf6` | なし |
| Nemotron-3-Nano-30B-A3B | 30B-A3B | — | `metric/nemotron-3-nano-30b-a3b-bf16` ほか | なし |
| Nex-N2-mini / XYZ-Aquila-mini（Qwen3.5 MoE 系） | 35B-A3B | — | `dominic789654/nex-n2-mini-w4a16` | 上記のとおり eval 0/64（素のまま使った場合） |

> 訂正（10-22・[flint-2026-10](flint-2026-10.md)）: Qwen3.8-27B の ARC-AGI-2 の公式スコアは現在ある（v2 Semi-Private xhigh 42.4 = [qwen38-effort](qwen38-effort-2026-10.md)）・AA の Index 52 は旧版（v4.3.2 で 34）。Flash-Next は「125B（6B active）**に加えて** n-gram 51B ＋ MTP 4B」（「うち」は誤り）

出典:
- Qwen 一覧: https://codersera.com/blog/qwen-3-5-complete-guide-2026/
- Qwen3.8-27B: https://kingy.ai/blog/qwen3-8-27b-specs-benchmarks-local-hardware/
- Qwen3.8-Flash-Next: https://www.marktechpost.com/2026/08/26/alibabas-qwen-team-releases-qwen3-8-flash-next-a-125b-multimodal-moe-with-6b-active-parameters-previewing-the-qwen4-architecture/
- Gemma 4: https://huggingface.co/google/gemma-4-31B
- Kaggle Models は `kaggle models list --search` で確認（2026-10-01）

**[解釈]**
- **Qwen3.8-27B FP8**（TP=4 で約 29GB）と **Qwen3.8-Flash-Next W4A16**（6B active なので L4 でも高速）が、今季 Kaggle 上位勢の基盤として最も有力な候補。keithtyser（LB 33.06）が Flash-Next を "private offline evaluation" 用として Kaggle に置いていることも傍証になる。
- L4（Ada 世代）は FP4 をネイティブにはサポートしないので、NVFP4 の重みを実用速度で動かせるかは未確認。

---

## 5. 我々への示唆（すべて [解釈]）

前提: 残りは約 32 日で、submission は最大約 32 回（1 日 1 回）。測定済みのボトルネックは candidate generation（約 60% のタスクで正解が pool に入っていない）。

1. **競争環境の再認識**
   - 1〜3 位（75〜83%）は別次元にいる。現実的な目標は 4〜8 位帯（現状 36.9〜55）。
   - 8 位ラインは 9 月中に 33→37 へ上がった。締切までにさらに上がる見込み。
   - NVARC 単体の天井は約 33〜34 で、seed 運込みの値。賞金圏に入るには、NVARC に +4〜6pt 以上を上乗せする何かが必要。
2. **低コストですぐ入れるもの（coverage と決定性の改善）**
   - perfpatch（GPU 側の logits 縮約、KV cache の無効化）
   - largest-first の queue 投入
   - `PYTHONHASHSEED` と crc32 による seed 固定
   - adapter cache を使った決定的な A/B 比較

   いずれも、未完了タスク（= candidate pool が空のタスク）を減らす方向に効く。**240 タスク / 12h** を前提に、タスクあたりの時間予算を再計算すること。期待値は +1〜3pt で、ばらつきの影響を受ける。
3. **candidate pool を広げる本命: 「LLM program synthesis を追加の生成器にする hybrid」**
   - 構成例: Qwen3.8-27B FP8（または Qwen3.8-Flash-Next W4A16）を vLLM で動かし、`transform(grid)` を書かせて train pair で実行検証する。全 train pair を通過したプログラムの出力は高精度な candidate として attempt_1 に優先投入し、通らなければ NVARC の結果を使う。
   - 学習データ: Nemotron-SFT-ARC-AGI-v1（CC BY 4.0）で短期 SFT するか、まず zero/few-shot で計測する。
   - リスク:
     - 素の 27〜35B は eval でほぼ 0 という報告がある（Dominic）。
     - 240 タスクで NVARC と時間を奪い合う。
     - vLLM の wheel を offline で用意する手間（Dominic の `arc-vllm026` bundle が参考になる）。
     - RL データはライセンス未確定なので、使えば賞の資格に影響しうる。
   - 判断基準: **public eval 120 タスクで「NVARC が外したタスクのうち、program synthesis が train 検証を通して当てた数」**を 1 週間以内に測る。≥5 タスク（+4pt 相当）なら本格投入する。
4. **TRM / 再帰モデル系は今月は見送り推奨。** CPMP と Adarsh の実測では TRM は LB 約 10%、ensemble による増分は 1〜2 タスク。
5. **Paper track を副次的に狙う。** 「oracle coverage の分析」と「hybrid 生成器」で Theory と Progress の軸に訴求できる。code submission の点数は不問。締切 11-08。
6. **運用面**
   - L4 キューの混雑に備えて、最終週の前に final 候補を確定させる。
   - final 2 本は「決定的に動く最良版」と「hybrid の攻め版」に分ける。
   - Team merger の締切（10-26）を意識する。現在の top 勢は合流を受けていない。

---

## 6. 未検証・確認できなかった事項

- Tufa Labs / rabbithole / nvbanana / Yi-Chia Chen の ARC-AGI-2 手法: 一次情報なし。上記はすべて推測。
- ARCANA の「48M で 32.5%」、PTRM の ARC 数値、NischayDnk の HF repo の数値: 検索要約のみで、原文では確認できていない。
- Greg Kamradt の X 投稿の日付。
- benchlm.ai などのアグリゲータの数値は採用せず、arcprize.org の v2.json を一次情報とした。
- arcprize.org のライセンス表記（CC0 / MIT-0）と Kaggle rules（CC BY 4.0）の不一致、および OSAID 条項の解釈: 公式回答なし。
- huikang tracker の runtime 値（分）の厳密な意味（obfuscation を含むかどうか）。
- Qwen3.8 系 / Gemma 4 の ARC-AGI-2 公式スコア: 見当たらない。
