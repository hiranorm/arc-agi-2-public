# ARC Prize 2025（ARC-AGI-2）の LB と上位解法

> 関連: [prior-art](prior-art.md) · [landscape-2026-10](landscape-2026-10.md) · [small-model-candidates-2026-10](small-model-candidates-2026-10.md) · [baseline-repo](baseline-repo.md) · [sota-models](sota-models.md) · [flash-next-on-4xl4](flash-next-on-4xl4.md) · [leaderboard](../competition/leaderboard.md) · [discussion](../competition/discussion.md) · [public-notebook](../competition/public-notebook.md) · [results](../../experiments/results.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-02（subagent による Kaggle CLI / Web 調査）

- LB の原データは `data/inputs/kaggle/2026-10-02/arc-prize-2025/` に保存した。
  - `arc-prize-2025-publicleaderboard-2026-10-02T13:22:34.csv`: `kaggle competitions leaderboard arc-prize-2025 -d`。終了したコンペでも `-d` は **public** を返す。
  - `arc-prize-2025-privateleaderboard-2026-10-02.csv`: `kaggle competitions leaderboard arc-prize-2025 -s --format json --page-size 200` をページ送りして作った。終了したコンペでは `-s` が **private** を返す。1,456 チーム。Rank は並び順なので、同点でも連番になっている。
  - `arc-prize-2025-public-private-merged-2026-10-02.csv`: 上の 2 つを TeamId で結合したもの。`PubRankC` / `PriRankC` は同点を同順位として振り直した順位（min 方式）。
- Discussion の原文は CLI（`kaggle competitions topics show arc-prize-2025 <id>`）で読んだ。wiki には要点と URL だけを書く。
- 表記: **[事実]** は出典で確認できたもの（URL と出典の日付を付ける）。**[解釈]** は筆者の推論。**[未検証]** は出典を直接確かめられなかったもの。
- NVARC の SFT データ・学習規模の詳細は [small-model-candidates-2026-10](small-model-candidates-2026-10.md) に書いてあるので、ここでは繰り返さない。

---

## 0. 結論（先に）

1. **[事実] 2025 年の private は public より系統的に低く、上位 3 チーム以外は大きく入れ替わった。**
   - 上位 3 チームの private/public 比は 0.87 / 0.76 / 0.82 だった（NVARC 27.64→24.03、ARChitects 21.67→16.53、MindsAI 15.42→12.64）。0 点でない 781 チームの平均差は public − private = **+2.44pt**。
   - public で 10 位以内（同点を含めて 12 チーム）だったチームのうち、private でも 10 位以内に入ったのは 6 チーム。public 4 位（12.08）は private 102 位（3.33）に落ち、public 255 位（4.17）が private 4 位（6.67、賞金圏）に上がった。
   - 上位 3 チームは手法が本当に違い、順位も変わらなかった。4 位以下は ARChitects 2024 を少し直した fork の団子で、そこが総入れ替えになった。
   - **[解釈]** 2026 年の 31〜34 帯（NVARC fork の団子）も、private では同じように入れ替わると考える。public でいちばん良い 1 本を選ぶと private で損をしうる。ARChitects は public 21.67 の版を選んで private 16.53 だった。選ばなかった版は public 19.17 / private 19.17 だった。
2. **[事実] 2025 年の Kaggle 枠内（4×L4・12h）では、LLM program synthesis で点を取ったチームは見つからなかった。**
   - Barbadillo（private 5 位）は、BARC の 8B induction model に search-and-learn（hindsight relabeling で TTT）を組み合わせた。ARC-AGI-1 eval では 28.3% 解けたが、ARC-AGI-2 eval では 0.8%（pass@2）で、private タスクは 1 問も解けなかった。L4 では 1 予測あたり約 1.26 秒かかり、1 タスク 512 予測が上限だった。
   - NVARC（CPMP）は「reasoning model もテスト時のコード生成も遅すぎたので、重い処理（LLM による理解・コード生成）は事前学習のデータ生成側に移した」と書いている。
   - **[解釈]** これは 8B の BARC 世代と 2025 年のモデルでの結果で、2026 年の 27B 級 / Flash-Next の program synthesis が効かないことの証拠ではない。2025 年の Kaggle 上には、program synthesis が transduction にどれだけ上乗せするかを測った**データ自体がない**。exp007 で測るしかない。
3. **[事実] 「別の生成器を足すと何問増えるか」を定量的に報告したのは、2025 年では NVARC の TRM アンサンブルだけ。**
   - TRM が解いたタスクの大半は Qwen も解いていた。Qwen が外して TRM が解いたのは 120 問中 2〜3 問で、Qwen のスコアリングがそれを選べたのは平均 1 問だった。
   - LB では、Qwen3-2B 21.53 → +TRM 22.50（+1 問強）、Qwen3-4B（10h 版）27.22 → +TRM 27.22（±0）。
   - **[解釈]** 追加生成器の価値は「unique solve の数 × 選択が拾える率」で決まる。TRM の候補は NVARC の LLM スコアで選ばれたので取りこぼした。program synthesis には「train pair を全部通る」という独立した検証信号がある。だから、NVARC のスコアを経由せずに attempt に優先して入れる配線にしないと、同じ取りこぼしが起きる。
4. **[事実] NVARC 自身も締切の後に伸びた。この伸びは我々の現在地と同じ水準。**
   - 締切後の版（Qwen3-4B-Thinking-2507 を同じ 3.2M サンプルで SFT し、選択を「DFS で出た回数 + 8 aug の log-prob の幾何平均」に変えたもの）で、public は 27.64 → **29.72** になった。同じ notebook でも再実行で 1〜2pt ばらつく。
   - 締切時に選んだ版は時間切れで、最後の約 5% のタスクを解けていなかった（CPMP、2025-11-04）。
   - **[解釈]** 我々の public 約 30.5 は「NVARC の締切後の版 + 運」の水準。+4〜6 問を上乗せするには、別の生成器（program synthesis）を足すか、基盤モデルを強くする（蒸留・追加 SFT）しかない。NVARC 内のノブを触るだけでは足りないという、2026 年の観察（[landscape §3.3](landscape-2026-10.md)）と整合する。
5. **[事実] 同じ計算量なら「1 本を長く回す」より「seed や checkpoint の違う 2 本を合わせる」方が良い、という ablation がある。**
   - MindsAI の 77M model・ARC 1.5 での結果で、計算量をそろえて +6.2%。TTT と AIRV の効果はほぼ加法的だった。
   - ARChitects は、確率の cutoff を 17% から 7% に下げて候補を増やし、scoring の aug を 8 から 32 に増やし、speculative decoding で DFS を 4.7 倍速くした。
   - **[解釈]** NVARC 系では、seed を変えた 2 run の和集合で coverage がどれだけ増えるかはまだ測られていない。安く試せる。
6. **[事実] 2025 年の private 4〜10 位（6.7〜5.7%）のうち、手法が分かっている 4・5・6（ippeiogawa）・8 位は、どれも ARChitects 2024 の微修正（単一タスク TTT・seed の変更）だった。**
   - Lonnie（private 4 位）は、seed を変えただけで同じ notebook のスコアが 3.33〜6.67 に振れたと報告している。
   - 自チーム（Hira Norm）は 2025 年に public 7.08（36 位タイ）→ private 5.28（13 位タイ）だった。
   - **[解釈]** 2025 年の 4〜15 位帯（private 6.7〜5.3）は運の成分が大きかった。2026 年の金圏（public 33.89）の手前は団子がさらに厚い。だから「期待値で 34 を超える」こと以外は、private で再現しないと考える。

---

## 1. 2025 年の LB（public / private）と shake-up

### 1.1 private 上位 15 チーム（[事実]、CLI で 2026-10-02 取得）

出典: 上記の CSV。順位は同点を同順位にしたもの。手法の列は §2 の出典による（空欄は不明）。

| Private 順位 | チーム | Private | Public 順位 | Public | Subs | 手法（§2） |
|---:|---|---:|---:|---:|---:|---|
| 1 | NVARC (cpmpml, sorokin) | **24.03** | 1 | 27.64 | 90 | Qwen3-4B SFT（合成 103k）+ TTT + DFS |
| 2 | the ARChitects | **16.53** | 2 | 21.67 | 60 | LLaDA-8B masked diffusion + 再帰 refinement |
| 3 | MindsAI & Tufa Labs | **12.64** | 3 | 15.42 | 208 | CodeT5 660M + TTT + AIRV + self-ensemble |
| 4 | Lonnie | 6.67 | 255 | 4.17 | 10 | ARChitects 2024 fork（Nemo-Minitron-8B）+ seed の変更 |
| 5 | Guillermo Barbadillo @ Veridas | 6.53 | 5 | 11.94 | 53 | ARChitects 2024 + 単一タスク TTT（4 月の版） |
| 6 | ippeiogawa | 6.25 | 7 | 10.28 | 193 | ARChitects 2024 の微修正（単一タスク TTT） |
| 6 | Ggmam1 | 6.25 | 36 | 7.08 | 6 | 不明 |
| 8 | rxe (Richard Emslie) | 6.11 | 6 | 10.42 | 102 | ARChitects 2024 8B の微修正（単一タスク TTT） |
| 9 | Abdelmoneim Desouki | 5.83 | 20 | 7.50 | 58 | 不明 |
| 10 | Boiled-Sweet-Potato | 5.69 | 36 | 7.08 | 12 | 不明 |
| 11 | MenghaoZhao | 5.42 | 15 | 7.92 | 5 | 不明 |
| 11 | Ttkuma | 5.42 | 90 | 6.25 | 13 | 不明 |
| 13 | PoerMP | 5.28 | 20 | 7.50 | 30 | 不明 |
| 13 | yarkhom | 5.28 | 132 | 5.83 | 7 | 不明 |
| 13 | **Hira Norm（自チーム）** | 5.28 | 36 | 7.08 | 69 | （2025 年の自チーム） |

- 賞金は 1〜5 位（$25k / $10k / $5k / $5k / $5k）。ARC Prize 2025 Technical Report の Table 1 と一致する（Chollet, Knoop, Kamradt, Landers、2026-01-15、https://arxiv.org/abs/2601.10904 ）。
- 1,455 チーム・15,154 entries（同上、および https://arcprize.org/blog/arc-prize-2025-results-analysis 、2025-12-05）。
- Lonnie の writeup には「public 344 位」とある（https://www.kaggle.com/competitions/arc-prize-2025/discussion/617939 、2025-11-12）。CSV で同点を同順位にすると 255 位になる。
- MindsAI の Kaggle writeup には "Private Leaderboard Score: 15.42%" とあるが、実際には public の値。private は 12.64（https://www.kaggle.com/competitions/arc-prize-2025/discussion/629790 、2025-11-17）。

### 1.2 大きく動いたチーム（[事実]、同じ CSV）

| チーム | Public（順位） | Private（順位） | 備考 |
|---|---|---|---|
| The North Stars | 12.08（4） | 3.33（102） | public 4 位から転落。手法は不明 |
| Amelia Pastry Shop（jojobagel ほか） | 8.33（13） | 1.94（250） | Qwen2.5-0.5B の ARChitects 系（§2.7） |
| arrr | 10.00（8） | 3.75（75） | |
| CCT / Jensen_01 | 8.75（10） | 3.33（102） | |
| kglctf / Aleksandr Lutskiy | 7.50（20） | 2.50（196） | |
| Lonnie | 4.17（255） | 6.67（4） | 賞金圏に浮上 |
| Ggmam1 | 7.08（36） | 6.25（6） | |
| Ttkuma | 6.25（90） | 5.42（11） | |

- Giotto.ai は締切直前まで public 首位だった（CPMP、https://www.kaggle.com/competitions/arc-prize-2025/discussion/614436 、2025-11-04）。しかし LB から消えている。CPMP によると「open source にしたくなかったらしい」（https://www.kaggle.com/competitions/arc-prize-2025/discussion/614623 、2025-11-29）。8 月時点の public は 22.36%（Giotto.ai のプレスリリース、https://www.prnewswire.com/news-releases/breaking-all-records-in-computing-performance-giottoai-leads-global-competition-in-ai-reasoning-302527026.html 、2025-08-12）。CSV にこのチームは載っていない。

### 1.3 shake-up の定量（[事実]、CSV から筆者が計算）

| 指標 | 値 |
|---|---|
| public・private のどちらかが 0 より大きいチーム | 781（public > 0 は 727、private > 0 は 494） |
| 上記 781 チームの Spearman ρ（public vs private）/ Pearson r | 0.66 / 0.80 |
| private 上位 10 内の Spearman ρ / 上位 20 / 上位 50 / 上位 100 | 0.66 / 0.67 / 0.42 / 0.29 |
| public − private（781 チーム） | 平均 +2.44、中央値 +2.50、IQR +1.67〜+3.33、標準偏差 1.44 |
| public − private（public 帯別） | 20〜30: +4.4（2 チーム）/ 10〜20: +5.3（6）/ 8〜10: +5.2（6）/ 6〜8: +3.3（117）/ 4〜6: +2.8（214） |
| private/public 比（上位 3） | 0.87 / 0.76 / 0.82 |
| public 6.5〜8.5 帯（77 チーム）の private | 平均 3.53、標準偏差 1.03、範囲 1.53〜6.25、帯の中での Spearman 0.26 |
| public と private で両方 10 位以内 / 両方 20 位以内（同点込み） | 6 / 10 |
| 金・銀・銅相当線（N = 1,456 で 2026 年と同じ定義: 10+0.2%N / 5% / 10%） | public 8.75 / 6.67 / 5.83 → private **5.42 / 4.03 / 3.33** |

**[解釈]**
- **private が低い理由**は 2 つが重なっていると考える。
  1. private のほうが難しい、または public LB との相性が悪い。上位 3 チームのように public を見て選んでいないはずの手法でも、×0.76〜0.87 に落ちている。
  2. 多数の提出から public 最大を選ぶことによる選択バイアス（winner's curse）。public 6〜10 帯の落ち方（−3〜−5pt）は上位 3 チームより大きく、提出回数の多い団子ほど落ちる、という形と整合する。
- NVARC が落ちた分（−3.6pt）には、時間切れで最後の約 5% のタスクを処理できなかった影響が混ざっている可能性がある（§2.1）。
- **2026 年への含意**: 2026 年の public は 2025 年の public（semi-private）と同じデータ（§1.4）。だから 2025 年の public と 2026 年の public の数字はそのまま比べられる。2026 年の private が 2025 年の private と同じセットかは確かめられていない。同じなら、NVARC fork の public 30.5 は private で 26 前後（×0.87）と見込む。どちらにしても、金圏の判定は全チームが同じ比率で縮んだ後の順位で決まる。public で団子の上端を引いても、private で同じ位置にいられる保証はない。

### 1.4 2026 年との比較可能性（[事実]）

- 2026 年の public LB のデータは 2025 年の semi-private と同じで、arcprize.org の verified LB とも同じ（CPMP、https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/743880 、2026-09-28）。2025 年の public LB も semi-private 120 タスクで計算されていた（Technical Report §1）。verified LB の "NVARC (Kaggle 2025) 27.6%" は、2025 年の public 27.64 と一致する。
- NVARC の public: 締切時 27.64 → 締切後の版 29.72（2025-11-08、https://www.kaggle.com/competitions/arc-prize-2025/discussion/615018 ）。2026 年の NVARC fork は 28〜33.9 に散らばっている（[leaderboard](../competition/leaderboard.md)、[landscape §3.3](landscape-2026-10.md)）。
- **[未検証]** 2026 年の private 120 タスクが 2025 年の private と同じかどうか。ARC-AGI-2 の private eval は「fully private」な 120 タスクと定義されている（Technical Report §1）ので同じ可能性は高いが、公式の明言は見つけられなかった。

---

## 2. 上位チームの手法

### 2.0 一覧（[事実]、各節の出典による）

| Private 順位 | チーム | 系統 | モデル | 12h × 4×L4 の使い方 | コード / 重み |
|---:|---|---|---|---|---|
| 1 | NVARC | transduction（ARChitects 型 TTT）+ 合成データ | Qwen3-4B（16 token 語彙に縮小、full SFT）。TRM（7M + embedding）は試したが final から外した | 単一タスク LoRA TTT（r=256, bf16, 4bit なし）→ batch DFS → 8 aug で再スコア。12h をほぼ使い切り、時間切れも出た | 公開: https://github.com/1ytic/NVARC 、Kaggle model `sorokin/qwen3_4b_grids15_sft139`、合成データ 3 種 |
| 2 | the ARChitects | transduction（masked diffusion）+ 再帰 refinement | LLaDA-8B（2D RoPE）＋ 形状予測用の LLaDA | タスクごとに 128 step の TTT（LoRA r=32）→ 102 step の soft-mask refinement → 最多訪問の候補 2 つ | 技術レポートは公開。final notebook は writeup 時点で非公開だったという指摘あり |
| 3 | MindsAI & Tufa Labs | transduction（encoder-decoder）+ TTT + AIRV + ensemble | CodeT5-Large を 660M に剪定（decoder 24→16 層） | 全タスクまとめて TTT（約 45k 例、full FT）+ AIRV（約 10k aug 推論）× 2 checkpoint、約 11h | 公開: https://github.com/jcole75/arc_2025_mindsai 、HF `mindware`、データ ARC-AGI Mega |
| 4 | Lonnie | ARChitects 2024 fork | Nemo-Minitron-8B（4bit）LoRA r=32 | 4 GPU にタスクを分割して TTT → Turbo DFS → aug スコア | 公開 notebook |
| 5 | G. Barbadillo | transduction TTT（得点源）/ program synthesis（研究） | ARChitects 2024 の 8B / BARC induction Llama 8B | 得点は 4 月の単一タスク TTT 版。program synthesis は private で 0 問 | 公開: https://github.com/ironbar/arc25 |
| 6 | ippeiogawa | ARChitects 2024 の微修正 | 同上 8B | 単一タスク TTT（epoch 24）、DFS top_k=4、2 subprocess。12h に収まらないタスクがある設定 | 公開 notebook |
| 8 | rxe | ARChitects 2024 8B の微修正 | 同上 | 単一タスク TTT | 公開 notebook `albartrose/10-4-notebook-arcitects-tweaked` |

### 2.1 NVARC（1 位）

出典: Kaggle writeup（ivan、2025-12-04、https://www.kaggle.com/competitions/arc-prize-2025/discussion/651671 ）、論文 `nvarc_2025.pdf`（Sorokin & Puget、2025-11、https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf ）、CPMP の投稿（https://www.kaggle.com/competitions/arc-prize-2025/discussion/614436 2025-11-04、/652927 2025-12-06、/615018 2025-11-08）。

- **[事実] 中心は合成データ。** gpt-oss-120b（一部 Claude Opus 4 / Sonnet 4.5）で、puzzle 要約 3,268 件 → 混合要約 266,593 件 → 入力生成プログラム 126,901 件 → 出力プログラムの一致で絞った 103,253 puzzle を作った。実データと合わせて 3.2M の augmented sample。Qwen3-4B の full SFT に 4 node × 8×H100 で 27 時間かかった（詳細は [small-model-candidates §1](small-model-candidates-2026-10.md)）。
- **[事実] テスト時の処理。** 単一タスクの LoRA TTT（r=256, α=32、gradient checkpointing なし、4bit 量子化なし、bf16、Unsloth + FA2）→ batch DFS → 8 aug で再スコア。aug の集合は全候補で共通にした（候補どうしのスコアを比べやすくするため）。
  - batch DFS は非決定的になる。Thinking Machines の batch-invariant ops で決定的にでき、ローカルの検証スコアも上がったが、Kaggle 上では **17% 遅くなった**ので final では使わなかった。
- **[事実] 締切後の改善。** 再スコアを `score_agg(s) = (DFS で s が出た回数) + (1/m) Σ_j log P_j(s)`（m=8）に変え、同じデータで SFT した 2 モデルを評価した。

  | モデル | eval（120 puzzle） | 提出の実行時間 | Public LB |
  |---|---:|---:|---:|
  | Qwen3-VL-2B-Instruct（LLM 部分だけ） | 25 | 6h10m | 22.22 |
  | Qwen3-4B-Thinking-2507 | 30 | 12h | **29.72** |

  「同じ notebook でも再実行ごとに 1〜2pt ばらつく」とも書かれている（論文 Table 2）。
- **[事実] ローカル eval と LB の相関。** eval 120 の要約を合成データに「リーク」させていたにもかかわらず、eval loss は public LB とよく相関した（論文 §3.5）。
- **[事実] TRM。** TRM（7M）は、puzzle embedding が 1 puzzle あたり 512 次元ある。合成データ全部を使うと embedding が 51B パラメータ相当になり、Kaggle に載らない。そこで 3k 合成 + 1.2k 実データ、256 aug、10k epoch で 8×H100 24h 事前学習し、Kaggle 上で約 2h の TTT をした。単独では 7.5%、締切後の 4k epoch 版で 10.0%（4h 未満）。CPMP がさらに 10 日学習した版は public eval で 18.05%（pass@2）だった。
- **[事実] final の選択と時間切れ。** 選んだ版は時間切れで、最後の約 5% のタスクを解けていなかった。「private が public の後に順番に処理されるなら、private の約 10% を落とす」と CPMP が書いている。より安定した版は 10 時間キューに詰まったので選ばなかった（後日の late submission では同じ public スコアだった）。
- **[事実] 「なぜ reasoning / code ではないのか」への CPMP の答え（2025-12-06）:** "We tried reasoning models but they were too slow. Same for code generation at test time. We had to move the heavy lifting (generative LLM for puzzle understanding + code gen) to pretraining."

### 2.2 the ARChitects（2 位）

出典: Kaggle writeup（David Hartmann、2025-12-09、https://www.kaggle.com/competitions/arc-prize-2025/discussion/656966 ）、技術レポート（https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/ 、2025-12）。

- **[事実] final は LLaDA-8B（masked diffusion）。**
  - 1D RoPE を 2D 版（Golden Gate RoPE 由来）に置き換えた。
  - 事前学習は 8×H100 で約 175k step（39h、batch 8、LoRA r=512）。データは ReARC / ARC-GEN-100k / ARC1・2 / ARC-Heavy / ConceptARC。
  - TTT はタスクごとに 128 step（LoRA r=32、batch 1、L4）。
  - 推論は、全位置に mask embedding を足す "soft-masking" で出力を再帰的に書き直す。51 step × 2 回（cold restart 付き）の計 102 step で、最も多く訪れた候補を top-2 にする。
  - 出力の形状は別の LLaDA で予測した（正答率約 85%）。
- **[事実] 期待値と実際。** 形状が既知の場合の eval は 30.5% ± 1%、形状予測込みの期待値は約 26% だった。実際は public 21.67 / private 16.53。**別のハイパラ選択機構で作った版は public 19.17 / private 19.17** だったが、public が低かったので選ばなかった。
- **[事実] 前半の AR 版（Mistral-NeMo-Minitron-8B）。** 単一タスク TTT、speculative decoding（16〜32 token 先読み、DFS 4.7 倍速）、prefix caching、確率 cutoff を 17% から 7% に下げる、scoring の aug を 8 から 32 に増やす。これで 8/11 に public 16.94。各変更の ablation はない。弱点として「全体の再構成が要るタスク（対角線・シミュレーション）に弱い」と書いている。
- **[事実] 効かなかったもの。** 自動生成した合成タスク（有用だったのは 1〜2%）、Canon layer、H-Net、中間 reasoning token。
- **[事実] AR と diffusion は組み合わせていない。** "a combined model would most likely helped to improve the score further"（技術レポート）。

### 2.3 MindsAI & Tufa Labs（3 位）

出典: Kaggle writeup（Jack Cole、2025-11-17、https://www.kaggle.com/competitions/arc-prize-2025/discussion/629790 ）、ablation 付きの PDF（https://github.com/jcole75/arc_2025_mindsai/blob/main/MindsAI_Tufa_Labs_2025_Solution.pdf ）。

- **[事実] モデルと学習。** CodeT5-Large を encoder 24 層・decoder 16 層に剪定した 660M。TPU で 100M 超の例（うち ARC 系は約 70M）を、累計で最長 2.5 年分学習した。
- **[事実] テスト時の処理（4×L4 で約 11h）。** 全タスクまとめて TTT（約 45k 例、full FT）、AIRV（augment → inference → 逆変換 → board 単位の投票）を約 10k、2 checkpoint の self-ensemble、BPE dropout。
- **[事実] ablation（77M model、ARC 1.5 テストセット、5 回平均）。**
  - beam search 比で TTT +110%、AIRV +103%、併用 +261%（ほぼ加法的）。
  - **計算量をそろえた比較で、self-ensemble 2 本が単独 run を +6.2% 上回った。**
  - 新しい augmentation（mixup / combine）で top-2 が +6.3%。
  - 投票は board 単位が最良で、行単位・pixel 単位・logit 平均は上回らなかった。
- **[事実] 足しても伸びなかったもの。** refinement、DPO（beam のペア）、ARC-2 向けの追加データ、model merging、MC dropout。単独では効くが TTT/AIRV と併用すると加法的でなかった。"ARC-AGI-2 appears partially adversarial to the current TTT/AIRV paradigm"。
- チームには Tufa Labs（Dries Smit、Isaiah Pressman = 2026 年の public 首位 Tufa Labs のメンバー）がいた。refinement 系や diffusion 系の試みは final に入っていない。

### 2.4 Lonnie（4 位）

出典: writeup（2025-11-12、https://www.kaggle.com/competitions/arc-prize-2025/discussion/617939 ）、notebook https://www.kaggle.com/code/lonnieqin/lb-5-83-baseline-from-1st-place-of-2024

- **[事実]** sanyul / boristown による ARChitects 2024 fork（Nemo-Minitron-8B、LoRA r=32、先頭 32 層だけ学習、Turbo DFS、aug スコア）。自分の変更は **random seed を 19920627 にしたこと**だけ。同じ notebook で seed を変えると 3.33〜6.67 に振れた（±4 タスク）と報告している。

### 2.5 Guillermo Barbadillo（5 位）

出典: Kaggle 投稿（2025-11-04、https://www.kaggle.com/competitions/arc-prize-2025/discussion/614521 ）、Solution Summary（https://ironbar.github.io/arc25/05_Solution_Summary/ 、2025-11-04）、iteration ノート（https://github.com/ironbar/arc25/tree/main/docs/modeling ）。

- **[事実] 得点源。** ARChitects 2024 のモデルを、単一タスク TTT・4 GPU 効率化・ハイパラ調整で動かした版で、2025 年 4 月に public 11.94。その後の 6 か月、これを超えられなかった。private は 6.53。
- **[事実] 研究の本線は program synthesis（§3.1）。**

### 2.6 ippeiogawa（6 位）・rxe（8 位）

- **[事実] ippeiogawa**（https://www.kaggle.com/competitions/arc-prize-2025/discussion/615041 、2025-11-08）: ARChitects 2024 の微修正。単一タスク TTT（epoch 24、num_train 3、batch 4、grad accumulation 2）、推論は n=1、DFS top_k=4、2 subprocess。この設定では 12h に収まらないタスクが出るが、epoch を減らすと大きく下がったので 24 のままにした。**「スコアが不安定なので、LB 最良ではなく挙動が一貫している 2 本を選んだ」**。public 10.28 → private 6.25。
- **[事実] rxe（Richard Emslie）**: 「8B の ARChitects model を単一タスク TTT で使うのが一番うまくいった」と書いている（https://www.kaggle.com/competitions/arc-prize-2025/discussion/615239 のコメント、2025-11-09）。notebook は `albartrose/10-4-notebook-arcitects-tweaked`。
- **[事実] Ggmam1 / Abdelmoneim Desouki / Boiled-Sweet-Potato**: Kaggle CLI でコンペ内の kernel を検索したが見つからず、writeup も見当たらない。

### 2.7 参考: 上位ではないが手法の知見が出ているもの

- **[事実] jojobagel ほか（Amelia Pastry Shop）**: Qwen2.5-0.5B を ARC-2 データで SFT した ARChitects 系。単一タスク TTT（560 aug、140 step、embedding と lm_head は凍結）、TTT step 数で double descent を観測、greedy + 16 aug。約 5h で public 8.33（https://www.kaggle.com/competitions/arc-prize-2025/discussion/615239 、2025-11-09）。**private は 1.94（250 位）**。
- **[事実] TRM のテスト時適応（R. McGovern、Paper Track 佳作）**: 公開タスクで事前学習した TRM を Kaggle 上で TTA して semi-private 6.67%（https://trelis.com/wp-content/uploads/2025/11/mcgovern_test_time_adaptation_trm.pdf 、2025-11）。

---

## 3. 2025 年の Kaggle で LLM program synthesis は使われたか

### 3.1 Barbadillo の search-and-learn（[事実]）

出典: Solution Summary（2025-11-04）、Iteration 16・19・23・27（https://github.com/ironbar/arc25/tree/main/docs/modeling ）。

- 構成: BARC induction model（Llama 8B を BARC データで FT、BARC DSL の Python を出力）で n 本の予測を生成 → 実行 → 失敗したプログラムの出力を正解とみなした hindsight relabel タスクで LoRA TTT → 再び生成、を繰り返す。
- 結果:

  | 条件（予測予算 512） | ARC-AGI-1 eval pass@n |
  |---|---:|
  | 独立に 512 予測 | 23.3% |
  | 256 → learn → 256 | 26.0% |
  | 128 × 3 epoch | **28.3%** |

  **ARC-AGI-2 eval は 0.8%（pass@2）で、private タスクは 1 問も解けなかった。** Kaggle 上では ARC-AGI-2 eval での改善も観測されなかった。
- Kaggle の L4 での速度: vLLM で約 340 tok/s（自宅の 3090 は約 650 tok/s）。**1 予測あたり平均 1.26 秒**で、"I won't be able to do more than 512 predictions per task on a submission using the current model"。学習時間を入れると 256 以下が現実的。Qwen2.5-Coder（0.5B〜14B）を DSL つき prompt で zero-shot 探索に使った試み（Iteration 16）では、ARC-AGI-1 training 400 タスクを 1 タスク 8 予測で解かせて 0.0〜3.8%（14B が最良）だった。
- refinement: BARC 8B は実行結果のフィードバックから自分の出力を直す能力を持たなかった。128 独立予測と「64 予測 → 上位 8 を refine」は同じ精度だった。RL で refine を学習させても 16.3% → 17.8% だった。
- 著者の結論: "A stronger induction model is needed"。transduction TTT の改良に時間を使っていれば LB は上だっただろう、とも書いている。

### 3.2 その他（[事実]）

- **NVARC**: テスト時のコード生成は遅すぎたので採用しなかった（§2.1）。program synthesis は**オフラインでの合成データ生成**に使った（gpt-oss-120b が入力・出力の Python を書き、実行の一致で検証）。
- **Tong Hui Kang**（2025-10-27、https://www.kaggle.com/competitions/arc-prize-2025/discussion/613470 ）: Claude Code に、全 train pair を通る関数ができるまで書かせた（Kaggle 外、月額サブスク）。ARC-AGI-2 eval で約 26/120（約 20%）。それを 4B に蒸留しようとしたが成功せず、LB は 0（https://www.kaggle.com/competitions/arc-prize-2025/discussion/614983 、2025-11-07）。解答コードは https://arc.huikang.dev/ で公開されている。
- **Paper Track の program synthesis 系**（Kaggle の計算枠外）:
  - SOAR（Pourcel ほか、2 位）: Qwen2.5-Coder 7〜32B / 72B の自己改善 + 進化探索で、ARC-AGI-1 test 52%（https://arxiv.org/abs/2507.14172 ）
  - E. Pang（佳作）: Python + 抽象化ライブラリ
  - J. Berman（佳作）: 自然言語プログラムの進化

  いずれも Kaggle の 4×L4 でのスコアは報告していない（Technical Report §3.1.1）。
- **自チーム**: exp002（base Qwen3-4B NF4 の zero-shot プログラム合成 + train 全一致検証）は LB 0.00（2026-07-03、[results](../../experiments/results.md)）。

### 3.3 program と transduction の割合・補完性

- **[事実]** 2025 年の Kaggle 上位で「解けたタスクのうち program 由来は何割か」を報告した例はない。program synthesis を final に入れたチームが上位にいないため。
- **[事実]** 補完性について 2025 年の Kaggle で定量的な報告があるのは NVARC の TRM だけ（§4.1）。program synthesis と transduction の補完性は、ARC-AGI-1 での 2024 年 Paper Track 1 位（Li ほか、"Combining Induction and Transduction for Abstract Reasoning"、https://arxiv.org/abs/2411.02272 ）が示した話で、ARC-AGI-2 の Kaggle 条件で測った数字はない。
- **[解釈] exp007 への含意:**
  1. 2025 年の失敗は「8B の BARC model が ARC-AGI-2 で 0.8%」という**生成器の弱さ**によるもので、「検証付き program synthesis は 4×L4 では原理的に無理」という証拠ではない。2026 年の 27B 級が ARC-AGI-2 eval で何問解けるかは、2025 年の文献からは分からない。測るしかない。
  2. 時間予算: 2025 年の 8B で 1 予測 1.26 秒（L4・vLLM）だった。27B dense の FP8 TP は、1 本あたりこれより桁で遅い。予測数ではなく「NVARC と時間を分けたとき、何タスク × 何本を出せるか」で設計する。量子化と Flash-Next の速度は [flash-next-on-4xl4](flash-next-on-4xl4.md) を参照。
  3. 判定の仕方: [landscape §5.3](landscape-2026-10.md) の「public eval で NVARC 外し ∩ PS 当たり ≥ 5 タスク」はそのまま有効。2025 年の TRM の教訓（§4.1）から、**unique solve の数**と、**それが attempt に入るか**（選択で負けないか）を**別々に**数える。

---

## 4. アンサンブル・生成器の組み合わせ

### 4.1 NVARC: Qwen3 + TRM（[事実]、論文 §4.4・writeup）

- TRM に 1 puzzle あたり 10 attempt を出させ、ARChitects 側の候補に加えて Qwen3 のスコアで選んだ。
- eval 120 で、TRM が解いたものの大半は Qwen も解いていた。Qwen が外して TRM が解いたのは 2〜3 問で、スコアリングで選ばれたのは平均 1 問。

| 構成 | Public |
|---|---:|
| Qwen3-2B 単独 | 21.53 |
| Qwen3-2B + TRM（締切前日、未調整） | 20.28 |
| Qwen3-2B + TRM（締切後） | 22.50 |
| Qwen3-4B（10h 版）単独 | 27.22 |
| Qwen3-4B（10h 版）+ TRM | 27.22 |

- 2026 年の追試（Adarsh、TRM を candidate に足して 1〜2 タスク）は [landscape §3.3](landscape-2026-10.md)。

### 4.2 MindsAI: self-ensemble（[事実]、§2.3）

- 同じアーキテクチャの 2 checkpoint（強い初期版 + ARC-2 向けデータを追加した後期版）の予測を合わせた。「学習の時点が違うと、全体の正答数は増えていても解けるタスクの集合が違う」と書いている。
- 計算量をそろえて self-ensemble 2 本が単独 run を +6.2% 上回った（77M、ARC 1.5）。「性能が近いモデルどうしを合わせるのがよい。強さが違うなら推論 sample 数で暗黙に重み付けする」。

### 4.3 ARChitects: AR + diffusion（[事実]、§2.2）

- 組み合わせていない。「組み合わせればさらに上がった可能性が高い」とだけ書いている。AR は全体の再構成が要るタスクに弱く、diffusion はそこを補う、という定性的な対比はある。

### 4.4 [解釈]

- 2025 年のデータでは、「強い transduction に別系統の弱い生成器を足す」と +0〜1 問。足す側が「主モデルの外したタスク」を当てる力と、選択がそれを拾う力の両方が要る。
- 一方、「同じ主モデルの seed / checkpoint 違い」は MindsAI で compute-matched の正の効果がある。NVARC 系で 12h 内に 2 run（例: 半分ずつ × 別 seed）を回して和集合を取る案は、単純に比べられない。DFS の候補数と TTT の質が半分になるので、別に測る必要がある。

---

## 5. 我々（NVARC fork、public 約 30、+4〜6 タスクが必要）が 2025 年から取れること

| 項目 | 2025 年の事実 | 出典 | 我々への含意 [解釈] |
|---|---|---|---|
| 選択（スコアリング） | NVARC の `score_agg` = DFS 出現回数 + 8 aug log-prob の幾何平均。締切後の 29.72 はこれとモデル交換の合算（寄与は分解されていない）。ARChitects diffusion は最多訪問の候補。MindsAI は board 単位の投票が最良 | §2.1–2.3 | fork が `score_kgmon` 等で既に入っているか確認する。選択だけで動くのは、候補にすでに正解があるタスクに限られる（我々の測定では pool にないタスクが大半） |
| 候補を広げる | ARChitects: 確率 cutoff 17%→7%、scoring aug 8→32、speculative decoding 4.7x | §2.2 | DFS の閾値を下げる案は、時間予算と引き換え。240 タスクで時間切れを出さない範囲で測る |
| 時間切れ | NVARC の final は最後の約 5% のタスクを処理できなかった。ippeiogawa も 12h に収まらない設定のまま出した | §2.1, §2.6 | rerun は 240 タスク（[AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md)）。未処理タスクは確実に 0 点なので、最後のタスクまで回る運用点を先に決める |
| 決定性 | batch-invariant ops は 17% 遅いので NVARC は不採用 | §2.1 | 決定性はローカル A/B 用に使い、提出版では速度を優先する、という切り分けが 2025 年の判断 |
| 速度 | bf16・4bit なし・Unsloth FA2・16 token 語彙・batch DFS・queue。Qwen3-2B 版は 6h10m で 22.22 | §2.1 | 2B 版で時間を空けて、そこに別の生成器を載せる構成もありうる（2B 単独は −7pt） |
| final の選び方 | ARChitects は public 最良を選んで private −3pt（選ばなかった版は 19.17/19.17）。ippeiogawa は一貫性で選んだ。Lonnie は seed だけで ±4 タスク | §2.2, §2.4, §2.6 | final 2 本は public の値ではなく、ローカル eval の期待値と分散で選ぶ（[arc2 規則](../../../.claude/rules/arc2.md)の 4pt 未満は判定しない、と同じ方向） |
| ローカル eval と LB | NVARC: eval 120 の値は public と近かった（2B 25 → 22.22、4B 30 → 29.72）。eval の要約を合成データに入れていても相関した | §2.1 | 我々のものさし（層化 32 タスク）が LB を予測するかは未確認のまま。NVARC の 120 タスク版は相関したという外部の証拠にはなる |
| 基盤モデルを強くする | NVARC の勝因は SFT データの規模（3.2M、4×8×H100 で 27h）。MindsAI は数年分の TPU。ARChitects の自動合成タスクは 1〜2% しか有用でなかった | §2.1–2.3 | 蒸留・追加 SFT は効く方向だが、データの質が律速。Nemotron-SFT-ARC（[landscape §3.1](landscape-2026-10.md)）が使える素材 |
| 小型化 | 0.5B の ARChitects 系は public 8.33 / private 1.94 | §2.7 | 小型モデルの public は private でいちばん崩れた例。速さだけを理由に小型化しない |

---

## 6. 確認できなかったこと

- **2026 年の private 120 タスクが、2025 年の private と同じセットか。** 公式の明言は見つけられなかった。§1.3 の「×0.87」を 2026 年に当てはめるのは、この前提に依存する。
- **NVARC の private 24.03 のうち、時間切れ（最後の約 5% 未処理）の寄与。** CPMP の事前の懸念はあるが、事後の分析は見当たらない。
- **NVARC の締切後の 29.72 で、`score_agg` とモデル交換（Qwen3-4B-Thinking-2507）のそれぞれの寄与。** 論文は合算でしか報告していない。論文 Table 2 の "Evaluation score (120 puzzles)" の 25 / 30 は単位が明記されていない（% と読んだ）。
- **private 6〜15 位の多く（Ggmam1、Abdelmoneim Desouki、Boiled-Sweet-Potato、MenghaoZhao、Ttkuma、PoerMP、yarkhom）の手法。** writeup が見つからず、CLI でもコンペ内の kernel が見つからなかった。
- **The North Stars（public 4 位 → private 102 位）の手法と、転落の原因。**
- **Giotto.ai の最終 public スコアと手法。** LB から除外されている。プレスリリースの 22.36% は 8 月時点。
- **ARChitects の 12h × 4×L4 の配分**（TTT と refinement の時間、量子化）。技術レポートに記載がない。final notebook が公開されているかは、writeup のコメント（2025-12-11、「非公開」）以降は確認していない。
- **Kaggle の writeups ページ**（https://www.kaggle.com/competitions/arc-prize-2025/writeups ）は JS で描画されるため一覧を取得できなかった。writeup は Discussion の同名スレッドで代用した。そのため、Discussion に投稿していない入賞外チームの writeup は見落としている可能性がある。
- **program synthesis と transduction の補完性を、ARC-AGI-2 の Kaggle 条件で測った数字。** 存在しない（§3.3）。
- **Trelis の NVARC 解説（https://trelis.substack.com/p/nvarc-2025-arc-prize-winners 、2025-12-09）にある「Qwen-2-VL」「TRM 18% pass@1」などの記述。** 一次情報（論文・writeup）と食い違うので採用しなかった。
