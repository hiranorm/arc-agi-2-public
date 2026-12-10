# Discussion 要約（2026-07-25 以降を重点的に、全期間を確認）

> 関連: [research](../index.md) · [leaderboard](leaderboard.md) · [public-notebook](public-notebook.md) · [overview](overview.md) · [landscape-2026-10](../external/landscape-2026-10.md) · [AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md)

取得日: 2026-10-01
ソース: `data/inputs/kaggle/2026-10-01/arc-prize-2026-arc-agi-2/discussion/`（topics.json と {id}.txt、全 82 スレッド）、`pages/*.md`（Overview / Rules / Data）。
URL の形式: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/{id}
注意: スレッドのコメントは取得時点で途中が切れていることがある（"..." 表記）。下の引用はその範囲で読めた内容に基づく。


## 1. ホストの告知・ルール（事実）

| 日付 | 内容 | 発言者 | URL |
|---|---|---|---|
| 2026-04-07 | L4×4 を導入。ARC-AGI-2 は L4×4、H100 は ARC-AGI-3 用とのこと。L4 は quota を 2 倍の速さで消費する | María Cruz / Addison Howard（Kaggle） | /689054 |
| 2026-04-27 | 今年が ARC-AGI-2 の最終年で、Grand Prize の支払いは保証される。daily submission 1 回/日は変更なし | Greg Kamradt（ARC Prize） | /694745 |
| 2026-05-15 | **Public LB = semi-private 120 タスク、Private LB = private 120 タスク** | Greg Kamradt | /699858 |
| 2026-05-18 | AI coding assistant を開発に使うのは可（提出物が offline で動くこと） | Greg Kamradt | /701528 |
| 2026-07-24 | notebook を fork するとデータや L4 の表示が消える不具合を修正 | María Cruz | /724231 |
| 2026-09-28 | Grand Prize 用の writeup は **Paper Track コンペ**（https://www.kaggle.com/competitions/arc-prize-2026-paper-track ）に提出する。CC BY 4.0 で自動的に公開される | Addison Howard | /743581 |
| 2026-09-29 | L4 キューの詰まりに対応して容量を増強（下の §2 参照） | Dustin、María Cruz（Kaggle） | /743927, /689054 |

ルール・ページの要点（`pages/` より、7/29 以降の変更は確認できない）:
- 締切: Entry / Team merger は **2026-10-26**、最終提出は **2026-11-02**、勝者発表は 2026-12-04。
- 提出は 1 日 1 回。最終選択は 2 本。12h、internet off。チームは最大 5 人。
- 提出の実行時間は ±10 分の範囲で難読化されている。
- Data ページ: 再実行では **240 タスク**（`arc-agi_test_challenges.json`）で採点する。「大半は test input 1 個、少数が 2 個」と書かれている。
- 回答のないルール質問: OSAID と基盤モデルの関係を問うもの（2026-09-08 /740268、Qwen3 系で賞の対象になるか）。ホストの回答はない。

## 2. 計算資源・実行時間（事実）

- **2026-09-27〜29: L4 の commit / submission が数時間から 17 時間キューで待たされた**（/743927）。
  - CPMP の提出も始まらなかった。
  - 原因として、L4×4 を使う別コンペ（gemma-4-developer-agent）が挙げられている。
  - 09-29 に Kaggle の Dustin が容量を増やし、キューは一度解消した。「ピーク時も容量を維持した」とのこと。
  - **締切が近づくと再発する可能性がある。**
- **2026-08-31: 原因不明のタイムアウト**（/738313）。CPMP の同一 notebook が普段は 10h 未満で終わるのにタイムアウトした。再提出では 9h10 で完了しており、インフラ側の問題とみられる。Daniel Hidru も 9h 未満で system error に遭い、再提出で成功した。
- 2026-06-04: 同一コードの提出が 15 分で 0.00 を返した例がある（Darragh、/704408）。Giba は、Kaggle API で weights の dataset を上げ直したら 0 点になった経験を報告している。
- GPU quota は週 30h。L4 は 2 倍消費なので、12h の commit 1 本で quota を使い切る。**submission の実行は quota を消費しない**（CPMP 2026-04-27、/694745）。
- CPMP の運用: 直接 Submit せず、必ず先に Save する。このコンペでは accelerator が自動で OFF になるため（/697859）。
- 実行時間付きの履歴 LB: https://arc3.huikang.dev/leaderboard/?comp=arc2 （/709522、2026-06-19）。nvbanana の提出はすべて 10h 程度で完了しているとのこと（/738313）。

## 3. 既知の罠（事実）

| 日付 | 罠 | URL |
|---|---|---|
| 2026-09-19 | `mikelou1/arc-agi2-lb33-89-minimal-perfpatch` 系の `arc_solver.py` は、採点用 augmentation の seed を `hash(bk) % 1024**2`（bk は str）で決めている。`PYTHONHASHSEED` を設定していないので、実行ごとに seed が変わり、選抜結果が並び替わる。候補プール自体も run ごとに異なる（bf16 / flash-attn backward の非決定性）。同一コードの 2 回の提出が 29.86 と 30.14。履歴 LB では同じ notebook を使うチームが 28.06〜33.47 に散っている。「公開されている数値は再実行の最大値であって期待値ではない」との指摘 | /742027 |
| 2026-09-21 | Minimal Perfpatch V2 と RS V2 をコピーした提出が 29.72 と 29.31。作者の表示は 32.22 | /742271 |
| 2026-09-27 | 2025 年優勝 notebook が 23.33、その複製が 32.22。CPMP によれば Public LB のデータは昨年と同じで（ARC Prize サイトの verified LB と同じ semi-private）、差は運によるもの | /743880 |
| 2026-08-09 | 33.89 と同設定（r=256 + rslora、DFS p≥0.2、1200s/タスク、kgmon）でも安定して 28〜29。Adarsh は「NVARC の notebook はほぼ最適化済みで、33 は seed の運」とコメント | /733930 |
| 2026-04-12 | （参考）同じ fork を 3 回出して 3 回とも 28.47 という報告もある | /685142 |
| 2026-08-13 / 08-25 | `sorokin/qwen3_4b_grids15_sft139` と `qwen3_2b_grids15_sft141` は、Kaggle Models 上で「fine-tune 不可」になっていた。CPMP が 08-13 と 08-25 に tunable へ変更した。CPMP は「モデルのライセンスは必ず読むこと」とも書いている | /735058 |
| 2026-07-30 / 05-10 | public eval のタスク `963c33f8`、`17829a00` の train 例に正解の誤りがある | /731040, /698462 |
| 2026-08-09 | eval は training より構造的に難しい。最大グリッド面積の中央値は 400 対 144、対称性ありは 9.2% 対 21.3%、shape rule の不一致は 11.7% 対 4.9%。training split で校正すると評価が甘くなる | /734018, /734068 |
| 2026-09-21 | public eval は multi-test タスクが 40.8%（training は 6.9%）。test input ごとに DFS するなら所要時間が倍以上になる | /742277 |
| 2026-08-04 | wheel を `/kaggle/working` に展開すると、teardown 時の output commit で ERROR になる。Kaggle では `VLLM_USE_FLASHINFER_SAMPLER=0` が必要 | /732723 |
| 2026-05-11 | TRM は public eval で 22% だが LB では 10.83%。NVARC（Qwen）は eval 30% に対して LB 27% で、落ち幅が小さい | /697859 |

## 4. 上位チームの手がかり（事実 → 解釈）

### 事実
- **nvbanana（CPMP + Darragh、3 位 75.42）**
  - 07-25: 「NVARC と同じレシピで別モデルなのか」と聞かれ、CPMP は「自分たちにも分からない（笑）。85% に届くかもしれない」と答えた（/729509）。別の参加者は「Different weights」とコメント。
  - 「去年の優勝解をいじるだけでは今年は勝てない」（04-24、/691081）。
  - 「締切まで何も共有しない」（07-04、08-02、09-14。/704408、/724647、/741315）。
  - 08-06、cm391 が HF の `nvidia/Nemotron-SFT-ARC-AGI-v1` を示し、「使われたツールは arc-python-executor、commit、augmenter と読める。nemotron-ultra を学習済み」と指摘した。CPMP は「nvbanana の名前が nano banana 由来なのは本当。他はノーコメント」と返した（/724647）。
- **rabbithole（2 位）**: 07-12 の時点で「NVARC のノブ調整の範囲を明確に超えた」（CPMP、/724647）。07-30 に 44%、08-23 に 70.42、09-09 に約 76、現在 79.72。手法の情報はない。
- **LLM-agent 論（09-23、/742796）**: Van-Phuc Huynh は「推論できる LLM を中核にした agent が上位の鍵だと思う」と書いた。Russell Kirk はローカルで 30〜50%。Gladstone025 は Qwen3.8 の agent で **LB 13.75%** だった。
- **大型 LLM のゼロショット（08-04、08-07、/732723、/733501）**: Nex-N2-mini や Aquila-mini（35B MoE、4×L4、fp8 / W4A16）は eval で 0/64。GPT-5.6-Sol（reasoning none）の program synthesis は 2/12 で、plain reasoning は 0/12。「program synthesis は強いモデルの増幅器にすぎない」とのこと。
- **TOPAS（Bitterbot、HRM と TRM の混成、約 100M）**: LB 11.67% から 16.5%。05-14 に「public 120 で 44%」と書いたが、LB への反映は確認できない（/697859、/695556）。

### NVARC 改良の実験報告（Adarsh、2026-07-26、/729743）
- `batch_invariant_ops` を使って NVARC を決定論的に再現した。per-puzzle adapter をキャッシュできるようにした。
- 効かなかったもの:
  - TTFT の early stop
  - NLL 閾値（動的にしたものも含む）
  - 推論時間を増やすこと（per-puzzle loss は頭打ち）
  - kgmon 以外の選抜（CV では効いても LB に乗らない）
  - 余った時間での別 seed による 2 回目のデコード
- TRM 候補を ranker のプールに加えるのも効かなかった。Qwen が解けず TRM が解けるのは 1〜2 puzzle しかない。
- 結論: 「大きく上げるには、合成データを増やして NVARC の Qwen を追加学習するしかなさそう」。

### 解釈
- 上位 3 チームは NVARC の延長ではない。nvbanana については、「Nemotron 系の大型モデルに ARC 用 SFT（実行ツールを使う trace を含む）をかけ、それを 4×L4 に収めた」という推測が流れている。ただし確証はない。
- 公開情報から言えるのは 2 点だけ。
  - 「NVARC の選抜・閾値・時間配分の調整は効かない」という報告が独立に複数ある（Adarsh、こちらの 7/29 分析、/733930）。
  - 「モデル（weights）を変える」ことが上位との差だと上位者自身が示唆している。
- LLM-agent や program synthesis を Kaggle 内の open model で試した公開例は、すべて NVARC を下回っている（0〜16%）。

## 5. 自チームの前提に関わる注意（解釈）

- **hidden の再実行は 240 タスク**。Public は 120、Private は 120 で、1 回の submission が 240 タスクすべてを処理する（Data ページ、Greg 05-15、CPMP 09-13）。
- 2026-07-29 の AN001 は「隠しセット = 120 タスク」と推定し、GPU 予算の充足率を 208.9% と計算していた。Public LB の分母（1/720）としては 120 タスクで正しい。しかし **12h 以内に処理するタスク数は 240** なので、同じ実測（平均 680s/タスク）から計算し直すと充足率は約 **104%** になる。
  - p=0.10（中央値 763s）では約 86% になる。**240 タスクを流し切れない可能性が高い。**
  - luxluxshan も「標準設定（128 TTT seq / 16 views）は 240 タスクで 12h をほぼ使い切る」と書いている（public-notebook.md 参照）。
  - 一方、Data ページには「hidden は大半が single-test」とあり、public eval（multi-test が 41%）より 1 タスクあたりの時間は短い可能性がある。ここは 1 回の提出ログでは確認できない。
- 7/29 の分析は「時間律速ではない」としていたが、それは 120 タスクを前提にした結論。**生成幅を広げたり per-task 上限を延ばしたりする変更は、240 タスク前提で予算を計算し直すべき。**

## 6. その他（7/25 以降、低シグナル）

- 09-11〜09-16: Paper Track の勧誘、生成文っぽい投稿（/740808、/741313、/741314、/741315、/741650）。votes はマイナス。
- 09-04〜09-17: Hodel DSL を使ったニューロシンボリックの協力者募集（/739494、/741650）。LB 0。
- 09-23: 8 対称 + 色写像の CPU solver（/742790）。training で 0.84%。
- 09-29: L4 向けカーネル最適化プロジェクトの宣伝（/744237）。

## 7. 個別に回収したスレッド（10-01 の一括取得の後）

### /750577 Watching LLM Agents Solve ARC-AGI-2（Chris Deotte・2026-10-19・17 票・取得 2026-10-22）

ソース: `data/inputs/kaggle/2026-10-22/arc-prize-2026-arc-agi-2/discussion/750577.txt`

- **[事実] 公式 LB（v2 Semi-Private = このコンペの public LB と同じ 120 タスク）の表を転載しただけ**。値は 10-08 に取得した `data/inputs/arcprize-leaderboard-2026-10-08/evaluations.json` と同じで、新しいモデルは無い（[landscape-2026-10](../external/landscape-2026-10.md)・[qwen38-effort](../external/qwen38-effort-2026-10.md)）
  - Qwen3.8-27B (XHigh) **42.36%**・$0.447 / タスク。Inkling Small (XHigh) 40.14%。open-weight の最高は Dots3-Note Preview 76.81%（280B-A16B・4×L4 に載らない）
- [事実] 本文の残りは、Gemini-4-Argon（API）が public **training** のタスクを解く過程を見せる 12 本の notebook の紹介と、ac0c2ac3（正方形の輪を色で塗る）の解説。offline の提出には使えない。本人も「独立した評価ではない・既に見たタスクかもしれない」と書いている
- [事実] コメント: training の 3d588dc9 を「難しい」とする往復だけ（Gemini の解答へのリンク）。手法の情報は無い
- **[解釈] 新しい手がかりは無い（低シグナル）**。ここから言えるのは、私たちの exp068（2 本の平均 41.53）が、公式が時間無制限で測った同じモデルの直答 42.36 と同じ水準にある、ということだけ（10-16 の時点で 35 チームが 42.4 を超えている = [lb-jump](lb-jump-2026-10-16.md)）

## §8 751344「Submission scored 0.00 after <2h with no error」（2026-10-21〜22・取得 10-22・`data/inputs/kaggle/2026-10-22/arc-prize-2026-arc-agi-2/discussion/751344.txt`・票 12・コメント 21）

- 報告: 同じ notebook が 0.00 か 5〜10% 低い点になる（複数チーム・CPMP / Jeroen Cottaar ほか）。原因の合意: **`/kaggle/input` が NFS から GCSFUSE（`FUSE.GCSFUSE`）に変わり、重みの読み込みが遅い**（875〜1,300 s・ARC3 では 1 shard 2h の例）→ 自前の起動の締切で落ちる・12h を食う。10-02 の image の更新とは別の変更で、告知なし。「前日にはもう FUSE だった」（CPMP）・save run でも不安定（NguyenThanhNhan）
- **私たちへの効き（10-22 夜に調べた）**: commit 5 本（exp068 / 071 / 082 / 088 / 103）の vLLM のログはすべて `Filesystem type for checkpoints: NFS`・重みの読み込み 32〜36 s（exp103 だけ 183 s）。**vLLM 0.30 は nfs / nfs4 / lustre のときだけ自動でページキャッシュに先読みする**（`vllm/model_executor/model_loader/weight_utils.py` の `safetensors_weights_iterator`・FUSE は「認識できない FS」で先読みなし = mmap の遅い読み）→ hidden の rerun が FUSE なら、私たちの本番は検証した NFS の読み方と違う読み方で重みを読む。`--safetensors-load-strategy prefetch` で NFS のときと同じ先読み（8 スレッド・16 MB）を強制できる
- exp068 の kernel は variant ごとに起動を最大 2,400 s 待ち、落ちたら次の variant で読み直す → 読み込みが長いと 12h を数十分食う・全部落ちると fallback（≈ 0 点）
- 読み（SOFT・未確認）: exp068 の派生 4 本が全部下（平均 35.5）の一部はこれで説明できる可能性（提出日 10-18〜22・FUSE への切り替えの日は不明）。確かめる: 次の commit の vLLM のログの FS の行・hidden の LB
- **ホストの回答（10-23・取得 10-24・`data/inputs/kaggle/2026-10-24/arc-prize-2026-arc-agi-2/discussion/751344.{txt,json}`・票 15・コメント 32）**:
  - [事実] Dustin（#3543186・10-23 01:35 UTC）: 「ここ数日、一部の region で dataset の cache が不安定だった。直して、いまは安定したと思う。**不安定で failed / timed out になった提出の rerun ができるか、明日見る**」
  - [事実] Dustin（#3543199・10-23 02:11 UTC）: 「Models は dataset でなく **Kaggle Models** に置くことを強く勧める（読みの型が分かり、適した cache に置ける）。FUSE が NFS よりずっと遅いとは限らない（region・読み方・競合）」→ NguyenThanhNhan が Models に上げ直し、save run で NFS にマウントされたと報告
  - [事実] 完走したが点が低い提出（エラーなし）の扱いは未回答（shiiin9: 65.56 の同じ notebook が 59.31 / 58.61・amn: 0.00 が 3 本と 72.50 → 低い 1 本）。0.00 を placeholder で黙って書く設計でも rerun の対象になるかも未回答
- **私たちへの含意（10-24・解釈）**: 不安定の期間（「ここ数日」〜10-23 01:35 UTC の修正）は、低かった 4 本（exp088 10-20・exp082 10-21・exp103 10-22・exp117 10-23 00:53 UTC の提出）と重なる。exp117 の commit（10-22）の NFS の ~100 倍遅い読み込みもこの不安定と合う。4 本はどれも完走して点が付いた側なので、表明された rerun の対象（failed / timed out）には入らない公算。27B の重みはすでに Kaggle Models（`mikedan7/qwen3-8-27b-fp8-official`）・wheelhouse は dataset・Spark（exp110）は kernel の出力から読む

## §9 Flash-Next の license と賞の資格（取得 10-23・`data/inputs/kaggle/2026-10-23/arc-prize-2026-arc-agi-2/discussion/{746307,750575,740268,743581}.txt`）

- **[事実] host の回答は無い**: 746307（10-06・「Qwen Community License 1.0 = Flash-Next は OSI でないが賞の解法に使えるか」）はコメント 1 件が削除済み・750575（10-19・同じ問いを Flash-Next 名指しで・Rule 1.a の OSAID）はコメント 0・740268（09-08・OSAID の要件 2.5.a と「license の合わない学習済みモデルは open source の license を付けなくてよい」2.5.3 の関係）もコメント 0
- **[事実] ルールの本文**（rules.md 87〜93 行）: 2.5.1 = 勝った提出とコードを CC BY 4.0 で・**2.5.1.a = open source の system・model・weights（OSI の Open Source AI Definition の checklist）**・2.5.3 = license の合わない入力データや学習済みモデルを使ったときは、そのデータ / モデルに open source の license を付けなくてよい。743581: writeup は paper track に出す（Kaggle の staff・自動で CC BY 4.0）
- **[解釈] 未決（SOFT）**: 2.5.1.a を絶対の関門と読むと、Flash-Next（qwen-community-1.0）も学習データ非公開の Qwen3.8-27B（Apache-2.0）も OSAID を満たさない。2.5.3 の carve-out で救われると読めば両方とも使える。**Flash-Next だけが特に不利という根拠は無い**（27B と同じ曖昧さの側）が、license が OSI でない点は 27B より一段悪い。蒸留した生徒（自前の重み）は carve-out の対象の「学習済みモデル」ではなく自分の成果物 → CC BY 4.0 で出す側になり、qwen-community-1.0 の条件（MaaS の商用は別 license・大規模の名前の表示）と両立するかは未確認。LB と賞の資格は別（LB には影響しない）
- **[事実] 前例（ユーザーの指摘 10-23・ARC3 の記録）**: ARC-AGI-3 の Milestone 2 は **Flash-Next（Intel W4A16）を使った解法が受賞（暫定）**: Daniel Franzen 27.9%（$25K）・Lord Han Solo 23.8%・Lohit Siriki 22.5%（`~/ws/kaggle_workspace/arc3/wiki/research/milestone2-others-2026-10-02.md` の 10 行目・ARC Prize の告知）。ARC3 側でも Qwen Community License の賞の資格を運営に訊いたスレッド（745079）は未回答のまま
- **[解釈] 更新（SOFT）**: 同じ主催（ARC Prize）が Flash-Next の解法に賞を出した前例がある → **実務上は使える公算が高い**。ただし Milestone と Grand Prize の扱いが同じ、という確認は無い・「暫定」の受賞・ARC2 の規則 2.5.1.a の文言は変わっていない。蒸留した生徒の扱い（自前の重みを CC BY 4.0 で出す）は前例の範囲外


## §10 10-27 の一括取得（160 スレッド・955 コメント・nvidia-kaggle スキル・取得 2026-10-27 13:37 JST）

ソース: `data/inputs/kaggle/2026-10-27/arc-prize-2026-arc-agi-2/discussion/`（`discussions.db` = 全件の SQLite・`{id}.txt` = 読んだ 20 本）。10-01 の取得以後に立った 60 本のうち、wiki に未記載の本と、記載済みで新しいコメントが付いた本を読んだ。**上位 5 チーム（Tufa Labs・Yi-Chia Chen・Domdolus Tolus・nvbanana・rabbithole）が手法を書いたスレッドは無い**

### 速さ・harness の系統（27B を 4×L4 で回す）

- **[事実] mikelou1（LB 69.72・15 位・最終提出 10-23）の発言**（[748082](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/748082)・[750546](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/750546)）:
  - 経過: 10-11 に約 25 → 10-13 に 36 → 10-16 に 40（「kernel の小さな不具合で CV の見込み 60 に届かなかった」）→ 10-18 に 66（CV は ~60）
  - 「NVARC との ensemble ではない（時間が無い）」。10-23 には「**蒸留は使っていない**」
  - CV は「LB に近い環境」（240 問を 12h の模擬と読める）で 79 ± 5。66 の提出の CV は 70。「CV → LB はたいてい雑音の範囲で揃う。LB は CV より少し易しい」
  - 「4×L4 の速さの制約で 87%（CV）。推論の跡を見るとほぼ全問で規則をつかんでいた。80 も出ないと思う」
  - 手法は書いていない（「85% を狙えると思うので公開しない」）
- **[事実] Kris Dreemurr**（750546・10-18）:
  - harness・xhigh・pass@2 で、タスクあたりのトークンの中央値 70k（1 枠 35k）。CV 45%（120 問で ~52 問）
  - 「箱（12h）に入らない」
  - NVARC は 240 問を ~4h で回せたので、ensemble の候補と書いている
- **[事実] TheDivine Aurora**（750546・10-20）:
  - 300〜500 tok/s で 19〜20%。半分のタスクにしか届かなかった
  - 「600〜800 tok/s なら 1 試行で 40% は可能」
  - 「答えまで行かない試行が多いが、行った試行はほぼ正しい」
  - 「128k〜256k の文脈が要る」
- **[事実] Anil Thomas**（750546）:
  - NVARC 系と 27B の ensemble で 35 → 45 になった
  - 10-23 に「レシピは蒸留だと思う。L4 1 枚に載る生徒なら GPU 間の遅い通信が効かない」と書いたが、mikelou1 に否定され「振り出しに戻る」
- **[事実] Adarsh**（750546）:
  - 「xhigh の 27B は遅く、大半のタスクに届かない。推論の速さやタスクの選び方の工夫も効かない」
  - 「Python の REPL に考えさせてトークンを減らすべき → 推論の跡の SFT だが予算外」
- **[事実] NguyenThanhNhan**（[745787](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/745787)・10-05）:
  - SGLang の設定: `--kv-cache-dtype fp8_e4m3`・flashinfer・`--speculative-algorithm EAGLE`（steps 3・topk 1・draft 4）・mamba の radix cache の `extra_buffer`
  - 49k で思考を打ち切り、答えを書かせる（1 試行）。「素の推論はトークン効率が悪い。簡単な harness で解ける数は増える」
- **[事実] CPMP**（[749035](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/749035)・10-13）: Anil の「点 × 実行時間の Pareto 前線では nvbanana が勝ちそう」に対し、「勝つかは分からないが、**私たちの提出はこれまで速く走っている**」
- **[事実] ARC3 の Franzen M2 の harness の負の結果**（[750885](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/750885)・Francise Liang・RTX Pro 6000）:
  - 同じコードの 2 回の差は、ゲームごとの sd が 24 点
  - 同時ストリームを 10 → 14 にすると平均 47.3 → 29.9。throughput は 600 → 280〜344 tok/s。KV が溢れて preempt された（コメントの指摘）
  - 1 レベルが 110k トークンを使ったら打ち切る規則は −9.1。打ち切ったゲームは、元の 2 本ではどちらも最後まで解けていた
- **[解釈]**
  - 外の材料で最も強い手がかりは、mikelou1 の「**27B・蒸留なし・ensemble なしで LB 69.72**」（自己申告。LB の 69.72 は CSV で確認）。私たちの 27B の直答（exp068 41.53・exp127 44.86）との差は約 25 点で、「tricks」の中身は書かれていない
  - 書かれた部品のうち、MTP・投機デコード、上限での強制回答、fp8、240 問の時間の配り方は、私たちが測った側にある（AN031〜AN034・exp064）
  - 外から読めない残りは harness（実行のフィードバック）と、1 試行の長さの配り方
  - Franzen の 110k の打ち切りが負けた件は、AN034 の「暴走の目印は本番に移らない」と同じ向き（長い試行を切ると、解けたはずの本を落とす）

### 蒸留・短く解く系統

- [事実] 新しい材料は無い。746149 の Swift-Qwen3.8-27b・ThinkingCap は [swift-thinkingcap](../external/swift-thinkingcap-2026-10.md) に記載済み
- [事実] Dmitrii Gluzdov（[748895](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/748895)・10-13）:
  - NVARC の 4B に、LLM が書いた 1,369 の規則の合成データ（342K 例）で追加学習した。未見の合成規則は 83 → 108 / 372 に上がったが、public eval は 17 → 18 / 172 で、LB は 30.83 → 27.9〜29.2（揺れ ±2〜4 の範囲）
  - 「合成の規則の上達は ARC-AGI-2 にほぼ移らない」
- [解釈] 「蒸留が鍵」説は、10-23 に Anil が出し、mikelou1 が自分については否定した。上位 5 チームについては、肯定も否定も材料が無い

### 運用（10-22〜26・提出の計画に効く）

- **[事実] 採点のキューが 19〜23 時間**（[752531](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/752531)・10-25〜27）:
  - 「Running が 19 時間」「21 時間で完了」「~23 時間待って 0.00」
  - 原因は、障害で失敗した提出の rerun が積まれたことと読まれている
- **[事実] Kaggle Models の mount error**（[752147](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/752147)・CPMP・10-23〜26）:
  - `ERRORED_MOUNTING_DATASET … gs://kagglesdsdata/models/… retry budget exhausted (30 attempts)` が出て、提出は即座に Kaggle Error になる
  - CPMP は、保存の 2 / 3 がこれで落ち、48 時間提出できなかった
  - Dustin は、10-24 に別の region の汚れた cache を消し、rescore を回している（「失敗した提出の rerun を先に、その後に汚れた cache の分」）。10-26 にも、別チームが同じ error を報告している
- [事実] CPMP（[752876](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/752876)・10-26）: dataset の一括ダウンロードが 22 バイトの壊れた zip になる（ファイルを 1 つずつ取れば中身は正しい）
- **[事実] 締切と final の選択**（[751292](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/751292)・María Cruz・10-23）:
  - **11-02 23:59 UTC までに Submit した提出は、締切の後も採点が続く**。final の 2 本に入れたければ、締切の前にチェックを入れる
  - private LB は全部の採点が終わってから出る
  - Grand Prize の 85% は private で判定する（ARC Prize の X は public と読める告知で、CPMP は確認を求めている）
  - **[訂正 10-30]** 上の「締切の後も採点が続き、final に選べる」は、host が 10-29 に取り消した（採点中の提出には選択のチェックボックスが出ない）→ §12
- [事実] 752709（10-26・9 票）: Flash-Next の賞の資格を host に問うたが、コメントは 0（§9 と同じく未回答）
- [解釈・誤りの指摘] adam99（[745846](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/745846)・−2 票）は、「hidden test 240 タスクの盤の大きさは training と同じ分布」と書いている。しかしこれは、見える `arc-agi_test_challenges.json` を測ったもの。このファイルは training のコピー（placeholder・`.claude/rules/arc2.md`）なので、**hidden の分布の材料にはならない**

### 私たちへの含意（解釈・10-27）

1. **LB の戻りが遅れる**: 10-28 09:00 JST に exp134 を Submit すると、キューが 20 時間なら戻りは 10-29 の朝。ST002 の「10-28 夜に LB → 学習 → 10-30 Submit」は 1 日ずれうる。exp137 を学習するかは、exp134 の LB を待たずに h1・exp136 の数で決められる形にしておく。exp130（57684535・10-27 01:13 UTC）が採点待ちなのもこれと合う
2. **mount error**:
   - 27B の重みは Kaggle Models にあるので、この障害の対象。直前の commit（exp134 v1）は通っている
   - Kaggle Error で枠が戻るかは、このコンペでは確認できていない（ARC3 の Tong Hui Kang は「ゲームを問い合わせる前なら枠を消費しない」と書いている）
   - final の 2 本は、11-01 までに Submit を済ませ、締切の日に頼らない
3. **金線**は 69.44 に上がった（[leaderboard](leaderboard.md) の 10-27 の定点）。27B で金の帯に届くという外の唯一の手がかり（mikelou1）は残っているが、手法は読めない。ST002 の「倍率を持つ候補だけが金に届く」の見立ては変えない

## §11 10-28 の取得（180 スレッド・1,139 コメント・更新順 4 ページ・取得 2026-10-28 12:30 JST・`data/inputs/kaggle/2026-10-28/arc-prize-2026-arc-agi-2/discussion/discussions.db`）

ユーザー（10-28）「48 付近から 68 付近まで跳ねたチームを見た。速度軸で大きなマジックがあるのでは」→「共有された手がかりがないか調べて」。LB で 2 週間に +15〜40 跳ねたチームが 27 ある（[leaderboard](leaderboard.md) の 10-28 の定点）

### 共有された手がかり（[750546](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/750546)「Qwen3.8 or something else?」の 10-27〜28 のコメント）

- **[事実] Anil Thomas（10-27 19:46）**:
  - 「上位の多くが **Qwen3.8-Flash-Next ＋ Duck harness** を使っているのは明らか」
  - 「跳ねの始まりは、Daniel Franzen の ARC-AGI-3 の Milestone 2 の解法の公開と重なる」（[dfranzen/arc-agi-3-milestone-2-solution](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution)）
  - 粗い模擬: Flash-Next は 1 回で ~75%・2 回で ~80%
  - 1 タスクの平均を 64k トークンとすると、240 問の被覆 100% に要る速さは `240 × 64k ÷ 12h ≈ 365 tok/s`。2 回目を足すと ~440 tok/s
- **[事実] Adarsh（10-27 20:50）**:
  - 「Franzen の Duck harness の設定で、**27B と Flash-Next は L4×4 で速さも当たりもほぼ同じ**。1 枚の GPU なら Flash-Next の方が速い」
- **[事実] Darren Amadeus Martin（10-27 21:17 / 21:31）**:
  - 「Claude Code にいろいろ最適化させて、最高 **900 tok/s**。1 分の harness の作業（tool call と prefill を含む）で 980 tok/s」
  - 「L4 は 1 本の stream がとても遅い。**速さは同時の本数を上げたときだけ出る**。秘訣は、1 問が 10 万トークン以上考えるのに、どうやって同時を高く保つか」
  - 「ほとんどが engineering」
- **[事実] 753315「Unstable GPU server」（Bushi Liu・10-27）**:
  - 同じ notebook でも run で速さが違い、一部の L4×4 は GPU 間の通信が 10 倍遅い（probe の notebook で、極端な場合は decode が 3 倍以上遅い）
  - mp（10-28）: 「同じ notebook で、前の最高点に戻らない」
- [事実] 751344 / 751598 / 752147: 重みの読み込みの FUSE（GCSFUSE）が遅い・mount error。10-22 前後の 0 点や −10 点の報告（§8 の続き）

### 私たちの記録との突き合わせ

- **Flash-Next ＋ Duck harness が跳ねの源**という読みは、[lb-jump-2026-10-16](lb-jump-2026-10-16.md)（ARC3 M2 の上位 3 解法 = Flash-Next × Duck / TAAF が 10-01 に公開・第 2 波は 10-11〜15 の提出）と同じ。新しいのは、上位の多くがそれだと Anil が書いたこと
- 私たちの Flash-Next:
  - exp010 / exp070（L4×4 で起動の壁）→ exp118（h1 の直答 raw 19.5 対 27B 18.25・1 回書き 16.0 対 15.5・G4 の速さは同じ同時で ~1.9 倍・**L4×4 の速さは未測定**）で閉じた（SOFT）
  - 賞の資格は host の回答なし（§9・752709）
- 私たちの harness: ゲームの harness（exp011 / exp012・multi-turn と道具）は直答に負けて本線を外した
- **Darren の「同時を高く保つのが秘訣」は、私たちの実測と合う**:
  - exp095 では、NVFP4 の KV で同時 21 → 28 にしても全体は ×1.007（α 0.98 = 1 歩の時間が同時にほぼ比例）
  - = 同時 21 の時点で、1 歩は重みの読み出しでなく、長い文脈の attention（KV の読み）か MTP の検証の側に律速されている公算（1 歩の内訳は未測定）
  - Duck harness は文脈を追い出す（context eviction）ので、1 本の文脈が短い → 同時を上げられる。直答の 61k の 1 本の思考とは負荷の形が違う
- **exp147（PR #60532）との関係**: 本番の MTP の検証は、FlashInfer の prefill の経路（3 トークンの query）で、graph の外で回っている。fa2 の decode（`q_len_per_req`）に替わると、長い文脈の KV を 1 本ずつ読む形になる → 長い文脈 × 高い同時の attention に効く向き（未測定・exp147 の profiler で見る）

### [解釈] 私たちへの含意

1. 「速さのマジック」の候補は 2 つある
   - (a) Flash-Next ＋ Duck harness（モデルと harness を丸ごと替える）
   - (b) 同時を高く保つ engineering（KV と attention の側）
   - (a) は、Adarsh が「L4×4 では 27B とほぼ同じ」と書いており、私たちの exp118 の当たりとも合う。残り 5 日で harness ごと替えるのは、検証の回数が足りない（SOFT）
   - (b) は、私たちの直答の土台のままで入る
2. (b) の順: exp147（spec decode を FULL graph・attention の kernel）→ 1 歩の内訳（profiler）→ NVFP4 の KV ＋ 同時 28〜32 の再測定（exp095 では得なし = 1 歩が同時に比例。exp147 で 1 歩の形が変わったら測り直す）
3. 753315 のノードの揺れ（GPU 間の通信が 10 倍遅い機がある）は、LB の単発の分解能をさらに下げる。速さの比較は同じ kernel の中の腕どうしで読む（いまのリグの作り）

## §12 10-30 の取得（更新順 3 ページ・60 スレッド・568 コメント・10-28 12:30 JST 以後のコメント 68 件・取得 2026-10-30 13:28 JST・`data/inputs/kaggle/2026-10-30/arc-prize-2026-arc-agi-2/discussion/`）

`discussions.db` は全件、`new_threads.txt` と `new_comments.txt` は 10-28 03:00 UTC 以後の分。**手法の新しい開示は無い。** 大半は採点の遅れと基盤の不調の話

### 締切と final の選択（計画に効く・事実）

- **[事実] María Cruz（host・10-29 22:37 UTC）が §10 の告知を取り消した**（[751292](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/751292)）:
  - 取り消した中身は「11-02 23:59 UTC までに Submit した提出は、締切の後も採点が続き、final に選べる」
  - 取り消した理由: 採点中の提出には選択のチェックボックスが出ない（CPMP の指摘）
  - 「採点の遅れへの対処案（[753723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/753723)）を見ており、選択肢ができたら知らせる」。今のところは何も決まっていない
- [事実] 採点の待ち時間は、Submit から LB まで **18〜26 時間**（Karan Bhatti・amn は「12h の実行 ＋ ~11h のキュー」）。753723（masspeaks）は「締切の 12h 前までの提出は、採点が締切の後でも final に選べるようにしてほしい」と提案している（16 票・host の回答なし）
- [事実] 延長の要望（[753674](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/753674)・27 票）にも、host の回答は無い
- [事実] Grand Prize は private LB で判定する（Darren が公式サイトで確認し、CPMP が「これで決着」と書いた）
- [解釈・未確認] chiefkeith は「final を選ばなければ public の上位 2 本が自動で選ばれる。締切の後に返った提出も入りうる」と書いた。根拠は無い

### 基盤の不調（事実）

- **[事実] 最近の LB が手元より低いという報告が複数ある**:
  - mp（[753820](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/753820)・753659）: 「save run の throughput と public の相関がきれいだった。10 日前の 63.47 の後は、ほぼ同じ提出が大きく揺れる」
  - Chan Kha Vu: 手元の 4×L4 より、いつも 7〜8 点低い
  - renxiaohan（[753865](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/753865)）: 56.94 → 26.67。ただし checkpoint と harness の両方を変えている
  - Darren: 「手元では decode が速いのに、点が大きく下がる」
- [事実] Dustin（Kaggle・[753315](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/753315)・10-28）:
  - 「GPU のせいではないと思う。全部同じ cloud で、min CPU platform も揃えている」
  - 「dataset の cache は一部の region で IO に問題がある。重みは dataset や notebook の出力でなく、Kaggle Models に置くと読みが速い」
- [事実] Chan Kha Vu: 「同じ 4×L4 でも、cloud が違うと限界の速さは 30% 揺れる」（他の cloud での経験）

### 速さ（事実）

- [事実] Darren Amadeus Martin（750546・10-28）:
  - 980 tok/s は「出力のトークン ÷ harness の壁時計」。prefill が多い時間帯は 250 tok/s まで落ちる
  - **public eval を 2 回解いた 6 時間の平均は 710 tok/s**。「末尾は同時の本数が足りなくなる」
  - 同じ最適化は ARC3 では効かず、RTX Pro 6000 では速くなっても LB に移らなかった
- [事実] TheDivine Aurora: 「Flash-Next は public eval で 27B よりずっと解ける。27B で何週間も無駄にした」「量子化は品質を落とす」。数字は無い（OpenRouter で 16 問 × 4〜5 回）
- [事実] Yi-Chia Chen（LB 上位 5 チームの 1 つ・751598・10-29）: 「Qwen4 が来週出る」。xz: 「噂では 11-01」

### [解釈] 私たちへの含意

1. **final に選べるのは、締切（11-02 23:59 UTC）の前に採点が返った提出だけ**、と読んで計画する（host の取り消し後の現状）
   - 待ち時間が 18〜26h なら、**最後に間に合う Submit は 11-01 の中**（例: 11-01 00:00 UTC の Submit → 11-02 00:00〜02:00 UTC に返る見込み）
   - **11-02 の枠は、final に選べない公算が高い**（00:00 UTC に出しても、24h を超えれば締切に間に合わない）。host が猶予を足したら見直す
   - したがって exp148 の GO を exp152 に入れた提出は、**11-01 の 1 本**が最後になる。10-31 のうちに commit を済ませる
2. Qwen4 が 11-01 に出ても、vLLM の対応・重みのアップロード・commit を 11-01 中に済ませないと final に入らない。現実的には入らない（SOFT・host が猶予を足したら再開）
3. 基盤の揺れ:
   - 私たちの LB（exp127 44.86・exp130 44.44・exp134 39.72・exp140 42.50）は、報告されている「7〜8 点の低下」や「半減」の形ではない
   - それでも単発の LB の分解能はさらに落ちている公算がある。exp134 の −5.14（exp127 比）を adapter のせいと読まない根拠が 1 つ増えた
   - 重みは Kaggle Models、adapter は小さい dataset なので、Dustin の言う IO の問題の主な対象ではない。ただし vLLM 0.32 の wheel を dataset から入れる段は対象になりうる（commit のログで install の時間を見る）
4. Darren の「末尾は同時の本数が足りなくなる」は、私たちの直答（240 問を 12h）でも起きうる形。末尾の詰め方は、exp148 の腕にはまだ無い
