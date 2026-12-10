# exp163 — 自前 REAP の統計を Kaggle の本番 engine で取る（段 A = 軌跡の収集・段 B = routing の記録）【11-05 段 A 完了: 71 本・1.11M トークン = 線 1.2M を −8%（原因は 49 本の SKIP）・文脈が伸びなかったのは自前の clamp（即時監査で訂正）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。対照: [exp162](../exp162/README.md)。出典: [writeup-10th](../../wiki/research/competition/writeup-10th-amn-reap448-host-kv.md)・[writeup-15th](../../wiki/research/competition/writeup-15th-flash-next-agent.md)（付録 A の式・表）
> ユーザー決定（11-05）: 「REAP は自分でやって、土台は借りる」「K は 448 -> 384 で進めよう」
> grep: `grep -rlE "routed_experts|enable-return-routed|keep JSON" wiki/`→ research/index と ideas だけ（どちらも 11-05 の追記。Flash-Next の自前 REAP の試行なし。exp118 は REAP の手前の関門で閉じた）

## 目的

K < 448 の keep set は公開されていない（10 位の repo は 448 の結果だけ）。K = 384 を作るには自前の統計が要る。

## 設計の変更（Colab → Kaggle）

当初は Colab G4（~15 units）の案だった。Merlin engine は sm89 用で G4 では動かず、本番と別の engine・AZ-Focus / drafter の有無の差が残る。**Kaggle の L4×4 で本番の engine のまま取る**案に変えた（段 A ＋ B でクォータ ~4h の見込み）。段 A は commit が engine を動かすので、私たちの環境での速さの実測も兼ねる。

## 段 A（`build_traffic.py` → kernel `hiranorm/arc-agi2-exp163-traffic-l4`）

- exp162 の notebook から 3 か所だけ変える: `SCORING = True`・タスクと attempts と締切のセルを挿入・最後のセルを「軌跡の保存」に
- ARC training の無作為 120 タスク（seed 163）・1 本ずつ・**起動後の窓 3,000 s**（起動の上限 STARTED + 5,400 s・生成の絶対的な終わり STARTED + 6,600 s）。engine の設定は変えない（K = 448・同時 64・文脈 196,608）。wall ~1h10m（クォータ ~2.4h）・遅い node で最大 ~1h55m（~3.8h）
- **harness を 3 か所だけ変える（レビュー 🔴3 ほか・短い窓で軌跡を失わないため）**: ①rate が出る前の序盤の job にも `turn_clamp` を効かせる（rate 既定 8 tok/s）= 窓に対して長すぎる思考は `</think>` が強制される ②`deadline_brake` 900 → 300 ③`deadline_budget` 16,384 → 8,192
- 出力: `trajectories.jsonl.gz`（最後の prompt・各ターンの prompt 長と生成トークン・result）・`calib_tally.json`・`metrics.jsonl`（60 秒ごとの累計）・`run_logs.tar.gz`（server.log・status）
- **計器に写る負け経路**: tok/s と起動は写る。**写らないもの**: ①training は eval より易しいので routing は易しい側に偏りうる ②1 本あたり ~34k トークンまでの文脈しか踏まない（10 位は 65k で切ると −31〜36 点と記録・長い文脈の routing は写らない）③K = 448 の下で刈った後の router なので、落とした 64 experts の統計は取れない（K > 448 の順位には使えない）。段 B で `deadline_brake` 以降のターン（思考なしの直答）は除く

### 事前登録（段 A）

| 指標 | 通過 | 落ちたら |
|---|---|---|
| 応答が 1 つ以上ある軌跡（`with_response`） | ≥ 50 | 起動と窓を見直す |
| 総トークン（各軌跡の prompt の最終長 ＋ 最後の応答の長さの和） | ≥ 1.2M（参考: 15 位 12.6M） | 段 B の前に読み直す |
| tok/s（`metrics.jsonl` の生成の累計・同時が 64 に近い区間） | 記録するだけ（10 位の 677 は 5.37h 平均・文脈 131k の旧設定で比べられない） | — |
| 道具の呼び出しを含む軌跡の割合 | ≥ 80% | harness の動作を確認 |

## 実施前レビュー（pre-run-reviewer・11-05）

判定「修正後に投入」・🔴 3 → 全部処置: ①kill 直後の書きかけファイルで保存が落ちる → ファイル単位で読み飛ばし・tar を先に・各段を別の try に ②締切が起動込みで遅い node ほど窓が消える → ready の後に窓を置き直す ③序盤の無制限ターンが kill で丸ごと消える → 序盤にも clamp（harness の変更・上記）。🟡: 100 ターン以上の順序崩れ・`run()` の例外でも完走・関門の定義・metrics の保存を処置。差分は 3 か所に収まるので再レビューはせず、CPU テスト 5 件を追加・更新して通した。未確認のまま: 実際の起動時間・engine の SIGTERM 後の挙動・ターン長の分布

## 段 B（未実装・段 A の後）

- 段 A の軌跡を 1 本ずつ prefill だけ（`max_tokens` 1）で流す teacher-forced replay。engine の `RoutedExpertsCapturer` と同じ口（router の `set_capture_fn` / monolithic の `set_capture_fn`）で層ごとの top-k ID を記録。`--enable-return-routed-experts` は PP > 1 と併用不可なので API は使わない
- スコア: 使用量 ＋ 0.5 × 道具の呼び出しトークンの routing ＋ 0.25 × 道具の応答（15 位の式から gate × 出力ノルムの項を使用量に置換 = **近似**）。書式のヘッダの routing 90% を保護
- 確かめ: 行数がトークン数と一致（padding の混入検査）・10 位の 448 との重なり・held-out の routing 被覆とヘッダの被覆（15 位の表 A.1: 384 で 97.5%）

## 段 A2 ＋ B（`build_stats.py` → kernel `hiranorm/arc-agi2-exp163-stats-l4`）

**A2（traffic）**: public eval の rest88（ローカル 32 は含まない・テストで確認）を seed 163 で並べて順に流す。動かす本数は client の 32（engine は 64 のまま）・起動後の窓 3,600 s・`turn_clamp` の rate は固定 20 tok/s（当初案の 27 から変更: 窓 × 20 = ~68k で ≥ 65k に届き、kill で失う進行中のターンが減る）・SKIP は切る（`deadline_budget` に rate を渡さない）。**held-out = 並びの 3 本に 1 本**（`split.json`・統計の keep に使わず被覆を測る。当初案の「60 ＋ 28」を、流せた分から切る形に変更）

**関所（probe）**: A2 の前に replay のサーバを立て、段 A の短い 5 本で「起動・全 48 層の行数・位置のずれ（正の対照）・cached 0」を確かめる。落ちたら A2 も本番の replay も走らせない（~3.2h を守る）。入力の mount とトークン名もここで確かめる

**B（replay）**: A2 の後に同じ kernel で、段 A ＋ A2 の軌跡（最後の prompt ＋ 最後の応答）を 1 本ずつ prefill だけで流す（`max_tokens` 1）。drafter なし・eager（fork のガードは `VLLM_E2_ALLOW_BREAKABLE=1` で外す）・`MAX_SEQS` 1。prefix cache は引数を外しても既定で ON なので、`cache_salt` で軌跡を分け `cached_tokens` を記録する。順は文脈 ≥ 65k を先に・残りは shuffle。engine の router の capture 口に自前の書き出しを bind し、`(軌跡, 種類, 層, expert)` の回数を `route_counts.npz` に。種類 = 最初の prompt / 道具の呼び出し / そのヘッダ（先頭 16 トークン）/ 道具の応答 / その他。replay の上限 1,800 s（順は seed 163 で shuffle・届かなければその分は 0 回）

クォータ **~4.5h** の見込み（install ＋ probe ~1,300 s ＋ 再起動 ~400 s ＋ 3,600 s ＋ 再起動 ~400 s ＋ 1,800 s）。再起動の時間は未測定。遅い node の上限は ~3.5h wall（~7h）。**push は土曜 11-07 09:00 JST のクォータ復活の後**（11-05 の残りは 3h25m）

### 事前登録（A2 ＋ B）

| 指標 | 線 | 読み |
|---|---|---|
| A2: 応答のある軌跡 | ≥ 30 | 落ちたら起動と窓を読む |
| A2: 文脈 ≥ 65k の軌跡 | ≥ 5 | 落ちたら長い文脈は取れていない。keep の採用時に明記 |
| probe: 行数・正の対照（先頭の行の一致 ≥ 0.9・全 48 層）・cached 0 | 必須 | 落ちたら以降を走らせない |
| A2: 最後のターンが応答なしの軌跡（`last_turn_lost`） | 記録（≤ 全体の 25% を目安） | kill で長いターンの生成が消えている |
| A2: `forced`・`len(think) ≈ 予算` の本数 | 記録 | 段 C の感度で除いて比べる |
| A2: `num_preemptions_total` の増分 | 記録 | KV の較正の材料（同時 32 なので少ないはず） |
| A2: `gpu_used_mib` の最大・`free` の available の最小 | 記録 | K 448 の真の余白と host の RAM |
| B: `arc_route_dump: bound` がログに 2 行（PP0・PP1） | 必須 | 無ければ統計なし（traffic は残る） |
| B: 全 48 層で行数が合う軌跡（`checks` なし） | ≥ 90% | 落ちたら種類別は読まず総数だけ |
| B: 正の対照（`control` の最小） | ≥ 0.9 | 落ちたら位置がずれている。種類別を読まない |
| B: 記録できたトークン（行数から数える） | ≥ 1.5M | 落ちたら段 C の前に読み直す |
| B: 文脈 ≥ 65k のうち replay できた本数 | 記録 | A2 の本数と比べる |

計器に写らないもの: gate の重みと出力ノルムは取らない（回数だけ = 15 位の式の近似）・training ＋ rest88 の routing で hidden の routing を代用・K 448 の router の下の順位（落とした 64 個は順位が付かない）・**刈った後の router の再配分**（gate は残りに配り直すので、448 の下の被覆はスコアを保証しない。**採否は段 C の本番の指標で決める**）。grep: `grep -rln "arc_route_dump\|route_counts" wiki/ experiments/exp1[0-5]*/README.md` は実行していない（新規の名前）・同種の統計の前例は exp163 だけ

### 実施前レビュー（段 A2 ＋ B・pre-run-reviewer・11-05）

判定「修正後に投入」・🔴 1 → 処置: `--enforce-eager` を fork のガードが拒否する（段 B が必ず全損）→ `serve_command` の後に opt-out の env。🟡 → 処置: A2 の前の probe（fail-fast）・prefix cache は ON のまま `cache_salt`・欠けた stage を写す全層の行数検査・集計の失敗時に生データを保存・範囲外 ID を数える・GPU の解放待ち・`free` の全列・mount の形（gz / 展開）・正の対照・`natural` のキーを外す。**差分が大きいので push の前にもう一度レビューを通す**。実機で未確認: eager の起動・capture の行数・prefill の速度（全部流すには ~1,780 tok/s・線の 1.5M には ~830 tok/s が要る）・再起動の時間・`/dev/shm` の残り

## 段 C（K = 384 の提出）

keep JSON を差し替え、空いたメモリ（算数で ~1.87 GB / GPU）に合わせて `KV_BYTES` と `MAX_SEQS` を較正してから提出。手順は [KV の較正](../../wiki/method/kv-calibration-merlin-qsa-host.md)。**drafter（`mtp.layers.0`）は 10 位の 448 のまま**にして本体だけ 1 因子で動かす案（`num_experts` を別に渡す小さな patch が要る）。

**宿題（[exp162 の即時監査](../exp162/README.md)・11-06）**: ①exp162 は段 C の 1 因子の対照ではない（K・順位の出所〔自前の近似式〕・`KV_BYTES`・`MAX_SEQS` が動く）→ まず K 384 を **KV・`MAX_SEQS` を 448 と同じ**で出す運用点の対照を置く。順位の出所の交絡は残る（自前 384 は 448 の部分集合で、448 に出所だけ変えた対照は作れない）②判定線と本数を段 C の前に事前登録する。1 対 1 の差の 95% 幅は ±6.6〜±11.1 で、4 対 5 本で ±3.1〜±5.3（SD を既知とした計算・固定 seed の反復なので下限寄り）。提出は人手なので本数はユーザーと決める

## 別枝（K > 448）

ユーザー「もっと多いバージョンも試してもいいかも。実験という意味で」。512 は統計なしで作れる（全 ID の keep か patch を外す）が、~2 GB / GPU 増で `KV_BYTES` の較正が要る。480 は 512 の下の統計が要る（段 A の軌跡では順位が付かない）。10 位の測定は 448 対 512 = 73.61 対 64.86（1 本目）。

## 結果（段 A・11-05）

一次データ: `runs/traffic_v1/`（`calib_tally.json`・`metrics.jsonl`・`trajectories.jsonl.gz`・`run_logs.tar.gz`・kernel のログ）

### 事前登録の判定

| 指標 | 線 | 実測 | 判定 |
|---|---|---|---|
| 応答が 1 つ以上ある軌跡 | ≥ 50 | 71（status 全部 ANSWERED・読めないファイル 0） | 通過 |
| 総トークン | ≥ 1.2M | **1,108,625** | **落ちた**（−8%） |
| 道具の呼び出しを含む割合 | ≥ 80% | `sources` が 68 / 71（`submit_answer` 経由でだけ付く）・出現パターンから道具の ID と推定したトークンが 71 / 71 | 通過（ID のデコードは未確認） |

### 起きたこと

- **起動**: `run()` から ready まで 668 s（kernel の起動からは t ≈ 1,010 s・最初の job は t = 1,047 s）。wall 2,885 s（クォータ ~1.6h）。restart なし・fallback なし
- **49 本の SKIP は `deadline_budget` の誤判定（確定）**: 8 本目の完了（t = 1,240）で rate = 5.16 tok/s（`queue.rate()` = 直近 32 本の中央値・分母に prefill 待ちを含む）。閾値 6.57 を下回り fits = 4,671 < 8,192 で残り 49 本が一度に消えた。rate が閾値を超えたのは 23 本目（t = 1,339）で、取り戻せない。**線に届かなかった原因はこれ**（同じ平均なら 77 本で線を超え、120 本で ~1.87M）。hidden 相当の残り時間なら閾値 ~0.44 tok/s で起きない = 窓を縮めた副作用
- **窓を ~1,200 s 残して終わった原因の半分は、私たちが入れた `queue.rate() or 8.0`（レビュー 🔴3 の処置）**: 全 71 本が rate の出る前に始まり 8.0 が固定された。`force` は (at − now) × 8 ≤ 8,192 で t = 2,806 に発動 → 残りの 3 本（d0054・d0003・d0002）が t = 2,810〜2,828 に `forced` ・未検証で終わった。~1,200 s は 8192 / 8 + 180 = 1,204 s の構造定数。turn 0 の思考も ~14,070 トークンで打ち切られた本が 4 本（`natural: true` のまま = 印が付かない）
- **文脈の裾は打ち切り**: 文脈 ≥ 50k は 5 本・最大 64k だが、**これはタスクの性質ではなく clamp の結果**。clamp に触れた 5 本で生成の 27.8%
- **中心は短い**: 生成の中央値 ~3.7k（clamp の 4 本を除いても ~3.5k）・文脈の中央値 ~11k・検証済み 67 / 71・正解 65 / 71（91.5%・training の solutions で採点・採否には使わない）。生成の ~50% を上位 10% の軌跡が占める（clamp 接触を含む）
- 総トークンのうち最初の prompt が 362,918（33%）
- per-job の生成 rate: 中央値 11.1・最大 27.1 tok/s

### engine の実測（K 448・同時 64）

| 項目 | 値 |
|---|---|
| 重み（`Model loading took`） | PP0 15.67 GiB・PP1 15.9 GiB |
| GPU の total / KV 予約 | 22.03 GiB / 3.63 GiB（3.9e9 B） |
| 固定の buffer | PP0 1.214 GB・**PP1 1.393 GB**（drafter の QSA で 7 層） |
| GPU blocks | 1,324 個 × 1.893 MB = 2.51 GB |
| host | 647 blocks・70.6 GB・worker あたり 5.30M トークン（**7 層の枚で決まる**） |
| **GPU KV cache size** | 5,300,224 トークン（196,608 で 26.96 倍）= host の値 |
| KV 使用率 | 同時に比例: 立ち上がり 40 本 33.6%・52 本 43.8%・64 本 54.0% = ~11 blocks / 本。下り全体の OLS: 6.1% ＋ 0.764% × 本数（~10 blocks / 本・0 本でも ~6% 残る）。≤ 64k の範囲では文脈にほぼ依らない |
| PP1 の余白 | prefill の山（t ≈ 1,140）で `OOM ... free 31〜36 MB` の警告が 2 事象 × 2 GPU（再試行で続行・以後の 28 分は再発なし）。`free` は caching allocator の予約を除いた値で、**真の余白の下限にすぎない**（未測定） |
| device buffer の hit | PP0 99.5 → 最低 80.8%・PP1 99.2 → ~87%（文脈が伸びる・同時が減る相と交絡）・host 読み 3〜17 MB / forward |
| drafter | 受理長 重み付き 2.82・中央値 2.76（2.54〜4.0） |

### tok/s と同時本数（`metrics.jsonl`・60 秒平均）

区間末の本数で 54〜62 本: 719〜795・43: 719・33: 616・25: 500・14: 367・7: 240。60 本以上の継続は ~100 秒だけで、prompt 負荷が小さい 10 秒ログでは 61〜64 本で 998〜1,121 tok/s。[解釈] 傾きは 7〜64 本で ~0.5〜0.6 乗だが、**40〜64 本では 0.32 ± 0.36 で 0 と区別できず**、> 64 本は外挿。同時 80 / 96 の倍率は未測定（文脈の伸びとも交絡）。10 位の 677 とは比べない

### 読み（SOFT）

- **統計の入力として足りるかは未測定**（長さと集中度しか見ていない）。代表性は段 B で測る: 軌跡を 2 分割して keep の順位の一致・「training 由来の keep」と「eval 込みの keep」の eval held-out の被覆。eval を同じ harness で流した対照は無く、「eval の代表にならない」は向きの推測
- 長い文脈の routing が欠けるのは事実だが、**原因の一部は私たちの clamp**。eval に替えるだけでは直らない（下の案）
- **同時本数の結論は保留**: 使用率を揃える前提で「96 は見送り」と書いたが、その前提は測っていない。blocks を増やさなければ増分は固定分だけ（80: +0.31 GB・96: +0.61 GB）で、外挿の使用率は 96 で ~79〜87%（≤ 64k の範囲）。preemption は `metrics.jsonl` が取っていない。懸念は host の上限（96 で平均 ~55k / 本）と RAM。**80 / 96 は短い kernel（K 384）で決める**

### 次の案（監査を受けて改訂・11-05 ユーザー「進めて良い」→ 下の段 A2 ＋ B に具体化）

| 変更 | 理由 |
|---|---|
| `queue.rate() or 8.0` の既定値を外す（実測の上限に寄せて 27） | 文脈の裾を打ち切らない |
| 窓 3,600 s ＋ 動かす本数を 32 に（engine は 64 のまま・client の `concurrency` だけ） | per-job ~19 tok/s × 3,600 s = ~68k で ≥ 65k を踏む。総量 ~2.1M（見積もり） |
| タスク = public eval の rest88 から 60（28 は held-out・**ローカル 32 は触らない** = ものさしを汚さない）。分割は事前登録 | hidden に近い難しさ |
| SKIP は切らなくてよい（60 本は rate が出る前に全部始まる・`minimum` を下げると `budget = fits` が効く） | 当初案の「SKIP を切る」は律速ではなかった |
| 事前登録の指標に「clamp に触れた本数」「forced 本数」「文脈 ≥ 65k の本数」「preemption」を足す。段 B は `natural` を信じず `len(think) ≈ 予算` で印を付け、感度を見る | 今回の計器が負けを写せなかった |

同じ kernel で段 B の replay（段 A ＋ 新しい軌跡）まで行う。クォータ ~3.2h の見込み（未実装）

## 即時監査（en-auditor・2026-11-05）

| 指摘 | 処置 |
|---|---|
| 致命的: 窓の余りの半分は自前の clamp（`or 8.0`）・「~1,200 s」は構造定数 | **受け入れ**（`forced` 3 本の時刻と `result` を一次データで確認）→ 本文を訂正 |
| 致命的: 「eval ＋ SKIP を切る」は律速を外していない | **受け入れ** → 次の案を改訂 |
| 重大: 「同時 96 は見送り」に測定の根拠なし | **受け入れ** → 保留に格下げ（handoff・results・method に反映） |
| 重大: `natural` は clamp の打ち切りを反映しない | **受け入れ** → 段 B の設計に追加 |
| 中: eval の分割がものさし（ローカル 32）を汚す | **受け入れ** → 事前登録に追加 |
| rate の「記録がない」は誤り（5.16 @ t = 1,240 を復元できる） | **受け入れ**（自分でも再計算）→ 本文を確定に |
| 同時の推移・受理長・hit の系列・OOM の回数と但し書き・`H` の算数 | **受け入れ** → 本文と method を訂正 |
| 「実効の情報は少ない」「eval の代表にならない」は根拠不足 | **受け入れ** → 段 B の測定に回す |
| 未確認（agent も確かめられず）: token ID の意味・turn 1 以降の clamp 接触・preemption・PP1 の真の余白・RAM・rank と PP の対応 | **保留** → 次の kernel の計器に入れる。下の「15 位 12.6M・表 A.1」は付録 PDF（`755321-appendix.pdf`）で私が確認済み |

