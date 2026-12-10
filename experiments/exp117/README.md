# exp117 — exp068 ＋ vLLM の重みの先読みを明示（`--safetensors-load-strategy prefetch`）（本番の kernel・L4×4・短い commit → Submit）【10-22 生成（CPU テスト 10 passed）・事前登録 → 10-22 夜 push（ユーザー了承）→ commit v1 は起動の待ちが 478 s に縮んで失敗（私の設定ミス・commit だけの問題）・**NFS でも読み込みが ~100 倍遅い**と分かった → v2 = ＋ 起動の待ちの上限 2,400 → 5,400 s（ユーザー選択）→ push・10-23 の枠で Submit】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [discussion §8](../../wiki/research/competition/discussion.md)（751344: `/kaggle/input` が NFS → GCSFUSE・重みの読み込みが遅く 0.00 や 5〜10% 低い点）・[exp068](../exp068/README.md)（LB 41.39 / 41.67）・[exp103](../exp103/README.md)（LB 36.53・派生 4 本が全部下）
> 方向: ユーザー（10-22）「スコアが 0 になるエラーが出ているらしい・probabilistic が下がったのか何かの影響か分からない・ますます明日は exp068 を出したほうがいいか」→ 選択肢（exp068 ＋ 先読みの強制 / exp068 をそのまま）→ **「exp068 ＋ 先読みの強制」**（見送った案は ideas）
> 既存記録の grep（`grep -rln "safetensors-load-strategy\|GCSFUSE\|FUSE\|prefetch" wiki/ experiments/*/README.md <memory>/`）: discussion §8（今日）・exp100 / exp103 の probabilistic（draft の方式で、ここの prefetch とは別物）だけ

## 仮説

hidden の rerun が GCSFUSE の上なら、vLLM 0.30 は重みを先読みせず（自動の先読みは nfs / nfs4 / lustre だけ・`weight_utils.safetensors_weights_iterator`）、mmap の遅い読みで起動が延びる → 12h が削られる・最悪は起動の締切（variant ごとに最大 2,400 s）を全部割って fallback。`prefetch` を明示すると、私たちが commit で検証した NFS の読み方（先読み・8 スレッド・16 MB・読み込み 32〜36 s）と同じになる。**NFS の上では自動の先読みと同じ経路**なので、exp068 からの行動の差は「FUSE のときだけ」

## 設計（`build_prefetch.py` → `notebooks/exp117_prefetch_l4.ipynb`・kernel `hiranorm/arc-agi2-exp117-prefetch-l4`）

- 提出した exp068 の notebook（ディスクの版）を読み、CFG の 2 か所だけ替える（exp103 / exp111 と同じ作り）:
  1. server_variants の 4 本すべての extra の末尾に `--safetensors-load-strategy prefetch`
  2. commit の締切を短く: stop_new_h 0.8 → 0.35・abandon_h 1.5 → 0.6（commit の中だけ・クォータの節約。rerun の締切は exp068 と同じ）
- プロンプト・サンプリング（greedy の MTP 2）・思考の上限・rescue・fill・並び・rerun の締切・metadata（docker の pin・wheelhouse・L4）は exp068 と同じ
- CPU テスト [test_exp117.py](test_exp117.py) 10 passed: variant の差は末尾の 2 語だけ・MTP 2 は先頭のまま・commit だけ短い・ほかの CFG は同じ・違うセルは markdown と CFG の 1 行だけ・起動のコマンドが extra を末尾に足す形・compile・1 MB 未満・metadata
- 実施前レビュー: 対象外（CFG の設定値だけ・コードは exp068 のまま）
- 費用: commit ~40 分（起動 ~8 分 ＋ 新規の停止 0.35h ＋ 見捨て 0.6h）= クォータ ~1.3h（10-22 夜の残り ~2.2h・土曜 10-24 09:00 JST に戻る）

## 事前登録（2026-10-22・回す前）

**commit の関門**（通れば 10-23 09:00 JST の枠で Submit・ユーザーが人手で）:
1. vLLM のログに `prefetch` の行（`Prefetching checkpoint files into page cache started` / `finished`）があり、variant 0（MTP 2）で起動する
2. 起動が完走して submission.json を書く・例外 0
- 記録（判定にしない）: ログの `Filesystem type for checkpoints:` の値（**NFS か FUSE か** = 今の save run の環境）・`Loading weights took`・`Prefetching ... finished in`・起動の秒数（exp068 の commit 450 s）

**LB の読み**（基準 = exp068 の 2 本の平均 41.53）:
- **≥ 39** → exp068 の水準は戻る = 派生 4 本の低さの一部は環境（読み込み）の公算・以後の kernel は全部 prefetch を付ける
- **≤ 36** → 環境の読み込みだけでは説明できない（または FUSE の遅さが重みの読み込みの外 = wheelhouse の install・コンパイルの cache にもある）・派生 4 本の個々の害の疑いは残る
- 間は言わない（提出 1 本の std 2.3〜2.8）
- **どちらでも以後の kernel（exp110 の Spark・exp111 の上限 53k）にこのフラグを足す**（NFS では同じ経路・FUSE では得しかない = 害の経路が無い）

**この計器に負けうる経路は写るか**: 写る —— 先読みで RAM が足りない（28.75 GiB 対 空き 146 GiB = 写らない大きさだが、落ちれば起動の関門で見える）・フラグを vLLM が受けない（起動の関門）。**写らない**: hidden の rerun の FS（commit と rerun で違う可能性）・FUSE の遅さが重みの外（install・cache）にあるか・時間帯で変わる FUSE の速さ

## 派生 4 本の低さとの照合（10-22 夜・ユーザーの問い「exp088 / exp082 は起動のログでは何とも言えない？」）

- **commit のログでは言えない**: 5 本の commit はどれも提出の前の save run で NFS（読み込み 32〜36 s）。hidden の rerun はログが一切出ない（kaggle-submission の規則）。台帳の API にも採点の時刻は無い（ref・date・status・score だけ）
- **提出日の並びは FUSE の筋と合う**（SOFT・状況証拠）: 10-17 exp068 41.39・10-18 exp071 39.03・10-19 exp068 41.67 → **10-20 exp088 32.36・10-21 exp082 34.03・10-22 exp103 36.53**（10-20 以降の 3 本が全部低い）。Discussion の 0.00 の報告も 10-21 から
- **大きさも 1 つの機序と合う**（推測）: rerun で variant 0（MTP 2）の起動が 2,400 s の締切を割ると、kernel は variant 1（MTP なし）に移って読み直す → 速さ ×0.714 ＋ 読み直しの時間。exp113 の効果量のモデルで MTP なしは **−8.3 点**・3 本の差は −9.2 / −7.5 / −5.0。未確認（rerun のログが無い）
- exp117 の LB が ≥ 39 ならこの筋を支える。commit の FS の行が FUSE で読み込みが長いことも、支える材料になる（rerun と同じ FS とは限らない）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `arc-agi2-exp117-prefetch-l4` v1 commit → `runs/commit_v1/` | exp068 ＋ prefetch・短い commit | v1: COMPLETE だが関門 1 不通過（下）・submission.json は fallback |
| kaggle 同 v2 commit | v1 ＋ 起動の待ちの上限 5,400 s | 10-22 夜 push（version 2・RUNNING）・commit は v1 と同じ短い設定なので起動の待ちは ~478 s のまま = 起動の確認は期待しない（COMPLETE になれば Submit できる） |
| **Submit** | v2（10-23 09:53 JST・ユーザー） | 台帳 57543620・**LB 37.64** |
| **Submit 2 本目** | v2 そのもの（10-24 10:35 JST・ユーザー・ホストの修正の後の環境の検算） | 台帳 57578412・採点待ち（読みは下の「2 本目の事前登録」） |

## commit v1 の結果（10-22 夜・`runs/commit_v1/`）

- **関門 1 不通過 = 私の設定ミス**: 起動の待ちは `min(2400, 締切 − 経過 − 余白 600)` で、commit の締切を 0.6h に縮めたため **478 s** しか無かった（install 181 s の後）。variant 0 は読み込みの途中（34 / 66 shard）で時間切れ → 止められ、残り時間で variant 1 も起動せず fallback（0 答え）。rerun の締切（11.15h）では待ちは 2,400 s のまま = rerun の挙動には効かない設定だった
- **フラグは効いていた**: vLLM の引数に `safetensors_load_strategy': 'prefetch'`・4 rank とも `Prefetching checkpoint files into page cache started`（8 スレッド・16 MB）
- **FS は NFS**（`Filesystem type for checkpoints: NFS`・この save run は FUSE ではなかった）。**ただし読み込みが ~100 倍遅い**: 1 shard 目 100 s・2 shard 目 69 s・34 / 66 shard に 5 分 27 秒（後半は 10〜22 s / shard に落ちた）。exp068 の commit（10-17）は 66 shard を 0.6 s（先読みの後のページキャッシュから・Loading weights 36 s）→ **遅いのは FUSE だけでなく、今のストレージ全体**（Discussion の「NFS 自体も遅くなった」と合う）
- 含意: この速さだと読み込みに ~20 分 ＋ コンパイル・graph ~5 分 = ~1,500 s で、rerun の起動の待ち 2,400 s に近い。超えれば kernel は MTP 2 の variant 0 を捨てて MTP なしの variant 1 で読み直す（派生 4 本の −5〜−9 点の推測の経路と同じ）→ **v2 で上限を 5,400 s に**（2,400 s 未満で起動するなら exp068 と同じ動き・超えたときだけ MTP を保つ）
- 教訓（guardrails に転記）: commit の締切を縮めると、起動の待ちも `min(…, 締切 − …)` で一緒に縮む

## v2（10-22 夜・ユーザー「v2: 先読み ＋ 起動の待ちを延ばす」）

- 差: rerun が使う cfg 版の `start_server` の 1 行（`min(2400, …)` → `min(5400, …)`）だけ。CPU テスト 12 passed（違うセルは markdown・CFG・start_server の 3 つ・start_server の違う行は 1 行・古い形の start_server は触らない）
- 見送った案: exp117 v1 をそのまま・exp068 をそのまま（ideas）
- **検証の限界**: v2 の commit も短い締切なので、起動まで確かめられない（コードの差は定数 1 つ・フラグは v1 の commit で受け付けを確認済み）。読みは事前登録の LB の線のまま

## LB（10-23 夜）

- **37.64**（基準 exp068 の 2 本の平均 41.53 と −3.89）→ **事前登録の間（36 < LB < 39）= 読まない**（単発・2 本の差の SD ~3.5 の ~1.1σ）。判定は台帳の verdict
- 並び: 10-20 以降の 4 本（exp088 32.36・exp082 34.03・exp103 36.53・exp117 37.64・平均 35.1）が全部 exp068 の 2 本より下。exp117 は NFS では exp068 と同じ経路（FUSE でも先読みが入るだけ）= **4 本目は「派生の害」を持たない exp068 の再測に近い** → 低さの一部は派生の害ではなく、今の環境での exp068 の水準か、41.5 の上振れ（2 本とも上振れの可能性）と読む方が筋が通る（推測・分けられない）
- 処置（事前登録どおり）: 以後の kernel（exp110・exp111）に prefetch と起動の待ち 5,400 s を入れる。exp103 ＋ 直しの出し直しの条件（≥ 39）は満たさない
- 後続の Δ の基準: exp068 の 41.53 を基準のまま使うと、環境が下がっていれば派生を過小評価する。**exp068 系の 3 本（41.39・41.67・37.64）の平均 40.23** を併記して読む（中の 1 本は直しが入っているので厳密な同条件ではない）

## 2 本目の事前登録（2026-10-24・出す前）: 同じ v2 の再提出 = ホストの修正の後の環境の検算

- きっかけ: ホストの回答（discussion/751344 #3543186・10-23 01:35 UTC「一部の region で dataset の cache が不安定だった・直して安定したと思う」・[discussion §8](../../wiki/research/competition/discussion.md)）。1 本目（10-23 00:53 UTC の提出）は修正の ~40 分前で、重みを読む起動の頭は不安定の期間に入っていた公算（hidden のログが無いので未確認）。ユーザーの決定（10-24・見送った案は ideas の 10-24）
- 出す物: kernel `hiranorm/arc-agi2-exp117-prefetch-l4` の **version 2 そのもの**（push しない・ユーザーが 10-24 09:00 JST 以降に Submit）
- **読み**（基準 = exp068 の 2 本の平均 41.53・1 本目の線と同じ）:
  - **≥ 39** → 修正の後は exp068 の水準に戻る = 低かった 4 本（exp088 32.36・exp082 34.03・exp103 36.53・exp117 37.64）は環境の公算が高い → 4 本の「害を疑う」を「未測定」に下げ、後続の基準は 41.53 のまま（exp068 系の平均に今回の値を足して併記）。派生のどれを出し直すかは、残りの枠で別に決める
  - **≤ 36** → 修正の後も戻らない = 環境がまだ悪い、または 41.5 自体が上振れ → 基準を exp068 系の全部の平均に替える・派生の害の疑いは残す
  - **間（36〜39）** → 読まない。exp068 そのものを 1 本足して 3 本で読むかを決め直す（ideas の再開条件）
- この計器に負けうる経路は写るか: 写る（環境が戻らなければ低く出る）。**写らない**: その日の region と FS（hidden のログなし）・時間帯の混み具合・exp068 の 41.5 が 2 本とも上振れだったか（1 本では分けられない）
- 既存記録の grep（`grep -rln "exp117.\{0,20\}再提出\|環境の検算" wiki/ experiments/exp117/README.md <memory>/`）: ideas の 10-24 の行だけ = 同じ版の再提出で環境を測るのは初めて
