# exp087 — L4×4 で 27B のサーバ設定を詰める: prefix cache なし・CUDA graph の取り込み 64 まで・util 0.93〜0.95（KV の容量・1 本あたりの固定分・負荷での生死）【10-20 完了（wall 1.6h）: **本番の候補 = util 0.94 × prefix cache なし × graph 64**（KV は物理のブロックで +8.7%・本番と同じ素の起動の予測で **+7.1%**（即時監査で表示の +13.0% から訂正）・生成の速さは区別できない・負荷で生存）・0.95 は起動で OOM（compile cache の効いた起動で）・**固定分は prefix cache を切っても減らない**・MTP 3 は prefix cache なしでも遅い → exp088】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [AN031](../../wiki/analysis/AN031-2026-10-20-kv-bound-12h.md)（12h の ~10% が KV 律速・容量 +8% で模擬 +1.45 点・1 本あたりの固定分 9.4k）・[exp070](../exp070/README.md)（util 0.95 は CUDA graph の取り込みで OOM）・vLLM #43559（MTP ＋ prefix cache の併用で hybrid の Qwen3.6 の精度が落ちる・v0.28 でも未解決の報告 #53912・修正 PR #61845 が 10-15 に open）

## 背景と目的

- ユーザー（10-20）:「作ってよい。パラメーターはまだまだ詰めれる気がする。block-size はデフォルトの 16 か？ gpu-memory-utilization は 0.01 でも高く上げれるなら上げたい」・Gemini の要約（MTP ＋ prefix cache の不具合）の共有
- vLLM 0.30.0 のソース（`config/cache.py`・`platforms/interface.py`・`v1/worker/gpu_worker.py`）で確かめたこと:
  - **block size は 16 ではない**: hybrid（GDN ＋ attention）では attention の page を mamba の状態の page 以上にするため、本番は **attention block 1,600 トークン**（起動ログ）。`--block-size` は下限の合わせ（kernel の倍数）にしか効かない
  - prefix cache が有効だと mamba の cache mode は自動で **'align'**（区切りごとの状態も持つ）。切ると 'none'（1 本 1 状態）。本番の KV の固定分 9.4k / 本（AN031）の大半はこの状態の持ち方の公算
  - **CUDA graph のメモリは util の中から見積もりで引かれる**（0.92 → graph の見積もり 0.86 GiB を引いた「実効 0.8809」）。見積もりを切る環境変数は「util を +0.039 上げる」のと同じで、空きは増えない（exp070 の 0.95 の OOM と同じ側）。graph は既定で 120 トークンまで取り込むが（本番の起動ログ・実施前レビューで訂正）、本番の decode の 1 歩は 21 本 × (1 ＋ MTP 2) = 63 トークン → **取り込みを 64 までに絞れば graph の分が減り、その分 KV が増える**見込み
  - util の上限: 0.92 は通り 0.95 は OOM（exp070）→ 0.93 / 0.94 を測っていない
- **#43559（MTP ＋ prefix cache）**: Qwen3.6-27B / 35B-A3B（本番と同じ hybrid GDN）で、併用時だけ精度が落ちる（分類 ~20%・別の作業で ~50%・「上限まで考え続けて答えない」型）。v0.26 で一部の経路が直ったが v0.28 でも壊れるという報告が open。**本番は vLLM 0.30.0 ＋ MTP 2 ＋ prefix cache（align）で、該当の構成**。手元の記録（[scripts/mtp_pc_check.py](../../scripts/mtp_pc_check.py)）: Kaggle の commit（MTP ＋ PC）の「タスクの最初のキー」163 本は正解 57・Colab（PC のみ）の同じキーからの期待 57.4 で大きな損は見えない。prefix cache に当たりうる「同じタスクの 2 つ目以降のキー」は 12 本で 4 対 5.4（読めない）。本番で当たりうるのは 2 つ目以降のキー（キーの ~30%）・解析のやり直し・rescue → **prefix cache を切ると、この危険が消え、KV も空く**（ここでは速度と KV だけを測る）

## 設計（[build_exp087.py](build_exp087.py) → `notebooks/exp087_kv_sweep_l4.ipynb`・kernel `hiranorm/arc-agi2-exp087-kv-sweep-l4`・commit だけ・提出しない）

- 本番の部品は exp068 の notebook のセルをそのまま写す（exp070 と同じ作り）・計器は [exp070_main.py](../exp070/exp070_main.py) を写して import（stress・log_facts・health ほか）・本体 [exp087_main.py](exp087_main.py)
- **variant**（順に起動し直す・前の段が落ちたら上の段は飛ばす）: 本番の variant 0（FP8 KV・MTP 2・同時 21・窓 106,496）に
  1. `base`: 本番のまま（util 0.92・prefix cache あり）
  2. `nopc`: `--no-enable-prefix-caching`（本番の引数の後ろ = argparse の後勝ち）
  3. `nopc_mtp3`: ＋ MTP 3（同時 21 のまま）—— ユーザー（10-20）「MTP 3 が遅い理由も prefix cache がオンの時限定でないか」。exp036 で MTP 3 は同時 24 なら最速（393 tok/s）だが 1 本の固定分 ~7k（MTP なし ~1.7k）で KV が足りず、同時 17〜19 に下げて MTP 2・同時 21（418）に負けた → 固定分が prefix cache 由来なら、切れば MTP 3・同時 21 が最速になりうる
  4. `nopc_cg64`: ＋ `--compilation-config '{"max_cudagraph_capture_size": 64}'`（本番の起動ログの既定は 120 = 21 × 3 × 2 を丸めたもの。64 で落ちるのは 72〜120 の 7 本だけ = 効きは小さい見込み・実施前レビュー）
  5. `nopc_cg64_u93` → `_u94` → `_u95`: util 0.93 / 0.94 / 0.95（前の段が起動 ∧ 負荷で生存のときだけ）
  - （外した）`pc_cg64`: 時間内に回らない（実施前レビュー 🟡3）
- 各 variant で:
  - 起動ログの事実: KV のトークン・KV に回った GiB・attention block・mamba cache mode・graph の GiB・util の換算・OOM
  - **固定分 O**: eval の中くらいの長さの 21 キー（1 タスク 1 キー = prefix の共有で prefix cache ありの腕だけ KV が小さく出るのを避ける・本番のプロンプト = lbl ＋ 事実）を `/v1/completions` に `ignore_eos` で 4,000 トークンちょうど生成させ、7 本ずつ 30 秒ずらす。5 秒ごとの KV の使用率 × 容量を「a × Σ (プロンプト ＋ 生成済み) ＋ O × 走っている本数」に当てる（AN031 と同じ回帰・待ちのある時刻は除く）。21 本が走り・待ちが無く・prefill の動かない区間の生成 tok/s（前後半の差 = 雑音の目安・MTP の受理長も）
  - 起動ログから engine config の `enable_prefix_caching`・`max_cudagraph_capture_size`・`cudagraph_capture_sizes`・Model Runner の版・MTP の段数も拾う（prefix cache を切ると mamba の mode のログは出ないため）
  - **負荷**: exp070 の stress（最長の 21 キー・思考 3,072・同時 21・3 分）→ `/health`・OOM の文字列
- 締切: T0 ＋ 2.7h（1 variant ~18 分・残り 1,500 s 未満なら飛ばす）
- CPU テスト [test_exp087.py](test_exp087.py) **19 passed**（metadata・本番のセルの一致・variant の順と前提・graph の上限 ≥ 63・偽の系列で O 9,400 と a 1.0 が戻る・待ちのある時刻を除く・未定義の名前 0・本番の start_server が env を渡す）
- **費用**: 1 variant ~18 分（起動 ~7.5 分・固定分 ~5 分・負荷 ~5 分）× 7 ＋ install → **wall ~2.2〜2.7h・GPU クォータ ~4.4〜5.4h**（L4×4 は 2 倍）

## 事前登録（2026-10-20・push の前）

> 既存記録の grep（`grep -rln -i "prefix.cach\|cudagraph\|capture.size\|mamba cache\|block size\|gpu-memory-utilization" wiki/ experiments/*/README.md <memory>/`）: exp070（util 0.95 の OOM）・AN031・ideas（vLLM の起動設定・rescue の prefill）・exp051 の即時監査（prefix hit は上がらない）。prefix cache を切った記録・graph の大きさを変えた記録は無い

- **variant ごとの使える容量** U = (KV のトークン − 21 × O) / a（21 本の固定分を引き、長さに比例する費用 a で割った、文脈に使える量・実施前レビュー 🟡4）。base との比 U / U_base。a と O を並べて報告
- **本番の候補にする条件**（variant ごと）: 起動 ∧ 負荷の後も生存 ∧ OOM なし ∧ 固定分の測定と負荷で error 0 ∧ **生成 tok/s ≥ 0.97 × base**（prefix cache を切って速さが落ちないか・base の前後半の差が 3% を超えるなら、この線は雑音の内として読まない）∧ **U / U_base ≥ 1.04**。通った中で U が最大のものを候補にする
- 候補の効き: AN031 の模擬（`simulate_kv.py`）の容量と固定分を差し替えて 12h の点の差を出す（CPU）。**提出に入れるのは、その設定で回した本番の commit（関門つき）を通した版だけ**
- **読み**: nopc で O が大きく減る（≤ 5k）→ AN031 の「固定分は align の状態」が支持される。O が変わらない → 固定分は別（page の端数・MTP の層）で、prefix cache を切る得は KV の側には無い（#43559 の危険を消す得だけが残る）。cg64 で KV が増えない → graph の見積もりは取り込みの大きさに依らない
- **この計器に負けうる経路は写るか**: 起動・数分の負荷での OOM・速度の低下は写る。**写らないもの**: ①12h の後半・1 本 ~10 万トークンの長い文脈での OOM（負荷は 1 本 ≲ 4 万）②prefix cache を切った損（2 つ目以降のキーと rescue の再 prefill）は時間の上で小さいと見込むが、ここでは測らない ③#43559 の精度の損そのもの（ここは速度と KV だけ）④hidden の最長のプロンプト → 候補を本番に入れる commit で KV のピーク・preemption・解析率を見る

## 実施前レビュー

`pre-run-reviewer`（10-20）: 判定「投入可」・🔴 0 / 🟡 6 / 🟢 3 → 全部処置。🟡1 固定分の 21 キーに同じタスクの 2 キーが 4 組（prefix の共有で prefix cache ありの腕だけ O が低く出る）→ 1 タスク 1 キー／🟡2 例外で variant の記録が消える・途中の save に入らない → 先に recs に入れて埋める／🟡3 pc_cg64 は時間内に回らない → 外して MTP 3 の腕（ユーザー）に替え、締切 2.7h・余白 1,500 s／🟡4 U が a を無視 → (KV − 21·O)/a／🟡5 生成 tok/s の関門の分解能 → 区間を延ばし（4,000 トークン・30 s ずらし）・待ちと prefill の時刻を除き・前後半の差と受理長を記録／🟡6 prefix cache なしで mamba の mode はログに出ない → engine config の行から拾う／🟢 kv_tokens が無ければ O を出さない・graph の GiB を出た順で・push は code_file の名前で。記載の訂正: graph の既定の上限は 512 ではなく 120（本番の起動ログ）。確かめられなかった点（GPU 上の起動・O と a の実際の動き・波の時間割・run 間の揺れ）は run に任せる

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp087-kv-sweep-l4` v1（COMPLETE・wall 1.6h・クォータ ~3.2h・`runs/v1/`） | 上の 7 variant | 10-20 ユーザー確認済み（「まずはそれ試していいよ」）→ 15:42 UTC push（version 1・RUNNING）→ 回収は `kaggle kernels output hiranorm/arc-agi2-exp087-kv-sweep-l4 -p experiments/exp087/runs/v1` |

## 結果

一次データ: `runs/v1/exp087.json`（variant ごとの起動ログの事実・固定分の回帰・生成 tok/s・負荷）・`vllm_0_{1..7}.log`・kernel log。7 variant を順に（wall 1.6h）

| variant | 起動 | KV のトークン（base 比） | KV の GiB / 枚 | graph の GiB | 固定分 O（a） | O（a = 1） | 生成 tok/s（21 本・前後半） | 受理長 | 負荷 |
|---|---|---|---|---|---|---|---|---|---|
| base（本番） | 450 s | 1,194,372（1.000） | 11.50 | 0.86 / 0.09 | 6,433（1.31） | 10,272 | **505.0**（496 / 514） | 2.75 | 生存 |
| nopc | 340 s | 1,241,519（**1.039**） | 11.50 | 0.86 / 0.09 | 6,239（1.39） | 11,124 | 518.8（517 / 521） | 2.78 | 生存 |
| nopc_mtp3 | 350 s | 1,188,980（0.995） | 11.44 | 0.92 / 0.09 | 10,732（1.30） | 14,412 | **468.4**（487 / 448） | 3.46 | 生存 |
| nopc_cg64 | 330 s | 1,283,557（1.075） | 11.88 | **0.48** / 0.09 | 5,756（1.44） | 11,230 | 511.7（513 / 511） | 2.76 | 生存 |
| nopc_cg64_u93 | 140 s | 1,325,594（1.110） | 12.27 | 0.48 / 0.09 | 6,401（1.39） | 11,159 | 503.7（500 / 508） | 2.75 | 生存 |
| **nopc_cg64_u94** | 140 s | **1,349,416（1.130）** | 12.49 | 0.48 / 0.09 | 6,537（1.37） | 11,153 | **504.9**（499 / 513） | 2.76 | **生存** |
| nopc_cg64_u95 | **OOM**（graph の取り込みで「free 17.9 MB」） | （1,373,237 を確保した後） | 12.71 | — | — | — | — | — | — |

- 起動ログの確認: 全 variant で attention block 1,600・V2 の model runner・prefix cache は nopc 系で False（mamba の mode のログは出ない）・graph の上限は base 120 → cg64 で 64（取り込みの見積もり 0.86 → 0.48 GiB）・MTP 3 は上限 168
- **負荷**: 最長の 21 キーは 300 s の間に終わらず全部見捨て（ok 0・transport / http400 / 例外 0）だが、21 本が走り KV 0.48〜0.59 まで上がった状態で全 variant 生存・OOM なし（prefill の山は通った・終わるまでは見ていない）

**事前登録の判定**: 使える容量 U = (KV − 21·O) / a の base 比は nopc_cg64_u94 で **1.09**（a = 1 で 1.14）・u93 で 1.06（1.12）・生成 tok/s は 504.9 対 505.0（base の前後半の差 3.6% = 0.97 の線は雑音の内 → 「遅くならない」まで）→ **候補 = nopc_cg64_u94**（U が最大。生成の条件は事前登録の規定では base の前後半の差 3.5% で「読まない」= 判定不能・点推定は同じ）。模擬（`simulate_kv.run()` を同じ 12 × 3 で回し直し・即時監査）: 素の起動の予測 ×1.071 で **+1.32 ± 0.29 点**・×1.087 で +1.41（~~×1.13 で +1.6~~ は表示の換算込みの内挿で誤り）

**読み**:
- **util は 0.94 まで上がる**（0.95 は起動時の graph の取り込みで空きが 17.9 MB）。graph を 64 に絞ると見積もりが 0.86 → 0.48 GiB で、その分 KV が **+3.4%**（物理 915 / 885 ブロック）。**ただし u93〜u95 の 3 本だけ torch.compile の cache が効いた起動**（`Directly load AOT compilation`）で、活性化の見積もりが 0.78 → 0.61 GiB に下がった分（0.17 GiB）が KV に乗っている（即時監査）。本番の rerun は素の起動 → **u94 の予測は 12.32 GiB = 物理 +7.1%**（表示で ~1.113 倍）。0.95 の OOM も cache の効いた起動での値で、素の起動の上限とは言えない（逆に余白は本番側が 0.17 GiB 大きい）
- ~~prefix cache を切ると KV の容量が +3.9%~~ **（即時監査で訂正）物理の KV は 885 ブロックで同じ**（KV の GiB 11.50 も同じ・同じ負荷での使用ブロックも同じ）。表示のトークン数だけが `kv cache group sizes` の変化（[1600×4] → [106496×3, 1600]）で 1 ブロックあたり 1,349.6 → 1,402.8 トークンに換算し直された。**速さは区別できない**（+2.7%・雑音の内）・vLLM #43559 の経路が消える = 切る得はこれだけ
- **1 本あたりの固定分は prefix cache を切っても減らない**（物理の使用ブロックが base と nopc で同じ = 回帰より強い根拠）→ AN031 の「'align' だから」は**外れ**。ただし固定分そのものは GDN の状態: 使用ブロックから attention の page を引くと 1 本あたり **MTP 2 で 8.5 page・MTP 3 で 11.7 page** ≈ mamba の group 3 つ × (1 ＋ 投機の段数) = 9 / 12（即時監査の数え直し・機序はソース未確認）。回帰の a = 1.3〜1.4 は本数の点が少ない共線による当てはめの偏り
- **MTP 3 は prefix cache なしでも遅い**（nopc 比で 468 対 519 = −9.7%・base 比 −7%・前後半で 487 → 448 と揺れる腕・受理長 3.46 対 2.78）・固定分も増える → ユーザーの問い「MTP 3 が遅いのは prefix cache がオンのときだけでは」→ **違う**（SOFT・同時 21・この負荷）
- 回帰の a が 1.3〜1.4（AN031 の commit の当てはめは 1.003）: この負荷（ignore_eos・生のテキスト・決まった長さ）と本番の違い。variant の比較は同じ負荷の上なので読めるが、O と a の絶対値は本番に写さない

## 即時監査（agent・2026-10-20）

`en-auditor`: 残る = 「u94 × prefix cache なし × graph 64 は起動・短い負荷で生存・遅くならない」「固定分は prefix cache で減らない」「MTP 3 は同時 21 で遅い」。容量の数字は格下げ。

| 指摘 | 処置 |
|---|---|
| prefix cache なしの「KV +3.9%」は表示の換算（group の block size の変化）で、物理のブロックは 885 で同じ | 受け入れ → 訂正（AN031・handoff・results・exp088 にも） |
| 見出しの +13.0% は物理で +8.7%・u93〜u95 は compile cache の効いた起動（活性化 0.61 対 0.78 GiB）→ 本番の素の起動で u94 は予測 +7.1% | 受け入れ → 訂正。exp088 の関門 2 を表示のトークンから「KV の GiB ≥ 12.0」に改める（push の前） |
| 0.95 の OOM も cache の効いた起動での値 | 受け入れ → 書いた（素の起動で u94 / u95 を試す追試は ideas へ・保留） |
| 模擬の +1.6 は内挿で、回し直すと ×1.071 で +1.32 ± 0.29 | 受け入れ → 訂正 |
| 固定分は GDN の状態（MTP 2 で 8.5 page・MTP 3 で 11.7 page ≈ 3 × (1 ＋ 段数)）・a の偏りは共線 | 受け入れ → 書いた（ソースでの確認は保留） |
| 生成の条件は事前登録の規定で「読まない」 | 受け入れ → 判定不能と書いた |
| MTP 3 の −7% は base 比・nopc 比は −9.7% | 受け入れ → 両方書いた |
| graph の +3.5% は +3.4% | 受け入れ → 訂正 |
