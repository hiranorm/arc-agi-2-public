# exp062 — L4×4 の直答の生成速度: vLLM 0.30.0（本番）対 0.31.0（MTP 2・同時 21・Kaggle commit 専用・Submit しない）【10-15 設計・実装（exp060 のリグの写し ＋ 腕ごとの venv・0.31.0 は自前の wheelhouse から・`build_bench.py`・CPU テスト 17 passed）・事前登録 → 実施前レビュー「投入可」→ 🟡 3・🟢 4 を直した（テスト 21 passed）→ ユーザー「push して」→ internet ON の push が 400 → 0.31.0 の wheelhouse の private dataset を作って offline に（テスト 22 passed）→ **結果: R 1.0044（揺れの帯 1.37%）→ 0.30.0 のまま（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp060](../exp060/README.md)（同じリグ・M2 420.6 / M2b 417.7 = 揺れ 0.7%）· [exp036](../exp036/README.md)（L4 の速度ベンチ・MTP 2・同時 21）· [serving-versions-2026-10](../../wiki/research/external/serving-versions-2026-10.md)（0.31.0 のリリースノートで当たりうる項目）

## 背景と目的

- ユーザー（10-15）:「Kaggle GPU で高速化の検討を進められないか？ 気になっているのは、vLLM の新しいバージョンでさらなる高速化アップデートが入っていないか」→ 調査（0.30.0 の次は 0.31.0（10-05）だけ・sm89 / dense GDN の速度の項目は無い・当たりうるのは FlashInfer 0.7.0.post1 とスケジューラ（KV を持つ要求の優先）・見込みは数 %）→ 提案（版だけを変えた L4×4 の比較）→「進めて」
- 速度は被覆（12h で回れるタスクの割合）に直結する（exp036 の背景）。版を上げるだけなら学習も検証も要らず、効けば本番の全提出に乗る

## 設計（[build_bench.py](build_bench.py)・[speed_bench_main.py](speed_bench_main.py) = exp060 の写し ＋ ①腕ごとの venv ②0.31.0 の install ③drafter の処理を外した ④2 本の平均どうしの R）

- 負荷・窓・数え方・サーバの引数は **exp060 の M2 と同じ**（trace_pack_v1・pack sha **b4552a2735c3**・同時 21・TP4・gpu 0.92・窓 90,112・FP8 KV・prefix caching・`--reasoning-parser qwen3`・思考の予算付き・MTP 2・prefill の後 60 秒おいて 5 分の窓）。**違うのは vLLM の版（venv）と、その版が pin する依存一式だけ**（実施前レビューが uv で解決: flashinfer 0.6.18.post1 → 0.7.0.post1・新しく humming-kernels / tilelang / cutlass-dsl 4.7.1 / pip 版 nvcc 13.4.92・torch 2.13.0 / triton 3.7.1 / nccl 2.29.7 は同じ・transformers 5.17.0 → R は「0.31.0 と依存一式」の効果 = 本番に入れるものと同じ）:

| 腕 | venv | 版 | 意図 |
|---|---|---|---|
| **M2** | `/tmp/vllm_venv` | 0.30.0（wheelhouse `aihelpme/kcc-vllm0300-wheelhouse` = 本番） | 対照 |
| **N2** | `/tmp/vllm31_venv` | 0.31.0（自前の wheelhouse `hiranorm/vllm031-cp312-wheelhouse`・依存は vLLM の pin = torch 2.13.0・flashinfer-python 0.7.0.post1・transformers 5.17.0） | 処理 |
| **N2b** | 同上 | 同上 | N2 の繰り返し |
| **M2b** | `/tmp/vllm_venv` | 0.30.0 | M2 の繰り返し（**ABBA の並び**で、時間の線形の変化を打ち消す） |

- 0.31.0 は **自前の wheelhouse の private dataset `hiranorm/vllm031-cp312-wheelhouse`** から offline で入れる（10-15 作成: `uv pip compile`（vllm==0.31.0・Python 3.12・x86_64-manylinux_2_35）で解決した 199 本・3.7 GB を `pip download --no-deps --only-binary` で集め、`requirements.lock` を同梱 → kernel は `--no-index --find-links <dir> -r requirements.lock`）。**当初の「internet ON の kernel で PyPI から」は push が 400**（`Internet cannot be enabled for this competition with the current accelerator` —— commit 専用でもこのコンペの L4 では internet を有効にできない）。本番に入れるときも同じ dataset を使える。0.31.0 が入らなければ 0.30 の 2 腕だけ測って止まらない
- 0.31.0 との互換（ソースとリリースノートで確かめた）: `thinking_token_budget` は completions の要求に残る（`entrypoints/openai/completion/protocol.py`）・破壊的変更（`--enable-mamba-fine-grained-prefix-cache` の改名・`quantization="fp8"` → `fp8_per_tensor`）は本番の引数に無い。起動しなければ本番と同じ予備（`--attention-backend TRITON_ATTN`）
- トークンの数え方: 両版とも 0.30 の venv の transformers で数える（同じ tokenizer）
- 所要: 4 腕 × ~23 分（exp060 の M2 / M2b の実測）＋ install 2 回 ~0.2h ≈ **1.8h（MAX 3.0h）→ L4×4 のクォータ ~3.6h（上限まで使えば 6h）**。0.31 の install は 1,200 s で打ち切る。同じ版の 2 本目は 1 本目が起動できた予備から（1 本目が全部落ちたら 2 本目は飛ばす）。commit 専用（誤って Submit されても形式の正しい提出を書く）
- テスト（10-15 の offline への変更後 22 passed）: [test_exp062.py](test_exp062.py)（腕の構成・venv ごとのサーバの引数が版以外同じ・ABBA の順・0.31 が入らないときの分岐・予備の持ち越しと 1 本目が落ちたときの飛ばし・pooled R と complete・notebook < 1 MB・metadata・pack の sha・compile）→ 21 passed（exp060 の 19 も通る）

## 事前登録（2026-10-15・回す前）

> 既存記録の grep（`grep -rln -iE "0\.31|vllm の版|版を上げ" wiki/ experiments/*/README.md <memory>/`）: 研究ノート serving-versions-2026-10（今日）だけが版の比較の話。他の当たりは無関係の数字（0.31 の比率など）。**vLLM の版を変えて速度を測った記録は無い**

- **主の指標**: **R = (N2 ＋ N2b) ÷ (M2 ＋ M2b)**（同じ kernel・同じ負荷の tok/s）。揺れの帯 = max(|M2b ÷ M2 − 1|, |N2b ÷ N2 − 1|)（exp060 の M2 / M2b は 0.7%）
- **0.31.0 を採る条件**（全部）:
  1. **R ≥ 1.03** かつ R − 1 > 2 × 揺れの帯（R は両版 2 本ずつそろったとき = `ratio_pooled.complete`。そろわなければ判定しない）
  2. 実効の 1 要求の KV（N の 2 本の平均）≥ M の 2 本の平均 − 2k（exp060 の judge と同じ数え方: 実効 = (KV の容量 − 1 要求の固定のかかり × 同時) ÷ 同時）
  3. 窓のエラーで落ちたスロット 0・最初のトークンが来ないスロット 0（N の 2 本とも）
  4. N の 2 本とも予備 0（既定の backend）で起動
- **読み**:
  - 採る → 0.31.0 の cp312 wheelhouse を private dataset に（freeze から・ユーザーに諮る）→ 提出 kernel（lbl ＋ rescue）を 0.31.0 で commit（本番の 12h の流れでの速度・当たり・preempt・思考の予算で上限に当たった試行の解析率）→ 通れば Submit
  - R ≤ 0.97 かつ 1 − R > 2 × 揺れの帯 → 0.31.0 は遅い → 0.30.0 のまま（SOFT・この構成）
  - それ以外（差が 3% 未満・または揺れに埋もれる）→ 0.30.0 のまま（SOFT・版の更新の危険に見合わない）。再開条件: sm89 / GDN / MTP の速度の項目を含む次の版
- **副（判定に使わない）**: prefill の秒数（21 本）・受理長と位置ごとの受理率・KV の容量・1 要求の固定のかかり・cudagraph の mode（0.30 は PIECEWISE）・起動の秒数・flashinfer の版・preempt・install の秒数。prefill が N の 2 本とも M の 0.85 倍以下なら（decode が同等でも）記録して別に諮る（本番では prefill も 12h を食う）
- **この計器に写らないこと**: 精度（数値の経路が変わると答えの分布が変わりうる —— 採るなら本番の commit の当たりで破局が無いかを見る）・思考の予算で上限に当たる経路（窓では発火しない）・12h の後半の KV の詰まり・hidden・internet OFF の wheelhouse からの install（採ったときに別に確かめる）
- **効果量の見込み**: リリースノートに L4 / GDN の速度の項目は無い → 0〜+5%（FlashInfer とスケジューラ経由）。遅くなる可能性もある（新しい既定・kernel の選択）

## 実施前レビュー（agent・2026-10-15）

判定「投入可」・🔴 0 / 🟡 3 / 🟢 4 → 全部直した（テスト 21 passed）。レビューの検算: exp060 との差分は venv の鍵・0.31 の install と版の probe・drafter の削除・pooled R の 4 点だけ・4 腕のサーバの引数は exp060 の M2 の実際の cmd とバイナリ以外一致・v0.30.0 / v0.31.0 のソースで thinking_token_budget の検査・reasoning・/metrics の名前・"Maximum concurrency" の行・`VLLM_USE_FLASHINFER_SAMPLER` は同じ・uv で 0.31.0 は cp312 の wheel だけで 199 パッケージに解決（llguidance は glibc 2.31 以上・image は 2.35）。

| 指摘 | 処置 |
|---|---|
| 🟡 drafter の予備の持ち越しを消した → N2 が起動しないまま hang すると N2b も同じ予備を最初から試し、~100 分を失って M2b が飛ぶ（ABBA が崩れる）・N2 と N2b の backend が食い違いうる | 直した → 同じ版の 2 本目は 1 本目が起動できた予備から・1 本目が全部落ちたら 2 本目は飛ばす・MAX 2.5 → 3.0h |
| 🟡 PyPI の 199 パッケージを pip のキャッシュにも溜める → ディスクが溢れうる | 直した → `--no-cache-dir`・install の前後の `df -h` を記録 |
| 🟡 `timeout=3600` が shell の pipe 越し → PyPI が止まると GPU が 1h 遊び、pip は裏で走り続ける | 直した → 1,200 s・引数をリストで（shell を挟まない） |
| 🟢 片側 1 本でも pooled R が出る | 直した → `complete` を付け、判定は両側 2 本のときだけ |
| 🟢 FlashInfer の JIT がどの nvcc を使ったかが残らない | 直した → START_LINES に nvcc / ninja / JIT / cudagraph_mode・install の後に `which -a nvcc` などを記録 |
| 🟢 0.30 の venv の freeze が無い | 直した → 両側の freeze |
| 🟢 kernel-metadata の code_file と生成ファイル名が違う | 直さない（push の一時 dir で ipynb を code_file の名前にコピーする —— exp060 と同じ手順） |

確かめられなかったこと（レビュー）: FlashInfer 0.7.0.post1 の JIT（FP8 KV・head_dim 256 の prefill）が image の nvcc で sm89 向けに通るか（0.31 の venv には pip 版 nvcc 13.4 と cuda-runtime 13.0 が混在 —— 通らなければ N2 は TRITON の予備で起動し、条件 4 で不採・版の比較にならない）・L4 の kernel のディスクの容量・PyPI への速さ・0.31 の既定（stream interval・スケジューラ・cudagraph の mode）の違い（版の効果として R に含まれる）・driver 580 上で nvcc 13.4 の cubin が動くか

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| wheelhouse の dataset | `hiranorm/vllm031-cp312-wheelhouse`（private・199 wheel ＋ requirements.lock・3.7 GB）。200 ファイルを個別に上げると CreateDataset が非 JSON の応答（502 とみられる）で 2 回失敗 → zip 1 本（無圧縮）で上げ直して成功・展開済みで 200 ファイル（vllm-0.31.0・torch-2.13.0 cp312・flashinfer_python-0.7.0.post1・requirements.lock を確認） | 10-15 ready |
| commit v1 | M2 → N2 → N2b → M2b・MAX 3.0h・internet OFF | 10-15 push（version 1）→ COMPLETE・`runs/commit_v1/`（speed_bench.json・腕ごとのサーバのログ） |

## 結果（2026-10-15・commit v1）

| 腕 | 版 | tok/s（窓 300 s） | prefill（21 本） | 起動 | 予備 | KV の容量 | preempt |
|---|---|---|---|---|---|---|---|
| M2 | 0.30.0 | 409.7 | 521.0 s | 450 s | 0 | 1,157,090 | 0 |
| N2 | 0.31.0 | 415.9 | 516.0 s | 410 s | 0 | 1,157,090 | 0 |
| N2b | 0.31.0 | 410.2 | 510.9 s | 140 s | 0 | 1,174,067 | 0 |
| M2b | 0.30.0 | 412.8 | 510.9 s | 170 s | 0 | 1,174,067 | 0 |

- **R = (415.9 ＋ 410.2) ÷ (409.7 ＋ 412.8) = 1.0044**（`ratio_pooled.complete` = true）・揺れの帯 = max(0.76%, 1.37%) = **1.37%**。4 本からの 1 本の SD ~0.79% で R − 1 の 95% 区間は ~[−1.8%, +2.6%]（即時監査）→ +3% 以上はぎりぎり否定・+1〜2% は否定できない
- 0.31.0 は wheelhouse から offline で入った（192 s・rc 0・flashinfer 0.7.0.post1）。4 腕とも予備 0 で起動・エラーは sitecustomize の `wrapt` の警告（4 腕で同じ・既知）と flashinfer の artifactory への接続の WARNING（internet OFF）だけ
- KV の容量は版ではなく**順番**で分かれた（前半 2 本 1,157,090・後半 2 本 1,174,067 = 同じ版どうしでも違う）→ 条件 2（定義どおりの実効の 1 要求の KV: M2 50,112・M2b 51,010・N2 50,334・N2b 50,742 → 平均 N 50,538 対 M 50,561）は満たす
- prefill の秒数も同等（N / M = 0.99）→ 「prefill だけ速い」の別の諮りは無し

### 読み（事前登録どおり）

- **条件 1 を割る（R 1.0044 < 1.03・差 0.44% は揺れの帯 1.37% の中）→ 「それ以外」の枝: 0.30.0 のまま（SOFT・L4×4・MTP 2・同時 21・この負荷）**。見込みの 0〜+5% の下端（点推定）。言えるのは「KV の詰まりが無い 5 分の decode で ±2〜3% の範囲」・0.31.0 は internet OFF の wheelhouse から入り、4 腕ともエラー無しで 5 分の decode を回せた、まで（精度・思考の上限の発火・12h の後半は写らない）
- 再開条件（事前登録のとおり）: sm89 / GDN / MTP の速度の項目を含む次の版。**＋（即時監査）**: 0.31 で効きうる経路のうちスケジューラ（KV が詰まったときの優先・preempt）は全腕 preempt 0 で一度も動いていない（未検証）→ 本番 12h のログで KV の詰まり・preempt が見えたら、詰まる負荷で測り直す。wheelhouse の dataset は残す（次の版との比較の土台・削除するならユーザー判断）

## 即時監査（agent・2026-10-15・結果）

数字（R 1.0044・帯 1.37%・KV・prefill・予備 0）は一次データと一致・判定の枝は事前登録どおり。

| 指摘 | 処置 |
|---|---|
| 「0.31.0 は遅くもない（壊れない）」は計器の範囲を超える（5 分の decode・精度や思考の上限の経路は写らない） | 受け入れ → 本文と results を「5 分の decode でエラー無し・±2〜3% の範囲」に |
| n = 2 対 2 の 95% 区間 ~[−1.8%, +2.6%] を書くべき | 受け入れ → 足した |
| 条件 2 は容量ではなく実効の 1 要求の KV で定義 | 受け入れ → 4 値を足した |
| スケジューラの経路は preempt 0 で未検証 → SOFT の範囲と再開条件に | 受け入れ → 再開条件に足した |
| 設計節の依存差分（nvcc 13.4.92・tilelang・cutlass-dsl は両 venv で同じ版） | 受け入れ → 下に訂正: 実際の差は vllm・flashinfer-python 0.6.18.post1 → 0.7.0.post1・humming-kernels 0.1.12 → 0.1.16・tokenspeed-triton 3.8.10 → 3.9.10・nccl-extensions（新規）・cuda-bindings など |
| 起動の列は順番と cache に交絡（M2 は重みの初回読み・2 本目は compile cache が温い・N2 だけ FlashInfer 0.7 の prefill の JIT ~43 s） | 受け入れ → ここに注記（版の比較ではない・本番で 0.31 を使うなら起動に JIT ~40 s が乗る公算） |
| 閾値 3% の効果量モデルが無い | 保留（採否は変わらない。AN018 の模擬で速度 −20% が完了キー −36（232 → 196）・点 −2.8 → 速度 +3% ≒ 完了キー +~5・点 +~0.4 の目安 → 次の版の比較で使う） |
| 窓の中の prefill の量が M2b だけ ~35% 多い・受理長が実行順に下がる（2.442 → 2.393） | 記録（ABBA で打ち消し・判定は変わらない・原因は未確認） |
