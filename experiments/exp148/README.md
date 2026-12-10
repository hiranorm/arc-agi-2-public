# exp148 — L4×4: decode の通信を詰める（NCCL の env の掃引 → 条件つきの腕 N / C ＋ use_local_argmax_reduction の A）＋ 窓の後の profiler（commit 専用・Submit しない）【10-28 生成・CPU テスト 39 passed・事前登録 → **10-29 段 1 だけの先行版（`--stage1`・43 passed）を残りのクォータ 41 分で**・本体は土曜（10-31 09:00 JST）のクォータのリセットの後に push → **10-31 00:06 UTC push・COMPLETE → 事前登録の判定は GO 0。即時監査で A を読み直し: 受理 −0.088 は空の本の汚れ（A だけ 0 本）・補正後は線の上・共通 16 本で +2.5%・答えの分布を変えない手 → 本番の候補の第一**（K は +15% で OOM・残り ~0.5 GiB は未測定／F は sm89 で融合が無効 = 未実行／T2 害）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp147](../exp147/README.md) の profiler（即時監査済み）: 1 歩の kernel ~126 ms のうち、NCCL の all-reduce 34.6 ms（27%・1 歩 135 回・1 回 p50 256 µs）・all-gather 8.7 ms（7%・5 回 = 5.03 / 0.14 / 1.69 / 0.10 / 1.70 ms）・Marlin 33.3・attention 24.3
> - [exp025](../exp025/README.md): L4×4 は全組 PHB。NCCL 2.29.7 は TP4 で SHM を張る（P2P は 3.9〜7.6 倍遅い = v2）。custom all-reduce は TP2 では正しく速い（16 行で 6.2 対 PyNccl 9.1 ms）が、TP4 は vLLM が「PCIe のみの 3 枚以上は非対応」で切る。v2 の再開の条件「NCCL の P2P の別設定（`NCCL_CUMEM_ENABLE=0`・`NCCL_PROTO=Simple` など）」・nChannels 1
> - 753315（discussion §11）: 一部の L4×4 は GPU 間の通信が遅い
>
> 方向: ユーザー（10-28）「一旦 NCCL の方優先して進めよう」
>
> 既存記録の grep（`grep -rln "NCCL_MIN_NCHANNELS\|NCCL_PROTO\|NCCL_ALGO\|use_local_argmax_reduction\|force_fc" wiki/ experiments/*/README.md <memory>/`）:
> - exp025（`NCCL_P2P_LEVEL=SYS` だけを測った・PROTO / CUMEM は再開の条件の中だけ）・exp147（次の手）・ideas / handoff / results（今日の記録）だけ
> - **channel 数・protocol・algo・SHM の memcpy を掃引した記録も、TP4 で custom all-reduce を強制した記録も、`use_local_argmax_reduction` を測った記録も無い**
>
> 候補から外した 2 つ（10-28・ユーザーの問い「`VLLM_SKIP_P2P_CHECK=1` は？」「`--worker-use-ray` を外して Ray の通信の費用を減らす」・vLLM 0.32.0 のソースと exp147 の起動ログで確かめた）:
> - **`VLLM_SKIP_P2P_CHECK=1`**: 0.32 では既定が `"1"`（`envs.py`）。しかもこの env が効く `_can_p2p` は、「PCIe だけの 3 枚以上」で切る判定（`world_size > 2 and not fully_connected` → return）の**後**にある → L4×4 では届かず、変えても何も起きない（exp147 の server のログに「not supported on more than two PCIe-only GPUs」が 16 行）。TP4 で custom all-reduce を開けるのは `fully_connected` を上書きしたとき（= 腕 C）だけ。上書きの後は、この env の既定のまま `can_device_access_peer` を信じる（exp025: 全組 True）
> - **Ray を外す**: `--worker-use-ray` は今の vLLM に無い（`--distributed-executor-backend` に替わった）。1 台で Ray の placement group が無ければ既定は `mp`（`config/parallel.py`）で、exp147 も `multiproc_executor` で動いている → **すでに Ray を使っていない**。外せる費用は 0（HARD・この構成 = 1 台・TP4・mp）

## 目的と仮説

- **NCCL の env**:
  - 645 KB（63 行 × 5,120 × bf16）の all-reduce が 1 回 ~256 µs（~2.5 GB/s の実効）。exp025 では nChannels 1 で、SHM の LL
  - channel を増やす（並列の SHM の copy）・protocol / algo を替えると、1 回の時間が縮む可能性
- **custom all-reduce（TP4 に強制）**:
  - vLLM の custom all-reduce は P2P の IPC で、他の rank のバッファを直接読む（one-shot / two-shot）
  - TP4 で NCCL の P2P が遅かった原因（exp025 v2・機序は未特定）が custom AR にも及ぶかは未測定
  - 判定は 1 行だけ（`fully_connected` の判定の直後に `= True`・[patches/](patches/)）。正しさは段 1 で先に確かめる
- **use_local_argmax_reduction**:
  - draft の logits（20 行 × 62k / rank）を全部集めず、TP の中の局所の argmax だけを集める（0.32 にある・Qwen3_5MTP は LocalArgmaxMixin・draft は greedy）
  - exp147 の trace の大きさの比から、1.7 ms × 2 / 歩が draft の all-gather の公算 → **天井 ~3.4 ms / 歩 ≈ 2.6%**
- 効果量のモデル（exp137 と同じ按分）: 全体 ×1.03 ≈ +0.8 点・×1.10 ≈ +2.6 点
  - all-reduce が半分（−17 ms / 歩）になれば、1 歩 ~−13%（kernel の時間の上での上限・他の rank を待つ時間の分は残る）

## 設計（[build_bench.py](build_bench.py) → `notebooks/exp148_comm_bench_l4.ipynb`・kernel `hiranorm/arc-agi2-exp148-comm-bench-l4`）

**段 1: NCCL のマイクロベンチ**（サーバの前・GPU が空いている間・~6 分）
- [bench_nccl.py](bench_nccl.py)（exp025 の縮小版）を、1 設定 = 1 回の torchrun（NCCL は env を初期化時に読む）で回す。本番と同じ vLLM 0.32 の venv
  - 区間 1: PyNccl の正しさ
  - 区間 2: PyNccl の all-reduce を CUDA graph に 135 回（本番の 1 歩）・行数 21 / 63
  - 区間 3: PyNccl の all-gather（行数 × vocab / 4・bf16）・行数 21 / 63
  - 区間 4（ca4 だけ）: custom all-reduce の初期化・正しさ（rank + 1 の和・63 行 × hidden の乱数で NCCL との差）・graph
- 設定（13）:
  - base・ch2 / ch4 / ch8 / ch16（`NCCL_MIN_NCHANNELS`）・simple / ll128（`NCCL_PROTO`）・tree（`NCCL_ALGO`）
  - memcpy（`NCCL_SHM_USE_CUDA_MEMCPY=1`）・nthr512（`NCCL_NTHREADS`）・cumem0（`NCCL_CUMEM_ENABLE=0`）
  - ca4（custom all-reduce・差し替えた版）・base2（同じ base を最後に = 揺れ）
  - 各設定のログに NCCL_DEBUG=INFO（INIT・GRAPH・TUNING）の経路と channel の行を残す
- base が測れなければ掃引を打ち切る（条件つきの腕は開かない）

**段 2: サーバの腕**（exp147 のリグ・負荷は exp141 と同じ・窓 300 s・全腕で profiler と NCCL_DEBUG=INFO（INIT・GRAPH）の初期化の行）

| 腕 | 因子（本番との差） | 開く条件 |
|---|---|---|
| P | なし | 常に（対照・前） |
| N | 段 1 の最良の NCCL の env | 段 1 の規則 |
| C | custom all-reduce（`custom_all_reduce.py` を差し替え） | 段 1 の規則 |
| A | spec の config に `"use_local_argmax_reduction": true` | 常に |
| P2 | なし | 常に（対照・後） |

- 起動の前に、腕ごとに site-packages の `custom_all_reduce.py` を差し替える・戻す（元の sha を照合 = exp147 の `set_vllm_files`）
- 所要: install ~4 分 ＋ 段 1 ~6 分 ＋ 5 腕 × ~23 分 ≈ 2.1h → L4×4 のクォータ ~4.2h（`max_hours` 2.6）
- CPU テスト [test_exp148.py](test_exp148.py)（**39 passed**）。exp147 のテストに次を足した:
  - 腕の引数（P / N / C / P2 は同じ・A は spec の config の 1 キーだけ）・条件と差し替えの印・全腕の NCCL のログの env
  - 差し替えは 1 行だけ（判定の直後・切る分岐の前）・元の版は手元の 0.32.0 と同じ
  - files_b64 に bench_nccl.py の中身が入る
  - **偽の torchrun で段 1 を通す**: 13 設定を 1 つずつ・env が cmd に入る・ca4 だけ `--custom-ar` と差し替え → 戻す
  - 規則の分岐: 開く / 正しさが落ちた設定を除く / gate に届かない / custom AR の NCCL との差が大きい / 基準が測れない
- 解析 [analyze.py](analyze.py)
  - exp147 の即時監査で壊れていると分かった profiler の要約を直した（表の行ごとに足す・包みの op を除く）。exp147 の P の表で、手の計算と一致することを確かめた（allreduce 34.62・Marlin 33.31・attention 24.28 ms / 歩）
  - 判定の分岐は、exp147 の P / F を P / A / P2 に見立てて通した
- 実施前レビュー: 対象外（学習コードではない）。bench_nccl.py は GPU なしでは走らない（CPU テストは偽の torchrun まで）→ 段 1 が落ちても、P / A / P2 の腕は測れる作り

## 事前登録（2026-10-28・push の前）

**段 1 の規則**（腕を開く・判定ではない）:
- 基準 = base と base2 の、63 行の PyNccl の graph の ms / 歩の平均
- **N**: 正しさと全 rank の成功が通った NCCL の env の設定のうち最速を best とする。best ≤ 0.85 × 基準なら開く
- **C**: custom all-reduce が、初期化され、正しく（rank + 1 の和・NCCL との最大差 ≤ 0.0625）、全 rank で成功し、ms ≤ 0.85 × 基準 かつ（N が開いていれば）≤ best なら開く

**段 2 の判定**（`analyze.py`）:
- 歩の速さ = 窓の `spec_decode_num_drafts_total` の差 ÷ 秒（受理に依らない）
- 分母 = P と P2 の平均。ε = max(|P2 ÷ P − 1|, 0.005)

1. **N / C（通信の腕）の GO**: 次を全部満たす
   - R ≥ 1 + max(3ε, 0.03)
   - KV の容量 ≥ 0.98 × P
   - 受理長の差 ≥ −0.08
   - 計器の前提: preempt 0・背景 20 本とも生存・窓の中で終わった背景 0・注入の error 0
   - **機序**: profiler の all-reduce（NCCL ＋ custom）の ms / 歩 ≤ 0.8 × P
   - → 提出 kernel（exp140 の形）に同じ env / 差し替えを入れて commit する（lp_diff・関門・速さ・同じキーの上限の数）→ Submit
2. **A の GO**（天井 ~2.6% に合わせた線・exp147 の即時監査）: 次を全部満たす
   - R ≥ 1 + max(2ε, 0.015)
   - KV ≥ 0.98 × P
   - 受理長の差 ≥ −0.08
   - 計器の前提
   - **機序**: profiler の all-gather の ms / 歩 ≤ P − 2.0
   - → N / C と組めるなら組で commit する（組は測っていない = commit がその検証）
3. **害**: R ≤ 1 − 2ε → 閉じる（SOFT・vLLM 0.32・L4×4・この負荷）
4. **間** → 記録だけ。開かなかった腕は判定しない（段 1 の表を記録する）

**副（判定にしない）**:
- 段 1 の全設定の 21 / 63 行の ms・all-gather の ms・NCCL の経路と channel の行
- 各腕の NCCL の経路（`via SHM / P2P` の数）・custom all-reduce の有効 / 無効の行
- profiler の内訳・空の本の数（受理長の交絡・exp147 の即時監査）・prefill（注入の秒数）

**この計器に負けうる経路は写るか**:
- 写る: decode の 1 歩の速さ・prefill の時間（大きな all-reduce は custom AR の大きさの上限を超えると NCCL に落ちる）・KV の容量（custom AR のバッファ）・起動の失敗・数値の大きな破綻（受理長）
- **写らない**:
  - ①custom AR の稀な不整合（P2P の race）。正しさの確かめは段 1 の 2 回だけ → GO なら commit の lp_diff で見る
  - ②機ごとの揺れ（753315 の遅い機）。NCCL の env の得が機の topo に依る可能性 → 同じ kernel の中の腕どうしでしか読まない
  - ③12h の後半の長い文脈
  - ④受理長の比較は空の本で汚れる（腕ごとの数を並べて読む）

### 追記の事前登録（2026-10-29・段 1 の先行・push の前）

- 方向: ユーザー（10-29）「GPU 復活するの明後日で 41m だけ残っているけど、何か試しておけることはない？」→（段 1 だけを先に回す案）→「うん、進めて」
- 既存記録の grep（`grep -rln "段 1 の先行\|nccl-sweep" wiki/ experiments/*/README.md <memory>/`）: 該当なし（初めて）
- 形: `build_bench.py --stage1` → `notebooks/exp148_nccl_sweep_l4.ipynb`・kernel `hiranorm/arc-agi2-exp148-nccl-sweep-l4`（metadata は土曜の版と slug 以外同じ）。腕は 0（サーバを立てない）・段 1 の 13 設定・1 設定の timeout 240 → 90 s・**掃引の締切 840 s**（開始から・過ぎたら残りを飛ばして規則を読む）
  - 締切は `speed_bench_main.nccl_sweep` に足した（`deadline_s` が無ければ何もしない = 土曜の版は従来どおり）。CPU テスト 39 → 43 passed
  - 所要: 起動 ~2 分 ＋ install ~4 分 ＋ 掃引 ~6 分 ≈ 12 分（クォータ ~24 分）。最悪 締切 14 分 ＋ 1 設定 2.5 分 ＋ 起動 2 分 ≈ 19 分 < 20.5 分（残り 41 分 ÷ 2）
- 目的（判定ではない）: ①bench_nccl.py の GPU での初回（土曜の 1 回で段 1 が壊れるのを防ぐ）②段 1 の規則（上と同じ・gate 0.85）で N / C が開くかを先に知り、final の kernel（N の env を入れた版・C の 0.30 への移植の要否）を金曜に用意する ③NCCL の経路（SHM / P2P・nChannels）のログ
- 読み: 段 1 の規則のまま。**土曜の段 1 もそのまま回す**（別の機での 2 点目）。2 回で開く腕が食い違ったら「機に依る」と記録し、土曜の段 2 の腕（同じ kernel の中の比較）を正とする。今日の表だけで本番に入れることはしない（段 2 と commit の tok/s が要る）
- 締切で base2 が飛んだら、基準は base だけ（規則の「片方だけなら片方」）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp148-nccl-sweep-l4` v1 commit | 段 1 の先行（13 設定・腕 0・締切 840 s） | 10-29 生成・CPU テスト 43 passed・**10-29 ~14:00 UTC push（version 1・ユーザー「うん、push して」）→ 完了: N / C とも開かない（下の節）** |
| kaggle `exp148-nccl-sweep2-l4` v1 commit | 段 1 の先行の 2 本目（夜に足した 10 ＋ base 2・締切 480 s） | 10-29 push（ユーザー「push して」）→ **完了: 12 設定とも測れた・規則の直前で KeyError（直した）・N は開かない**（上の節） |
| kaggle `exp148-comm-bench-l4` v1 commit | 段 1（13 設定）＋ P / N / C / A / P2 | 生成済み・**土曜（10-31 09:00 JST）のリセットの後に push**（いまのクォータは exp147 で使い切った） |

## 段 1 の先行の結果（2026-10-29・`runs/stage1_v1/`・kernel `arc-agi2-exp148-nccl-sweep-l4` v1・壁時計 ~7 分（log の末尾 423.7 s）= install 181 s ＋ 掃引 226 s（memcpy の 90.7 s を含む）・締切に当たらず）

数字は 1 歩（PyNccl の CUDA graph・135 回の all-reduce）の **ms = 小さいほど速い**。基準 = base と base2 の平均 33.275 ms（2 本の差 0.3%）

| 設定 | 63 行 ms | 基準比 | 21 行 ms | 備考 |
|---|---|---|---|---|
| base / base2 | 33.33 / 33.22 | 1.00 | 16.32 / 16.25 | SHM・coll channels 2・215 / 645 KB とも **RING / SIMPLE**（per-call の行） |
| ch2 | 33.14 | 0.996 | 16.30 | 既定と同じ 2 channel = **処理になっていない**（base の反復） |
| ch4 | 35.00 | 1.052 | 16.38 | coll channels 4 |
| ch8 / ch16 | 38.73 / 38.71 | 1.164 | 16.28 / 16.31 | coll channels 8 / 16 |
| simple | 33.15 | 0.996 | 16.42 | 既定がすでに SIMPLE = **処理になっていない** |
| ll128 | 51.83 | 1.558 | 19.98 | |
| **tree** | **61.11** | **1.837** | 24.91 | 既定（Ring）の 1.84 倍遅い・**all-gather が `invalid usage` で落ちた**（all_ranks_ok false） |
| memcpy（`NCCL_SHM_USE_CUDA_MEMCPY=1`） | — | — | — | 90 s で終わらない（rc 124・21 行の graph の再生中に止まる・固まったか遅いだけかは区別できない） |
| nthr512 | 32.41 | 0.974 | 16.80 | 最速（−2.6%・21 行では +3% 遅い。何も変えない 5 設定の sd 0.23% に対し −10 sd / +8 sd = この機での実効果） |
| cumem0 | 33.08 | 0.994 | 16.35 | |
| ca4（TP4 に強制した custom all-reduce） | 146.45（custom） | 4.40 | 96.40 | 正しさは通る（NCCL との差 0.0625 = 上限ちょうど）・遅い |

- **規則: N は開かない**（最速の nthr512 32.41 > 0.85 × 33.275 = 28.28）・**C も開かない**（146.45）→ 土曜も開かない**公算**（段 2 の腕は土曜の同じ run の段 1 で決まる = 追記の事前登録）
- ベンチと本番の 1 回の時間は**桁が合う**（base 0.247 ms × 135 = 33.3 ms・exp147 の本番 34.6 ms / 歩・p50 256 µs）。ただし ①exp147 は本番の kernel を RING_LL と記録・ベンチの per-call は RING / SIMPLE（NCCL の kernel 名の慣習 = LL の名の kernel が他の proto も回す、の公算だが未確認）②行数が違う（本番 60 / 20 行・ベンチ 63 / 21 行。2 点の直線で 614 KB に直すと 32.1 ms = ~7% 差）③本番は他の rank を待つ時間を含む → env の差が本番に移るかは、この照合では示されていない
- 経路: 全設定で SHM（P2P 0）・coll channels 2（ch4 で 4）= exp025 と同じ
- 範囲（SOFT）: この 1 台の機・NCCL 2.29.7・単独のベンチ（サーバの負荷なし）・1 設定 1 回。nthr512 は gate から遠く（1 歩 ~126 ms の ~0.6%）、21 行では逆向き → 本番の候補にしない
- 読み: **処理として何かが変わった 9 設定の env 単独では、gate 0.85（−15%）に届く手は無い**（SOFT）。未測定: `NCCL_PROTO=LL`（tuning 表の LL / Simple の境界 ~195 KB が本番の 20 行 205 KB の近く）・channel を減らす側（`NCCL_MAX_NCHANNELS=1`・ch2 < ch4 < ch8 の単調の反対の端）・`NCCL_BUFFSIZE`・組み合わせ
- 1 回の時間の分解（21 / 63 行の 2 点の直線）: 固定 ~0.058 ms ＋ 大きさに比例する項（~3.4 GB/s 相当）= 63 行の 1 回の **77% は大きさに比例**（busbw ~3.9 GB/s・NCCL のモデルの Ring/Simple 6.7 GB/s より低い）。縮める向きは all-reduce の回数（TP の形 → ideas の「27B を TP2 × 2 組」・KV が負け筋）だけでなく **1 回あたりの bytes**（量子化した all-reduce など）にもある。床（固定の遅延）は直接は測っていない（1 行と 128 行の 2 点が要る）
- **土曜の版への変更（push の前・この監査から）**: 段 1 に `ll`（`NCCL_PROTO=LL`）と `ch1`（`NCCL_MAX_NCHANNELS=1`）を足して 15 設定・規則の `_bench_ms` に all-gather の成功を要件として足した（tree のように all-gather を壊す env を N の候補にしない）。CPU テスト 43 passed。段 2 の `NCCL_LOG` に TUNING（per-call の行）は**足さない**: 本番の負荷の eager の prefill で 1 歩 135 行が出続け、測る速さそのものを乱しうる → 本番の proto は段 1 の per-call の行（同じ bytes・同じ topo）で代える

### 土曜の版の段 1 を広げた（2026-10-29 夜・push の前・ユーザー「NCCL ってまだまだ測れるものあるよね」「NCCL 変数めっちゃあるけど、効きそうなものはないのか」）

- 出典: NCCL の [env の一覧](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)・[チューニングガイド](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)（「PCIe では小さい buffer が効くことがある」）・ユーザーが共有した Gemini の候補（PROTO を LL / LL128・MAX_NCHANNELS を絞る・BUFFSIZE を広げる）
- 段 1 は 22 設定（1 設定 ~11 s・~4 分）: 既存の 13 から memcpy を外し（90 s に終わらない）、`ll`・`ch1`・`ll_ch1`（LL ＋ 1 channel）・`buf256k` / `buf1m` / `buf16m`（`NCCL_BUFFSIZE`・既定 4 MiB）・`nthr128`・`cumemhost0`（`NCCL_CUMEM_HOST_ENABLE=0` = SHM の host 側の buffer の確保）・`noaff`（`NCCL_IGNORE_CPU_AFFINITY=1`）・`ctaeff`（`NCCL_CTA_POLICY=EFFICIENCY`）を足した
- 掃引の締切 25 分（install 込み）を足した（固まる設定が出ても段 2 の時間を守る）。規則（gate 0.85・all-gather の成功）は変えない。CPU テスト 43 passed
- 外した候補と理由: `NCCL_P2P_LEVEL=SYS` 系（exp025 で P2P は TP4 で SHM の 3.9〜7.6 倍遅い）・`NCCL_ALGO=PAT` / NVLS（1 node の PCIe では選ばれない）・`NCCL_GRAPH_REGISTER` / `NCCL_RUNTIME_CONNECT`（初期化と登録の話で 1 歩の時間に効く経路が無い）・`NCCL_SHM_DISABLE`（SHM が今の経路）
- 効きそうなものの見込み（事前の言葉・判定にしない）: 一番は **LL**（per-call の行で既定は Simple・tuning 表の LL / Simple の境界 ~195 KB が本番の 20 行 205 KB のすぐ上 = 20 行の呼び出しは LL の方が速い公算）。次が **BUFFSIZE を小さく**（ガイドの記述）。どれも gate（−15%）に届くかは分からない

### 段 1 の先行の 2 本目（2026-10-29 夜・push の前・ユーザー「今週はまだ 26m のクオータ残ってる」）

- 形: `build_bench.py --stage1b` → `notebooks/exp148_nccl_sweep2_l4.ipynb`・kernel `hiranorm/arc-agi2-exp148-nccl-sweep2-l4`。夜に足した 10 設定（ll・ch1・ll_ch1・buf256k・buf1m・buf16m・nthr128・cumemhost0・noaff・ctaeff）＋ base / base2 の 12 設定・timeout 90 s・掃引の締切 480 s（install 込み）
- 所要: 起動 ~2 分 ＋ install ~3 分 ＋ 12 × ~11 s ≈ 7 分（クォータ ~14 分）。最悪 締切 8 分 ＋ 1 設定 2.5 分 ＋ 起動 2 分 = 12.5 分 < 13 分（残り 26 分 ÷ 2）
- 読み: 段 1 の規則のまま（gate 0.85・all-gather の成功を要る）。判定にしない。別の機（なら）での base の 2 点目にもなる。土曜の段 1（22 設定）はそのまま回す

### 段 1 の先行の 2 本目の結果（2026-10-29 夜・`runs/stage1b_v1/`・kernel `arc-agi2-exp148-nccl-sweep2-l4` v1・install 249 s・12 設定とも完走・締切に当たらず）

**規則の読みの直前で落ちた**: `choose_comm` が ca4 の無い掃引で `KeyError: 'ca4'`（`main_error`）→ 12 設定の測定（`runs`）は全部残った・choice は手で同じ規則を当てた。**土曜の版にも同じ穴**（締切で ca4 が飛ぶと main ごと落ちて段 2 が 1 本も走らない）→ 直した（ca4 が無ければ C を開かない・テスト 55 passed）

| 設定 | 63 行 ms | 基準比 | 21 行 ms | 21 行の比 | per-call（215 / 645 KB） |
|---|---|---|---|---|---|
| base / base2 | 33.26 / 33.35 | 1.00（基準 33.305） | 16.27 / 16.29 | 1.00 | RING / SIMPLE・SHM・2 channel |
| ll | 52.66 | **1.581** | 18.02 | 1.107 | RING / **LL**（効いた）・all-gather も 5.3 → 10.2 ms |
| ch1 | 36.48 | 1.095 | 16.23 | 0.997 | 1 channel |
| ll_ch1 | 58.75 | 1.764 | 21.19 | 1.302 | LL・1 channel |
| buf256k | 33.21 | 0.997 | **15.37** | **0.945** | SIMPLE |
| buf1m | 33.38 | 1.002 | **15.38** | **0.945** | SIMPLE |
| buf16m | 35.46 | 1.065 | 16.28 | 1.000 | SIMPLE |
| nthr128 | 34.55 | 1.037 | 15.84 | 0.973 | SIMPLE |
| cumemhost0 / noaff / ctaeff | 33.28 / 33.29 / 33.38 | ~1.00 | 16.24 / 16.27 / 16.23 | ~1.00 | 変化なし |

- **規則: N は開かない**（最速の buf256k 33.21 > 0.85 × 33.305 = 28.31）。1 本目と合わせて、**測った env の単独 15 設定（＋組み合わせ 1）で gate に届く手は無い**（63 行の最速は 1 本目の nthr512 0.974・SOFT・2 つの session・各設定 1 回）。cumemhost0 / noaff / ctaeff は NCCL が env を受理したかをログで確かめていない（DEBUG_SUBSYS に ENV が無い → 土曜の版に足した）
- **LL は遅い**（63 行 1.58 倍・21 行 1.11 倍）: 本番の 20 行が LL の境界の近く、という見込み（事前の言葉）は外れた。機序は未確立: LL は 8 B に 4 B のデータ ＋ 4 B の flag で ~2 倍のバイト（all-gather の 1.92 倍はこれに合う）だが、flag の上乗せ ~7% の LL128 も 1.56 倍遅い（1 本目）= バイトの量だけでは説明できない（SHM の上での flag の polling などの別の費用の公算）
- **BUFFSIZE を小さく（256 KB / 1 MB）は 21 行で −5.5%**（差の出なかった 7 設定の 21 行の sd 0.15% で −36 sd・256 K と 1 M の 2 値が揃い、間の buf16m で戻る = 時刻の drift でもない = この機での実効果）・63 行では 0（±0.3% は雑音の中）。**満員の batch では 1 歩への効きは ~0**: 本番の 1 歩の all-reduce ~135 回は大半が target の検証（63 行・推定 64 層 × 2 ＋ 1 = 129）で、21 行は MTP の draft の ~6 回だけ（≈ 0.04 ms / 歩・層の数と内訳は一次データで未確認）。**ただし範囲の外は未測定（閉じない）**: 12h の後半で同時が ~7 本まで減ると target の all-reduce 自体が 21 行（215 KB）の大きさになり −5.5% の領域に入る・大きい prefill の all-reduce で小さい buffer が害か（buf16m は 645 KB で +6.5% と大きさで向きが変わる）も測っていない
- 2 つの session（container は別: hostname fec9a49fd041 / 0d8d46cd1c03・物理的に別の機かは分からない）で base は 33.33 / 33.22・33.26 / 33.35 = ±0.2% で一致。2 点では 753315 の「遅い機」の分布は読めない
- 土曜の段 1（24 設定）は予定どおり回す（base は 3 本目・ca4 / tree は 2 本目・p2poff / shmloc1 は 1 本目の点）

### 追記の事前登録 2（2026-10-29 夜・push の前）: 腕 T2（TP2 × 2 組）と F（AllReduce ＋ RMSNorm の融合）・段 1 に p2poff

- 方向: ユーザー（10-29）「TP2*2 は回す。どうせ GPU 上限使い切らないと思うから」「All-Reduce Fusion はもう使っているんだっけ？」→（sm89 では既定で無効）→「後悔のないように、すぐ試せる内容は全部試しておく」「`NCCL_P2P_DISABLE=1` とかは試したっけ？」
- 既存記録の grep（`grep -rln "TP2 × 2\|fuse_allreduce_rms\|AllReduce Fusion\|allreduce_rms" wiki/ experiments/*/README.md <memory>/`）: ideas の「直答の 27B を TP2 × 2 組」（10-28 机上・10-29 に KV の算数を追記）・「ゲームの 27B を TP2 × 2 組」（10-10・未実装）・exp108（Spark-4B の TP2 × 2 の見込み・未測定）・exp025（通信のマイクロベンチの TP2）・exp036（残る手として名前だけ）・vllm-031-032-speed-knobs（融合は SM90 / SM100 だけと確認）・古い handoff。**27B の直答を TP2 × 2 で L4×4 で測った記録も、融合を sm89 で強制した記録も無い**
- 腕の並び: P → N → C → A → **P2** → **T2** → **F**（危ない 2 本は対照の後ろ = 対照の時間を食わない）。`max_hours` 2.6 → 3.5（クォータ ~5.8〜7h・ユーザー「GPU 上限は使い切らない」）
- **T2**（[speed_bench_main.py](speed_bench_main.py) の `start_dp` / `dp_slots` / `scrape_all`）: GPU 0,1 → port 8000・GPU 2,3 → 8001 の TP2 のサーバ 2 本（本番の引数のまま・`--max-num-seqs 11`・custom all-reduce は TP2 で vLLM が自分で有効にする）。予備の起動 = `--gpu-memory-utilization 0.95`（KV が窓 106,496 に足りず起動できないとき）
  - 背景の本数は**起動のログの KV の容量で決める**: P と同じ 20 本を文脈の順に並べて等間隔に取り（文脈の分布を P と揃える）、1 本の必要 =（文脈 ＋ 12,000）× 1.19 が各サーバの KV × 0.83 − 注入 1 本に収まるだけ。注入 10 本は 2 本のサーバに交互
  - 読み（analyze）: client の tok/s（背景の窓の合計 ÷ 窓）で **R_tok = T2 ÷（P と P2 の平均）**・ε_tok = max(|P2 ÷ P − 1|, 0.005)。GO: R_tok ≥ 1 + max(3ε_tok, 0.03) かつ 前提（preempt 0・選んだ本数とも生存・注入の error 0）。害: R_tok ≤ 1 − 2ε_tok。**見込み（事前の言葉）: 害**（KV が TP4 の ~0.31 倍 → 本数が ~1/3 になり、1 本の速さが上がっても合計は届かない公算）。1 本あたりの tok/s も並べる
  - 写らないもの: 12h の本番で本数が少ないことの得失（長い本の詰まりが減る等）・2 本のサーバの負荷の偏り
- **F**: P の引数 ＋ `--compilation-config '{"pass_config":{"fuse_allreduce_rms":true,"fi_allreduce_fusion_max_size_mb":2}}'`（vLLM 0.32 の `enable_allreduce_rms_fusion` は sm90 / sm100 系だけ・上限の表に sm89 が無い → 上限を手で渡す）。FlashInfer の融合の kernel は IPC の one-shot / two-shot（今日の ca4 = 4.4 倍遅い と同じ種類の通信）
  - 読み: N / C と同じ線（R ≥ 1 + max(3ε, 0.03)・KV ≥ 0.98 × P・受理長 ≥ −0.08・前提）・**機序 = profiler に融合の kernel が出た**。pass が自分で外れた（workspace の初期化の失敗など）なら起動の行（START_LINES に足した）に出る → 「機序なし」で間。**見込み: 害 か 起動できない**
- 段 1 に `p2poff`（`NCCL_P2P_DISABLE=1`）を足して 23 設定。10-29 の段 1 は全設定で SHM（P2P 0）= 既定と同じ公算の確かめ
- CPU テスト 43 → 54 passed（T2 の本数の決め方・2 本の偽のサーバで run_arm・/metrics の和・analyze の T2 / F を合成の JSON で）
- 回さないもの: TensorRT-LLM の custom all-reduce（ユーザー「さすがにやるとしても土曜以降」・FlashInfer の融合の kernel はこれの移植 = F がその代わりの検算）

### 追記の事前登録 3（2026-10-30・push の前）: 腕 K（CUDA graph のメモリの見積もりを差し引かない）・段 1 に shmloc1・全腕で GPU のメモリの使用量

- 方向: ユーザー（10-30）「vLLM の nightly でも CUDA の graph がメモリに乗らなかったみたいなバグが残っていた件」「SHM の帯域が詰まっている場合の対策とかはないの？」
- 既存記録の grep（`grep -rn "ESTIMATE_CUDAGRAPHS\|graph pool memory\|見積もり" experiments/exp137/README.md experiments/exp147/README.md`）: exp137（0.30）は「本番の FlashInfer は 見積もり ~1.69 対 実際 1.65 GiB = 取り残し無し」・exp147（0.32）は「graph pool の実測 P 0.10・F 0.79 GiB（見積もり 1.65 / 2.42）= 見積もりが ~1.6 GiB 上回る」
- **本番（exp140 の commit・vLLM 0.32）のログ**（`runs/commit_v1/vllm_0_1.log`・4 worker とも同じ）:
  - KV の前: `Graph capturing finished in 79 secs, took 1.65 GiB` → `Available KV cache memory: 10.67 GiB`
  - KV の後: `Graph capturing finished in 22 secs, took 0.10 GiB` → `CUDA graph pool memory: 0.1 GiB (actual), 1.65 GiB (estimated), difference: 1.55 GiB`
  - `Free memory on device (21.71/22.03 GiB) … 7.66 GiB for consumed memory, 1.95 GiB for peak activation（= 一時の山 0.30 ＋ graph の見積もり 1.65）, and 0.1 GiB for CUDAGraph memory … --kv-cache-memory=11193564980 (10.42 GiB) to fit into requested memory, or 12736007168 (11.86 GiB) to fully utilize gpu memory`
  - **解けていない点**: KV の前の 1.65 GiB の capture（79 s）が実行中も残っているのか（残っていれば KV の後の capture が 0.10 で済むのはそのため = 見積もりは正しい）、解放されているのか（なら ~1.55 GiB / 枚が util 0.92 の中で使われずに空いている）。ソースの `profile_cudagraph_memory` は 1 モード 2 本だけ capture する作りで、79 s・1.65 GiB の行の出どころはソースからは決めきれなかった
- 腕 **K** = P と同じ引数 ＋ env `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`（0.21 より前の挙動 = 見積もりを KV から引かない）。位置は A と P2 の間（危なくない腕・対照の時間に守られる）
  - 見込み: KV ~+1.65 GiB / 枚（10.67 → ~12.3・~+15%）。算数: 要求 20.27 − 消費 7.66 − 一時の山 0.30 = KV 12.31。graph が実際に 0.10 なら合計 ~20.4 GiB で収まる。**graph が実際に 1.65 を使うなら合計 ~21.9 > 起動時の空き 21.71 GiB → KV の後の capture で落ちる公算** = 起動の成否そのものが「解けていない点」の答えになる（落ちても腕 1 本の損で、ほかの腕には響かない）
  - 読み: **GO = KV の容量 ≥ 1.08 × P かつ R ≥ 1 − 2ε かつ 前提（preempt 0・20 本とも生存・注入の error 0）** → 本番の kernel（exp127 か exp140 の形）に env を入れて commit（1.5h の本番の負荷で OOM が無いか・KV の行）→ Submit。害 = R ≤ 1 − 2ε。起動の失敗・OOM = 閉じる（SOFT）
  - AN031 の按分（容量 +8% で +1.45 点）を延ばすと +15% は ~+2.7 点の桁（外挿・単発の LB では読めない大きさ）
  - 写らないもの: 12h の後半の KV の満杯 × 長い prefill の山での OOM（commit で一部・hidden でしか全部は見えない）
- **全腕で窓の始まりと終わりに `nvidia-smi` の使用量（MiB / 枚）を記録**: P の実行中の使用量が 20.27 GiB（util 0.92）に近いか、~18.7 GiB（1.55 GiB 空き）かで、上の「解けていない点」を直接決める
- 段 1 に `shmloc1`（`NCCL_SHM_LOCALITY=1` = SHM の buffer を送る側に置く・既定 2 = 受ける側）を足して 24 設定（SHM の帯域の対策として env で残る最後の 1 つ。`NCCL_SHM_USE_CUDA_MEMCPY` は 10-29 に 90 s で終わらない）
- `max_hours` 3.5 → 3.9（8 腕）。CPU テスト 56 → 57 passed

### 追記の事前登録 4（2026-10-30・push の前）: 腕 L7 / L7B（同時 7 で NCCL_BUFFSIZE 1 MiB）

- 方向: 段 1 の 2 本目の即時監査「BUFFSIZE 小の 21 行 −5.5% は同時が減る局面では未測定」→ ユーザー（10-30）「足そう」
- 腕: K の後・P2 の前に L7（同時 7 = 背景 6 ＋ 注入 1・`--max-num-seqs 7`・背景は P の 20 本を文脈の順に並べて等間隔の 6 本 = slot 0, 3, 22, 33, 41, 47）と L7B（同じ ＋ env `NCCL_BUFFSIZE=1048576`）を隣に並べる。7 本 × 3（MTP 2）= 21 行 = 段 1 の 21 行（215 KB）の大きさ
- 読み（analyze）: **分母は L7**（P ではない）。GO = R(L7B ÷ L7) ≥ 1 + max(2ε, 0.015)（A と同じ線 = 天井が小さい）かつ 前提（両腕とも preempt 0・6 本とも生存・注入の error 0）かつ 機序（profiler の all-reduce の ms / 歩 ≤ 0.97 × L7）。害 = R ≤ 1 − 2ε
- 見込み（事前の言葉）: 段 1 の −5.5% × 同時 7 での all-reduce の割合（~30〜35% と置く）≈ 1 歩 −1.5〜2% → **線の近く〜間**。GO でも効くのは 12h の後半（同時が減る局面）だけ = 本番に入れる価値は 12h の模擬で別に見る
- `max_hours` 3.9 → 4.7（10 腕・クォータ ~9.4h）。CPU テスト 59 → 61 passed

### 実施前レビュー（pre-run-reviewer・2026-10-30・T2 / F / K / 掃引の変更）

判定「修正後に投入」・🔴 0・🟡 5・🟢 3。処置（CPU テスト 59 passed）:

| 指摘 | 処置 |
|---|---|
| 🟡 T2 は KV で背景が 4〜6 本になり、20 本の P と client tok/s を比べると R_tok ≈ 0.3 =「害」が起動の時点でほぼ決まる | 受け入れ（読みを明記）→ T2 の「害」は **「TP2 では KV が足りない（容量の結果）」**と読む。通信の良し悪しの判定にはしない。1 本あたりの tok/s は batch の大きさが違うので TP の比較にしない（記録だけ）。腕はそのまま回す（ユーザー「TP2*2 は回す」= 運用点での答えを取る） |
| 🟡 T2 は vLLM が TP2 で custom all-reduce を自分で有効にする = 「TP2 × 2」と「CA」の 2 因子 | 却下 → T2 の問いは「vLLM が TP2 × 2 で自然に走る形の運用点」。TP2 の CA は exp025 で NCCL より速い（16 行で 6.2 対 9.1 ms）と測ってあり、4.4 倍遅いのは TP4 に強制した ca4。遅かったときの切り分けは CA を切った腕の追試（ideas に回さない = 腕 23 分。T2 が害でも原因は KV で先に決まる） |
| 🟡 最後の腕は締切を ~5〜25 分はみ出しうる（最悪 ~4.1h・クォータ ~8.2h） | 受け入れ（確かめ）→ 週のクォータはリセット直後（ユーザー「GPU 上限は使い切らない」）。push の前に残りを確かめる。N / C が開かなければ実際は ~3h |
| 🟡 T2 の 2 本のサーバが同じ compile の cache に同時に書く | 受け入れ → サーバごとに `VLLM_CACHE_ROOT=/tmp/vllm_cache_s{i}` |
| 🟡 F の出力の正しさを確かめていない（P2P の Lamport の one-shot で値が壊れても tok/s は数えられる） | 受け入れ → 全腕の暖機の後に温度 0・32 トークンの固定の要求を 1 本送り、出力を残す（analyze で P / P2 と一致を並べる・関門にしない = MTP ＋ FP8 で P と P2 の間でも揺れうる） |
| 🟢 K は「危ない腕は対照の後」に反して P2 の前 | 却下 → K の失敗（capture での OOM）は起動の段で出て、kill と次の腕の pkill で戻る。P2 の後ろに置くと T2 / F の時間に押されて K が飛ぶほうが損 |
| 🟢 T2 の preempt が s0| / s1| と和で 2 倍に数えられる | 受け入れ → analyze で「|」の付いた行を除いた |
| 🟢 `env.setdefault` が start() と違う | 受け入れ → start() と同じ書き方に |

## 即時監査（agent・2026-10-29・段 1 の先行の節）

| 指摘 | 処置 |
|---|---|
| ch8 / ch16 も channel 数が変わっている（8 / 16） | 受け入れ → 表を直した |
| 既定が 215 / 645 KB とも RING / SIMPLE → `simple` と `ch2` は処理になっていない | 受け入れ → 表に明記・LL を未測定に |
| tree の all-gather が落ちた・`_bench_ms` が all-gather を見ない（土曜の版も同じ穴） | 受け入れ → 表に明記・`_bench_ms` に all-gather の成功を足した（テストあり） |
| memcpy は「固まる」と「90 s で終わらない」を区別できない | 受け入れ → 書き方を弱めた |
| nthr512 は −10 sd でこの機の実効果・候補にしない理由は「gate から遠い」 | 受け入れ → 理由を差し替えた |
| 「土曜の段 2 は P / A / P2 だけ」は追記の事前登録（土曜の段 1 を正とする）と矛盾 | 受け入れ → 「公算」に直した |
| 「ベンチは本番を写している」は 1 回の時間の桁だけ（proto の記録・行数・待ち時間が違う） | 受け入れ → 限定した。RING_LL は NCCL の kernel 名の慣習の公算（未確認） |
| 段 2 に TUNING を足して本番の proto を確かめる | 却下 → per-call の行が本番の負荷の eager の prefill で出続け、測る速さを乱しうる。段 1 の per-call の行（同じ bytes・同じ topo）で代える |
| 「27% を縮める手は無い」は範囲が広い（LL・channel 1・BUFFSIZE が未測定） | 受け入れ → 9 設定の範囲に狭め、LL と ch1 を土曜の段 1 に足した（BUFFSIZE・nthr の他の値は足さない = 時間と天井） |
| 「~0.25 ms は床に近い」は根拠不足（63 行の 77% は大きさに比例） | 受け入れ → 分解を書き、縮める向きに 1 回の bytes を足した。1 行 / 128 行の 2 点は保留（ideas に回さない = 土曜の段 1 の時間を優先） |
| 掃引の時間は 226 s（2.6 分ではない） | 受け入れ → 見出しを直した |
| CPU テストの 43 passed を確かめられなかった | 記録だけ（手元で `python3 experiments/exp148/test_exp148.py` が 43 passed・pytest ではなくスクリプト） |

## 即時監査（agent・2026-10-30・段 1 の先行の 2 本目の節）

| 指摘 | 処置 |
|---|---|
| 「18 の env 単独」は再現できない（ca4・memcpy・tree・組み合わせ・受理を示せない設定が混ざる）・「1 台ずつ 2 回」は各設定 2 回と読める | 受け入れ → 「測った env の単独 15 設定（＋組み合わせ 1）・2 session・各 1 回」に直した |
| LL の「1.6 倍のバイト」は誤り（~2 倍）・LL128 も同程度に遅く、バイトだけでは説明できない | 受け入れ → 機序は未確立と書き直した |
| BUFFSIZE の物差しが 63 行の sd だった | 受け入れ → 21 行の sd 0.15%（−36 sd）に直した。結論は同じ |
| 「1 歩への効き ~0」は満員の batch の前提だけ・同時が減る 12h の後半と prefill は未測定 | 受け入れ → 範囲の外は未測定（閉じない）と書いた。追試（同時 ~7 の窓で BUFFSIZE の有無・prefill の大きさの行数）は保留 → ideas |
| cumemhost0 / noaff / ctaeff は env の受理をログで確かめていない | 受け入れ → 土曜の版の掃引の `NCCL_DEBUG_SUBSYS` に ENV を足した |
| 「機をまたいで」と「分からない」の矛盾 | 受け入れ → 「2 つの session（container は別）」に直した |
| 土曜の段 1 は 24 設定（shmloc1）・「3 本目」は base だけ | 受け入れ → 直した |
| results の exp148 の行が古い（「memcpy は固まる」「~4% で一致」「18」） | 受け入れ → results を直した |

## push（10-31）

- **10-31 00:06:43 UTC（epoch 1793405203）push・version 1・QUEUED**（ユーザー「exp148 と exp155 を push して。GPU 復活してる」）。exp155 と並べて GPU の 2 枠。push の秒の時刻と clock_probe の first_cell（PID 1 の年齢）で、L4 の push → PID 1 の起動の時間を出す（exp153 の未検定の材料）

## 結果（10-31・`runs/commit_v1/`・`python3 -I experiments/exp148/analyze.py speed_bench.json analysis.json --prof-root <dir>` → `runs/commit_v1/analysis.json`・profiler の生は `~/exp148_prof_tmp/`（180 MB・Drive に置かない））

- COMPLETE・ログの末尾 7,969 s（2.21h）・clock_probe: PID 1 → 最初のセル **8.9 s**（L4）・push → PID 1 の起動 1,758 s（exp155 と **1.6 s 差で同時に起動** = 2 本が互いの GPU の枠を待ったのではない。全体のキューか割当かは分けられない）
- 分母: P 130.91・P2 131.03 drafts/s → ε = 0.005（P2 ÷ P = 1.0009）。受理長は P 2.484・P2 2.422（対照どうしで −0.062）

| 腕 | R（drafts/s ÷ P と P2 の平均） | 生成 tok/s ÷ 平均 | 受理長の差 | 機序 | 判定（事前登録） |
|---|---|---|---|---|---|
| N（NCCL の env） | — | — | — | 段 1 で関門（≤ 0.85 × base）に届く設定なし（最良 nthr512 33.10 → 32.41 ms = 0.979） | skip |
| C（custom all-reduce を TP4 に強制） | — | — | — | 146.8 ms（NCCL の 4.4 倍遅い） | skip |
| A（use_local_argmax_reduction） | **1.026**（線 1.015 を越える） | **1.002** | **−0.088**（線 −0.08 を割る） | あり | **間（記録だけ）** |
| F（AllReduce ＋ RMSNorm の融合を強制） | 0.999 | 1.015 | +0.007 | **なし**（融合の kernel が profiler に出ない） | 間 |
| L7B（同時 7 ＋ BUFFSIZE 1 MiB・分母 L7） | 1.008 | 1.033 | — | あり | 間 |
| T2（TP2 × 2 組） | R_tok **0.381** | — | — | KV 241,301（P の 0.22） | **害（閉じる SOFT）** |
| K（graph のメモリの見積もりを差し引かない） | — | — | — | **起動で CUDA OOM**（graph の捕捉で 2 MiB が取れない・GPU 0 の 22.02 / 22.03 GiB） | start_failed |

**読み**
- 事前登録の文字どおりの判定は GO 0
- **A は「間・線の上の可能性・本番の候補の第一」に読み直した（即時監査）**: 事前登録の写らないもの④（受理長は空の本で汚れる）を当てる。空の本は P 3・P2 2・F 4・**A 0** で、受理は空の本の数と単調（F 2.491 > P 2.484 > P2 2.422 > A 2.396）。exp147 の係数（+0.038 / 本）で補正すると A − (P, P2 の平均) = **+0.038**（線 −0.08 の上）。4 腕とも空でない共通の 16 本の client トークンで A は対照平均の **+2.5%**（F −0.1%・P / P2 ±0.8%・SE ~1.35%）。歩の速さ +2.6% は対照 3 本の幅 0.14% の外
  - 機序（ソース `v1/spec_decode/llm_base_proposer.py:440`・`config/speculative.py:457`）: A は MTP の draft の greedy の argmax を、各 rank の語彙の局所 argmax ＋ 小さい all-gather に替えるだけ。draft のトークンは同じ（同着を除く）で、出力の分布は rejection sampling が保証する → **答えの分布を変えない速さだけの手**。profiler の all-gather 8.62 → 5.33 ms（4 rank とも）
  - 留保: 補正係数は別の実験（exp141）の推定・共通の本の比較は 1 窓 n = 16。R +2.6% のうち kernel で説明できるのは半分程度（kernel 合計 −1.4%）
  - P2 ÷ P の生成は −2.4%（−1.2% は平均に対する値だった・訂正）
- K: KV 12.32 GiB = 1,279,300 tokens（P の +15.5%）で起動し、2 回目の graph の捕捉で OOM。OOM の時点で graph の pool は 22 MiB だけ = 捕捉の前に装置が埋まっていた。**事前登録 3 の nvidia-smi**: P 21,879 MiB（21.37 GiB）・A / P2 22,049 MiB → 1 枚の空きは ~0.5〜0.66 GiB しか無い → util 0.92 のまま +15% は起動しない（SOFT）。**残りの空き ~0.5 GiB（KV +3〜4%）を `--kv-cache-memory` で取る手は未測定で閉じていない**
- T2: KV は 1 サーバ 241,301（2 本で P の 0.44）。L7 と T2 は背景が同じ 6 本 → 同じ同時数で client 106.5 対 161.2 tok/s（0.66）・空でない本 1 本 21.2 対 26.9（0.79）= 害は KV だけでなく同じ同時数の 1 本の速さでも出る → 閉じる（SOFT）
- **閉じるのは「NCCL の env 単独（測った 24 設定）と TP4 に強制した custom AR は gate −15% に届かない」まで**（SOFT・L4×4 PCIe・NCCL 2.29.7・vLLM 0.32）。通信の軸全体は閉じない（A は歩の線を越えた・F は未実行・量子化した all-reduce は未測定）。3 session 目なのは base・nthr512・ca4 など 1 本目の設定だけ。ctaeff・p2poff はログに「set by environment」が無い = 読まれたか不明。再開条件: NVLink のある機・NCCL の版が変わる
- F: 起動のログに `No supported CUDA architectures found for major versions [9, 10, 12]` → `AllReduce fusion pass is disabled` = **融合は一度も走っていない**（F は P の 3 本目の反復）→ この FlashInfer の build と sm89 では検証できない
- L7B: R 1.008（線 1.015 の下）・機序 rank 0 で −4.4%。生成 1.033 は受理の差由来。ideas の BUFFSIZE の保留はこの run で答えが出た（+0.8%・線の下）

## 即時監査（agent・2026-10-31・結果の節）

| 指摘 | 処置 |
|---|---|
| A の「得は見えない」「足すもの無し」は事前登録④（空の本の汚れ）を当てていない。補正すると受理の線の上・共通 16 本で +2.5% | **受け入れ** → 読みを直した。ソースで A が答えの分布を変えないことを確かめて追記した。**11-01 の版の候補の第一**に戻す |
| 「通信の軸は閉じる」は広すぎる・再開条件が無い・ctaeff / p2poff は env が読まれたか不明 | **受け入れ** → 範囲を「NCCL の env 単独 24 設定と TP4 の custom AR」に狭め、再開条件を書いた。results も直す |
| K の機序（graph の捕捉で OOM）は生ログと合わない・事前登録の nvidia-smi を書いていない・残り ~0.5 GiB は閉じていない | **受け入れ** → 直した。`--kv-cache-memory` で +3〜4% は ideas へ（保留） |
| F は融合が一度も走っていない（起動ログ） | **受け入れ** → 「未実行・sm89 では検証できない」に直した |
| T2 の帰属（KV だけでない・同じ同時数の L7 に 0.66） | **受け入れ** → 直した（判定は害のまま） |
| P2 ÷ P の生成 −1.2% は基準が揃っていない（−2.4%） | **受け入れ** → 訂正 |
| L7B で ideas の BUFFSIZE の保留に答えが出た | **受け入れ** → 本文に書いた。ideas も直す |
