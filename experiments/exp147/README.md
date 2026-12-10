# exp147 — L4×4: vLLM 0.32 に PR #60532 を当てる（MTP の検証を FlashInfer の fa2 decode に回し、CUDA graph を PIECEWISE から FULL に）＋ 窓の後に torch profiler（commit 専用・Submit しない）【10-28 生成・CPU テスト 33 passed・事前登録 → 10-28 push → **完了: R 1.015・KV −5.6% = 間 → 本番は 0.32 の素のまま**／profiler で 1 歩の内訳: **all-reduce 27%・Marlin 26%・attention 19%**・PR の後も attention の kernel は同じ（FlashInfer の prefill の kernel）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp137](../exp137/README.md): 本番は L4（sm89）で `FULL_AND_PIECEWISE is not supported with spec-decode for attention backend FlashInferBackend (support: UNIFORM_SINGLE_TOKEN_DECODE); setting cudagraph_mode=PIECEWISE`
>   - 再開の条件は「sm89 で FlashInfer が MTP の検証を full graph に載せられる版が出たとき」
>   - TRITON_ATTN は full graph でも 0.834（kernel・KV の配置・fused draft がまとめて変わった）
> - [exp141](../exp141/README.md): 同じリグ・同じ負荷。対照の揺れは drafts の歩で 0.5%
> - [exp146](../exp146/README.md): Triton の W8A8 ＋ profiler。この run のために止めた（結果なし）
> - vLLM の PR [#60532](https://github.com/vllm-project/vllm/pull/60532)（10-22 に merge・0.32 には入っていない）
>
> 方向: ユーザー（10-28）「vLLM の nightly も見てない」→ #60532 を見つけた →「exp146 を止めて P / F で出し直す」→ クォータの残り 1h50m 以上

## PR #60532 の中身（PR の本文と diff）

- **何をするか**:
  - SM90 より前の GPU では、FlashInfer に XQA / trtllm-gen の decode が無い。そのため、MTP の検証（1 本あたり 1 ＋ 段数のトークン）は prefill として分けられ、graph が PIECEWISE に落ちていた
  - FlashInfer の fa2 の tensor core の decode は、0.7.0.post1 から一様な複数トークンの query（`q_len_per_req`）を graph で回せる（flashinfer#3871）
  - PR は検証の query をこの経路に送り、`UNIFORM_BATCH` を報告する（FULL の decode graph）
- **PR の実測**（SM80・Qwen3.8-27B NVFP4・NVFP4 KV・MTP 3 トークン・batch 1・greedy 256 トークン）:
  - TP1: 73.6 → 108.1 tok/s
  - TP2: 61.0 → 83.1 tok/s
  - 出力は同一で、受理も同じ。MTP ありでは KV が ~0.05 GiB 減る
- **0.32 に当てる**:
  - 変わるのは `vllm/v1/attention/backends/flashinfer.py` の 1 本だけ（+44 / −9）。0.32.0 の元に 13 の塊が全部当たった
  - 足した行・消した行は PR と一致（テストで照合）。元・当てた版・diff は [patches/](patches/)
  - FlashInfer は 0.32 が固定している 0.7.0.post1 で、`q_len_per_req` に対応している（wheel の `decode.py` で確認）
  - 本番のログでは、GDN の spec decode はすでに `GDN spec decode kernel: cuda`（fused）。PR #60896 は当たらない

## 仮説と効果量

- 本番の 1 歩 ~127 ms（exp141）のうち、full attention の 16 層は graph の外で回っている。graph が 17 以上の断片に切れ、CPU からの起動と FlashInfer の prefill の経路の plan が毎歩かかる
  - FULL にすると、これが 1 回の replay になる。attention も prefill の kernel から decode（fa2・q_len 3）の kernel に替わる
- 見込み:
  - batch 1 の +36〜47% は、起動の費用が大きい側の数字。同時 21（1 歩 63 トークン）では、重みの読み出しと通信が大きく、得は縮む
  - 見込みは +5〜15%（根拠は弱い・1 歩の内訳は未測定）
  - AN020 の按分では、×1.05 ≈ +1.3 点、×1.10 ≈ +2.6 点
- 負け筋:
  - fa2 の decode の kernel が、長い文脈（平均 27.5k）× q_len 3 で prefill の kernel より遅い
  - FULL graph の capture のメモリで KV が減る
  - FP8 KV × fa2 × q_len > 1 は、PR では NVFP4 KV でしか確かめていない → 数値が壊れていれば受理長が落ちる（副の指標で見る）
  - LoRA ＋ FULL graph の組

## 設計（[build_bench.py](build_bench.py) → `notebooks/exp147_fa2_spec_decode_bench_l4.ipynb`・kernel `hiranorm/arc-agi2-exp147-fa2-spec-decode-bench-l4`）

- **リグ** [speed_bench_main.py](speed_bench_main.py) = exp146 の写し（exp141 の負荷 ＋ 窓の後の profiler）＋ `set_vllm_files`:
  - 起動の前に、腕の指定どおり site-packages の `flashinfer.py` を書き換える（F = PR の版・P = 元に戻す）
  - 初回に、元のファイルの sha が手元の 0.32.0 の wheel と同じかを照合する（違えば止める）
  - pyc を消す。腕ごとに書いたファイルの sha を記録する
  - 記録: graph の capture の記述子（`Capturing CUDA graphs (…)`）と、PIECEWISE への格下げの警告の数 = **処置が届いたか**
- **負荷**: exp141 と同じ。背景 20 本（ignore_eos・文脈の平均 27.5k）＋ 注入 10 本（計 71,323 トークン）
  - 窓は 300 s（exp141 は 360 s）で、注入は窓の 6〜276 s に 30 s ごと
- **サーバ**: 本番（exp140 の variant 0）と同じ。引数は両腕で同一（profiler の設定を含む）

| 腕 | 因子 | 役割 |
|---|---|---|
| P | なし（0.32.0 のまま） | 対照・R の分母・内訳（PIECEWISE） |
| F | `flashinfer.py` を PR #60532 の版に | 処置・内訳（FULL） |

- 揺れ: exp141 の同じリグの対照 2 腕（drafts の歩で 0.5%）→ ε = 0.01（exp146 と同じ扱い）
- 所要: install ~4 分 ＋ 2 腕 × ~22 分 ≈ 50 分 → クォータ ~1h40m（残り 1h50m 以上・ユーザー）
  - `max_hours` 0.9。F は残りが 1,300 s 未満なら始めない。profiler は締切の 10 分前より後は取らない
- CPU テスト [test_exp147.py](test_exp147.py)（**33 passed**）。exp146 のテストに次を足した:
  - 引数は両腕で同じ
  - 差し替えの版 = 元 ＋ PR の diff（行の集合が一致）・要点の行
  - `set_vllm_files` で F は書き、P は戻し、pyc を消し、sha が違えば止める
  - graph の記述子と格下げの警告の数え方（実物の exp141 のログでも確かめた: `['PIECEWISE']`・4）
- 解析 [analyze.py](analyze.py)（exp146 の写しで、T を F に、処置が届いたかを足した）
- 実施前レビュー: 対象外（学習コードではない）

## 事前登録（2026-10-28・push の前）

> grep: `grep -rln "60532\|fa2 の decode\|q_len_per_req" wiki/ experiments/*/README.md <memory>/` → この README だけ。PR #60532 を当てた記録・fa2 の spec decode を測った記録は無い

**主の指標**: R = F の歩の速さ ÷ P の歩の速さ
- 歩の速さ = 窓の `spec_decode_num_drafts_total` の差 ÷ 秒（受理に依らない）

**処置が届いたか**（判定の前提）: F で PIECEWISE への格下げの警告 0、かつ P で > 0。F の graph の記述子に FULL の decode があることも見る

**判定**（ε = 0.01）:
1. **GO（本番の候補）**: 次を全部満たす
   - R ≥ 1.03
   - 処置が届いた
   - KV の容量 ≥ 0.98 × P
   - 受理長の差 ≥ −0.08（数値が壊れていれば受理が落ちる）
   - 計器の前提: preempt 0・背景 20 本とも生存・窓の中で終わった背景 0・注入の error 0
   - → 土曜（10-31 09:00 JST）のクォータのリセットの後、提出 kernel（exp140 の形・0.32）に同じ差し替えを入れて commit する
     - commit で見る: lp_diff（LoRA ＋ FULL graph）・関門・速さ・同じキーの上限の数
     - 通れば Submit
   - **MTP 3 を測り直す理由にもなる**（検証のトークンが増える費用が FULL で変わる）。NVFP4 KV との組はその後
2. **害**: R ≤ 0.98 → 0.32 の素のまま（SOFT・この負荷・この PR の版）
3. **間** → 記録だけ
4. **無効**: 処置が届かない（格下げの警告が残る）、または計器の前提が崩れた → 原因をログで見る

**この計器に負けうる経路は写るか**:
- 写る: decode の 1 歩の速さ（graph・attention の kernel）・注入の prefill の時間・KV の容量・起動の失敗・数値の大きな破綻（受理長）
- **写らない**:
  - ①小さな数値の差（思考の長さ・当たり）。PR は greedy で同一の出力と書いているが、FP8 KV と LoRA では未確認 → GO なら commit の lp_diff と当たりで見る
  - ②12h の後半の長い文脈（5〜9 万）での fa2 の decode の速さ

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp147-fa2-spec-decode-bench-l4` v1 commit | P / F ＋ profiler | 10-28 push（ユーザー「止めて P / F で出し直す」）→ **COMPLETE**（2 腕とも ok・profiler 4 表 × 2）・一次データ [runs/commit_v1/](runs/commit_v1/)（speed_bench.json・analysis.json・起動ログの頭と尻・profiler の表。trace の gz 8 本は `~/exp147_out_tmp/prof_*` だけに置いた・50 MB）→ 返ったら `python3 -I experiments/exp147/analyze.py <speed_bench.json> <out.json> --prof <prof_P> <prof_F>` |

## 結果（10-28・`python3 -I experiments/exp147/analyze.py runs/commit_v1/speed_bench.json …` → [runs/commit_v1/analysis.json](runs/commit_v1/analysis.json)）

| 腕 | drafts の歩 / s | R | /metrics の生成 tok/s | 受理長 | KV の容量 | 注入の prefill（平均） | 起動 | graph |
|---|---|---|---|---|---|---|---|---|
| P | 130.63 | 1.000 | 313.1 | 2.397 | 1,108,097 | 5.71 s | 530 s（cold） | PIECEWISE（格下げの警告 4 = 4 rank） |
| F | 132.55 | **1.015** | 316.7（1.012） | 2.390（−0.007・汚れた比較 = 下） | **1,046,087（0.944）** | 5.60 s（0.981） | 180 s（P の compile cache を使った = PR の効果ではない） | FULL ＋ PIECEWISE（警告 0） |

- **処置は届いた**:
  - F で格下げの警告が 0 になった。FULL の decode graph は 22 / 22 を capture した（2 / 2 はメモリの見積もりの取り込み・即時監査で訂正）。speculator の FULL も prefill 11・decode 8
  - 差し替えたファイルの sha は、P = 元（6ff31ee8）・F = PR の版（c297bc1e）
  - profiler の中で、attention の op（`vllm::unified_attention_with_output`）の呼び出しは 720 → 40 に減った = graph の中に入った
- **計器の前提**: preempt 0・背景 20 本とも生存・窓の中で終わった背景 0・注入の error 0
- 受理長の差 −0.007 は**汚れた比較**（即時監査）: F だけ窓の中で 4k 未満の背景が 2 本（63・1,074 トークン = 空の本）ある。exp141 の 5 腕では、空の本 1 本あたり受理長 +0.038 → 補正後の F − P ≈ −0.08 = 関門の線の上。窓の頭 10 行の平均でも −0.04。**FP8 KV × fa2 × q_len > 1 の数値の健全性は示されていない**
- クライアントの tok/s（0.897）は判定に使わない。ignore_eos の空の本で汚れる（exp141 の即時監査）

## 判定（事前登録どおり）

- **R = 1.015 → 間（1.03 に届かない）。KV の容量も 0.944 で、線 0.98 を割った → 本番は 0.32 の素のまま（GO ではない）**
  - KV の −0.60 GiB / 枚（Available 10.67 → 10.07 GiB）。graph pool の実測は P 0.10・F 0.79 GiB（見積もりは 1.65 / 2.42 で、どちらも実測を ~1.6 GiB 上回る）
  - AN031 の按分（容量 +8% で +1.45 点）では、−5.6% は ~−1 点の大きさ。速さの +1.5% より大きい。**ただしこれは運用点（graph の取り込み 1..120・util 0.92）を固定したときの話**（即時監査）。本番の decode は 63 トークンで、64〜120 の FULL graph は使われない → 取り込みの上限 64 で KV の差がどれだけ縮むかは未測定。受理の低下（上）があれば速さの得も正味 ≈ 0
- PR の batch 1 の +36〜47% は、起動の費用が支配する領域の数字。同時 21 では移らなかった
  - **attention の kernel は PR の後も同じ `BatchPrefillWithPagedKVCacheKernel`**（P 24.3・F 24.4 ms / 歩）
  - FlashInfer の tensor core の decode は、q_len に関係なく prefill の module を使う（`decode.py` の `plan()` 1932〜1995 行・即時監査で行番号を訂正）。trace で template の引数まで同一と確認（MaskMode 1・CTA_TILE_Q 64・bf16 Q・fp8_e4m3 KV が 680 回）
  - 得は graph の起動の分（~2 ms / 歩）だけ。trace: 1 歩の周期 132.7 → 130.7 ms・kernel の合計は不変・GPU の稼働率 P 0.950 / F 0.967 = 同時 21 では graph で取れる上限が ~5% しかない
- 閉じる範囲（SOFT）: vLLM 0.32 ＋ #60532・L4×4・MTP 2・同時 21・FP8 KV・文脈の平均 27.5k
- 再開の条件: ①取り込みの上限 ≤ 64 か util の較正で KV の差が ≤ 2%、かつ空の本を除いた受理長が P と同じ ②MTP 3（検証のトークンが増える）で graph の得が大きくなる場合

## 1 歩の内訳（profiler・記述・判定に使わない）

- 窓の後に 40 歩。背景 20 本が decode、注入なし
- 1 歩あたりの kernel の self の時間（ms・40 歩の平均）。4 rank の差は ±0.5 ms
- `execute_context` の 105.5 / 103.8 ms は target の前向きだけ。kernel の合計 ~126 ms には MTP の draft が入る
- profiler の下の壁時計は遅い（CPU の記録の費用）ので、比率だけを読む

| 項目 | P | F | P の割合 |
|---|---|---|---|
| **NCCL の all-reduce**（RING_LL・1 歩 135 回・1 回 p50 256 µs・他の rank を待つ時間を含む） | 34.6 | 34.8 | **27%** |
| **Marlin の FP8 GEMM**（重みだけ FP8） | 33.3 | 33.4 | **26%** |
| **attention**（FlashInfer の prefill の kernel・1 歩 18 回 = target 16 ＋ MTP 2） | 24.3 | 24.4 | **19%** |
| bf16 の GEMM（lm_head・MTP の head など） | 9.1 | 9.1 | 7% |
| **NCCL の all-gather**（logits・1 歩 5 回 = trace で 5.03 / 0.14 / 1.69 / 0.10 / 1.70 ms） | 8.7 | 8.7 | 7% |
| GDN の decode（fused の MTP の kernel・conv） | 8.0 | 7.9 | 6% |
| LoRA の shrink / expand | 4.9 | 5.0 | 4% |
| サンプラー・norm / act・その他 | 3.3 | 3.1 | 3% |
| 合計 | 126.1 | 126.5 | |

**分かったこと**（解釈・未検証の点を含む）:
1. **通信が 1 歩の 1/3（all-reduce 27% ＋ all-gather 7%）**
   - exp025 v2 の PyNccl graph（40 / 48 行で 0.168 / 0.190 ms / 回）を 60 行へ線形に伸ばすと ~0.224 ms × 135 ≈ 30 ms。観測 34.6 ms はその 1.14 倍 = マイクロベンチと大きく食い違わない（初稿の「exp025 の 2.6 倍」は 16 行と 60 行の別の base の比で、即時監査で取り下げ。753315 と同じ向きという根拠も無い）
   - 経路が SHM かは、この run では確かめていない（NCCL_DEBUG なし・exp025 のマイクロベンチだけ）
   - それでも kernel の時間の 1/3 が通信 = **速さの最大の当て先**
2. **重みの読み出し（Marlin）は 26%** = 実測の HBM の帯域 231 GB/s（exp025）での床 ~29 ms の 1.14 倍。Triton の W8A8（exp146・止めた）の天井は ~4 ms（~3%）（即時監査で訂正: 初稿は仕様の 300 GB/s で床 22 ms・1.5 倍としていた）
3. attention は 19%。長い文脈（平均 27.5k）× 21 本 × q 3。KV の dtype（NVFP4 は読みの量が半分）で動く項
4. all-gather の 8.7 ms のうち、draft の分は `use_local_argmax_reduction`（spec の config・draft の logits を全部集めず、TP の中の局所の argmax だけを集める・0.32 にある・Qwen3_5MTP は LocalArgmaxMixin）で消せる見込み
   - trace の大きさの比（5.03 / 1.69 ≈ 3 = 60 行 / 20 行）から、5 ms が target、1.7 ms × 2 が draft の公算（推論・呼び出し元は未確認）→ **天井 ~3.4 ms / 歩 ≈ 2.6%**

## 次の手

- **土曜（10-31 09:00 JST）のリセットの後、同じリグで**:
  - ①NCCL の env の掃引を、先にマイクロベンチで（exp025 のリグ・TP4・645 KB の all-reduce・`NCCL_PROTO`・`NCCL_ALGO`・`NCCL_MIN_NCHANNELS`・`NCCL_SHM_USE_CUDA_MEMCPY` など・~10 分）
  - ②最良の env と `use_local_argmax_reduction` を、それぞれサーバの腕で（P / N / A / P・~1.5h）
- TP2 × 2（ideas・10-28）は、通信を TP2 の custom all-reduce にする案。ただし、1 枚の重みの読みが倍（Marlin 33 → ~66 ms）になり、相殺の公算 → ①②の後

## 即時監査（agent・2026-10-28）

| 指摘 | 処置 |
|---|---|
| R 1.015・間・処置が届いたことは、drafts の歩と trace の周期（132.7 → 130.7 ms）の 2 つの計器で一致 | 維持。次のリグは P / 処置 / P の順にする（exp148 は P → … → P2） |
| 受理長 −0.007 は、F だけ空の本 2 本で膨らんだ汚れた比較。補正すると ≈ −0.08 = 関門の線の上。FP8 KV × fa2 の数値の健全性は未証明 | 受け入れ → 本文を直した。再開には、空の本を除いた受理を先に測る |
| KV −5.6% →「入れると損」は、運用点（取り込み 1..120・util 0.92）を固定した話。取り込みの上限 64 の対照が無い | 受け入れ → 限定し、再開の条件に足した |
| 「exp025 の 2.6 倍」は別の base（16 行対 60 行）。外挿では 1.14 倍・SHM の経路もこの run では未確認 | 受け入れ → 取り下げた。exp148 のサーバの腕で NCCL_DEBUG=INFO を 1 回 |
| Marlin の床は実測 231 GB/s で ~29 ms（1.14 倍）・W8A8 の天井 ~4 ms | 受け入れ → 直した |
| FULL の capture は 22 / 22（2 / 2 は見積もり）・attention は 1 歩 18 回・decode.py の行番号は plan() の 1932〜1995 | 受け入れ → 直した |
| 起動 180 s は P の compile cache の効果 | 受け入れ → 表に注を付けた |
| **analyze.py の profiler の要約が壊れている**（途中で切れた kernel の名前をキーにして上書き・包みの op を合計に入れる → analysis.json の attention の割合 0.115 → 0.015 は誤り） | 受け入れ → 本文の表は 4 rank の表から手で再計算した値（監査でも一致）。exp148 の analyze.py で直す（行ごとに足す・包みの op を除く）。exp147 の analysis.json の `profile` は読まない |
| use_local_argmax_reduction の天井（≤ ~2.6%）は GO の線 1.03 を構造上下回る | 受け入れ → exp148 の事前登録で、A の線を天井に合わせて決め直す |
| 確かめられなかった: 空の本を除いた受理・all-gather の draft の同定・SHM の経路・上限 64 の graph のメモリ | 保留（exp148 で一部を測る: NCCL_DEBUG・A の腕の all-gather の時間） |
