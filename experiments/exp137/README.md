# exp137 — L4×4 の直答の生成速度: 本番のサーバ（exp134）に、vLLM の既定のままの knob を 1 つずつ足す（TRITON_ATTN の full graph・FlashInfer のサンプラー・prefill の塊 8192・長い文脈の対）（commit 専用・Submit しない）【10-27 生成・CPU テスト 20 passed・事前登録 → 10-27 06:10 UTC push → **完了: 3 つとも本番の候補に届かず → 本番の起動は変えない（TRITON R 0.834 = 閉じる SOFT・サンプラー / 塊 8192 は P21b 比 ~1.00 で得なし）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp092](../exp092/README.md): 同じリグ・同時と MTP の段数。揺れ 0.1%。ベンチの 1 本 19.7 対 本番 17.11 tok/s の食い違いは未解決
> - [exp095](../exp095/README.md) / [exp062](../exp062/README.md): 版と KV の dtype
> - [exp025](../exp025/README.md): 通信は 1 歩の ~19%
> - [tensorrt-llm](../../wiki/research/external/tensorrt-llm-2026-10.md): 1 歩 ~98 ms のうち ~60 ms は重みの帯域以外
>
> 方向: ユーザー（10-27）「vLLM の更新で速度に関わる内容が出てるとか、設定してないパラメータがあるとかは？」→「進めよう。速度軸で試せるものは試しといたほうがいい」「spark はダメ寄りなので、おそらく 27B でいく」

## 何を見つけたか（vLLM 0.30.0 のソースと exp134 の commit のログ・CPU）

- **vLLM の新しい版は無い**（PyPI の最新は 0.32.0 = 10-18。0.31 / 0.32 は測り済み）
- **本番は CUDA graph の全体を使えていない**:
  - ログに `CUDAGraphMode.FULL_AND_PIECEWISE is not supported with spec-decode for attention backend FlashInferBackend (support: UNIFORM_SINGLE_TOKEN_DECODE); setting cudagraph_mode=PIECEWISE` が出ている
  - FlashInfer が MTP の検証（1 本 3 トークンの uniform batch）を graph に載せられるのは trtllm の経路だけ（`flashinfer.py` の `get_cudagraph_support`）で、L4（sm89）では使えない → 64 層のうち full attention 16 層の attention は毎歩 graph の外で回る
  - あわせて `Fused multi-step draft decode is not supported by attention backend(s) FLASHINFER; falling back to rebuilding attention metadata between draft steps`
  - **TRITON_ATTN は `AttentionCGSupport.ALWAYS`・`supports_draft_decode_metadata_update = True`**、GDN は UNIFORM_BATCH → FULL_AND_PIECEWISE が残り、fused draft も使える見込み。L4 で MTP ＋ TRITON の速さを測った記録は無い（TRITON は本番の予備の variant 2 にあるだけ）
- **FlashInfer のサンプラーを切っている**: 本番の `start_server` が `VLLM_USE_FLASHINFER_SAMPLER=0` を付けている（exp010 の `-lcuda` のリンク失敗の回避）。いまは `LIBRARY_PATH` のリンクで FlashInfer の JIT が通っている（本番の attention は FLASHINFER）→ サンプラーを戻せる可能性。語彙 248k に top_k 20 / top_p 0.95
- **chunked prefill の塊が 2048**: L4（24 GB）の既定（`arg_utils.py`: 70 GB 未満の GPU は OPENAI_API_SERVER = 2048）。ログに `max_num_scheduled_tokens is set to 2048 … may lead to suboptimal performance` と出ている
- **async scheduling はすでに有効**（既定 None → MTP は `EagleModelTypes` に入り、multiproc の executor も対応 → 自動で True）。触る knob は無い
- PP 2 × TP 2 は今回は入れない: V1 の model runner は async scheduling と PP を併用できず（`max_concurrent_batches`）、async が切れる。KV の配置も変わり、1 因子にならない（記録だけ）

## 設計（[build_bench.py](build_bench.py) → `notebooks/exp137_vllm_knobs_bench_l4.ipynb`・kernel `hiranorm/arc-agi2-exp137-vllm-knobs-bench-l4`）

- **リグ**: exp060 の `speed_bench_main.py` の写し（[speed_bench_main.py](speed_bench_main.py)）に、exp137 の差分 4 つを足した
  - ①サーバの名前を `q27b_base` にし、`{LORA_DIR}` を sha を照合した adapter に置き換える → 要求（model `q27b`）は本番と同じく全部 adapter を通る
  - ②腕の env の sampler の指定を `0` で潰さない
  - ③腕ごとにスロットの列を指定できる（重複は先頭に `(k)` = prefix を共有させない）
  - ④起動の行に cudagraph_mode・fused draft・scheduled tokens・sampler・async・LoRA を足す
- **負荷**: exp036 / exp060 / exp092 と同じ trace pack（sha b4552a2735c3）
  - 直答のプロンプト（xhigh）＋ 実際の思考の頭 0〜48k
  - 既定の 21 本は exp092 の M2_21 と同じ本（文脈の平均 32.7k・計 0.69M）
  - **長い文脈の腕は、思考の頭 ≥ 21k の 14 本 × 21（7 本は 2 回目）**: 文脈の平均 40.5k・計 0.85M ＋ 窓の伸び ~0.15M ≈ 容量（1.10M）の 0.91 = 12h の後半の満杯に近い attention の読み
- **サーバ**: 本番（exp134 の variant 0）と同じ
  - util 0.92・prefix cache あり・FP8 KV・MTP 2・同時 21・窓 106,496
  - chat template の形式 openai・tool parser qwen3_coder・prompt tokens の詳細・**LoRA sft132（sha 99c0e59b1e1a）**
  - 予備の backend には落とさない（起動しなければ start_failed）

| 腕 | 因子（本番との差） | スロット | 役割 |
|---|---|---|---|
| P21 | なし | 既定 | 対照・R の分母 |
| T21 | `--attention-backend TRITON_ATTN` | 既定 | MTP の検証を graph の全体に・fused draft |
| S21 | env `VLLM_USE_FLASHINFER_SAMPLER=1` | 既定 | サンプラー |
| B21 | `--max-num-batched-tokens 8192` | 既定 | prefill の塊（prefill の秒数も） |
| PL21 | なし | 長い | 長い文脈の対の対照 |
| TL21 | `--attention-backend TRITON_ATTN` | 長い | 長い文脈で TRITON の attention の kernel が負けないか |
| P21b | なし | 既定 | 繰り返し（揺れ・時間の変化） |

- **所要**: 7 腕 × ~20〜25 分 ＋ install ≈ 2.6h（上限 3.4h）→ L4×4 のクォータ ~5.2h（上限まで使えば 6.8h）
- CPU テスト [test_exp137.py](test_exp137.py)（20 passed）。見ているもの:
  - 腕の並び・1 因子（引数の差の集合）・本番の引数（util・窓・prefix cache・FP8・MTP 2・名前）
  - LoRA の置換・env・sampler を潰さない
  - スロットが pack にある・既定は pick_slots(21)・長い本の KV ≤ 0.95 × 容量・重複の印
  - metadata（docker / model / wheelhouse / adapter は exp134 と同じ）・compile・1 MB 未満（848 KB）
- 実施前レビュー: 対象外（学習コードではない・[review-and-audit](../../.claude/rules/review-and-audit.md)）。リグの差分は CPU テストで押さえた

## 事前登録（2026-10-27・push の前）

grep: `grep -rln "TRITON_ATTN.*速\|FLASHINFER_SAMPLER=1\|max-num-batched-tokens 8192\|PIECEWISE" wiki/ experiments/*/README.md <memory>/`
→ 記録は次の 3 つだけ。**MTP ＋ TRITON・サンプラー・prefill の塊を、腕として測った記録は無い**
- PIECEWISE: exp060 / exp062 / exp095 で「FlashInfer の制約」と記録しただけ
- TRITON: 予備の variant
- `--max-num-batched-tokens 8192`: exp112 の再開条件に出てくるだけ

**主の指標**: R = 腕の tok/s ÷ P21 の tok/s（長い文脈の対は TL21 ÷ PL21）。揺れ ε = |P21b ÷ P21 − 1|（0.01 未満なら 0.01）

1. **TRITON_ATTN**:
   - R(T21) ≥ 1 ＋ 3ε **かつ** TL21 ÷ PL21 ≥ 1 − ε → 本番の候補（提出 kernel の variant 0 を TRITON に）
     - 本番の形の commit で確かめてから Submit する（速さ・関門・同じ 22 キーの上限の数）
   - R(T21) ≥ 1 ＋ 3ε だが TL21 ÷ PL21 < 1 − ε → 採らない（12h の後半で負ける）・記録
   - R(T21) ≤ 1 − 2ε → 閉じる（SOFT・この版・この同時）
   - 間 → 記録だけ
2. **サンプラー**: R(S21) ≥ 1 ＋ 2ε → 本番の候補（env 1 つ）・起動しない / R ≤ 1 → 0 のまま
3. **prefill の塊**:
   - prefill の秒数 B21 ÷ P21 ≤ 0.85 かつ R(B21) ≥ 1 − ε → 本番の候補
   - prefill が縮まない、または R(B21) < 1 − ε → 2048 のまま
4. **候補が 2 つ以上**なら組で本番の commit に入れる。組は測っていない = commit がその検証（検証した状態を出す）

**効果量のモデル**:
- AN020 の速さの表（×1.5 で被覆 ~1.0・+13 点）を線で按分すると、×1.03 ≈ +0.8 点・×1.05 ≈ +1.3 点・×1.10 ≈ +2.6 点（いまは被覆 0.72 で KV 律速 = 速さはほぼ被覆に効く側）
- 閾値 1 ＋ 3ε（ε = 0.01 なら 1.03）は exp092 の揺れ 0.1% の 30 倍
- 揺れが exp092 並みなら、TRITON の得が 3% あれば判定は動く

**副（判定に使わない）**:
- 起動の行: cudagraph_mode が FULL_AND_PIECEWISE になったか・fused draft・async・sampler の行
- KV の容量（TRITON は KV の配置が同じはず）・受理長と位置ごとの受理率
- prefill の秒数（全腕）・preempt（長い文脈の対で 0 か）・起動の秒数

**この計器に負けうる経路は写るか**:
- 写る: 1 歩の速さ（graph の mode・attention の kernel・サンプラー）・prefill の時間・長い文脈の attention の重さ（総量 0.85M まで）・起動の失敗
- **写らない**:
  - ①精度。TRITON の FP8 KV の読み方、サンプラーの実装の違いで、分布が同じとは限らない → 本番の形の commit の当たり（同じ 22 キー）と LB で見る
  - ②12h の後半の KV の圧（preempt）・prefix の当たり方の変化
  - ③LoRA ＋ FULL graph の組の数値（commit の lp_diff で見る）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp137-vllm-knobs-bench-l4` v1 commit | 上の 7 腕 | 10-27 06:10 UTC push（ユーザー「20h 残っている。push していい」）→ **COMPLETE**（~2.6h・クォータ ~5.2h・全腕 ok）・一次データ [runs/kaggle_v1/](runs/kaggle_v1/)（speed_bench.json・kernel のログ・各腕の起動ログの頭） |

## 結果（10-27・[runs/kaggle_v1/speed_bench.json](runs/kaggle_v1/speed_bench.json)）

全腕 status ok・予備に落ちた腕 0・prefill の打ち切り 0（`slots_without_first_token` 0）・preempt 0・窓 300 s。

| 腕 | tok/s | R（÷ P21） | ÷ P21b | 受理長 | KV の容量 | prefill | 起動 |
|---|---|---|---|---|---|---|---|
| P21 | 397.9 | 1.000 | 1.038 | 2.40 | 1,097,313 | 531 s | 550 s |
| T21 | 331.8 | **0.834** [0.813, 0.855] | 0.865 [0.841, 0.893] | 2.41 | 1,054,175（−3.9%） | 566 s | 410 s |
| S21 | 382.2 | 0.961 [0.934, 0.987] | **0.997** [0.972, 1.020] | 2.38 | 1,097,313 | 536 s | 530 s |
| B21 | 381.9 | 0.960 [0.939, 0.980] | **0.996** [0.968, 1.025] | 2.40 | 1,070,352（−2.5%） | **531 s（1.00 倍）** | 440 s |
| PL21 | 359.5 | — | — | 2.37 | 1,114,837 | 646 s | 170 s |
| TL21 | 326.6 | TL ÷ PL **0.908** [0.882, 0.937] | — | 2.39 | 1,071,700 | 692 s | 150 s |
| P21b | 383.4 | 0.964 [0.934, 0.991] | 1.000 | 2.39 | 1,114,837 | 526 s | 170 s |

- 区間 = 同じ 21 スロットの対（スロットの番号は全腕で同じ）の 95% bootstrap（2,000 回・窓の中のスロットごとの生成トークン）。**スロットの揺れだけで、run の間の揺れは覆わない**（同じ設定の P21b ÷ P21 が 0.964 [0.935, 0.990] で 1 を含まない）
- 受理長 = 窓の中の (accepted ÷ drafts) ＋ 1
- **処置が届いたか**（起動ログ）:
  - T21: `cudagraph_mode` は FULL_AND_PIECEWISE のまま（PIECEWISE への格下げの警告なし・`Capturing CUDA graphs (FULL)` の行あり）→ full graph は入った。fused draft は「not supported」の fallback の行が無いことだけ（使われたことを示す行は無い）
  - S21: `FlashInfer top-p/top-k sampling disabled` の行が消えた → サンプラーは FlashInfer に（起動も通った）
  - B21: `max_num_batched_tokens=8192`・`max_num_scheduled_tokens is set to 2048` の警告が消えた → 塊は 8192 に
- **揺れ ε = |P21b ÷ P21 − 1| = 0.036**（exp092 の 0.1%・exp095 の ~0 より大きい）
  - 大半は計器の交絡（即時監査で訂正）: 窓の中に入った差し替えの本の prefill の量が腕ごとに違う（`window_prompt_tokens` が P21 9,775・P21b / S21 / PL21 22,337・B21 27,102）。prompt が届いた 10 s 区間は生成が 150〜300 tok/s に落ちる
  - その区間とその直前を除いた tok/s: P21 407.7・T21 339.6・S21 402.6・B21 412.6・PL21 378.2・TL21 338.8・P21b 403.7 → P21b ÷ P21 = 0.990 = 残りの drift は ~1%（exp060 の 0.7%・exp092 の 0.1% と同じ桁）
  - 当初は「1 番目の腕だけ速い（温度・クロック）」と書いたが、上で 3.6 pt のうち ~2.6 pt が説明できる。温度の仮説を直接否定するデータ（nvidia-smi）は無い

## 判定（事前登録どおり）

1. **TRITON_ATTN**: R(T21) = 0.834 ≤ 1 − 2ε = 0.928 → **閉じる（SOFT・vLLM 0.30.0・L4×4・MTP 2・同時 21・FP8 KV・LoRA r16）**
   - P21b を分母にしても 0.865、長い文脈の対でも 0.908 = どの分母でも負け
   - full graph は入ったのに遅い。TRITON の 1 フラグで graph の mode・fused draft・attention の kernel・KV の配置がまとめて変わるので、どれが負けの源かは分けられない（attention の kernel が重い、は推定の 1 つ・kernel ごとの時間は測っていない）
   - 区間を除く方式でも T ÷ P = 0.833・T ÷ P21b = 0.841。prefill も遅い（1,212 対 1,292 tok/s）
   - KV の容量も −3.9%（cold 同士の T21 ÷ P21、warm 同士の TL21 ÷ PL21 で同じ）。**原因は不明**: graph の capture のメモリは FlashInfer 1.65 GiB 対 TRITON 1.68 GiB で差 0.03 GiB しかなく、`Available KV cache memory` の差 0.42 GiB は capture の外（profile のピークなど）で生じている
   - 再開の条件: sm89 で FlashInfer が MTP の検証を full graph に載せられる版が出たとき（そのときは TRITON でなく FlashInfer のまま full graph になる）
2. **サンプラー**: R(S21) = 0.961 ≤ 1 → **0 のまま**
   - ただし P21 は揺れの側に寄っている。P21b を分母にすると 0.997 [0.972, 1.020] = 得も損も見えない
   - 「サンプラーは遅い」とは読まない。「得がない」まで（区間を除く方式でも S ÷ P21b 0.997）
   - 注: 関門 1 ＋ 2ε = 1.072 は ε が膨らんだ分だけ厳しすぎ、+3% の得でも越えられなかった。結論は関門ではなく点推定 ≈ 1.00 に支えられている
3. **prefill の塊 8192**: prefill の秒数 B21 ÷ P21 = 531 ÷ 531 = **1.00 > 0.85** → **2048 のまま**
   - tok/s は P21b 比 0.996 = 得なし。KV の容量は −2.5%（cold 同士・同じ設定でも cold と warm で 1.6% 動く）
   - **prefill 中の decode が 1/4 に減る**: 起動の後、全スロットが最初のトークンを出すまでに生成された量（`generated_before_ready`）が P21 13,282 → B21 3,236。1 歩が ~4 倍長くなり、12h の本番では prefill のたびに decode が止まる損の側 → 2048 の方が良い側
   - prefill が塊の大きさで縮まない → この負荷の prefill（0.69M トークン・~1,300 tok/s）は塊の 2048 で詰まっていない。KV の側でもない（prefill 中の KV usage は 0.02〜0.80・running は ~25 s に 1 本ずつ P21 と B21 で同じ軌跡）→ 演算の側が残る（内訳は測っていない）
4. 候補 0 → **次の提出 kernel に足す knob は無い**。提出版は「vLLM 0.32 FP8（ユーザー 10-27 の決定）＋ 起動の引数は exp134 のまま」

## 副（記録）

- **P21（LoRA r16 あり）397.9 対 exp095 の M2_21（LoRA なし）413.8**: 0.962 倍（P21b 基準で 0.927）。exp095 の M2_21 は util 0.94・prefix cache なし・graph 64 で、本 run（util 0.92・prefix cache あり・graph は既定）とはサーバの設定も日も違う → LoRA の損とは読めない（交絡は ε より大きい）。測るなら同じ kernel の中で LoRA なしの腕を置く
- **長い文脈の重さ**: PL21 ÷ P21b = 0.938（区間を除く方式で 0.937）= 文脈の平均 32.7k → 40.5k で 1 歩 ~6% 遅くなる（FlashInfer）。TRITON は TL21 ÷ T21 = 0.984 [0.945, 1.024]（区間を除く方式で 0.997）
  - 限定: 窓の中の KV usage は PL21 で 0.68〜0.78 = 差し替えで長い本が抜け、設計の「容量の 0.91」には届いていない。実際の文脈は名目の 40.5k より短い
  - **= 文脈が長いほど TRITON の負けは縮む**（短い 0.833〜0.865 → 長い 0.896〜0.908・drift の 1% より大きい）。TRITON の不利は文脈に比例しない部分が大きい側と読める（何の部分かは測っていない）
  - 2 点の線で延ばすと、TL ÷ PL が 1 に届くのは文脈の平均 ~54〜56k（区間を除く値）。同時 21・KV 1.10M での 1 本の平均の上限 ~52k とほぼ重なり、TL ÷ T の区間を入れると交点は広く動く → **12h の後半で交わるかは言えない**（即時監査で格下げ）
  - 閉じる判定は変えない（12h の平均の文脈は短い側・KV −3.9% は文脈によらない損）。再開: 長い pack（思考の頭 40〜80k）・差し替えを抑えた条件で P と T の対を 1 組
- 受理長は全腕 2.37〜2.41 = 腕の差は 1 歩の速さの差（受理の差ではない）
- vLLM 0.32 の 1.007 倍（exp095 の自分の揺れと閾値 1.03 で判定済み）は版だけの得なしで、この run とは別の物差し。ユーザーの決定（新しい版に上げる）は「速さの得」ではなく「後半の差の懸念」と「新しい版の修正を取り込む」理由で、この結果と矛盾しない。0.32 で本番の起動が通るか・同じ 22 キーの上限の数・lp_diff は commit で確かめる

## 次の手

- 提出 kernel を vLLM 0.32 FP8（exp095 の private wheelhouse）＋ exp134 の起動の引数で組む → commit（速さ・関門・同じ 22 キーの上限の数・lp_diff）→ Submit
- 速度の軸で残っているのは ideas の「FP8 の行列積を Marlin から Triton の W8A8 へ」（未測定）。このリグの 1 腕（~20 分）で測れる。**差し替えの prefill を窓の外に寄せる**（max_tokens を窓より長くとる等）か、prompt が届いた区間を除く tok/s を併記する（先頭の腕の効果は ~1% 以下で、捨ての腕を足しても ε はあまり縮まない）

## 即時監査（agent・2026-10-27）

| 指摘 | 処置 |
|---|---|
| ε 0.036 の原因を「1 番目の腕だけ速い（温度）」としたが、窓の中の差し替えの prefill の量（`window_prompt_tokens` 9,775 対 22,337〜27,102）で ~2.6 pt が説明でき、区間を除くと P21b ÷ P21 = 0.990 | 受け入れ → 本文・results の行を「計器の交絡（差し替えの prefill）」に直し、次の手を「差し替えを窓の外に」に替えた |
| TRITON の KV −3.9% を graph の capture に帰したが、capture の差は 0.03 GiB・Available の差 0.42 GiB は capture の外 | 受け入れ → 「原因は不明」に |
| 長い文脈の外挿「12h の後半でも交わらない」は、交点 ~54〜56k が上限 ~52k と重なり言えない | 受け入れ → 格下げ（「言えない」・再開の条件）。閉じる判定は変えない |
| 「kernel の起動」を固定費の候補に挙げたのは full graph の機序と逆向き | 受け入れ → 候補から外した |
| 「TRITON の attention の kernel が重い」は、1 フラグで graph の mode・fused draft・kernel・KV の配置がまとめて変わるので分けられない | 受け入れ → 推定の 1 つに格下げ |
| fused draft は fallback の行が無いことだけ | 受け入れ → 書き方を限定 |
| bootstrap の区間は run 間の揺れを覆わない（P21b ÷ P21 の区間が 1 を含まない） | 受け入れ → 区間の注に明記 |
| サンプラーの関門 1 ＋ 2ε = 1.072 は ε の膨らみで厳しすぎ、結論は点推定 ≈ 1.00 に支えられている | 受け入れ → 判定の注に |
| 塊 8192 で prefill 中の decode が 1/4（`generated_before_ready` 13,282 → 3,236）・prefill は KV の側でもない | 受け入れ → 判定 3 に足した（2048 の側を強める） |
| PL21 ÷ (P21, P21b の平均) 0.920 は膨らんだ P21 で引かれている・PL21 の窓の KV usage は 0.68〜0.78 で設計の 0.91 に届かない | 受け入れ → 0.938（~6%）に直し、限定を足した |
| P21 対 exp095 の M2_21 の 0.962 は「ε の内」ではなく（0.038 > 0.036）、util・prefix cache・graph も違う | 受け入れ → 交絡を明記 |
| 0.32 の 1.007 をこの run の揺れで測るのは物差しの混同 | 受け入れ → 書き換えた |
| 所要 ~2.2h は誤り（~2.6h・クォータ ~5.2h） | 受け入れ → 直した |
| 確かめられなかった: 0.30 のソースの主張・async の有効の行・温度の直接のデータ・AN020 の効果量 | 保留（判定に効かない。ソースの主張は 10-27 のセッションで vllm030 のソースを読んで書いたもの） |

## 追記（10-27・ユーザー「TRITON で KV の容量が減った理由を深掘りしたい」）

### TRITON の KV −3.9% = CUDA graph のメモリの「見積もり」が 0.43 GiB 大きい（実際の capture は +0.03 GiB だけ）

- vLLM 0.30 は KV の容量を決める前に、CUDA graph のメモリを**見積もって先に差し引く**（`gpu_worker.py` の `determine_available_memory` → `profile_cudagraph_memory()`・既定 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`）
  - KV = util × 全体 − (重み ＋ profile の山) − **graph の見積もり**
  - 見積もり = モードごとに 2 本だけ試しに capture し、「1 本目 ＋ 2 本目 × (本数 − 1)」をモードごとに足す（1 本目はモードの間で max）
- 起動ログの行（`The current --gpu-memory-utilization=0.9200 is equivalent to ... without CUDA graph memory profiling`）から見積もりを逆算した（L4 の全体 ~22.5 GiB で換算）:

| | 見積もりの util 換算 | 見積もり | 実際の capture（`Graph capturing finished ... took`） | 見積もり − 実際 |
|---|---|---|---|---|
| FlashInfer（P21 / S21 / B21 / PL21 / P21b） | 0.92 − 0.8450 = 0.075 | ~1.69 GiB | 1.65 GiB | ~+0.04 |
| TRITON（T21 / TL21） | 0.92 − 0.8260 = 0.094 | ~2.11 GiB | 1.68 GiB | **~+0.43** |

- 見積もりの差 ~0.43 GiB ≈ Available KV の差 0.42 GiB（10.57 → 10.15）= **容量の差はほぼ全部この見積もりで説明がつく**。即時監査の「capture の外」は半分正しい（実際の capture の外・見積もりの中）
- TRITON は FULL の graph（decode の 63 トークン = 21 本 × 3 の uniform batch など 2 本）が PIECEWISE の 44 本に加わる → 見積もりに FULL の項が足される。実行時は同じ pool を重ねて使うので、実際の capture は +0.03 GiB しか増えない
  - どの項（FULL の 1 本目か 2 本目か）が大きいかは DEBUG のログにしか出ず、確かめていない
- **本番（FlashInfer）への含意**: 見積もりと実際の差は ~0.04 GiB → 見積もりを切って util を上げても KV はほぼ増えない（本番の経路に取り残しは無い）
- TRITON の側は util を +0.019 上げれば容量は戻るが、1 歩が 17% 遅いので判定は変わらない

### 副産物: cold と warm の起動で KV が 1.6% 違う = torch.compile の cache

| | cold（cache なし: P21・T21・S21・B21） | warm（同じ設定の 2 回目: PL21・TL21・P21b） |
|---|---|---|
| torch.compile | 104〜108 s | 0.8 s |
| 初回の profile / warmup の run | 94〜99 s | 1.8 s |
| graph の capture | 39〜45 s | 22〜23 s |
| Available KV（FlashInfer） | 10.57 GiB | **10.74 GiB（+0.17・+1.6%）** |
| Available KV（TRITON） | 10.15 GiB | 10.32 GiB（+0.17） |

- **本番の hidden の rerun は毎回 cold**（新しい container）。compile の cache（`/root/.cache/vllm/torch_compile_cache`・Triton の cache）を dataset で持ち込めば、起動 ~200 s 短縮（12h の ~0.5%）と KV +1.6% の見込み → ideas
- 負け筋: 版・設定の hash が合わなければ vLLM は compile し直すだけのはず（安全側）。壊れた / 合わない AOT の成果物で落ちる経路は未確認 = commit で確かめる。版を 0.32 に上げる（exp140）ので、作るなら 0.32 の commit の cache から
