# exp036 — L4×4 の直答の生成速度を serving の構成ごとに: vLLM / SGLang × MTP × 同時本数 × FP8 GEMM の経路（Kaggle commit 専用・Submit しない）【**第 2 段: vLLM ＋ MTP 2・同時 21 が 418 tok/s（V0b の 1.40 倍・decode だけで 1.37）→ 規則どおり採る。ただし KV の条件②は線上で判定不能・本番で preempt の見込み（即時監査）→ exp037 の commit で量を測る（SOFT）**／第 1 段: 事前登録済み・実施前レビュー「修正後に投入」→ 🔴 1・🟡 6 を直した（CPU テスト all ok）→ 結果: vLLM ＋ MTP 3 が 1.29〜1.33 倍（296.7 → 393.3 tok/s）だが KV の容量が 1.41M → 1.10M・1 要求の固定のかかりが ~4 倍（~7k）で条件②を割る → 同時 17〜19 で測り直す。SGLang の 2 設定は L4 のメモリに収まらず定常運転できなかった（SOFT・この設定に限る）→ 第 2 段（vLLM 4 腕）を push】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp021](../exp021/README.md)（直答の L4×4・vLLM・同時 24 で 266 tok/s・85 分で KV 95%）・[exp016](../exp016/README.md) / [exp017](../exp017/README.md)（SGLang は vLLM と同じ設定でしか比べていない・L4 で KV 753k 対 vLLM 1.41M）・[exp015](../exp015/README.md)（MTP はゲームで 1.06〜1.09 倍・prefix の全外れ）・[AN009](../../wiki/analysis/AN009-2026-10-10-light-arms-under-budget.md)（L4 は被覆が律速 → tok/s がそのまま LB に効く）・[leaderboard](../../wiki/research/competition/leaderboard.md)（10-11: 金の線 41.81・40〜70 の帯は「Qwen3.8 を速く回す」）

## 背景と目的

- 方向（10-11・ユーザー「SGLang の軸は探ってみるか」「SGLang の設計を進めて」・`--max-running-requests` / `--chunked-prefill-size` の問い）: exp016 / exp017 の SGLang は vLLM と同じ設定（同時 24・FP8 KV・MTP なし・radix の extra_buffer・chunked prefill 4096 は既定）で serving だけを替えた比較で、**SGLang に合わせた設定は試していない**。L4 では SGLang の KV が vLLM の約半分（mamba の状態の枠を extra_buffer で 5 倍とる）
- 予算のモデルでは、直答の 27B は L4 の速度で被覆 0.4〜0.5 に削られている（全部回れば ~42〜47・いまの見込み 17〜23）。10-11 の LB で、素の 27B 単体で 26.81 の報告がある → **速度が金の線（41.81）への一番太いレバー**
- 土台の腕は直答（exp021・LB 待ち）を前提に測る。直答は prefix を使い回さない → SGLang の radix の利点（ゲーム向け）は無く、効くのは decode の速さ・MTP・KV の容量

## ソースで確かめたこと（2026-10-11・SGLang 0.5.20 / vLLM 0.30.0 の wheel を読んだ・調査 agent）

- SGLang の MTP: `--speculative-algorithm NEXTN`（EAGLE に解決）・draft は `Qwen3_5ForCausalLMMTP` が同じ checkpoint の `mtp.*` を読む・既定 (steps, topk, draft) = (3, 1, 4)・`--speculative-use-rejection-sampling`（topk 1 で分布を保つ）・`--enable-linear-replayssm-spec`（検証の中間の GDN の状態を省く）
- SGLang のメモリ: `--disable-radix-cache` ＋ `--max-running-requests N` で mamba の枠はちょうど N（radix ありの extra_buffer は 1 要求 5 枠）→ KV に回る
- SGLang の FP8 GEMM は sm89 で Triton の W8A8 ブロック（DeepGEMM・CUTLASS は不可）。`SGLANG_FORCE_FP8_MARLIN=1` で重みだけ FP8 の Marlin。vLLM は sm89 でおそらく Marlin（起動の行で確かめる）
- vLLM の MTP: `{"method":"mtp","num_speculative_tokens":3}`・rejection sampler は温度・top_k・top_p の後の分布を保つ（Leviathan）
- L4 用にチューニングした GEMM の config は両方に無い。SGLang の生成トークンの counter は要求の完了時にしか足されない → 窓の速度はエンジンに依らず「受け取った文字列を tokenizer で数える」

## 設計（[speed_bench_main.py](speed_bench_main.py)・[build_bench.py](build_bench.py)・[make_trace_pack.py](make_trace_pack.py)・CPU テスト [test_exp036.py](test_exp036.py) all ok）

- **負荷 = 本番の直答の中盤の再現**（trace_pack_v1・sha 89a7b66215e4）: exp021 の commit は思考が伸びるほど遅くなる（開始 5〜25 分 331 → 65〜85 分 237 tok/s・KV 95%）→ 開始直後の窓では 1.4 倍の過大。各スロットに「直答のプロンプト（xhigh）＋ exp020 の rest88 の実際の思考の頭 g トークン」（g は 0〜48k に均等・全部違うタスク = prefix を共有しない・平均 3.2 万トークン）の生テキストを `/v1/completions`（stream）で渡し、続きを生成（max_tokens = 本番の残り 61,440 − g ＋ 4,096・vLLM の腕は本番と同じく思考の予算 61,440 − g も付ける・温度 1.0 / top_p 0.95 / top_k 20）。早く終わったスロットは予備 16 本（本番の新しい要求と同じくプロンプトだけ・g = 0）で埋め直す
- 腕ごと: 起動 → 暖機 1 本 → 全スロットの最初のトークン（prefill の終わり）→ 60 秒 → **5 分の窓**の tok/s（24 本 × ~11 tok/s × 300 秒 ≈ 8 万トークン・どの腕も同じ入力）。起動の行（KV の容量・mamba の枠・GEMM の kernel・spec）・`/metrics` の系列（受理・running・KV）・preempt / retract の行を残す

| 腕 | エンジン | 同時 | 違い（1 因子） |
|---|---|---|---|
| V0 | vLLM 0.30 | 24 | exp021 の本番のサーバ（TP4・gpu 0.92・窓 90,112・FP8 KV・prefix caching）= 対照 |
| S0 | SGLang 0.5.20 | 24 | radix なし（mamba の枠を同時本数ちょうどに）・mem 0.85・FP8 KV（Triton の W8A8） |
| V1 | vLLM | 24 | V0 ＋ MTP 3 |
| S1 | SGLang | 24 | S0 ＋ MTP（NEXTN 3/1/4・rejection sampling・中間の状態を省く版 → 起動しなければ省かない版） |
| V2 | vLLM | 32 | V1 の同時 32 |
| S2 | SGLang | 32 | S1 の同時 32 |
| S3 | SGLang | 24 | S0 の GEMM を Marlin（重みだけ FP8）に |
| V0b | vLLM | 24 | V0 の繰り返し（kernel の中の揺れ・時間の変化）—— 4 番目に回す（時間切れで飛ばされない） |

起動しないときの予備: vLLM の MTP は `--attention-backend TRITON_ATTN`（exp021 と同じ予備）・SGLang の MTP は中間の状態を省く → 省かない → mem 0.80。サーバが落ちる・生きているスロットが 0 なら空回りせずに次の腕へ

- **第 1 段 = V0・S0・V1・S1 の 4 腕だけ**（10-11 ユーザー「1 回で 7h だと週 4 回しか実験できない」）: 1 腕 ~21 分（起動 7・prefill 6〜9（24 本で 76 万トークン）・待ち 1・窓 5・後始末 1）× 4 ＋ install ~0.3h ≈ **1.7h**（MAX 2.3h・残り 25 分未満なら次の腕を始めない）→ **クォータは L4×4 で 2 倍 = ~3.5h**
- 第 2 段の候補（この版では回さない）: **V2 は回さない** —— vLLM の KV 1,408,000 ÷ 32 = 44k で条件②（≥ 50k）を構造上満たさない。S2（SGLang の同時 32）は S0 の KV の容量 ÷ 32 ≥ 50k なら・S3（Marlin）は SGLang が V0 に競るなら・V0b（揺れ）は第 2 段で並べる
- commit 専用（Submit しない）。誤って Submit されても形式が正しいよう test input を返す提出だけ書く

## 事前登録（2026-10-11・回す前）

> 既存記録の grep（`grep -rln -E "SGLang|MTP|speculative|max-running|disable-radix|Marlin" wiki/ experiments/*/README.md <memory>/`）: exp015（MTP・ゲーム・G4）・exp016（SGLang・G4・ゲーム）・exp017（SGLang・L4・ゲーム・同じ設定）・ideas（直答の L4 で投機的デコード・SGLang の設定を詰める・TP2×2）・research（tensorfold）。**直答の負荷で、L4 で、SGLang に合わせた設定・MTP を測った記録は無い**

- **主の指標**: 同じ kernel・同じ負荷での **R = 腕の tok/s ÷ V0 の tok/s**。揺れの帯 = 第 1 段では V0b を回さないので **±7% を仮に置く**（V0 の窓の速度と exp021 の後半の実測 25〜85 分: 286〜237 tok/s の検算を併記。この帯の外なら V0 の負荷の再現が崩れている疑い）
- **採る腕の条件**（全部満たす腕のうち R が最大）: ①R ≥ 1.15 かつ R − 1 が揺れの帯の 2 倍を超える ②**KV の容量 ÷ 同時本数 ≥ 50k トークン**（本番の後半は 1 要求 ~6 万まで伸びる。exp021 の V0 は 1.41M ÷ 24 = 58.7k で 85 分に KV 95%。50k を割る構成は窓の中では速く見えても後半で preempt / retract する —— この計器はそれを写さない）③窓の中の preempt / retract（`/metrics` の counter の窓の差）が V0 と同じ桁 ④エラーで落ちたスロットが 0
- **読み（LB の見込み）**: 採る腕の速度 ≈ 266 × R（exp021 の全体の値に比を掛ける）を exp021 の表（rest88: 300 → ~17・400 → ~21・560 → ~25・全部回れば ~30）と AN009 に当てる。R = 1.5 なら ~400 tok/s → 被覆 ~0.64
- **次の手**: 採る腕があれば → その構成で直答の L4 提出（exp021 と同じ commit = rest88 の当たりと全体の速度 → Submit）。SGLang なら思考の予算（exp017 の custom logit processor）と preflight を足す。採る腕が無ければ → serving の速度の軸は直答で見送り（SOFT・この 8 構成に限る）。残る手: TP2 × 2（データ並列）・思考の上限 40k（exp022）・RFT で短く（exp034）
- **副（判定に使わない）**: MTP の受理長（vLLM: 1 + accepted ÷ drafts・SGLang: spec_accept_length）・起動の時間・KV の容量と mamba の枠（起動の行）・GEMM の kernel（vLLM は "Selected … Fp8"・SGLang は Triton / Marlin）・prefill の時間（同時 × 3.2 万）・V0 の窓の速度と exp021 の後半（25〜85 分: 286〜237）の差（負荷の再現の検算）
- **この計器に写らないこと**: 精度（MTP は分布を保つ設計。SGLang の直答の当たりは未確認 —— 採るなら次の commit の rest88 で）・SGLang の思考の予算の custom logit processor の重さ（completions には付けない —— vLLM の腕は本番と同じく thinking_token_budget を付ける）・chat completions ＋ reasoning parser の API サーバの CPU の負荷（生の completions で測る）・12h の安定性と後半の preempt / retract（容量の条件②で代用）・新しい要求の prefill が decode に割り込む頻度（本番は 1 要求 ~1.8h に 1 回）・48k を超える思考の区間・hidden

## 実施前レビュー

判定「修正後に投入」（pre-run-reviewer・2026-10-11・🔴 1・🟡 6・🟢 3）→ 全部直した（CPU テスト all ok）。差分は負荷の上限・腕の並び・止め方で、計器の形は同じ → 再レビューはせずに投入する

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🔴 | 一律の max_tokens 12,288 では速い腕ほど窓の中で上限に当たり、予備（1 本 30〜37k）の再 prefill が割り込んで遅く測られる（R = 1.5 で 24 本中 11〜14 本・32 本では予備を使い切る）→ 採否の境の上で R が潰れる | max_tokens = 本番の残り（61,440 − g ＋ 4,096・窓に収まる分）・予備は本番の新しい要求と同じくプロンプトだけ（g = 0・3〜14k）・タスクを重ねない |
| 🟡 | 条件③の preempt をログの一致数で数えていた（SGLang は server_args の 1 行で 4 件・窓に限らない） | `/metrics` の counter の窓の差 ＋ server_args を除いた行の数 |
| 🟡 | サーバが落ちても全スロットが 4xx でも ~24 分空回りし、status ok・0 tok/s で記録 | 両方のループでサーバの生存と生きているスロットを見て、status server_died / no_live_slots で止める |
| 🟡 | V1 / V2 に起動の予備が無い（MTP ＋ FLASHINFER が sm89 で起動しないと 2 腕とも失う） | `--attention-backend TRITON_ATTN` の予備 |
| 🟡 | SGLang の MTP は mem 0.85 で OOM しうる（exp017 の素でも graph の後の空き 0.45 GB） | 最後の予備に mem 0.80 |
| 🟡 | 時間の見込み（prefill 6〜9 分）で V0b（揺れの帯）が最後に飛ばされやすい | V0b を 4 番目に・MAX 4.0h |
| 🟡 | SGLang の wheel の根を lock の sort の先頭で選ぶ（vLLM 側にも lock.txt があると誤選択） | vLLM の wheel の無い lock に絞る |
| 🟡 | 本番の vLLM の要求の thinking_token_budget を付けていない（MTP と予算の経路の組み合わせが写らない） | vLLM の腕に 61,440 − g を付けた。SGLang の予算（custom logit processor）は付けない → 写らないことに |
| 🟢 | pkill -f 'vllm serve' が Linux で親の sh に当たる | `vllm[ ]serve` |
| 🟢 | START_LINES が SGLang の decode の行で埋まる・GEMM の行に当たらない | CUDA graph は capture の行だけ・`W8A8 Block` を足した |
| 🟢 | 予備に同じタスク（prefix の共有）があった | 予備も含めて 80 本すべて違うタスク |

確かめられなかったこと（レビュー）: vLLM の wheelhouse に requirements.lock.txt があるか・SGLang の MTP が mem 0.85 / replayssm で Qwen3.8 の GDN で起動するか・vLLM の MTP ＋ FLASHINFER ＋ FP8 KV が sm89 で起動するか・長い文脈の実際の prefill の速さ・/tmp に venv を 2 つ置く容量・thinking_token_budget が MTP の速度に与える影響。

## 実行

- 2026-10-11: push（`hiranorm/arc-agi2-exp036-speed-bench-l4` version 1）。1 回目の push は 400「kernel のソースは 1 MB 未満」（notebook 1.9 MB）→ notebook に埋める pack を第 1 段の腕が使うスロット（pick_slots(24)）と予備 16 本だけにした（pack sha b4552a2735c3・notebook 0.86 MB・中身は trace_pack_v1 の該当の本と同じことを CPU テストで確認）

## 結果（2026-10-11・Kaggle L4×4・84 分で完走）

一次データ: `runs/v1/`（`speed_bench.json`・`server_*.log`・kernel のログ）

| 腕 | tok/s（窓 5 分） | R（÷ V0） | KV の容量（トークン） | ÷ 同時 24 | 窓の preempt / retract | 備考 |
|---|---|---|---|---|---|---|
| V0 vLLM（exp021 と同じ） | **296.7** | 1.00 | 1,408,000 | 58.7k | 0 | GEMM は Marlin（FP8 は重みだけ）・FLASHINFER・prefill 556 s |
| V1 vLLM ＋ MTP 3 | **393.3** | **1.29〜1.33** | **1,095,111** | **45.6k** | 0 | 受理長 2.87（窓の差: drafts 41,075・accepted 76,984）・max_num_scheduled_tokens が 2048 に下がる警告 |
| S0 SGLang・radix なし | — | — | 1,307,584 | 54.5k | — | **最初の prefill で OOM**（mem 0.85・KV を確保した後 3.31 GB → prefill の graph 2.16 GB → decode の graph の後 0.40 GB で余白が尽きた）→ 落ちて測れず |
| S1 SGLang ＋ MTP（alt 2 = mem 0.80・中間の状態あり） | 272.1 | 0.92 | **516,014** | 21.5k | retract 2 本 | 中間の SSM の状態 3.52 GB / GPU・**同時 9〜12 しか走らず 12〜15 本が待ち**・6 スロットは 900 s で最初のトークンが来ず・窓でトークン 0 のスロット 12・受理長 3.05（窓の平均）。alt 0（中間の状態を省く・mem 0.85 → KV 1,108,815 を確保した後）と alt 1（mem 0.85・KV 658,328）は CUDA graph の capture で OOM |

- **V0 の検算**: 296.7 は exp021 の commit の 25〜45 分（284.6〜285.6）と +4%・同じ KV usage（窓の平均 45.5%）でそろえると exp021 は ~307〜317 で −3〜6% → どちらでも ±7% の内側 = 負荷の再現（本番の中盤）は立つ
- **R の幅**: 窓の中で予備の要求を prefill した量が V0 21.7k・V1 10.7k と違う（窓で終わった要求 V0 6・V1 3）→ prompt throughput 0 の 10 秒行だけで比べると R 1.29。「どの腕も同じ入力」は窓の中では厳密には成り立たない → **R は 1.29〜1.33** と読む。揺れの帯は V0b を回しておらず実測していない（±7% は仮・R − 1 は帯の 2 倍を大きく超えるので判定は変わらない）
- **事前登録の判定**:
  - V1: ①R 1.33 ≥ 1.15・仮の揺れの帯 ±7% の 2 倍を超える ✓ ②**KV ÷ 同時 = 45.6k < 50k ✗**（KV のメモリは 11.97 → 11.36 GiB で 5% しか減っていない —— 減りの大半は 1 トークンのコストの 1.22 倍（block 1568 → 1600・padding layers・draft の KV group が無い警告）。さらに**全スロットの prefill の後の usage × 容量 − 既知のトークン数で、1 要求の固定のかかりは V0 ~1.7k・V1 ~7k**（GDN の状態を投機の段数ぶん持つ構造と整合・ソースは未確認）→ 実効 1 要求 ~38k（V0 ~57k）で、名目の 45.6k より厳しい。窓の中の KV usage も V1 79.6%（V0 45.5%）で毎分 ~1pt 上がる）③preempt 0（V0 と同じ）✓ ④エラー 0 ✓ → **事前登録どおりでは採らない**（窓の中では速いが、本番の後半（1 要求 ~6 万まで伸びる）で KV が先に詰まる見込み）
  - S1: ①R 0.92 ✗・②21.5k ✗ → 採らない。S0: 測れず（OOM）
- **SGLang の読み（SOFT・この設定に限る）**: 測れたのは「L4 の 24 GB でこの 2 設定は定常運転できなかった」まで（エンジンの速さの比較にはなっていない）。SGLang の MTP は GDN の検証用の中間の状態（3.52 GB / GPU）で KV が 516k に削られ、同時の半分しか走らない。初版の「走っている分の 1 本は ~25 tok/s で速い → メモリが足りれば速い可能性」は撤回（同時 9〜12 と 24 の比較で batch が交絡・exp021 の同時 8.6 の 1 本 17.5 に MTP の 1.33 を掛けると ~23 で同じ程度・exp017 も decode は同等）。未測定: 中間の状態を省く版を mem 0.80 で（0.85 は KV 1.11M を確保した後 graph の capture で OOM）・S0 を mem 0.80 か prefill の graph なしで
- **vLLM の MTP の読み**: 1.29〜1.33 倍は「同時 24・KV 1.10M」の窓の値。1 要求の固定のかかり ~7k を引くと、実効 50k には**同時 19 以下**・V0 と同じ実効 ~57k には **~17**（初版の「同時 21 で 52k」は名目の割り算で撤回・gpu 0.95 は +64k で同時 24 では名目でも 48.3k で届かない）。num_speculative_tokens 2 で固定のかかりが減るかは未測定。同時 17〜19 の速度も未測定（1 本は同時が減るほど速くなる）
- 写らないこと（追記）: V1 の prefill は 606 s で V0 の 556 s より 9% 遅い（max_num_scheduled_tokens 2048 の警告と整合）→ 本番の立ち上がりと新しい要求の prefill のコスト

### 次の手（ユーザーと決める・即時監査で改訂）

- **第 2 段のベンチ（~1.2h・クォータ ~2.5h）**: V1 を同時 17・19 で・MTP 2 の同時 21（固定のかかりが減るか）・V0b（揺れの実測）。腕ごとに prefill の後の「usage × 容量 − 既知のトークン数」（固定のかかり）と窓の中の prefill の量も dump する。条件②は名目でなく実効の 1 要求あたり（容量 ÷ 同時 − 固定のかかり）で読む
- SGLang は第 2 段の優先度を下げる（中間の状態を省く版を mem 0.80 で 1 腕だけ入れるかはユーザーと）
- 本番の commit（直答・L4）は、第 2 段で採る構成を決めてから（exp021 の LB も待つ）

## 第 2 段の事前登録（2026-10-11・ユーザー「vLLM の 4 腕だけ」・回す前）

- 腕（同じ kernel の version 2・負荷は第 1 段と同じ 40 本 = pack sha b4552a2735c3・同時 < 24 の腕は第 1 段の 24 本の中から等間隔に）: **V0b**（素・同時 24 = kernel の中の対照・第 1 段の V0 との差 = 揺れの実測）・**V1_17**（MTP 3・同時 17）・**V1_19**（MTP 3・同時 19）・**V2m_21**（MTP 2・同時 21）。~1.4h（MAX 2.0h）→ クォータ ~2.8h
- 追加の記録: 腕ごとに prefill の後の KV usage・スロットのプロンプトの合計・それまでの生成（tokenizer で数える）→ **1 要求の固定のかかり** =（usage × 容量 − プロンプト − 生成）÷ 同時・窓の中の prefill の量（prompt_tokens の counter の差）
- **採る条件**（全部満たす腕のうち tok/s が最大）: ①R = tok/s ÷ V0b ≥ 1.15 で、R − 1 が揺れ（|V0b ÷ V0 − 1|・0.07 未満なら 0.07）の 2 倍を超える ②**実効の 1 要求の KV** =（容量 ÷ 同時 − 固定のかかり）≥ 50k ③窓の preempt が V0b と同じ桁 ④エラー 0
- 採る腕があれば → その構成で直答の L4 提出（exp021 と同じ commit = rest88 の当たりと全体の速度 → Submit・LB で exp021 と比べる）。無ければ → MTP は L4 の直答では KV の側で効かない（SOFT・この 3 構成に限る）。残りは gpu util・思考の上限 40k・RFT

- 2026-10-11: 第 2 段を push（version 2・RUNNING）。結果は `runs/v2/` に取り込む

## 第 2 段の結果（2026-10-11・Kaggle L4×4・`runs/v2/`・判定は [judge_phase2.py](judge_phase2.py) → `runs/v2/judge.json`）

| 腕 | 同時 | tok/s | R（÷ V0b） | KV の容量 | 1 要求の固定のかかり | 実効の 1 要求の KV | 受理長 | 窓の prefill | preempt | エラー | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V0b（素・対照） | 24 | 298.5 | 1.00 | 1,408,000 | 1.5k | 57.2k | — | 21.7k | 0 | 0 | — |
| V1_17（MTP 3） | 17 | 357.7 | 1.20 | 1,115,136 | 8.6k | 56.9k | 2.82 | 10.1k | 0 | 0 | 通過 |
| V1_19（MTP 3） | 19 | 364.1 | 1.22 | 1,110,129 | 7.4k | 51.0k | 2.76 | 6.0k | 0 | 0 | 通過 |
| **V2m_21（MTP 2）** | 21 | **418.1** | **1.40** | 1,157,090 | 4.8k | **50.3k** | 2.43 | 13.9k | 0 | 0 | **①④通過・②は線上（判定不能）・③は空振り → 規則どおり採る（下の注意）** |

- 揺れ: V0b 298.5 対 第 1 段の V0 296.7（+0.6%）→ 下限の 0.07 を使い、条件①は R ≥ 1.15 かつ R − 1 > 0.14
- **事前登録の判定: 3 腕とも 4 条件を機械的には満たし、tok/s が最大の V2m_21（MTP 2・同時 21）を規則どおり採る** → その構成で直答の L4 提出へ（[exp037](../exp037/README.md)）。**ただし即時監査で②は「判定不能（線上）」・③は計器上の空振りに格下げ**（下の注意）→ commit で preempt の量を測り、損が出たら MTP 2・同時 19 に下げる
- decode だけ（prompt の counter が動かない 10 秒の行）で読み直しても R は V1_17 1.17・V1_19 1.19・**V2m_21 1.37**（即時監査）→ ①は V2m_21 で余裕があり、V1_17 は線に近い
- MTP 2・同時 21（418）は第 1 段の MTP 3・同時 24（393）より速い。受理長は 2.43 対 2.87 と短いが、1 歩で検証するトークンが 3 × 21 = 63 対 4 × 24 = 96 で軽い（L4 の行列積の重さが投機の段の数で増える、という読み・未検証）。位置ごとの受理率は MTP 2 が 0.79 / 0.64、MTP 3 が 0.74〜0.77 / 0.57〜0.61 / 0.45〜0.50（V1_17・V1_19・第 1 段の V1。即時監査で訂正）。同じ位置で MTP 2 の方が高い。2 位置目以降は、vLLM の警告「num_speculative_tokens > 1 は同じ MTP 層を何度も回すので受理率が落ちうる」が候補（1 位置目の差は説明しない）
- 1 要求の固定のかかりは MTP 3 で 7.4〜8.6k（同時で 1.2k 動く = この計器の揺れの目安）・MTP 2 で 4.8k・素で 1.5k → 投機の段を減らすと固定のかかりも減る

### 証拠を超えないための注意

- **条件②は判定不能（線上）・本番では preempt が出る見込み**（即時監査で格下げ）: V2m_21 の実効 50.3k は線の 50k を 0.6% 上回るだけ。素の固定のかかりは kernel をまたいで 1,489 / 1,508 と再現するが、MTP 3 は 7.4〜8.6k（同時 17 / 19 / 24）と ~1k 揺れ、MTP 2 は 1 点だけ → 50.3k ± ~1k は線をまたぐ。さらに、exp021 の実際のピーク（同時 24 で KV 95.1% = 1 要求 54.3k）を当てると、KV の占有は V1_17 0.96・V1_19 1.06・**V2m_21 1.07**。そもそも「50k を超えれば preempt しない」は導けない線だった。損の大きさ（preempt された要求の再 prefill）は未測定で、1.37 倍の利得を上回るとは限らない → commit で preempt の counter と KV の推移を記録し、損が出たら **MTP 2・同時 19**（実効 ~56k の概算・速度は未測定）に下げる
- **条件③は計器上の空振り**: 窓の KV usage の最大は 0.55 / 0.52 / 0.62 / 0.63 で、preempt が起こりえない水位。さらに judge は当初 `*_preemptions_created`（時刻の gauge）を数えていた → `vllm:num_preemptions_total` に直して再計算（全腕 0 で判定は不変）
- **思考の予算 × MTP の経路は窓で一度も通っていない**: どのスロットも残りの予算 ≥ 12,288 で、窓の中で 61k の上限に当たった要求は無い。本番では直答の 7 割前後が上限で強制回答になる → 上限に当たった要求が答えを出せるかを commit で確かめる（exp037 の関門 5）
- **窓の prefill の量が腕で違う**（V0b 21.7k・V2m 13.9k・V1_19 6.0k）: prefill の多い V0b が不利なので、decode だけの R はこれより少し低い（第 1 段の監査では 1.33 → 1.29 の大きさ）
- 5 分の窓 1 つの値で、12h の曲線ではない。負荷は本番の中盤を再現したもので、開始直後と KV が詰まる終盤は写らない
- **精度は測っていない**: rejection sampling の MTP は分布を変えない仕組みだが、exp015（ゲーム・G4）で 1 回目 −5（再現せず）の前例がある → commit の rest88 の当たり（exp021 と同じ test input）で破局がないかを見る。分解能は粗い

## 即時監査（agent・2026-10-11）

数字の大半（tok/s・counter の差・受理長・KV・preempt 0）は一次データと一致。重大 2 件を受け入れて本文を直した。

| 指摘 | 処置 |
|---|---|
| 条件②の物差しが MTP で変わる: 1 要求の固定のかかりが V0 ~1.7k・V1 ~7k（prefill の後の usage × 容量 − 既知のトークン）→ 案 B の「同時 21 で 52k」・案 A の「gpu 0.95」は根拠にならない | 受け入れ → 実効の 1 要求あたりで読み直し（同時 19 以下・~17）・次の手を第 2 段のベンチ（17 / 19 / MTP 2 / V0b）に |
| SGLang の「1 本は速いのでメモリがあれば速い可能性」は batch の交絡 | 受け入れ → 撤回。表題を「この 2 設定は L4 のメモリに収まらず（SOFT）」に |
| 「KV が 22% 減ったのは draft の分」は帰属の誤り（メモリは 5% 減・1 トークンのコストが 1.22 倍） | 受け入れ → 訂正 |
| R は窓の中の prefill の量が腕で違う → decode だけなら 1.29 | 受け入れ → R は 1.29〜1.33 |
| S0 の OOM は graph の capture で余白（0.40 GB）が尽きた | 受け入れ → 訂正 |
| S1 の受理長は窓の平均 3.05 | 受け入れ → 訂正 |
| V0 の検算は時刻でそろえると +4%・KV でそろえると −3〜6% | 受け入れ → 両方併記 |
| V1 の prefill が 9% 遅い（立ち上がりと新しい要求のコスト）が写らない | 受け入れ → 写らないことに追記 |

## 即時監査（agent・2026-10-11・第 2 段）

表の数字（tok/s・R・KV の容量・固定のかかり・実効 KV・受理長・窓の prefill・preempt）は一次データと一致（サーバの generation counter とも）。重大 2 件を受け入れた。

| 指摘 | 処置 |
|---|---|
| 条件②の「通過」は計器の揺れ（MTP の固定のかかり ~1k）の中。exp021 の実際のピークを当てると V2m_21 は KV 1.07 で preempt の見込み | 受け入れ → 「判定不能（線上）」に格下げ・本文と results を直した。採否は覆さない（規則どおり・損の量は未測定）→ exp037 の commit で preempt の counter と KV の推移を記録し、損が出たら MTP 2・同時 19 |
| 思考の予算 × MTP の経路は窓で一度も発火していない | 受け入れ → exp037 の関門に「上限に当たった試行の解析率」を足した |
| ③は窓の KV ≤ 0.63 で空振り・judge が時刻の gauge を数えていた | 受け入れ → judge を `num_preemptions_total` に直して再計算（全腕 0）・本文に空振りと明記 |
| decode だけで読むと R 1.17 / 1.19 / 1.37 | 受け入れ → 併記 |
| MTP 3 の位置ごとの受理率の数字が合わない | 受け入れ → 訂正 |
| 揺れは 1 組・V0b は kernel の 1 番目だけ・V0b の窓の中の tok/s は 273 → 320 と単調に上がる | 保留 → 次の速度ベンチで V0b を kernel の最後にも置く（ideas に入れるほどの単独の価値は無いので、exp036 の設計の注記に留める） |
| 「MTP 2 / 21 が MTP 3 / 24 より速い」は 1 因子の比較ではない・「1 歩で検証するトークンが軽い」は機序の根拠なし | 受け入れ → 本文は「読み・未検証」のまま（既に明記） |
| 規則「tok/s 最大」は KV の余裕との交換を見ない → 代わりの構成を書いておくべき | 受け入れ → 代わり = MTP 2・同時 19（未測定）か V1_17 を本文に書いた |
