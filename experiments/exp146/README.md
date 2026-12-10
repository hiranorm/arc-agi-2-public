# exp146 — L4×4: FP8 の行列積を Marlin から Triton の block W8A8 に替える（`--linear-backend triton`）＋ 窓の後に torch profiler で decode の 1 歩の kernel の内訳（commit 専用・Submit しない）【10-28 生成・CPU テスト 28 passed・事前登録 → 10-28 push → **止めた（exp147 に替えた・結果なし）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [vllm-031-032-speed-knobs](../../wiki/research/external/vllm-031-032-speed-knobs-2026-10.md): 0.31 / 0.32 の新しい項目のうち、sm89 × GDN × MTP に効くものは無かった。新しい入口は `--linear-backend triton` だけ（ソースで確認）
> - [exp141](../exp141/README.md): 同じリグ・同じ負荷。対照 2 腕の揺れは drafts の歩で 0.5%。1 歩 ≈ 127 ms ＋ 0.7 ms × prefill のトークン
> - [exp137](../exp137/README.md): 本番の FP8 の行列積は L4 で `MarlinFP8ScaledMMLinearKernel`（重みだけ FP8・bf16 の演算）
> - ideas の「FP8 の行列積を Marlin から Triton の W8A8 block へ」（10-27・未測定）・「step 時間の内訳を測る」（exp090 の即時監査・未測定）
>
> 方向: ユーザー（10-28）「新しい vLLM の版で追加された項目で高速化できるものがないかを調査…すでに試したものは回避して、試せるものを試したい。GPU 残り 2h25m」→ 調査 → 選択「Triton ＋ 内訳を 1 本で」
>
> 既存記録の grep（`grep -rln "linear-backend\|linear_backend\|TritonFp8BlockScaled\|W8A8 block\|step 時間の内訳\|profiler" wiki/ experiments/*/README.md <memory>/`）:
> - L4 で linear backend を替えた記録は無い（ideas の未測定の項、今日の調査、Nemotron の調査の B200 の引数だけ）
> - decode の 1 歩を profiler で測った記録も無い（exp030 の学習の profiler だけ）

## 目的と仮説

- **Triton の W8A8**: L4（Ada）には FP8 の tensor core があるが、本番は Marlin（重みを bf16 に戻して演算）を使っている
  - prefill（演算律速）: 行列積の分が速くなりうる。机上の見積もりは、prefill が ~10% 速く、全体で ~+0.7%
  - decode（M = 63 = 21 本 × 3 トークン）: 帯域律速。Marlin は重みの読み出しの床に近いはずで、Triton（L4 向けの調整済みの config なし）は、活性化の量子化の kernel が増える分だけ負けうる
  - **机上の期待値は 0 以下**（[調査](../../wiki/research/external/vllm-031-032-speed-knobs-2026-10.md)）。ただし 1 歩の内訳は測っていないので、行列積の割合しだいで符号が変わる → 測って閉じる
- **内訳（記述）**: 1 歩 ~127 ms のうち、重みの読み出し（~22〜30 ms）と通信（13〜17 ms・exp025）を除いた ~80 ms が何か。attention・GDN・MTP の draft・サンプラーのどれか
  - これで速度の残りの手（`--mamba-ssm-cache-dtype bfloat16`・NCCL の env・attention）の当て先が決まる

## 設計（[build_bench.py](build_bench.py) → `notebooks/exp146_linear_backend_bench_l4.ipynb`・kernel `hiranorm/arc-agi2-exp146-linear-backend-bench-l4`）

- **リグ** [speed_bench_main.py](speed_bench_main.py) = exp141 の写し ＋ `profile_window`:
  - 窓（360 s）と注入が終わった後、背景 20 本が decode のままの状態で `/start_profile`（max_iterations 40）→ 25 s → `/stop_profile`
  - worker 4 本の `*.profiler_out.txt`（self の device 時間の表）と trace を `prof_<腕>/` に移す
  - 締切の 10 分前より後は取らない（クォータを越えない）。profiler の失敗は腕の結果を消さない
- **負荷**: exp141 と同じ。背景 20 本（ignore_eos・文脈の平均 27.5k）＋ 注入 10 本（計 71,323 トークン・窓の 6〜330 s に 36 s ごと）
- **サーバ**: 本番（exp140 の variant 0）と同じ。vLLM 0.32.0・util 0.92・prefix cache・FP8 KV・MTP 2・同時 21・窓 106,496・LoRA sft132
  - 両腕に `--profiler-config {"profiler":"torch",…}` を足す（呼ぶのは窓の後だけ。止まっている間の費用は、歩ごとの判定 1 つ）

| 腕 | 因子（本番との差） | 役割 |
|---|---|---|
| P | なし（＋ profiler の設定） | 対照・R の分母・内訳（Marlin） |
| T | `--linear-backend triton` | Triton の block W8A8・内訳（Triton） |

- **揺れ**: 同じ kernel の中で対照を 2 本置く時間が無い（クォータ）→ exp141 の同じリグの対照 2 腕（drafts の歩で 0.5%）から ε = 0.01 とする
- **所要**: install ~4 分 ＋ 2 腕 × ~25 分（cold の起動 ~9 分・背景の prefill ~7 分・窓 6 分・profiler ~3 分）≈ 55 分 → L4×4 のクォータ ~1h50m（残り 2h25m）。`max_hours` 1.05
- CPU テスト [test_exp146.py](test_exp146.py)（**28 passed**）。exp141 のテストに次を足した:
  - 1 因子（T と P の差は `--linear-backend triton` だけ）・profiler の設定
  - 偽のサーバで、窓の後に start → stop・4 表を `prof_T` に移す・締切の 10 分前より後は呼ばない
  - 起動の行に「linear backend override」と選ばれた kernel が残る
- 解析 [analyze.py](analyze.py)（exp141 の C2048a / C2048b を P / T に見立てて通した: R 0.995）
- 実施前レビュー: 対象外（学習コードではない・[review-and-audit](../../.claude/rules/review-and-audit.md)）

## 事前登録（2026-10-28・push の前）

**主の指標**: R = T の歩の速さ ÷ P の歩の速さ
- 歩の速さ = 窓の `spec_decode_num_drafts_total` の差 ÷ 秒 = 20 本 × 歩
- 受理に依らない（exp141 の即時監査）。T は数値の経路が変わるので、受理長は副で見る

**判定**（ε = 0.01）:
1. **GO（本番の候補）**: 次を全部満たす
   - R ≥ 1.03
   - KV の容量 ≥ 0.98 × P
   - 受理長の差 ≥ −0.08（exp141 の同じ設定の 2 腕で 0.06 動いた）
   - 計器の前提: preempt 0・背景 20 本とも生存・窓の中で終わった背景 0・注入の error 0
   - → 土曜（10-31 09:00 JST）のクォータのリセットの後、本番の形（提出 kernel の variant 0 に `--linear-backend triton`）で commit する（速さ・関門・lp_diff・同じキーの上限の数）→ Submit
2. **害**: R ≤ 0.98 → 閉じる（SOFT・vLLM 0.32・L4×4・この負荷）
3. **間** → 記録だけ（本番は Marlin のまま）
4. 副: 注入の prefill の秒数の比
   - ≤ 0.90 でも R が間なら、本番には入れない。prefill は壁時計の ~6〜8% で、全体で ≤ +1% = 分解能の下

**効果量のモデル**:
- AN020 の按分では、×1.03 ≈ +0.8 点
- 閾値 1.03 は、exp141 の揺れ 0.5% の 6 倍・ε の 3 倍

**内訳（記述・判定に使わない）**:
- P の self の device 時間を kernel の名前で大まかに分ける（Marlin の GEMM・その他の GEMM / LoRA・通信・attention・GDN・サンプラー・norm / act・memcpy・その他）
- 40 歩で割って 1 歩あたりを出す。T でも Marlin と Triton の GEMM の時間を並べる
- 分け方の正規表現（analyze.py の CATS）は、表を見てから直してよい（記述だけなので）

**この計器に負けうる経路は写るか**:
- 写る: decode の 1 歩の速さ（行列積の kernel）・prefill の時間（注入の秒数）・KV の容量（Triton の作業領域）・起動の失敗
- **写らない**:
  - ①精度。W8A8 は活性化も FP8 に丸める（Marlin は bf16 の演算）→ 思考の長さ・当たり。GO なら本番の形の commit の lp_diff と、同じキーの当たりで見る
  - ②12h の後半の長い文脈（文脈の平均 27.5k の負荷だけ）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp146-linear-backend-bench-l4` v1 commit | P / T ＋ profiler | 10-28 02:47 UTC push → **~20 分で止めた（ユーザー・結果なし）**: nightly の PR #60532（spec decode を FULL graph に）を見つけ、残りのクォータを [exp147](../exp147/README.md) に回した。Triton は土曜のリセットの後に回すか決める→ 返ったら `python3 -I experiments/exp146/analyze.py <speed_bench.json> <out.json> --prof <prof_P> <prof_T>` |
