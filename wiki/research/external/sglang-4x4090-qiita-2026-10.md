# SGLang × Qwen3.8-27B × RTX 4090 ×4（PCIe・TP4）の Qiita 記事と、L4×4 の直答への当てはまり（2026-10-31）

> 出典: https://qiita.com/engchina/items/d37f3169be4da2d31548 （ユーザーが 10-31 に共有「L4 ではないが似た構成」）。WebFetch で要点だけ読んだ（全文の引用はしていない）

## 記事の構成と数字

- RTX 4090 24GB × 4（sm89・PCIe のみ・P2P なし）・WSL2 ＋ Docker・`lmsysorg/sglang:dev-qwen38-27b-dflash2`・FlashInfer 0.6.17・Qwen3.8-27B **BF16**・TP4
- attention は `flashinfer`（sm89 では実質一択。fa3 は sm90・trtllm_mha は sm100）。**all-reduce の融合ではない**
- all-reduce: `--disable-custom-all-reduce`（PCIe で 3 枚以上なら SGLang 自身が要求）・`NCCL_P2P_DISABLE=1`・symmetric memory を stub に（rank 0 の SIGFPE 対策）
- 設定: `--max-running-requests 8`・`--max-mamba-cache-size 40`・`--mamba-radix-cache-strategy extra_buffer`・`--chunked-prefill-size 2048`・**`--disable-prefill-cuda-graph`**・mem 0.85・KV bf16
- 罠: 投機を有効にして `--max-running-requests` を省くと 48 になり起動で OOM
- 数字: 素の decode（同時 1）SGLang ~40 対 vLLM 29.4 tok/s（1.35 倍）・KV は SGLang 281k 対 vLLM 441k・prefill の graph が free を ~1.55 GiB 食う（decode の graph は 0.21 GiB）・GDN の状態の枠 40 で 1.43 GiB / 枚
- 「~10.7 万トークンの文脈では MTP K=7 で受理長が伸びても 1 iteration が膨らみ、wall-clock はベースライン並み」（別記事の追試の引用）。長文・投機・fp8 KV は記事では未測定

## 私たちの記録との照合

- 同時 24 の decode は SGLang = vLLM（[exp017](../../../experiments/exp017/README.md)・MTP なし同士・定常 1.00）。vLLM は MTP 2 で同時 21 の R 1.40（[exp036](../../../experiments/exp036/README.md)）→ SGLang が MTP なしで並ぶには 1.4 倍が要る
- SGLang ＋ MTP は L4 の 24 GB で GDN の中間の状態 3.52 GB / GPU → KV 516k・同時 9〜12（exp036 の S1・R 0.92）。記事の箱も同時 8 で運用 = 同じメモリの壁の内側
- exp036 の S0（MTP なし）は **prefill の graph 2.16 GB で OOM** → 記事の `--disable-prefill-cuda-graph` が対策（ただし直っても上の 1.4 倍の壁が残る）
- 長文で K を上げても伸びない = exp036 で MTP 3 より 2 を選んだ結果と同じ向き
- vLLM 0.32 の「Capturing prefill CUDA graphs」は MTP の drafter の分（`spec_decode/target_dependent_ar/speculator.py`）で、記事の SGLang の 1.55 GiB とは別物

## 読み

- **L4×4 の直答（同時 21・文脈 ~80k・LoRA・思考の予算の差し込み）で SGLang に移して勝つ見込みは低い**（SOFT・exp017 / exp036 の範囲）。移すなら LoRA（GDN の Qwen3.8）と思考の予算の差し込み（クライアント側で作り直し）も要る
- 再開条件: SGLang の GDN の MTP の中間の状態を省ける版で KV が vLLM 並みに戻る・または同時を下げても勝つ負荷（同時 ≤ 8）に本番が変わる

## 同じ著者の vLLM の記事（2026-10-31 追記）

> 出典: https://qiita.com/engchina/items/f2621c103f9e695a4d02 （ユーザー共有）。RTX 4090 × 4・PCIe・BF16・TP4・vLLM nightly 0.27.2rc1.dev77

- 記事の落とし穴: ①`qwen38` タグは融合 GDN decode の判定が `is_device_capability_family(100)` で Ada は Triton に**静かに**落ちる ②MTP を有効にすると `num_v_heads == 8 * num_k_heads`（48/16 = 3）で不成立 → 融合の経路に入れず ~3.6 倍遅い → 著者は MTP を切った
- **本番（vLLM 0.32）で確かめた**: `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` の判定は `has_device_capability(80)`・`num_v_heads == 8 * num_k_heads` の判定は 0.32 に無い。本番のログ（exp155 `vllm_0_1.log`・exp148 `server_P_0.log`・exp140）は全部 **`GDN spec decode kernel: cuda`** = 融合の CUDA の経路に入っている → 記事の落とし穴は本番に当たらない（MTP 2 が 1.40 倍効いている exp036 と整合）
- GDN の prefill は Ada では Triton（FlashInfer の prefill は sm90+・本番のログ `GDN prefill kernel (requested=auto)`）= 構造の制約
- `--kv-cache-memory` 固定で KV +1 割（記事 399k → 441k）= exp148 の K と同じ話。L4 の空きの実測 ~0.66 GiB / 枚では +3〜4%（ideas に保留）
- 線形の状態は fp32 で 144 MiB / 本（48 層 × 3 MiB）。0.32 の融合 decode は bf16 の状態にも対応（`FUSED_GDN_STATE_DTYPES`）→ 「状態を bf16 で」の案（AN032）は速い経路を外さない。精度の経路だけ未測定
- 新しく本番に入れる手は無し
