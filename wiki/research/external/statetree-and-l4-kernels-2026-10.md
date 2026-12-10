# StateTree（可逆の 12 bit 表現）と、L4 の 27B に効きうる第三者の kernel（2026-10-27 調査）

> 依頼: ユーザー（10-27）「こんなサードパーティ見つけた https://github.com/ammarali32/StateTree-Representation 。これでなくても、同様のサードパーティで最適化できるものがあると候補になるかも」
> 出典: GitHub の README（取得 10-27）・vLLM 0.30.0 の wheel のソース・exp134 の commit のログ（`experiments/exp134/runs/commit_v1/vllm_0_1.log`）

## StateTree-Representation

- [事実・README] **BF16 の重みと KV を、ビットまで可逆に 1 値 ~12 bit で持つ**形式（論文 arXiv 2610.31931）。vLLM 0.32 の plugin（`--representation statetree` / `--kv-representation statetree`）と Transformers 5.0 で動く。Apache-2.0・17 star・5 commit
- [事実] 測ったのは Qwen3-8B・A100 40 GB だけ:
  - 重み 15.3 → 12.8 GiB・KV 144 → 112.5 KiB / トークン
  - batch 1 の生成 75.6 → 97.2 tok/s
  - 512 トークンの答えで 1.10〜1.28 倍
  - prefill は 0.87〜1.03 倍
- [事実] 制約:
  - KV は **BF16・head size 128 だけ**
  - **投機的デコード・sliding window・attention sink は未対応**
  - MoE 非対応・sm80 以上（L4 は A100 で測っただけ）
  - 推論だけ（LoRA は roadmap）
  - kernel は「正しいが最適ではない」
- **[解釈] 私たちには効かない（天井 0・SOFT）**:
  - 本番の重みはすでに FP8（8 bit）で、KV も FP8（8 bit）。12 bit の可逆表現は、BF16 から見て縮むだけで、FP8 より大きい
  - 27B の head size は 256（KV の対象外）・本番は MTP 2（投機は未対応）・GDN の hybrid は未検証・LoRA を載せる経路も無い
  - 再開条件: BF16 でしか精度が出ない構成に戻すとき（例: FP8 の重みが精度の害と分かったとき）

## 同じ方向（重み / KV の読み出しを減らす・kernel を速くする）の候補

- **本番の FP8 の行列積は、L4 で「重みだけ FP8」の Marlin に落ちている**（10-27 にログで確認）
  - ログ: `Selected MarlinFP8ScaledMMLinearKernel for Fp8LinearMethod`・`Your GPU does not have native support for FP8 computation … Weight-only FP8 compression will be used leveraging the Marlin kernel`
  - vLLM 0.30 のソース: block FP8（128 × 128）の kernel の候補の順は FlashInfer-DeepGEMM → DeepGEMM → Cutlass block → B12x → **Marlin** → Humming → Triton block → Torch。L4 では Cutlass block が使えず（`CUTLASS_BLOCK_FP8_SUPPORTED`）、Marlin が選ばれる
  - `VLLM_DISABLED_KERNELS=MarlinFP8ScaledMMLinearKernel` で、L4 の FP8 tensor core を使う **Triton の W8A8 block**（`w8a8_triton_block_scaled_mm`）に落とせる見込み（未確認）
  - [推論] decode（1 歩 63 トークン）は重みの帯域が律速で、Marlin も W8A8 も 8 bit の重みを読む → decode の得は小さいか負けうる（L4 向けに調整した Triton の config は wheel に無い。L40S の分だけ・形も TP1）。**prefill（12h の ~6%）は FP8 の演算で速くなりうる**
  - 測るなら exp137 と同じリグの 1 腕
- **GDN の decode の Triton kernel**（HF `baladhurgesh97/triton-gdn-decode`）
  - [事実] vLLM 0.27.1 の FLA の packed decode を差し替える patch で、GB10 で end-to-end +7%（GSM8K 10 問・1 人の計測）
  - [解釈] L4・vLLM 0.30 での互換は未確認。27B の 1 歩のうち GDN の比重も測っていない → 優先度は低い
- vLLM の Qwen3.5 の GDN の高速化（blog 2026-08-06）は Blackwell の FlashInfer の経路で、L4 には来ない
