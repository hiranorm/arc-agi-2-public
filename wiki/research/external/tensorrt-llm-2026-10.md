# TensorRT-LLM で 27B（Qwen3.8・GDN の混成・MTP 2）を L4×4 で速くできるか（2026-10-22）

> 訂正・追記（10-22 夜・[exp114](../../../experiments/exp114/README.md) の段取り 0）: 1.4.0rc1 の `thinking_token_budget` は one-model の MTP の経路で黙って効かない（測定 21 / 21・`spec_sampler_base.py` に「logits を書き換える口が無い」）。L4 1 枚の 9B で T ÷ V は 21 本 1.08・6 本 0.96 = 本数で変わる（腕の中では文脈の長さで平ら・即時監査）

> **追記（10-22・[exp112](../../../experiments/exp112/README.md) v1）**: 事実 5 の未確認は解けた —— Colab の L4 で 1.4.0rc1 が Qwen3.5-9B の block-scale FP8 で起動し、`fp8_block_scaling_gemm` が sm89 で回った（autotuner に無い形は既定の手）。install（torch 2.14.0+cu130・openmpi）も rc 0。速さは v2 で測った → **区間の中の decode で 9B ~+12%・4B ~+21%（灰色・Kaggle の 27B へは進まない・[exp112](../../../experiments/exp112/README.md)）**。注意: one-model の MTP は要求の `min_tokens` を 400 で拒否する

> 調査 2026-10-22（ユーザー「速度軸で、TensorRT-LLM を使うという線はない？」）。既存記録の grep（`grep -rni "tensorrt\|trt-llm\|trtllm" wiki/ experiments/*/README.md <memory>/`）→ [rl-short-trace-training](rl-short-trace-training-2026-10.md) の AIMO-2 の 1 行（「ReDrafter は未検討」）だけ。エンジンを替える試行は vLLM ↔ SGLang だけ（exp016 / exp017 / exp036: SGLang は速くならなかった）
> 関連: [AN033](../../analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（1 歩の時間の分解）・[serving-versions-2026-10](serving-versions-2026-10.md)・[AN020](../../analysis/AN020-2026-10-17-order-and-grid-format.md)（速度 ×1.5 で 12h の模擬 +13 点）

## 事実

1. **対応はある**（ソース・`v1.4.0rc1` = 2026-10-22 01:38 UTC）: `tensorrt_llm/_torch/models/modeling_qwen3_5.py` が `Qwen3_5ForConditionalGeneration`（私たちの checkpoint の vLLM の解決名と同じ）→ dense 27B の `Qwen3_5ForCausalLM`（Qwen3Next の実装を流用）に写す。GDN は `_torch/modules/fla/`（FLA 系の Triton カーネル = vLLM と同じ系統）。MTP は「one-model MTP」で、checkpoint の `mtp.*` を読む。PyTorch backend（`trtllm-serve`・engine の build なし）
2. **Ada（sm89）は対応表に載っている**（FP8・INT8・INT4 など）。ただし Qwen3.5 系を sm89 で動かした報告は見つからない
3. **第三者の比較は 1 本だけ**（ComputingForGeeks・10-13・RTX 5090 1 枚・TRT-LLM 1.3.0rc29 対 vLLM 0.31.0・`nvidia/Qwen3.8-27B-NVFP4`・**MTP なし**）: 出力 tok/s（同時 1 / 16 / 32）= TRT-LLM（FP8 KV）70.6 / 854 / 1,361 対 vLLM の最良 65.6 / 778 / 1,195 → **+7〜14%**。精度（GSM8K）は誤差内で同じ。不具合: テキストだけのモード（`disable_mm_encoder`）が落ちる・この構造では KV の block reuse（prefix cache）が無効・GDN の固定の状態 ~2.4 GiB
4. **AIMO-2 の「L4×4 で 210 → 554 tok/s」は、エンジンの差ではない**: FP8 ＋ ReDrafter 対 BF16 の比で、モデルは 14B の dense。私たちはすでに FP8 ＋ MTP 2 で 27B を ~370 tok/s（同時 21）で回している
5. **うちの checkpoint の形式が sm89 で通るかは未確認**: `mikedan7/qwen3-8-27b-fp8-official` は公式の FP8 の公算が高く、Qwen の公式 FP8 は 128 × 128 の block-scale（未確認）。TRT-LLM の `FP8BlockScalesLinearMethod` は sm100 系・sm120 に専用の経路があり、それ以外（sm89 を含む）は `torch.ops.trtllm.fp8_block_scaling_gemm` に落ちる。このカーネルが sm89 向けにビルドされているかは読めていない（Hopper の命令を使う版なら動かない）→ 動かなければ per-tensor の FP8 に量子化し直す必要がある（= 重みが変わる = 精度の確かめが要る）

## 解釈（SOFT・未測定）

- **天井**: 私たちの 1 歩の時間は 98 ms ＋ 文脈の分（AN033）。重みの読み出しの下限は ~7 GB / 枚 ÷ L4 の ~300 GB/s ≈ 25〜30 ms（MTP の 2 回の draft と lm_head を足して ~35 ms・粗い見積もり）→ **1 歩の ~60 ms は帯域以外**（PCIe の all-reduce・GDN のカーネル・語彙 248k のサンプリング・スケジューラ）。中身は分解していない。TRT-LLM の得がこの部分に効くなら 1 枚の比較（+7〜14%）より大きくなりうるし、PCIe の all-reduce が主なら、どちらのエンジンでも同じ
- **得の見込み**: 唯一の証拠（1 枚・MTP なし）の +7〜14% をそのまま使うと、12h で +2〜3 点の桁（AN020 の ×1.5 → +13 点からの粗い按分）。TP4 の PCIe と MTP 2 の上では未知
- **費用と罠**: ①offline の install（TRT-LLM の wheel ＋ tensorrt ＋ 指定の torch / CUDA ＋ MPI のライブラリ・Kaggle は internet なし・docker の Python 3.12 に合わせる）②block-scale の FP8 が sm89 で動かなければ量子化し直し ③今のハーネスは vLLM 固有の機能に依存（`thinking_token_budget`・`/metrics`・rescue の `/v1/completions`）→ 強制回答は fill と同じ 2 段（`</think>` で止めて答えを書かせる）に組み替え ④Kaggle の L4×4 の試験は 1 本 ~3h のクォータ
- **最初の一手（安い順）**: (a) Colab の L4 1 枚で、同じ GDN の構造の小さいモデル（Qwen3.5 系の 4B〜9B）を vLLM 対 TRT-LLM・同時 21・MTP ありで並べる（install の練習を兼ねる・数 units）→ sm89 で GDN と MTP が動くか・1 枚での速さの比。(b) 27B の checkpoint の `config.json` の `quantization_config` を確かめ、block-scale なら sm89 の `fp8_block_scaling_gemm` の可否をソース（`cpp/tensorrt_llm/kernels/`）で確かめる。(a) で 1 枚の比が ≥ 1.15 のときだけ (c) Kaggle の L4×4 で 27B の commit
- 却下の理由（負ける / 天井 0 / 検証不能 / 期限に収まらない）のどれにも、今は当たらない。ただし期限（final 11-02）までに offline の install・形式の問題・ハーネスの組み替えを通す必要があり、**時間の側の危険が大きい**

## 出典

- https://github.com/NVIDIA/TensorRT-LLM （`v1.4.0rc1` の `tensorrt_llm/_torch/models/modeling_qwen3_5.py`・`modeling_qwen3_next.py`・`_torch/modules/linear.py`・`_torch/modules/fla/`・releases の API）
- https://nvidia.github.io/TensorRT-LLM/1.2.0rc5/legacy/reference/support-matrix.html （Ada の精度の対応表）
- https://computingforgeeks.com/?p=173806 （TensorRT-LLM 対 vLLM・RTX 5090・NVFP4・10-13）
