# RTP-LLM（Alibaba の推論エンジン・arXiv 2605.29639）を入れていたら有望だったか（2026-11-01）

> 調査 2026-11-01（ユーザー「こんなものがあることを初めて知った。間に合わないだろうけど、見てみつつ、ベンチマーク見て、入れたとしたら有望だったかの予測を立てておきたい」）。
> 既存記録の grep（`grep -rli "rtp-llm\|rtp_llm\|rtpllm" wiki/ experiments/*/README.md`）→ **無し**。エンジンを替える試行は vLLM ↔ SGLang（[exp016](../../../experiments/exp016/README.md)・[exp017](../../../experiments/exp017/README.md)・[exp036](../../../experiments/exp036/README.md)）と TensorRT-LLM（[tensorrt-llm-2026-10](tensorrt-llm-2026-10.md)・[exp112](../../../experiments/exp112/README.md)・[exp114](../../../experiments/exp114/README.md)）。
> 関連: [AN033](../../analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（1 歩 = 98 ms ＋ 44 ms × 文脈の和）・[AN036](../../analysis/AN036-2026-10-27-steer-conv-breakeven.md)（速さ 1.25 倍で模擬 +6.2）

## 事実（論文・2026-05-28 投稿・CC BY 4.0）

- **ARC の手法ではない。** Alibaba の本番の推論エンジン（淘宝・天猫・菜鳥・1 億ユーザー）の **systems 論文**。学習・データ・ハーネスの変更は無い
- 中身: 重みの読み込みを「ファイル順・共有メモリ・放送」に／PD 分離（prefill と decode を別ノード）／完了時刻の予測で振り分ける scheduler ＋ ワーカーをまたぐ prefix の hash ＋ 3FS の遠隔 KV cache／投機的デコード（素の投機・MTP・Eagle・Prompt Lookup）／量子化（GPTQ・AWQ・HQQ・FP8・KV の INT8 / INT4 / FP8）／TP・PP・DP・EP（DeepEP）／ViT と LLM の分離（EPD）
- **ベンチマーク**（相手は vLLM と SGLang・**どちらも版と設定が書かれていない**・GPU の型も書かれていない・8 GPU / ノード）:

| 項目 | RTP-LLM | vLLM | SGLang | うちに効くか |
|---|---|---|---|---|
| 重みの読み込み（Qwen3-235B・TP 8） | 33.0 s | 204.0 s | 206.7 s | ほぼ効かない（exp157 v2 の読み込みは 28.9 s・起動 410 s の大半は compile / graph） |
| PD 分離（Qwen3-Coder-480B FP8）の **tok/s** | 1,081.7 | 1,084.6 | 1,153.0 | **throughput は vLLM と同じ**（勝ちは TTFT 1.3 s 対 7.1 s と cache の当たり = 待ち時間の側） |
| 投機的デコード（DeepSeek-V3-0324・最後の層を draft） | 187.5 tok/s | 168.0（1.12 倍） | 75.8 | 唯一の decode の勝ち。モデル・GPU・同時数が違う |
| 本番の MTP（Qwen3-235B） | ~1.9 トークン / 歩・KV 利用 > 90% | — | — | うちの MTP 2 の受理長は ~2.4〜2.5（exp107: 2.519） |
| FP8 KV（Qwen3-32B） | TTFT 1.9〜3.0 倍短い・PPL 差 ≤ 0.01 | — | — | TTFT は効かない（長い decode が律速） |
| 画像（Qwen2.5-VL-7B） | 6,288 tok/s | 2,493 | 3,374 | 効かない（本番は画像なし） |

- 論文の中でも倍率が食い違う（読み込み 4.7〜6.3 倍 / 1.4〜6.3 倍）・ほぼ自己申告・単一の本番の負荷

## 事実（コード・2026-11-01 時点の GitHub / PyPI）

- Apache-2.0。**私たちの checkpoint の解決名 `Qwen3_5ForConditionalGeneration` は main に登録あり**（`rtp_llm/models/qwen3_next/qwen3_next.py` の `qwen35_dense`）・`qwen3_next_mtp.py` もある = GDN の混成 ＋ MTP の dense 27B は**コードの上では**動く想定
- **入れる道が無い**: 最新の release は v0.2.0（**2025-10-31** = Qwen3.5 の対応より前）・PyPI の `rtp-llm` は **quarantined でファイル 0**・docker は Aliyun の registry（Kaggle は自前の image を使えない）・source の build は bazel（`--config=cuda13` は SM80+ = L4 の sm89 を含む）・**Python 3.10**（Kaggle の image は 3.12 = 別の Python ごと持ち込む）
- 未確認: block-scale の FP8 の GEMM と GDN の kernel が sm89 で通るか・NVLink の無い PCIe の TP 4・`thinking_token_budget` に当たる口（TRT-LLM は MTP の経路で黙って効かなかった = exp114）・OpenAI 互換の chat と reasoning の分離（ハーネスが vLLM 固有の機能に依存）

## 予測: 入れていたら有望だったか

**結論: 有望ではなかった（SOFT・期待値 ~0〜+1 点・金との差 ~25 は埋まらない）。** 却下の理由は「勝つ根拠が薄い（天井が小さい）」と「資源時間が期限に収まらない」。

1. **論文の勝ちは、うちの律速と違う側にある。** うちは 1 ノード（L4×4）で 240 タスク × 長い思考（~61k）の **decode の throughput** が律速（AN033: 1 歩 98 ms ＋ 文脈の和に比例）。論文の大きい倍率は読み込み・TTFT・PD 分離・cache の当たり・画像 = 待ち時間と多ノードの側で、throughput を測った唯一の対（PD 分離）は vLLM と同じ 1,082 対 1,085
2. **decode の勝ちは 1 つだけで、条件が遠い**: 投機的デコードの 1.12 倍は DeepSeek-V3（MoE 671B・MLA）・GPU の型も同時数も不明。うちの vLLM は既に MTP 2 ＋ local argmax（exp148 の A）で、受理長は論文の 1.9 より長い
3. **既存の対照の傾向**: 別のエンジンは L4×4 の 27B で vLLM ＋ MTP に勝てていない（SGLang ＋ MTP 272 対 vLLM ＋ MTP 393 = exp036）。対応が明示された TRT-LLM でも L4 1 枚の 9B で区間の中の decode ~+12%（灰色・exp112）で、27B には進まなかった。RTP-LLM はそれより Qwen3.5 の実績が薄い（release 前の main だけ）
4. **仮に速くても**: 楽観の 1.12 倍を AN036 の模擬に当てると ~+3（1.25 倍で +6.2 の線形の内挿・模擬の水準は LB と離れている）。中央の見込み 0.9〜1.05 倍では 0 か負。動かす確率（sm89 の FP8 ＋ GDN ＋ PCIe の TP 4 ＋ Python 3.10 の持ち込み ＋ 思考の予算の口）を掛けると期待値 ~0〜+1
5. **費用**: bazel の build（CUDA 13・Python 3.10）と offline の持ち込みは、学習ではないが Colab で 1 枚の比較（TRT-LLM の exp112 と同じ段取り = 数 units）の前に build が通るかで止まりうる。期限（11-02）の前に Kaggle の commit まで届く見込みは無い

**再開の条件**（締切の後・次のコンペで同じ構成なら）: Qwen3.5 系の対応を含む release か cp312 の wheel が出る → Colab の L4 1 枚で同じ構造の小さいモデル（9B）を vLLM ＋ MTP 対 RTP-LLM ＋ MTP（同時 21・exp112 と同じ測り方）→ 比 ≥ 1.15 なら 27B の L4×4。読む先は論文の「重みの読み込み」節（起動が律速になる設定 = 多ノードや大きい MoE では効く）
