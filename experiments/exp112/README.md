# exp112 — L4 1 枚で vLLM 0.30.0 対 TensorRT-LLM 1.4.0rc1（Qwen3.5 系の小さいモデル・同時 21・MTP 2）（Colab L4）【10-22 生成・事前登録 → **v1 完了（Colab L4）: TRT は install・import・起動まで通り、block-scale の FP8 は sm89 で `fp8_block_scaling_gemm` が回った（関門 1 は通過）。ただし要求の `min_tokens` を TRT の one-model の投機が 400 で拒否 → TRT の 3 腕は測れず・V9 は KV を超えて preempt 36（decode の速さとして読めない）** → v2（短い 21 キー × 生成 3,072・min_tokens なし・T から交互の順）→ **v2 完了: 初稿の R9 1.153 は計器の偏り（即時監査）→ 区間の中で直接測ると R9 ≈ 1.12 = 事前登録の灰色 → final までに (c) は回さない**（R4 ≈ 1.21・差の大半は 1 歩の時間 0.91 倍・受理長の差 ~1%）】

> 訂正リンク（10-22 夜）: [exp114](../exp114/README.md) の段取り 0（prefill 8,192・reasoning parser を揃えた・vLLM の計器を直した）では 9B の 21 本 × 3k で T ÷ V **1.084**・6 本 × 24k で **0.96**。vLLM の長い文脈の傾きは 81〜87 ms/M（214 からの差は計器と設定の変更が混ざる）

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [tensorrt-llm-2026-10](../../wiki/research/external/tensorrt-llm-2026-10.md)（対応はある・証拠は RTX 5090 1 枚・MTP なしで +7〜14% だけ・block-scale の FP8 が sm89 で通るか未確認）・[AN033](../../wiki/analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（1 歩 = 98 ms ＋ 44 ms × 文脈の和・帯域以外が ~60 ms）
> 方向: ユーザー（10-22）「速度軸で TensorRT-LLM を使う線はない？」→ 最初の一手 (a)「Colab の L4 1 枚で同じ構造の小さいモデルを vLLM 対 TRT-LLM」→「a を回そう」
> 既存記録の grep（`grep -rln -i "exp112\|tensorrt" wiki/ experiments/*/README.md <memory>/`）: research・ideas の 10-22 の項だけ（GPU で測った記録なし）

## 問い

1. **TensorRT-LLM は L4（sm89）で、27B と同じ形式（128 × 128 の block-scale FP8・GDN の混成・MTP）を動かせるか**（関門 1 の答え）
2. 動くなら、**同じモデル・同じトークン列・同時 21・MTP 2 で、vLLM（本番の 0.30.0・本番の引数）より decode が何倍速いか**

## 設計

- 材料: `lovedheart/Qwen3.5-9B-FP8`（rev 5d77dcb・`weight_block_size [128, 128]`・MTP の重み 22 本も block-scale = 27B の公式 FP8 `Qwen/Qwen3.8-27B-FP8` と同じ並び・第三者の量子化）と `Qwen/Qwen3.5-4B`（rev 851bf6e・BF16・公式）。どちらも `Qwen3_5ForConditionalGeneration`（27B と同じ構造名）・3 GDN ＋ 1 attention の繰り返し・MTP 1 層
- 入力（[make_prompts.py](make_prompts.py) → `prompts.json`）: 本番のプロンプト（`direct.build_messages`・`labels_objects_v1`）を 21 キー。選び方は結果を見ない（exp069 の rand30 の材料のキーを名前順・27B の pt ≤ 10,000 の先頭 21・平均 7.3k）。Colab でモデルの tokenizer の chat template を通し、**両エンジンに同じトークン列**を `/v1/completions` に渡す
- 負荷（[bench.py](bench.py)）: 21 本を同時に・生成 6,144（`max_tokens = min_tokens`・`ignore_eos`）・temperature 1.0 / top_p 0.95 / top_k 20（本番と同じ）・seed 1000 + i・stream で chunk ごとの時刻
- 腕（同じセッション・順に V9 → T9 → V4 → T4 → T9rs）:
  - **V9 / V4** = vLLM 0.30.0・本番の variant 0 の引数（MTP 2・FP8 KV・prefix cache・util 0.92・同時 21）・窓 16,384・`VLLM_USE_FLASHINFER_SAMPLER=0`
  - **T9 / T4** = TensorRT-LLM 1.4.0rc1（PyTorch backend・`trtllm-serve`）・MTP（max_draft_len 2・既定の受理 = サンプルした token と draft の一致 = vLLM の greedy draft と同じ受理率と出力分布）・FP8 KV・block reuse なし・CUDA graph（padding・21）・max_batch_size 21・max_seq_len 16,384
  - **T9rs**（副）= T9 ＋ `use_rejection_sampling: true`（試作・exp103 の prob に当たる）
- 計器: 主 = **21 本が全部 decode している区間 [max t_first, min t_last] の全体の tok/s**（1 本の decode を一様と置いて区間に按分）。副 = 壁時計の全体の tok/s・1 本の decode の tok/s の中央・TTFT・起動の時間・受理長（vLLM は `/metrics` の counter の差・TRT は iteration stats を生で保存）・出力の先頭 400 字（壊れていないか）
- notebook（[build_colab.py](build_colab.py) → `notebooks/exp112_colab_trt_vs_vllm_l4.ipynb`）: L4 と ドライバ ≥ 580（CUDA 13）で止める関門 0 → install（venv 2 つ: vLLM 0.30.0 / TRT-LLM 1.4.0rc1 ＋ torch cu130・openmpi は apt）→ 重み（revision 固定・/content）→ トークン化 → 腕 → まとめ（`summary.json`）→ `runtime.unassign()`。bench.py と prompts.json は notebook に埋め込み（Drive の大きいファイルの read を避ける）・結果はローカルに書いて小さいファイルとログの末尾だけ Drive の `runs/colab/trt_vs_vllm_l4_v1/` に写す・再開は腕ごとの result.json の ok
- CPU テスト [test_exp112.py](test_exp112.py)（19 passed・4 回続けて）: 偽のサーバ（SSE・/metrics）に run_arm を当てて 21 本・usage・受理長・起動しない腕の記録まで・本番の引数・YAML・notebook の compile・埋め込みとディスクのバイト一致・定義前の名前・腕の順・revision・関門 0・Drive から大きいファイルを読まない
- 実施前レビュー: 対象外（学習コードではない計測のリグ）
- 費用: install ~15〜25 分・重み ~10 分・腕ごとに起動 3〜10 分 ＋ 生成 ~3〜8 分 → **~1.5〜2.5h**（Colab の L4 の単価は未確認・G4 の 8.9 units / h より安い）

## 事前登録（2026-10-22・回す前）

**関門 0（動くか）**: TRT の install と import・T9 が block-scale の FP8 で起動して 21 本を返す。**T9 が FP8 の GEMM で落ちる → 関門 1 の答え =「この形式は sm89 で通らない」**（server.log のエラーを残す）。その場合の主は R4

**主 = R9 = T9 ÷ V9（steady の tok/s）**。効果量のモデル: 1 枚・MTP なしの第三者の比較で +7〜14%・帯域以外の ~60 ms に効けばもっと上・1 回の腕の揺れは数 % の見込み（同じ GPU・同じ入力）
- **R9 ≥ 1.15 → (c) に進む**: Kaggle の L4×4 で 27B の commit（offline の wheelhouse・MPI・強制回答の 2 段への組み替え・クォータ ~3h）
- **1.05 ≤ R9 < 1.15 → 灰色**: final までに (c) は回さない（移植の費用と危険に見合わない）・ideas に残す
- **R9 < 1.05 → TRT の線は閉じる**（SOFT・範囲 = L4 1 枚・9B・文脈 ~10〜14k・TP なし）
- T9 が動かず R4 ≥ 1.15 → per-tensor の FP8 に量子化し直す道を ideas に（精度の確かめが要る）・R4 < 1.15 → 閉じる
- 副（判定にしない）: 受理長が両エンジンで揃うか（±0.1 を超えて違えば、比の一部は MTP の差 = 1 歩の速さと分けて読む）・T9rs ÷ T9・TTFT・起動の時間・出力の文字が壊れていないか

**この計器に負けうる経路は写るか**: 写る —— TRT が起動しない / 遅い / MTP の受理が低い / 出力が壊れる。**写らない**: ①TP4 の PCIe の all-reduce（本番の 1 歩の帯域以外 ~60 ms の候補・1 枚では 0）②本番の文脈（12h の時間平均 ~37k・ここは ~10〜14k = 注意の割合が小さい）③27B と 9B の重みと固定の費用の比 ④Kaggle の offline の install ⑤正解率（第三者の FP8・出力の分布は比べない）→ R9 ≥ 1.15 でも (c) で 27B・TP4 を測るまで本番の得とは言わない

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab L4 `trt_vs_vllm_l4_v1` | V9 / T9 / V4 / T4 / T9rs（短くない 21 キー × 生成 6,144・min_tokens あり） | 10-22 完了（~50 分）→ TRT 3 腕は warmup の 400・V9 は preempt 36 → 主は測れず（下の v1） |
| Colab L4 `trt_vs_vllm_l4_v2` | T9 / V9 / T4 / V4 / T9rs（短い 21 キー × 生成 3,072・min_tokens なし） | 10-22 完了（5 腕とも ok・21 / 21）→ 下の v2 |

## v1 の結果（10-22・`runs/colab/trt_vs_vllm_l4_v1/`）

- 環境: NVIDIA L4・ドライバ 580.82.07（CUDA 13 が通る）・Colab の system は Python 3.13（venv は 3.12 で作った）
- **install はすべて rc 0**（openmpi の apt・uv・vLLM 0.30.0 = torch 2.13.0+cu130・**TensorRT-LLM 1.4.0rc1 = torch 2.14.0+cu130**）・import で `torch.cuda.is_available()` True（`install_*.log` に解決した wheel の一覧 = Kaggle の wheelhouse の材料）
- **TRT は 9B の block-scale FP8 で起動した**（起動 560 s 対 vLLM 335 s・内訳は autotuner 150 s・sampling の prewarm 106 s・GDN 76 s）。server.log に `trtllm::fp8_block_scaling_gemm using the fallback tactic, due to cache miss on input shapes=...`（autotuner に無い形は既定の手で回る）→ **sm89 で block-scale の FP8 の GEMM が動く = 研究ノートの未確認の関門 1 は通過**（速さは未測定）。CUDA graph は 21 / 16 / 8 / 4 … で取れた・MTP の GDN の replay あり
- KV: TRT 4.36 GiB = 16,384 B / トークン ＋ 固定 0.58 GB（~25 万トークン）・draft 0.48 GiB／vLLM 7.02 GiB = 222,939 トークン（同時 21 を 16k の窓で 13.6 本分）
- **TRT の 3 腕は warmup で 400**: `min_length is not supported with one-model speculative decoding`（私の要求の `min_tokens` が原因・`ignore_eos` だけで長さは揃う）→ v2 で外した
- **V9 は preempt 36**: 21 本 × (7.3k ＋ 6,144) ≈ 28 万トークン > KV 22.3 万 → 速さではなく KV の溢れを測っている（V9 steady 373.6・壁時計 260.8・TTFT 中央 44 s / 最大 87 s・受理長 2.593）→ v2 で負荷を KV の ~76% に。V4（4B BF16・KV に余裕・preempt 0）は steady 541.6 tok/s・1 本 26.1・受理長 2.554（v1 の設定の値・v2 とは比べない）
- 出力は ARC の思考として読める文（V9 の先頭「The user wants me to solve a puzzle …」）

## v2 の変更（10-22・事前登録の判定の線は v1 のまま）

1. 要求から `min_tokens` を外す（`ignore_eos` で 3,072 に揃う・両エンジン同じ要求）
2. 入力 = [make_prompts.py](make_prompts.py) `v2` → `prompts_v2.json`: public eval の全 172 キーを**プロンプトの文字数の短い順**に 21（結果を見ない・平均 6,802 字 ≈ 5.0k トークン・最大 8,048 字）× 生成 3,072 → 総量 ≈ 17 万トークン（vLLM の KV の ~76%）
3. 腕の順 T9 → V9 → T4 → V4 → T9rs（v1 は V から = 時間の向きの交絡を交互に）
4. 集計に `all_concurrent`（最後の 1 本が始まる前に終わった本が無い）を足した。**主の判定は、V の腕の preempt 0 かつ両腕 all_concurrent のときだけ書く**（満たさなければ負荷をさらに下げて v3）
- 留保（v1 より強まる）: 文脈がさらに短い（平均 ~6.5k）= 注意の割合が本番（~37k）よりずっと小さい → R9 は本番の 1 歩の「文脈によらない部分」（98 ms 側）の比に近い

## v2 の結果（10-22・`runs/colab/trt_vs_vllm_l4_v2/`・summary.json / 各腕の result.json・requests.json・server.log・metrics）

**有効の条件**（事前登録の v2 の 4）: vLLM の 2 腕は preempt 0・5 腕とも `all_concurrent`（最後の 1 本が始まる前に終わった本なし）・全 21 本が 3,072 トークン（usage 21 / 21）・送り直し 0・出力は ARC の思考として読める文 → **判定を書く**

| 腕 | steady の全体 tok/s | 1 本の decode tok/s（中央） | 壁時計の全体 tok/s | TTFT 中央 / 最大（s） | 受理長 | 起動（s） | steady の区間（s） |
|---|---|---|---|---|---|---|---|
| V9（vLLM・9B FP8） | 473.95 | 21.93 | 373.69 | 29.5 / 56.5 | 2.587（/metrics の counter） | 340 | 105.9 |
| **T9（TRT・9B FP8）** | **546.40** | 25.43 | 442.89 | 19.9 / 37.7 | **2.634**（iteration stats の 21 本 decode の 611 歩） | 575 | 96.7 |
| T9rs（TRT ＋ 棄却標本化） | 555.09 | 25.83 | 456.04 | 20.1 / 38.0 | 2.748（698 歩） | 350 | 99.1 |
| V4（vLLM・4B BF16） | 582.44 | 27.93 | 488.66 | 17.1 / 29.0 | 2.601 | 220 | 92.6 |
| T4（TRT・4B BF16） | 705.73 | 33.11 | 614.73 | 9.6 / 19.1 | 2.584（647 歩） | 165 | 79.1 |

- ~~主 R9 = T9 ÷ V9 = 1.153 → 線ちょうどで (c)~~ → **即時監査で訂正**: steady の式は各本の [t_first, t_last] 全体の平均の速さの和で、区間の外（他の本の prefill の間 decode が止まる時間）を混ぜていた（両腕とも下振れ・幅が違う: T9 0.88・V9 0.85）。**区間の中を両エンジンのログから直接測ると T9 621 tok/s（iteration stats の 21 本 decode の 611 歩）対 V9 ~555（server.log の 10 s 集計・21 本が走る区間）→ R9 ≈ 1.12**（自分でも再計算: T9 621.1・V9 の 10 s 集計 543〜580）・R4 ≈ 1.21〜1.23・R9rs ≈ 1.13
- **分解**（即時監査で訂正）: 1 歩 = T9 **89.3 ms**（iteration の timestamp の間隔の中央・host / gpu の 1 歩も 89.2）対 V9 ≈ **98 ms**（区間の 21 × 2.60 ÷ 555）→ **0.91 倍**・受理長は同じ区間で 2.634 対 2.596（×1.013）→ 差の大半は 1 歩の時間（~9%）。4B は 71.5 対 ~88 ms（0.81 倍）。初稿の 101 / 115 ms は偏った steady からの逆算
- TRT の棄却標本化（T9rs）は受理長 2.748（T9 の ×1.043）・1 歩は ~3% 重い（timestamp の間隔 92.0 対 89.3 ms）→ 区間の中で +1.2%（腕の繰り返しが無く揺れの中か判定できない）
- TTFT（prefill）は TRT が速い（中央 20 対 30 s）が、**設定が交絡**: vLLM は `max_num_scheduled_tokens 2048`・TRT は `--max_num_tokens 8192`（prefill に回せる量が 4 倍）。起動の 235 s の差は session で最初の TRT の起動だけ（T9rs は 350 s ≈ V9 の 340 s・T4 165 s < V4 220 s）
- この負荷の文脈は平均 ~6.5k（プロンプト ~5k ＋ 生成の半分）= 1 歩の「文脈によらない部分」の比に近い（本番の 27B・TP4 の 1 歩 98 ms 側に当たる部分）

### 読み（即時監査の後）

- **事前登録の判定 = 灰色**（区間の中の R9 ≈ 1.12 が 1.05〜1.15）→ **final までに (c)（Kaggle の L4×4 で 27B）は回さない・ideas に残す**（SOFT・範囲 = L4 1 枚・9B の block FP8・文脈 ~6k・TP なし・同時 21）
- 残るもの: 関門 1（sm89 で block-scale の FP8 が動き、21 × 3,072 を壊さず返す）・decode は TRT が速い（9B ~+12%・4B ~+21%・差の大半は 1 歩の時間）
- 副の壁時計の比 1.185 は prefill を含み、vLLM の 2048 対 TRT の 8192 の設定が交絡 → (c) の根拠にするなら「prefill を含む throughput で決める」と言い直し、vLLM に 8192 を与えた対照が要る（再開条件の 1 つ）
- 再開条件: ①vLLM に `--max-num-batched-tokens 8192` を与えた V9 との壁時計の比が ≥ 1.15 ②区間の中の R9 を ABBA で繰り返して ≥ 1.15 ③27B を TP4 で測る手段が安く手に入る（Kaggle の wheelhouse が別件で出来るなど）
- **写らないもの（事前登録のまま）**: TP4 の PCIe の all-reduce・本番の文脈 ~37k（注意の割合）・27B の形での block FP8 の GEMM（T9 の log には autotuner に無い形の fallback がある）・Kaggle の offline の install・正解率（出力の分布は比べていない）
- (c) の前に要るもの: Kaggle の image（Python 3.12）で動く TRT-LLM 1.4.0rc1 の wheelhouse（torch 2.14.0+cu130 ほか・`install_trt.log` の解決の一覧）と MPI のライブラリ（Colab は apt で入れた）・ハーネスの `thinking_token_budget` の代わり（2 段の強制回答）

## 即時監査（agent・2026-10-22）

総合: 関門 1 と R4 ~1.2 は残る。主 R9 1.153 と「(c) に進む」は格下げ（計器の偏り）。

| 指摘 | 処置 |
|---|---|
| steady の式は各本の [t_first, t_last] 全体の平均の和 = 区間の外の prefill の停止を混ぜる。区間の中は T9 620.1・V9 554.8〜559.9 → R9 ≈ 1.11〜1.12 = 灰色 | 受け入れ（自分でも再計算: T9 621.1・V9 の 10 s 集計 543〜580）→ 読みを灰色に・(c) は回さない |
| 1 歩 101 / 115 ms は偏った steady からの逆算 → 89.3 / ~98 ms（0.91 倍） | 受け入れ → 訂正 |
| 受理長の母集団が違う（TRT は tail の 611 歩・vLLM は全 run）→ 同じ区間で 2.634 対 2.596（×1.013） | 受け入れ → 訂正 |
| R9rs は区間の中で ≈ 1.13・T9rs / T9 +1.2%（繰り返し無し） | 受け入れ → 訂正 |
| TTFT は max_num_tokens 8192 対 2048 の設定が交絡 | 受け入れ → 記述に・再開条件 ① |
| 起動の 235 s の差は session で最初の TRT だけ | 受け入れ → 訂正 |
| 腕の順は各ペアで常に T が先（打ち消していない） | 受け入れ → 再開条件 ② に ABBA |
| v2 の入力は平均 4,486 トークン（最大 5,779）・総量 15.9 万（KV の 71%・V9 の KV の最大使用 90.3%）・文脈の平均 ~6.0k | 受け入れ → 下に訂正（本文の「6,802 字 ≈ 5.0k」「~76%」「~6.5k」は概算の誤り） |
| bench は chunk ごとの時刻・iteration stats の全部を保存すべき | 保留 → 再開するときの bench の直し（ideas） |
