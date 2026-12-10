# Qwen3.8-27B を低ビットにして精度を保つ版 — Underdog Saluki 27B・Ternary Bonsai 2 27B・ISTA の GSQ-RCO（2026-10）

> 調査 2026-10-16（ユーザー「まだ実施してないけど、Underdog Saluki 27B と Ternary Bonsai 2 27B も気になるので調べて資料に落としておいて。どちらも qwen3.8 27B の量子化した上で精度を高める方向で作られたモデルの様子。…なんしか精度を落とさず早くしたいよね」）。関連: [quantization-recovery-training-2026-10](quantization-recovery-training-2026-10.md)（量子化の精度を戻す学習の仕組み）・[nemotron-3.5-bolt-2026-10](nemotron-3.5-bolt-2026-10.md)（別系統の 2 bit）・[exp015](../../../experiments/exp015/README.md)（INT4 W4A16 の実測）・[exp062](../../../experiments/exp062/README.md)（L4 の直答の速度のリグ）

**要点**
- どちらも **Qwen3.8-27B の重みを 2 bit 前後に縮めて、精度の落ちを小さく抑えた版**。土台が私たちの 27B と同じなので、プロンプト・template・思考の挙動はほぼそのまま使える（Nemotron Bolt のような別モデルではない）
- **ただし両方とも llama.cpp 用の GGUF**（Bonsai 2 は PrismML の llama.cpp の fork が必須）。私たちの本番（vLLM・L4×4・TP4・同時 ~21 本）に**そのまま載る経路は無い**
- 公表の速度は全部 **batch 1**（手元の 1 人用）の値。低ビットの速さは「重みを読む帯域」が律速のときに出るもので、同時 20〜30 本では利得が縮む。前例: **exp015 の INT4 W4A16（RedHatAI・PTQ）は G4 の同時 32 で速度 1.05 倍・ゲームの top-2 −4.33**（損あり・使わない）
- 私たちの用途で一番近いのは、両者の土台の側にある **ISTA-DASLab の GSQ**: vLLM で読める **3 bit の版（`Qwen3.8-27B-3Bit-GSQ`・compressed-tensors・vLLM 0.27.1 ＋ パッチ・MTP なし）** がある（下）
- 「精度を高める方向」の中身は 2 つで別物: **Saluki = 量子化の格子と層ごとの bit の割り当てを最適化した PTQ（学習なしに近い・校正データを選ぶ）**／**Bonsai 2 = 3 値（−1, 0, +1）の重みで 98.2% を保つ —— 方法は非公開**（3 値にして精度を保つには学習で戻すのが通例 → 仕組みは [quantization-recovery-training](quantization-recovery-training-2026-10.md)）

## 比較（公表値）

| | Underdog Saluki 27B 1.0 | Ternary Bonsai 2 27B | （参考）ISTA GSQ-RCO IQ2_XS / IQ3_S | （参考）ISTA 3Bit-GSQ |
|---|---|---|---|---|
| 作り手・公開 | ConwayResearch（"Underdog"）・2026-10-08 | Prism ML・2026-09-16（初代 Bonsai 27B は 07-04） | ISTA-DASLab・08-28 | ISTA-DASLab・08-20 |
| 重みの形 | GGUF `IQ2-mix`（層ごとに型を混ぜる・2 bit 中心） | 3 値 g128（FP16 の group scale）・Hadamard の回転を畳み込み済み | GGUF・層ごとに型を混ぜる（2.50 / 3.50 bpw） | int3 g128（埋め込み・lm_head は int4 g64）・compressed-tensors |
| 大きさ（言語部） | 7.89 GB | 5.95 GB（PTQ1_0）/ 7.21 GB（PQ2_0） | 8.4 / 11.8 GB | ~10.9 GB（画像を外して） |
| 動く処理系 | 素の llama.cpp・Ollama・LM Studio（vLLM でも動くと二次記事・未確認） | **PrismML の llama.cpp の fork だけ**（素の llama.cpp は拒否するか、Q2_0 を黙って読んで壊れた出力）・MLX | 素の llama.cpp | **vLLM 0.27.1 ＋ 同梱のパッチ**（量子化した埋め込み） |
| MTP | 有志の `-MTP-GGUF` 版あり（Kujira） | 有志の MTP / DFlash2 の版あり | `-mtp` の版を同梱 | **外されている**（投機的デコード不可） |
| ライセンス | Apache 2.0 | Apache 2.0 | Apache 2.0 | Apache 2.0 |

精度（各社の自己申告・ハーネスはそれぞれ違う）:

| ベンチ | Qwen3.8-27B（全精度） | Saluki | Bonsai 2 | GSQ-RCO IQ2_XS（2.50 bpw） | GSQ-RCO IQ3_S（3.50） | 3Bit-GSQ | 素の IQ2_XXS（Bonsai の表） |
|---|---|---|---|---|---|---|---|
| AIME 2025 | 96.67（Bonsai の表）/ 100（ISTA の表） | 79.2 | 95.00 | 96.67 | 100 | 100 | 66.67 |
| AIME 2026 | 94.58 | 80.0 | 95.83 | — | — | — | 57.50 |
| LiveCodeBench（v6） | 90.05 / 85.71 | — | 90.07 | 76.57 | 85.71 | — | 56.40 |
| GPQA Diamond | 89.90（ISTA） | — | — | 84.85 | 89.39 | 91.41 | — |
| MuSR | 79.63 | 67.5 | 70.63 | — | — | — | 66.99 |
| BFCL（道具の呼び出し） | 76.74（v3） | 88 / 120（自前の 120 問・全精度 84） | 74.92 | — | — | — | 70.28 |

- **長い推論ほど量子化で壊れやすい**（Bonsai の白書の主張・表もその向き）: 素の IQ2_XXS は MMLU-Redux 88.9 を保つのに AIME26 57.5・LiveCodeBench 56.4 に落ちる。短い質問の点では壊れたことに気づけない
- Saluki は道具の呼び出しに寄せた版で、**競技数学は全精度の 82〜85% に落ちる**（自己申告）。長い思考の当たりが要る私たちの直答には向きが合わない公算
- Bonsai 2 の数学・コードは全精度とほぼ同じ（自己申告）。知識と推論（MMLU-Redux・MuSR・GPQA）と画像で 2〜6 点落ちる
- ARC-AGI の値はどれにも無い

## Underdog Saluki 27B 1.0

- HF `ConwayResearch/Underdog-Saluki-27B-1.0`（revision 5acfd92・最終更新 10-15）・ファイル `Underdog-Saluki-27B-1.0-IQ2-mix.gguf` 7.90 GB ＋ 画像の mmproj（F16 928 MB / Q8_0 629 MB）
- base_model に `Qwen/Qwen3.8-27B` と **`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`** を挙げる → ISTA の方法（GSQ で各 tensor を量子化した候補の表 → RCO で bit の割り当てを探索）の上に、**道具の呼び出しの挙動（関数名・JSON の引数・並列の呼び出しのトークン列）を保つように校正データを選んだ**もの（二次記事 alphasignal）。学習（重みの更新）をした記述は無い
- 推奨: 思考あり 温度 0.6・top_p 0.95・top_k 20／道具を速く呼ぶなら思考なし・温度 0
- 弱点（card）: 競技数学は全精度の 82〜85%・文字単位のパズル（回文・母音・アルファベット順）に弱い・並列呼び出しの 1/5 で書式の小さな崩れ・**思考ありでは長く考えがち**
- 評価は 120 問の自前のベンチが中心（第三者の再現なし）

## Ternary Bonsai 2 27B

- HF `prism-ml/Ternary-Bonsai-2-27B-gguf`（revision b072e1d・09-25 更新）: `PTQ1_0`（3 値を密に詰める・1.75 bpw・5.95 GB）・`PQ2_0`（1 値を 2 bit の枠に・2.13 bpw・7.21 GB）・`F16`（53.8 GB）・mmproj。MLX 版あり（2 bit 枠・8.49 GB）。9B / 4B / 2B の版もある（09-23）
- **重み**: 言語部のほぼ全部（埋め込み・attention と linear attention の射影・MLP・lm_head）が 3 値 {−1, 0, +1} × FP16 の scale（128 個に 1 つ）。高精度のまま残すのは 26.2M（0.0976%）だけ = **linear attention（Gated DeltaNet）の再帰の状態の経路**（in_proj_a / in_proj_b・conv1d・A_log・dt_bias・norm）と RMSNorm。初代は全部 3 値にしていた → 状態の経路を残したのが 2 代目の変更点の 1 つ
- **回転した基底**: 重みはブロック 1,024 の Walsh–Hadamard 回転（固定の ±1 の符号）を畳み込んで保存し、実行時に活性へ同じ回転をかける（QuaRot / SpinQuant 系の考え方 —— 外れ値を均して低ビットにしやすくする）。回転を知らない処理系では正しく動かない
- **作り方（学習）は非公開**: 白書（14 ページ・2026-09）は形式・kernel・評価だけで、3 値にした手順・学習のトークン・教師には触れない。初代（07 月）は 95%、2 代目で 98.2% に上げた
- 評価: EvalScope ＋ **vLLM（H100・TP 2 × DP 4）**・思考あり・AIME などの出力の上限 81,920 → 評価の時点では vLLM で動かしている（ただし重みを全精度に展開した形と読める。3 値の kernel は vLLM に無い）
- 速度（`llama-bench`・**batch 1**・深さ 0）: **L4 で PTQ1_0 32.1 / PQ2_0 29.8 tok/s**（生成）・RTX PRO 6000 117.9 / 124.8・H100 SXM 86.9 / 113.9。Ada と L4 は密に詰めた PTQ1_0 が速く、Hopper / Blackwell は PQ2_0 が速い（帯域が律速か、命令数が律速か）
- 既知の問題（KNOWN_ISSUES 09-23）: 思考が長く、`max_tokens` が小さいと空の答え（16,384 以上を推奨）・reasoning_effort は `xhigh`（既定）/ `medium` だけ（`high` は 500・`low` は縮まない）・`xhigh` で一部のプロンプトがループ・道具の呼び出しの崩れ（`// // //` の繰り返し）・思考の予算は template ではなく要求の top-level か `--reasoning-budget`
- 前の版（Ternary Bonsai 27B・07 月）は `-unpacked`（FP16 safetensors）と `-AWQ-4bit`（SGLang で serve）がある。2 代目には vLLM 用の版がまだ無い（10-16 時点の一覧）

## ISTA-DASLab の GSQ / RCO（Saluki の土台）

- **GSQ**（Gumbel-Softmax Quantization・arXiv 2604.18556）: PTQ。各重みをどの格子点に丸めるかと group の scale を、Gumbel-Softmax の緩和で**勾配で同時に学習**する（重み自体は更新しない —— 「丸め方を学ぶ」）。2〜3 bit でベクトル量子化に近い精度を、GGUF などの普通のスカラーの形式のまま出す
- **RCO**（Riemannian Constrained Optimization・arXiv 2605.00649）: N 個の tensor に K 種の量子化の型を割り当てる。合計の大きさの制約を logit の空間の多様体にして、タスクの損失で勾配の最適化をする（敏感な tensor に bit を多く）
- `Qwen3.8-27B-GSQ-RCO-GGUF`: IQ2_XS 2.50 bpw（8.4 GB）〜 IQ3_S 3.50 bpw（11.8 GB）。**IQ3_S は AIME25 100・LCB v6 85.71 で全精度と同じ・GPQA −0.51**（自己申告・1 回の評価）。同じ大きさの Unsloth の UD-IQ2_S より AIME25 +10・GPQA +8.6
- **`Qwen3.8-27B-3Bit-GSQ`（vLLM 用）**: transformer の重みを int3 g128（GSQ）・埋め込み / lm_head を int4 g64（RTN）。校正データは数学 13.5%・コード 17.5%・科学 20%・一般 12.5%・多言語 12.5%・長文 14%・agent の軌跡 10%。AIME25 100 / 100・GPQA 89.90 → 91.41・**生成のトークン数は全精度とほぼ同じ**（AIME25 0.603M 対 0.615M）。serve は vLLM 0.27.1 ＋ `patch_vllm_qwen35_embedding.py`・**MTP は外されている**・画像を外して ~10.9 GB
- 他に `Qwen3.8-27B-NVFP4-prefiller`（prefill だけ NVFP4 の別の重みで回す・Blackwell 専用）・Flash-Next の版

## 私たちの運用点での見込み（未測定・推論）

- **どこで速くなるか**: 低ビットの重みは「1 歩ごとに重みを読む量」を減らす。Qwen3.8-27B（config: 64 層 = linear attention 48 ＋ 全 attention 16・KV head 4 × 256・GDN の value head 48 × 128）を L4×4・TP4・同時 ~21 本 ＋ MTP 2 で回すときの、**1 枚が 1 歩で読む量の見積もり**（帯域だけのモデル・平均の文脈 ~4 万と仮定）:
  - 重み（FP8）: 言語部 24.35B × 1 B ÷ 4 ＋ lm_head ≈ **~6.7 GB**
  - KV（FP8）: 16 層 × K/V × 1 head（4 head ÷ TP4）× 256 × 1 B = 8 KB / トークン / 枚 × 4 万 × 21 本 ≈ **~6.9 GB**
  - GDN の状態: ~0.15 GB / 本 ÷ 4 × 21 ≈ ~0.8 GB
  - → 計 ~14 GB / 歩。**重みは半分だけ**なので、3 bit（重みが ~2.6 GB に）でも読む量は ~0.7 倍 = **上限 ~1.4 倍**、3 値（~1.75 bpw）でも上限 ~1.6 倍。実際の本番は帯域のモデルより遅い（実測 ~420 tok/s は帯域だけなら出る値の半分以下 —— 計算・prefill の割り込み・通信が乗る）ので、**利得はこの上限より小さい**。低ビットの重みを戻す計算も足される
- **もう 1 つの利得 = KV の空き**: 3 bit なら 1 枚あたり ~4 GB 空き、KV（= 同時本数・長い窓）に回せる。G4（96 GB）の直答でも KV の使用率は 99.9〜100% に張り付く（rest88・exp049 の記録）。L4×4 の KV の詰まり方は未確認だが 1 枚 24 GB でさらに窮屈な公算 → 同時本数・prefix cache の持ちに効く可能性がある
- **前例の注意**: exp015 の INT4 W4A16（AWQ ＋ GPTQ の PTQ）は G4 で 1.05 倍・ゲームの top-2 −4.33。G4 は帯域が L4 の ~5 倍なので L4 で同じとは限らない（L4 の INT4 は未測定）。精度は「復元率 98.5〜101%」の card でも私たちの長い推論では損が出た → **公表の復元率は私たちの直答の当たりを保証しない**
- **直答の思考は 4〜6 万トークン**と長い。Bonsai の白書が言う「長い推論ほど壊れる」はまさにこの運用点の危険（誤差が長い列で積み上がる）

## 試すなら（ideas に転記）

1. **ISTA の 3Bit-GSQ を Colab で h1 の直答に**（vLLM で読める唯一の版・最小の手間）: 当たり（27B の FP8 の raw 18.0 と）・生成のトークン数（長くなっていないか）・G4 の速度。vLLM 0.27.1 ＋ パッチで、0.30 の MTP / lbl の構成とは版が違う点に注意。良ければ L4×4 の速度を exp062 のリグで（MTP なしの対照も置く —— MTP が使えない分を差し引く）
2. **Bonsai 2 を vLLM に載せる**には 3 値の kernel と Hadamard の回転の実行が要る。vLLM には無い（compressed-tensors の回転の変換が使えるかは未確認）→ 今は試せない。全精度に展開した重みを vLLM で回すと精度だけは測れるが、速さの利得は出ない
3. **Saluki** は GGUF だけ・数学が弱い向き → 優先度は低い
3b. **llama.cpp を GPU ごとに 1 プロセス（DP4）**（10-16 ユーザーの問い）: 載る（1 枚に丸ごと・q8_0 の KV で 6 万 × 5〜7 本 / 枚）。TP4 の通信 16〜18%（exp025）は消えるが、各 GPU が毎歩モデル全体を読むので 2 bit の利得はほぼ相殺 → MTP なしで今の 420 tok/s の 0.7〜0.8 倍・MTP が同じだけ効いて同等（概算・未測定）。先に L4 の速度ベンチ（ideas）
4. **自分で 3〜4 bit に縮めて学習で戻す**（QAT / QAD）は [quantization-recovery-training](quantization-recovery-training-2026-10.md) で費用を見積もる

## 出典（2026-10-16 取得）

- Saluki: https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0 （API: https://huggingface.co/api/models/ConwayResearch/Underdog-Saluki-27B-1.0 ）・二次記事 https://alphasignal.ai/news/conway-research-squeezes-saluki-s-27b-model-into-8-gb-and-beats-the-original （2026-10-10）・https://www.mindstudio.ai/blog/underdog-saluki-27b-benchmarks ・https://www.kucoin.com/news/flash/underdog-compresses-qwen3-8-27b-to-7-89gb-with-enhanced-tool-calling-performance ・公式ページ https://underdog.ai/saluki は 403 で読めず
- Bonsai 2: https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf ・KNOWN_ISSUES https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/main/KNOWN_ISSUES.md ・白書 https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-2-27b-whitepaper.pdf ・fork https://github.com/PrismML-Eng/llama.cpp ・二次 https://datanorth.ai/news/prismml-releases-ternary-bonsai-2-27b ・https://openrouter.ai/prism-ml/ternary-bonsai-2-27b
- 初代の vLLM / SGLang 用: https://huggingface.co/prism-ml/Ternary-Bonsai-27B-unpacked ・https://huggingface.co/prism-ml/Ternary-Bonsai-27B-AWQ-4bit
- ISTA: https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF ・https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-3Bit-GSQ ・https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller ・GSQ https://arxiv.org/abs/2604.18556 （code https://github.com/IST-DASLab/GSQ ）・RCO https://arxiv.org/abs/2605.00649 （code https://github.com/IST-DASLab/RCO ）
