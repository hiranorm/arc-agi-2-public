# research/ — 外の情報

> 関連: [wiki index](../index.md) · [analysis](../analysis/index.md) · [method](../method/index.md) · [ideas](../experiments/ideas.md)

**外の情報**（ルール・他人の解法・論文・モデル・LB）を置く。手元のデータや自分の予測を見て分かったことは [analysis/](../analysis/index.md) に書く。

情報源の種類で 3 つに分ける。**同じ説明を 2 か所に書かない**。論文の中身は `papers/` に書き、`external/` からは数字とリンクだけで参照する。

| ディレクトリ | 置くもの | 主な取得手段 |
|---|---|---|
| competition/（下表） | このコンペの Kaggle 上の情報（ルール・Discussion・公開 NB・LB） | Kaggle CLI（`scripts/fetch_kaggle_pages.py`） |
| [papers/](papers/index.md) | 論文。1 本 1 ページ | arXiv / OpenReview |
| external/（下表） | 論文以外の外部情報源（過去コンペの writeup、GitHub、モデルカード、ベンチマーク LB、ライブラリの docs・issue、ブログ） | Web / GitHub / Hugging Face |

## competition/ — このコンペの Kaggle 上の情報

| ページ | 内容 |
|---|---|
| [overview](competition/overview.md) | 基本情報・データ・評価指標・提出形式・制約・タイムライン |
| [data-format](competition/data-format.md) | タスク JSON 形式・データセット構成・グリッドサイズ（ARC は JSON なので `dump_data_head.py` の data.md は使わない） |
| [evaluation-metric](competition/evaluation-metric.md) | ピクセル完全一致 × 2 attempts・L4×4 のクォータ |
| [offline-pip-runbook](competition/offline-pip-runbook.md) | L4×4 internet off での自前 wheel 手順（旧・exp001 期） |
| [discussion](competition/discussion.md) | Discussion の要点（Host 告知・罠・上位陣のヒント・§10 = 10-27 の一括取得・§12 = 10-30 の取得と final の選択の取り消し） |
| [public-notebook](competition/public-notebook.md) | 公開 Notebook の棚卸し（＝**何が飽和しているか**の地図） |
| [leaderboard](competition/leaderboard.md) | LB 定点観測（＝**いまの金圏はどこか**） |
| [lb-jump-2026-10-16](competition/lb-jump-2026-10-16.md) | 金線 41.81 → 57.08（10-11→10-16）の理由: 引き金は 10-01 の公開情報（ARC Prize の 27B verified 42.4・ARC3 M2 の serving）・伸びは 10-11 以降の提出（キュー回復）・35 チームが 42.4 超 = 直答の外側が要る |
| [writeup-15th-flash-next-agent](competition/writeup-15th-flash-next-agent.md) | public 15 位（75.69）の writeup（11-03）: Flash-Next の REPL agent（検証 ＋ 投票）・320 experts の 4/3 bit ＋ scale だけの RL・自作の vLLM plugin で 4×L4 >1,100 tok/s。私たちが測らなかったセル（Flash-Next × 多ターン agent）と exp118 の再開条件 ②③ の成立 |
| [final-results-and-top-writeups-2026-12-09](competition/final-results-and-top-writeups-2026-12-09.md) | **最終結果（private LB）と上位 writeup 45 本**（12-09）: 1 位 Chen 91.25（private に数えたのは RL 差分つきの x39）・3 位は public 10 位の notebook・上位は Flash-Next の REPL agent で答えのモデルは未学習が大半・上位は動かず NVARC 系が −8・我々 private 93 位 銀・我々との差（Flash-Next × agent を測らずに閉じた）・11-05 の synthesis の確定と訂正 |
| [writeups-synthesis-2026-11-05](competition/writeups-synthesis-2026-11-05.md) | **上位 writeup の横断**（11-05・public の順位・未公開 = 1・3・13 位）: 勝ち筋は Flash-Next × 検証つき agent × 200k 級・tok/s は 1 本の線に乗らない・画像・独立の 2 本・nvbanana の 4B 77.08 |
| [writeup-2nd-chen-flash-next-sglang](competition/writeup-2nd-chen-flash-next-sglang.md) | public 2 位 Chen（87.22）: gEAN320 ＋ INT3 ＋ QPAD・SGLang fork で 1,240 tok/s・KV 10.3M・2 solver ＋ refiner・トークン節約の RL |
| [writeup-4th-domdolus-gsq-2bit](competition/writeup-4th-domdolus-gsq-2bit.md) | public 4 位（83.47）: ISTA の 2 bit GSQ ＋ vLLM 改 ＋ REPL・短期記憶の窓・提出の履歴の表・費用 ~$350・コード公開 |
| [writeup-9th-reap-int4-two-harness](competition/writeup-9th-reap-int4-two-harness.md) | public 9 位（77.36）: 学習なし・REAP256 ＋ 3 bit ＋ INT4 KV・host 退避・別々の 2 harness |
| [writeup-10th-amn-reap448-host-kv](competition/writeup-10th-amn-reap448-host-kv.md) | public 10 位（77.22 / 78.06）: W4A16 ＋ REAP448 ＋ AZ-Focus・QSA の KV を host に・keep JSON の差し替えで剪定を変えられる・commit は GPU ほぼ不要 |
| [writeup-60th-flash-next-rehearsal](competition/writeup-60th-flash-next-rehearsal.md) | public 60 位（55.14）: SGLang の slot の罠・force / rescue submit・時間を揃えたリハーサルと揺れの読み方 |

- ページ・Discussion・LB の原文は `python scripts/fetch_kaggle_pages.py` で `data/inputs/kaggle/{日付}/{slug}/` に保存する（前回との差分も出る）。
  wiki には要点と出典（URL・取得日）だけ書き、原文は写さない。

## papers/ — 論文

- 索引と書き方の型: [papers/index](papers/index.md)

## external/ — 論文以外の外部情報源

| ページ | 内容 |
|---|---|
| [vllm-031-032-speed-knobs](external/vllm-031-032-speed-knobs-2026-10.md) | vLLM 0.31 / 0.32 の新しい項目と Gemini の回答の裏取り（10-28・ソースで確認）: 最新は 0.32.0 のまま・-O3 は O2 と同一・performance-mode は明示した値に効かない・DSpark の適応的な検証は 0.32 でも GDN で不可（HARD）・sm89 × GDN × MTP に効く新しい項目は無い・新しい入口は `--linear-backend triton`（Marlin → Triton W8A8・期待値は 0 以下・未測定） |
| [statetree-and-l4-kernels](external/statetree-and-l4-kernels-2026-10.md) | StateTree（可逆 12 bit）は FP8 の本番に効かない・本番の FP8 の行列積は L4 で Marlin（重みだけ FP8）に落ちている・GDN の decode の第三者 kernel（10-27） |
| [baseline-repo](external/baseline-repo.md) | NVARC repo・sorokin NB・L4×4 offline pip の障壁 |
| [flash-next-on-4xl4](external/flash-next-on-4xl4.md) | Qwen3.8-Flash-Next を 4×L4 で動かす検討（ARC3 の構成・checkpoint 別の載り方・sm_89・ホスト RAM・土曜の手順）→ exp007 |
| [small-model-candidates-2026-10](external/small-model-candidates-2026-10.md) | NVARC の SFT 規模・データ・2026 年の ≤9B ベース候補・学習し直しの計算量と go/no-go |
| [base-model-candidates-30b-2026-10](external/base-model-candidates-30b-2026-10.md) | 30B 級の土台の候補: Gemma 4 31B（RedHat FP8-block・exp049 で見送り）と Muse Glimmer-30B（Meta・KV が軽い・vLLM 0.29+ の muse_glimmer parser・exp050）。AIME 2026 の表・構造・思考の knob・vLLM の対応・次に候補を探す手順 |
| [sage-a15-2026-10](external/sage-a15-2026-10.md) | Sage-A1.5（InternScience・10-15〜21・Qwen3.6-35B-A3B の agent / 科学向けの後学習・Apache-2.0）: ARC / 数学の値なし・同じ base は直答で 27B の 1/10（exp027）→ 回さない（SOFT・再開は ARC の値か ARC で学習した 35B-A3B） |
| [spark-x26-4b-2026-10](external/spark-x26-4b-2026-10.md) | Spark-X2.6-4B（XHToken・10-19 公開）: 4B の sliding 512 ＋ full の hybrid・自己申告の AIME 2026 91.2・ARC の値なし・vLLM は外部の plugin・効きうるのは速さだけ（公表値は ARC の直答を予測しなかった前例） |
| [flint-2026-10](external/flint-2026-10.md) | Flint（Recursive・10-21・MoE 39.8B-A2.5B・Apache-2.0）: 公表値はコーディング / 指示追従だけ（ARC・GPQA・HLE なし・第三者の GPQA-D 72.1 対 27B 89.2 / Flash-Next 91.7）・思考の effort / 予算の knob なし（中央値 4.3K）・vLLM は未 merge（Blackwell の TP1 だけ）→ ARC2 は回さない・ARC3 も「速いが浅い」系統（SOFT）。Qwen3.8-27B / Flash-Next との比較表つき |
| [nemotron-3.5-bolt-2026-10](external/nemotron-3.5-bolt-2026-10.md) | NVIDIA の Nemotron 3.5 Bolt 74B-A9B 24GB（2026-10-15）: Super 3.5 VL を 74B-A9B に縮め experts を IQ2_XXS に・Mamba-2 40 ＋ MoE 40 ＋ attention 8（KV head 2 → KV ~4 KB / トークン）・思考は enable_thinking（effort は medium_effort だけ）・vLLM は nightly ＋ b12x（**SM120 / SM121 だけ → G4 は可・H100 / L4 は不可**）・公表値に ARC / AIME なし（GPQA 86.4）・速度は batch 1 の RTX Spark で 27B の ~3 倍・public eval の汚染の疑い・L4 に載せる 4 案 → exp066 |
| [qwen38-27b-lowbit-2026-10](external/qwen38-27b-lowbit-2026-10.md) | Qwen3.8-27B を 2〜3 bit にして精度を保つ版: Underdog Saluki 27B（ISTA の GSQ-RCO ＋ 道具の呼び出しを保つ校正・GGUF 7.9 GB・数学は 82〜85% に落ちる）・Ternary Bonsai 2 27B（3 値 ＋ Hadamard 回転・5.95 GB・98.2%・作り方は非公開・PrismML の llama.cpp の fork だけ）・ISTA の **3Bit-GSQ（vLLM 0.27.1 ＋ パッチで読める・MTP なし）**。公表の速度は batch 1 だけ・L4×4 の同時 ~21 本では重みは読む量の半分で上限 ~1.4〜1.6 倍の見積もり・exp015 の INT4 は G4 で 1.05 倍・−4.33 |
| [quantization-recovery-training-2026-10](external/quantization-recovery-training-2026-10.md) | 量子化の精度を戻す学習の地図（PTQ の丸めの学習・QAT・**QAD = 全精度の自分を教師にした蒸留**・on-policy の蒸留・回復アダプタ）。推論モデルでは CE の QAT は PTQ より悪くなりうる・KL の蒸留が効く。27B の W4A16 は PTQ でほぼ損なし・3 bit 以下で要る。**本番は Marlin の重みだけ FP8 ＋ FP8 KV（L4 のログで確認）**・1 歩に読む量の半分は KV → 4 bit で上限 ~1.2 倍・3 bit ~1.4 倍。QAD の費用 27B × 0.3B トークン ≈ 45 H100 時間 |
| [small-model-training-2026-10b](external/small-model-training-2026-10b.md) | 小型モデルの学習を Colab H100 / G4（20〜45 GPU 時間）で見直し: 新しい 4B / 8B は不可・Qwen3.5 は DFS の KV 巻き戻しが壊れる・sorokin 4B の continued SFT（eval 系譜を除く）を推奨。NVARC の合成データは eval 120 の説明を含む（sorokin の public eval は汚染） |
| [looped-transformers-2026-10](external/looped-transformers-2026-10.md) | Looped Transformer / 再帰モデル（DRM・TraceViT・LoopViT・URM・Ouro・TRM）: public eval で最良 ~25%・hidden 検証は TRM 6.25% だけ・NVARC と重なる → 見送り（SOFT） |
| [sensenova-loop-9b-2026-10](external/sensenova-loop-9b-2026-10.md) | SenseNova-Loop-9B-Preview（10-30・Apache-2.0）: Qwen3.5 系の 32 層・層 4〜27 を 2 回通す（56 層相当・~14.6B）＋ mHC・公表は agent / 業務系 8 本だけで Terminal Bench 2.1 / τ³-Banking は Qwen3.5-27B に負け・推論 / ARC の値なし・Qwen3.8-27B と同じ表は無い・vLLM 実装なし → 転用なし（SOFT・10-31） |
| [landscape-2026-10](external/landscape-2026-10.md) | 2026-06〜10 の外部動向（公式 LB・上位チームの推移・新モデル・Nemotron ARC データ・NVARC fork の実装知見） |
| [qwen38-effort-2026-10](external/qwen38-effort-2026-10.md) | 公式 LB の Qwen3.8-27B の effort 別の点（v2 Semi-Private: low 22.8・medium 13.2・xhigh 42.4）。medium だけ template が system に何も足さない・私たちは medium 固定だった → exp018 |
| [tensorfold-2026-10](external/tensorfold-2026-10.md) | 投機的デコードの推論エンジン TensorFold（2026-09 末）: 利得は低い同時本数で、同時 16 本では vLLM の 1/4・L4 / TP4 / FP8 / offline の経路なし → 見送り（SOFT）。vLLM の MTP / DFlash を直答の L4 で測る手は残る | 10-27 再確認: 27B は GB10 / Mac の 4bit だけ・L4 / TP4 の記載なしで据え置き
| [strata-2026-10](external/strata-2026-10.md) | 民生 GPU 向けの推論エンジン Strata（0.2.6・2026-10-27 調査）: 対象は Flash-Next / 35B-A3B / DeepSeek-V4.1-Flash の低ビット（2 bpw 前後・FP8 なし）・1 本の速さだけで同時の記載なし・27B dense は対象外 → 見送り（SOFT） |
| [eagle4-2026-10](external/eagle4-2026-10.md) | EAGLE-4（10-20 公開・Qwen3.8-27B 向けの 1 層の自己回帰の drafter 3.09B ＋ 負荷で木 / chain の大きさを決めるハーネス）: B300 の T 1 で対 MTP 1.65 倍（同時 1）→ 1.11 倍（同時 512）・同時 32 で DFlash2 と並ぶ・vLLM の木は量子化しない KV が要る・source-available。L4×4 の同時 21・FP8 KV は未測定 → 最初の一手は ARC の思考での生成なしの chain の受理（SOFT） |
| [dflash2-2026-10](external/dflash2-2026-10.md) | Qwen3.8-27B 向けの block diffusion の drafter DFlash2（1 歩で 7 トークン・受理長 4.1〜5.5）: 報告の速さは H200 で同時 1〜8 で 2.3〜3.4 倍だが同時 32 で 1.0〜1.45 倍・学習の文脈 4k・vLLM は未マージ PR。L4×4 の直答（同時 21〜24・文脈 ~8 万）では効きにくい見込みで MTP 2 より優先度は低い（SOFT・未測定） |
| [serving-versions-2026-10](external/serving-versions-2026-10.md) | vLLM 0.31.0 / SGLang 0.5.21 のリリースノートで L4×4 の直答（Qwen3.8-27B・GDN・MTP 2）に効きうる項目: sm89 や dense GDN の速度の項目は無く、FlashInfer 0.7・スケジューラ（KV を持つ要求の優先）程度。使った版は vLLM 0.30.0・SGLang 0.5.20。Kaggle の 0.31 の wheelhouse（cp312 / cp313） |
| [tensorrt-llm-2026-10](external/tensorrt-llm-2026-10.md) | TensorRT-LLM で 27B を L4×4 で速くできるか（ユーザーの問い・10-22）: `v1.4.0rc1` に Qwen3.5 系の dense 27B（GDN は FLA 系の Triton・one-model MTP）の対応あり・Ada は対応表に載る。第三者の比較は RTX 5090 1 枚・MTP なしで vLLM の +7〜14% だけ。AIMO-2 の 210 → 554 はエンジンの差ではない（FP8 ＋ ReDrafter 対 BF16）。**うちの block-scale の FP8 が sm89 で通るかは未確認**・offline の install・ハーネスが vLLM 固有の機能に依存 → 最初の一手は Colab の L4 1 枚で小さい同じ構造のモデルを vLLM 対 TRT-LLM（SOFT・未測定） |
| [rtp-llm-2605.29639](external/rtp-llm-2605.29639.md) | RTP-LLM（Alibaba の推論エンジン・arXiv 2605.29639・ユーザーの問い 11-01）を入れていたら有望だったか: ARC の手法ではなく systems 論文。勝ちは読み込み・TTFT・PD 分離・cache = 待ち時間の側で、throughput を測った唯一の対は vLLM と同じ（1,082 対 1,085）・decode の勝ちは DeepSeek-V3 の投機 1.12 倍だけ。`Qwen3_5ForConditionalGeneration` は main に登録あり（MTP も）だが release / PyPI に無い（Python 3.10・bazel・Aliyun の docker）→ **有望ではなかった（SOFT・期待値 ~0〜+1）**・再開は Qwen3.5 入りの release ＋ L4 1 枚の比 ≥ 1.15 |
| [swift-thinkingcap-2026-10](external/swift-thinkingcap-2026-10.md) | 思考を短くした 27B の fine-tune（ユーザーが Swift を発見・10-22）: Swift 1.5（UkisAI・RL ＋ OPD・GPQA 同じで思考 −42%・AIME 98.7 → 96.0）・ThinkingCap-Qwen3.8（平均 −37%・AIME 98.1 → 94.3）。ARC の数字は無い。天井は大きい（被覆が律速 → ×1.5 相当で +10 点の桁）が、落ちているのが思考の長い数学 = ARC の負け筋と同じ所。license は非 OSI（Swift Open / PolyForm）→ 賞の対象の危険。Swift 1.5 の FP8（第三者・block 128・30.9 GB・MTP あり）あり（SOFT・未測定） |
| [qwen38-27b-finetunes-osi-2026-10](external/qwen38-27b-finetunes-osi-2026-10.md) | Qwen3.8-27B の派生 954 本から OSI のライセンスで本線に効きうるもの（10-22）: 思考を短く = sabi-noema（RL・GPQA 90.6・agent の出力 −55%）・Qwopus3.8-Flash（**MTP の受理 66 → 81%**・生成 −10%）・Qwen3.8-27B-pi（GRPO の効率の報酬）・Tess-4.5（−25%）・Salience-R6・Signal・Tessera-CJK。KV = TelperionAI の MLA（2 倍・実験的な vLLM プラグイン 0.27.1）。どれも ARC の数字なし・効きの数字は agent の課題が主（SOFT） |
| [rl-short-trace-training-2026-10](external/rl-short-trace-training-2026-10.md) | 27B を学習で強く・短くする手法（2026-10-10）: 最短の正解の SFT 1 回は 5〜12% しか縮まない・大きく縮むのは「短く生成して指示を外して学習」・SimPO/DPO・長さ罰則 RL / 自己蒸留・打ち切り回答の学習（Elastic）。ARC の RL 事例（Barbadillo の崩壊・MiGrATe・Allspark の長さ罰則・ARC3 の 27B SFT は hidden に移らず）。Unsloth の Qwen3.8-27B 対応（SFT は公式・RL は vLLM なしの経路・27B 32k は CPU offload の checkpoint で載った例のみ・merge で MTP が消える）。Nemotron-RL の train の半分が public eval 由来。**10-11 追記**: 小さいモデルの GRPO（ARC では ARC-AGI-1 の数 pt だけ・ARC-AGI-2 を動かした例なし・成功例は始点 pass@1 > 0 から）・Kaggle の数学コンペ AIMO 1〜3（主流は強い base ＋ 長い SFT ＋ 推論の工夫・RL/DPO は長さを縮める後段・AIMO-3 入賞は全員学習なし） |
| [one-shot-rlvr-2504.20571](external/one-shot-rlvr-2504.20571.md) | 1 例の RLVR（arXiv 2504.20571 v3・2026-10-14 読了）: 小さいモデル・短い応答では 1 例で全量並み、長い思考の R1-Distill では効きが一番小さい（+1.4 対 +3.7）。27B の直答のオンライン GRPO は計算が回らない → 移るのは「当たりが揺れる例を選ぶ」「正解と外れの対（オフラインの DPO）」「エントロピーを保つ」。本文の ARC は AI2 の科学問題で ARC-AGI ではない |
| [prior-art](external/prior-art.md) | 過去・類似コンペの上位解法、有効/無効だった手法 |
| [arc-prize-2025-solutions](external/arc-prize-2025-solutions.md) | ARC Prize 2025 の public/private LB と shake-up の定量・上位チームの手法・Kaggle 枠内の program synthesis の有無・アンサンブルの実測（2026-10-02） |
| [ling-3.0-flash-2026-10](external/ling-3.0-flash-2026-10.md) | Ling-3.0-flash（124B / 有効 5.1B・MIT・KDA ＋ MLA）: vLLM 0.30 が載せる・KV が Flash-Next の ~半分・公式 int4 は L4×4 で KV が残らず REAP-320 の自前 W4A16 なら 27B の ~1.0〜1.3 倍（机上・10-23） |
| [sota-models](external/sota-models.md) | SOTA モデル・候補アーキ・ベンチマーク値（モデルカード・LB 由来） |
| [harness-memory-2608.15008](external/harness-memory-2608.15008.md) | Harness the Memory（arXiv 2608.15008）: エージェントの記憶の基盤 11 方式の比較（Qwen3 / Gemma-4・ARC は無し）。「読む幅より書く深さ」・取り出しすぎると agent の課題は悪化。ARC2 の直答への読み（ユーザー共有 10-18） |
| [inftythink-2503.06692](external/inftythink-2503.06692.md) | InftyThink（ICLR 2026）: 問題 ＋ 直前の要約だけで推論を短い区間に分ける。学習ありで AIME24 +11（7B）・**学習なし（プロンプトだけ）は下がる**。ARC2 への読み: 薄まりの実測が先・区間ごとの prefill は全文の再 prefill より短い（ユーザー共有 10-18） |
| [mimo-v26-pro-license-2026-10](external/mimo-v26-pro-license-2026-10.md) | MiMo-V2.6-Pro（OpenRouter）を教師に使うときの license と規約: 重みは MIT（metadata だけ・LICENSE のファイル無し）・OpenRouter と Xiaomi の規約に出力での学習の禁止は無い・provider は GMICloud の bf16 に固定（10-24） |
| [deepseek-v41-flash-1017-2026-10](external/deepseek-v41-flash-1017-2026-10.md) | DeepSeek-V4.1-Flash-1017 を教師に: 公式 ARC-AGI-2 は V4.1 Flash 72.9%（78.1% は二次の投稿だけ）・MIT（LICENSE あり）・284B-A13B で Kaggle に載らず教師の用途だけ・推奨 max_tokens ≥ 256K = 本が長い公算（10-24） |
| [nanbeige43-33b-2026-10](external/nanbeige43-33b-2026-10.md) | Nanbeige4.3-33B（BOSS 直聘・10-24 公開）: Apache-2.0（metadata だけ・LICENSE 無し）・素の Llama の dense 33.1B（52 層全部 full attention・MTP なし・effort の knob なし）・KV / トークンは 27B の ~3.3 倍で L4×4 の KV は ~0.4 倍・スループット ~0.25〜0.45 倍（机上）・推論の公表値は 27B と並ぶだけで ARC の値なし・API のホストなし → 置き換え・教師とも優先度低（10-25） |
| [runaway-reasoning-detection-2026-10](external/runaway-reasoning-detection-2026-10.md) | 長い思考の暴走・ループ・失敗を途中で検出する研究 ~25 本（10-27・ユーザー依頼）: ループは推論モデルで多く吸収的（Circular Reasoning・開始時にエントロピー → 0）・テキスト表層の信号は弱い（0.59）・**pooled の AUROC は問題の難しさで説明される（タスク内 0.496・2609.03436）**・深い所では固定の長さの上限が強い。すぐ試す上位 3 = 文字列のループ検出・DeepConf 型の logprob の窓（MTP との併用は要実測）・長さ ＋ 兄弟の試行による配分 |
| [thinking-control-2026-10](external/thinking-control-2026-10.md) | 思考の制御の研究（10-27・ユーザー依頼）: Thinking Intervention（思考の冒頭への差し込みが最も効く・MATH で −23% トークン / −0.8 pt）・s1 の budget forcing・NoWait（Wait / Hmm の抑制で −27〜51%）→ 本番の外れの主因は上限側なので延ばすより閉じさせる向き・冒頭の prefill と logit_bias は patch 不要 |
| [qwenputer-2026-10](external/qwenputer-2026-10.md) | Qwenputer（10-22・ユーザー共有 10-30）: Qwen3.5 4B の GDN の状態を RAM にして、RISC-V の CPU を重みに書き込む（学習なし・L4 で ~3,200 CPU トークン/s・多倍長の算術は Python の道具並み）。得は外の実行環境との往復が無いことで、役割は Python の道具と同じ。道具の軸は exp083 / 084 で負け、27B と vLLM への移植は期限に収まらない → 見送り（SOFT） |
- [SGLang × Qwen3.8-27B × 4090×4 の Qiita 記事（2026-10-31）](external/sglang-4x4090-qiita-2026-10.md) — 素の decode 1.35 倍は同時 1・BF16・短文。L4×4 の同時 21 では exp017（同時 24 で同速）・exp036（MTP で KV 516k）から勝つ見込み低い（SOFT）。prefill の graph 1.55 GiB は exp036 S0 の OOM の対策。同じ著者の vLLM の記事（Ada で GDN の融合 decode が Triton に落ちる・MTP で融合に入れない）は 0.32 の本番に当たらない（ログで `GDN spec decode kernel: cuda` を確認）

- **最初の調査の順番**: overview（ルール）→ data（実物）→ task-knowledge（領域知識）→ papers / sota-models / prior-art。理由と手順は [SETUP](../../SETUP.md) の 3。
- 調査が深まったら `external/{library}.md`（例: 使うフレームワークの仕様・既知の不具合）のようにページを足してよい。
  足したらこの索引に 1 行加える。
