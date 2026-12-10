# Qwen3.8-27B の fine-tune で OSI のライセンスのもの（思考を短く・推論を強く・KV を軽く）（2026-10-22）

> 調査 2026-10-22（ユーザー「Swift は Open Source じゃないのでやめる。Qwen3.8 27B を学習させたモデルは HF に結構あるから探そう。Clef は意思決定特化で使いづらそう。だらだら喋りを抑える学習をしたモデルはいくつかありそう。Tess-4.5-27B は Apache 2」）。前の調査: [swift-thinkingcap-2026-10](swift-thinkingcap-2026-10.md)（非 OSI で見送り）
> **→ 10-22 sabi-noema・Qwopus3.8-Flash・Tess-4.5 の 3 本を [exp113](../../../experiments/exp113/README.md) で測る**
> 方法: HF の API で `base_model:{finetune,adapter,merge}:Qwen/Qwen3.8-27B` を全件（finetune 681・adapter 248・merge 25 = 954 本）→ license が apache-2.0 / mit / cc-by-4.0 の 761 本 → 名前とタグで量子化・abliterated・drafter・分類器（decision model）を除いた 491 本のカードを取得 → 「思考を短く」「ARC」「推論ベンチ ＋ RL」の語で絞って読んだ（取得物は scratchpad・再取得は同じ API で）

## 候補（OSI・本線に効きうる順）

| repo | 作り方（カード） | 効き（カードの数字・ARC の数字はどれにも無い） | 注意 |
|---|---|---|---|
| **`sabicap/sabi-noema`**（10-13・Apache-2.0） | open-source の RL 環境だけで RL（agent・SWE・tool） | GPQA 90.6（base 89.2）・LCB 88.0（89.7）・MMLU-Pro 85.1（85.4）。出力トークン: TB2.1 の中央 29.3K 対 base 65.3K（−55%）・DeepSWE −30% | トークンの数字は agent の課題だけ（GPQA の思考の長さは無い）。MLA 版あり |
| **`Jackrong/Qwopus3.8-27B-Flash`**（09-03・Apache-2.0） | 閉じたモデル（Claude・GPT）の軌跡を再構成した SFT ＋ 反復の標本と報酬で更新（sequence-level の重要度比） | **MTP の受理 66.3% → 81.1%**（数学）・decode +12.8%・数学 / 物理 / 化学の生成 −9.9%・「暴走する長い思考」が減る | 作者の手元の測定だけ。閉じたモデルの出力で学習（ライセンスは Apache） |
| **`bytkim/Qwen3.8-27B-pi`**（09-29・Apache-2.0） | 軌跡の SFT ＋ GRPO（検証した結果 ＋ 推論の効率の報酬。low / medium を短く・xhigh は正しさ優先） | xhigh で base より高い点を出力 −23%（Pi の coding の課題） | Pi の agent 用 |
| **`migtissera/Tess-4.5-27B`**（10-18・Apache-2.0・ユーザーの例） | 非公開 | BenchLocal 150 で base と同点を −25% のトークン（CLI −32%・抽出 −43%）・ReasonMath-15 は 15 / 15 で同じ | 推論の長い課題の数字が無い |
| `vectionlabs/Salience-27B-R6`（09-06・Apache-2.0） | 「答えが出たら考えるのをやめる」を重みに（R6）・MTP の受理も目標 | 数字はカードの本文に見当たらない | 「飽和した選択式の知識ベンチで R5 より少し下」と自分で書く |
| `agentionai/Signal-3.8-27B`（09-10・Apache-2.0） | 「直截に」の指示の下での自己蒸留（外部データなし） | 一般の質問の思考の中央 −52%・GSM8K −32%（思考 119 → 81 の短い課題） | 長い推論での効きは不明 |
| `ZelligeAI/Tessera-27B-B-CJK`（10-11・Apache-2.0） | 思考を中英混じりの圧縮した記法で書く学習 | coding agent の 1 ターンの思考 0.50〜0.64 倍 | exp074（プロンプトで中国語の思考 → 英語のまま）と逆の作り。ARC の盤の書き写しで損の恐れ |

**別の軸（KV）**: `TelperionAI/Qwen3.8-27B-MLA`（09-30・Apache-2.0・学習なしで MLA に retrofit）: attention の KV / トークン 64 → 32 KiB（2 倍）・SWE-bench Verified 0.395 → 0.421・出力 0.88 倍。**vLLM の実験的なプラグイン（vllm 0.27.1 を入れる）でしか動かない**。私たちは KV 律速で天井 +1.2〜+2.6 点（AN031）→ プラグインを 0.30 に載せられるかが先。sabi-noema にも MLA 版がある

**除いたもの**: `Cloudflare/clef`・`autotrust/JEV-27B`・`perplexity-ai/pplx-decider*`・`vllm-sr/d3` など（文章を書かない分類器 = 意思決定モデル）・`ziyan98/E2K-cd82-*`（ARC-AGI-3 の 1 ゲームで学習した研究用のチェックポイントの列・自分で「format collapse・負の結果」と書く）・`tsinghua-sigs-robot-lab/VeriLoop-E2`（AIME 98.3・GPQA 93.9・TB2.1 88.8 と主張するが 27B として桁外れ・本体の Harness は非公開 → 主張を割り引く）・`hotdogs/thinkingcap_qwen3.8-27B_svd_lora`（ThinkingCap = PolyForm の派生）・abliterated / uncensored / 創作 / 言語特化の系統・merge（Moxie など Qwen3.6 との混合）

**ユーザーが挙げた変わり種（10-22・未測定・回していない）**: `HemmingwayAI/Hemmingway-1`（問題を解く系ではない）・`AlexWortega/Qwen3.8-27B-antislop`（EQ-Bench を上げた GRPO・文章の質の rubric の報酬）・`huihui-ai/Huihui-Qwen3.8-27B-abliterated`（abliteration で推論の性能は上がるのか、という問い）。測るなら exp113 と同じ形（rand30 × 1 本・本番の template）で 1 本ずつ

## 解釈（SOFT・未測定）

- どれも ARC で測られていない。カードの効きの数字の大半は agent / coding の課題（1 ターンが短い・ツールの往復）で、私たちの「1 本で 4〜6 万トークン考える直答」とは型が違う → **カードの −25〜−55% が ARC に移るかは不明**。思考を短くした系統で落ちやすいのは思考の長い数学（Swift / ThinkingCap の AIME −3〜−4pt）で、ARC はそちら側
- **Qwopus-Flash の MTP の受理 +15pt は、思考が短くならなくても速さに効く**（MTP 2 の受理長が上がれば 1 歩あたりのトークンが増える。exp103 の prob の +6% より大きい可能性）。ただし作者の手元の値
- 測るなら: Colab G4 の BF16 で、本番のプロンプト・61k・xhigh・MTP 2 のまま重みだけ替え、rand30 の部分集合で 1 本の当たりと 1 本のトークン・MTP の受理長を取り、exp069 の 4 本（FP8）を対照に 12h の模擬（AN033）で読む。FP8 対 BF16 の差が交絡する（スクリーニングの線は大きく取る）

## 出典

- HF API（`https://huggingface.co/api/models?filter=base_model:finetune:Qwen%2FQwen3.8-27B&limit=1000` ほか・2026-10-22）と各 repo の README
- https://huggingface.co/sabicap/sabi-noema ・ https://huggingface.co/Jackrong/Qwopus3.8-27B-Flash ・ https://huggingface.co/bytkim/Qwen3.8-27B-pi ・ https://huggingface.co/migtissera/Tess-4.5-27B ・ https://huggingface.co/vectionlabs/Salience-27B-R6 ・ https://huggingface.co/agentionai/Signal-3.8-27B ・ https://huggingface.co/ZelligeAI/Tessera-27B-B-CJK ・ https://huggingface.co/TelperionAI/Qwen3.8-27B-MLA

## 追記 2026-10-28: BAAI/AREX-2（ユーザーの共有「27B を学習させたパターンだと強い可能性は」）

- https://huggingface.co/BAAI/AREX-2 ・ HF API: 作成 2026-09-29・license 表記 apache-2.0（LICENSE は Apache 2.0 の本文・カードは「Qwen の base の条件にも従え」）・base_model = Qwen/Qwen3.8-27B・BF16 のみ（FP8 の公式版なし）
- 学習: 機械学習と競技プログラミングの課題（検証できる報酬）＋ AREX の deep research のデータ。売りは「複数ラウンドで解を改善する（propose → measure → reflect → revise）」。SFT か RL かはカードに書かれていない
- 表: Frontier-CS 70.7・MLE-Lite 81.8・BrowseComp 84.0・HLE（text）52.6・GAIA 92.2。**base の 27B の列が無い**（差が読めない）・**ARC・数学・GPQA の点は無い**
- 手元で確かめた構造（config・index・template）: `Qwen3_5ForConditionalGeneration`・64 層（linear 3 : full 1）・語彙 248,320 = base と同じ形。**`mtp.*` の重みが 0 本**（config には mtp_num_hidden_layers 1 がある = sabi-noema と同じ状況 → MTP 2 には exp116 の base の頭の移植が要る・移植は受理長 2.382 で効いた前例）。**chat_template.jinja は本番の template とバイト一致**（sha c3cf9e34abf4… = HF の Qwen3.8-27B-FP8 と同じ）
- 前例: exp113 の 27B の fine-tune 3 本（agent / 短い思考向け）はどれも base を超えなかった（Qwopus は害）・exp119 の agent 向けの 9B 派生も ARC に効かなかった = 「agent / code の表の伸びは ARC の直答を予測しない」の前例が 4 本
- 読み: 当たりの事前の見込みは低いが、天井 0 とは言えない（algorithmic programming の検証つき学習は、ARC の規則の帰納に近い領域の中で一番近い）。測るなら h1 × 事実あり × k1 で exp145 の素（raw 21.5）と並べる（G4・その場の FP8・~15 units）。本番に入れるには FP8 の checkpoint（~28 GB）を Kaggle の model に上げる・MTP の頭の移植・commit が要る（11-01 の final に間に合うかが際どい）
- **10-28 測った → [exp150](../../../experiments/exp150/README.md): 直答 raw 14.0 対 27B 21.5・1 回書き oracle 9.67 対 15.5 = 両方 NO（SOFT）**
