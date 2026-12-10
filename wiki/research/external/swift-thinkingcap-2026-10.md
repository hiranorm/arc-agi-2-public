# 思考を短くした 27B の fine-tune: Swift（UkisAI）・ThinkingCap（BottleCap AI）（2026-10-22）

> 調査 2026-10-22（ユーザー「速さを売りにしている Qwen3.8 27B を学習させたモデルを見つけた」https://huggingface.co/ukisai/Swift-Qwen3.8-27b ）。既存記録の grep（`grep -rni "swift\|thinkingcap\|ukisai\|bottlecap" wiki/ experiments/*/README.md <memory>/`）→ ThinkingCap-Qwen3.8 は [lb-jump-2026-10-16 §2-9](../competition/lb-jump-2026-10-16.md) で名前と license だけ（GPU では未試行）。Swift は初出
> 関連: [AN021](../../analysis/AN021-2026-10-17-think-cap-correct-tokens.md)（ARC の正解の思考の中央 41.5k・上限 61k に 43% が当たる）・[AN033](../../analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（12h の模擬）・[rl-short-trace-training-2026-10](rl-short-trace-training-2026-10.md)（自分で短くする学習の調査）

## 事実

| | Swift 1.0 | **Swift 1.5** | ThinkingCap-Qwen3.8-27B |
|---|---|---|---|
| repo | `ukisai/Swift-Qwen3.8-27b`（09-08・gated） | `ukisai/Swift-1.5-Qwen3.8-27b`（09-16・rev b4c84d4・**gated なし**） | `bottlecapai/ThinkingCap-Qwen3.8-27B`（09-23・gated） |
| 作り方（カード） | 過剰な思考を引き起こす「思考の印のトークン」の使用に罰を与えて fine-tune ＋ ThinkingCap-Qwen3.6 からの転移成分 | 1.0 から RL と on-policy distillation を拡大（主に長い・agent・coding） | 非公開（Qwen3.6 版の記事は「思考 −46%・精度ほぼ同じ」） |
| 思考の削減（xhigh） | GPQA 平均 −41.0%・中央 −58.3% | GPQA 平均 −41.9%・中央 −58.5%・AIME −40.0% | 12 ベンチの平均 −37.2%（11〜66%）・GPQA −43.1%・AIME −30.2% |
| 精度（base → これ） | GPQA 88.38 → 88.28・**AIME 98.67 → 94.00**・HMMT 99.33 → 96.00 | GPQA 88.28 → 88.59・**AIME 98.67 → 96.00**・HMMT 99.33 → 97.33・LCB 76.76 → 81.71 | 平均 86.6 → 85.8・**AIME 98.13 → 94.27** |
| 評価の条件 | BF16・vLLM 0.27.1・xhigh・temperature 1.0 / top_p 0.95 / top_k 20（私たちと同じ）・5 seed | 同 | H200・vLLM 0.29.0・MTP 3・xhigh・同じサンプリング・4〜32 seed |
| 重み | BF16 55.6 GB・MTP の頭あり（15 本・BF16） | 同（55.6 GB・MTP 15 本）。FP8 は第三者の `realderpz/Swift-1.5-Qwen3.8-27B-FP8`（compressed-tensors・FP8_BLOCK・group 128・30.9 GB・MTP も FP8 の 22 本） | FP8 版あり（公式・`-FP8`）・NVFP4・GGUF |
| license | Swift Open License v1.0（年商 100 万ドル以下は商用も無料・それ以上は別契約） | 同 | PolyForm Small Business 1.0.0 |

- どのカードにも ARC の数字は無い。精度が落ちているのは、思考の長い数学（AIME・HMMT: −2〜−5pt）

## 解釈（SOFT・未測定）

- **天井は大きい**: 私たちは 12h の被覆が律速（周 0 の被覆 0.72・AN033）。1 本の当たりを保ったまま思考が ~0.6 倍になるなら、速さ ×1.5〜1.7 と同じ効き → 12h の模擬で **+10 点前後の桁**（AN020: ×1.5 で +13）。速度の手（MTP・KV・エンジン）で取れる数 % とは桁が違う
- **負け筋も同じ所にある**: ARC-AGI-2 は思考の長さに強く依存する（公式の 27B: xhigh 42.4 対 medium 13.2）。私たちの正解の思考の中央は 41.5k（AIME の平均 22k の ~2 倍）で、正解の半分は 40k より後に出る（AN021）。カードで落ちているのは、まさに思考の長い数学 → **ARC では落ちが大きい公算**。AN021 の機序（続きを考える方が新しく投げるより 1 トークンあたり得）とも逆向き
- 罰を与えたのは「過剰な思考の印のトークン」= "Wait" 型の自己点検の言い回しの公算 → ARC の思考は仮説の検証で "Wait, let me check" を多用する（AN027 の思考）→ 検証が減ると当たりが落ちる経路がある
- **ルール**: 「提出は OSAID の定義の open source の model・weights を持つこと」（rules §5.a）・「賞の対象者が open source にできないなら除外」（§3）。Swift Open License も PolyForm も OSI の承認のライセンスではない → **賞（上位 5）の対象から外れる危険**。§5.a.3（互換でないライセンスの事前学習モデルは OS ライセンスを付けなくてよい）との関係は未確定。LB とメダルの側の扱いも未確認
- 測るなら: Colab G4・rand30 の部分集合で、本番のプロンプト（lbl ＋ 事実）・61k・xhigh・MTP 2 のまま重みだけ替え、exp069 の 4 本（k0..3）を対照に使い回す（1 キー 2 本 ≈ 92 要求）。主は「1 本の当たり p」と「1 本のトークン」ではなく、その材料を入れた **12h の模擬の点**（AN033 の KV ＋ 文脈つき）。Swift 1.5 の FP8（第三者）は Kaggle の L4×4 にもそのまま持ち込める大きさ（30.9 GB）

## 出典

- https://huggingface.co/ukisai/Swift-Qwen3.8-27b ・ https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b （カード・config・index・API）
- https://huggingface.co/realderpz/Swift-1.5-Qwen3.8-27B-FP8 （config・index）
- https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B （カード）
- コンペのルール: `data/inputs/kaggle/2026-10-16/arc-prize-2026-arc-agi-2/pages/rules.md`（§3・§5.a・§6）
