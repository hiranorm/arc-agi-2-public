# step-back-prompting: Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models

> 関連: [papers](index.md) · [self-backtracking](self-backtracking.md) · [AN027](../../analysis/AN027-2026-10-18-unsolved-thinking.md)（取れていないキーの思考を読む）· [exp093](../../../experiments/exp093/README.md)（HARD / SOFT の指示）· [exp039](../../../experiments/exp039/README.md)（段階式・思考の持ち越し）· [ideas](../../experiments/ideas.md)

- **出典**: arXiv 2310.06117（v1 2023-10・v2 2024-03-12・ICLR 2024）/ Huaixiu Steven Zheng, Swaroop Mishra, Xinyun Chen, Heng-Tze Cheng, Ed H. Chi, Quoc V. Le, Denny Zhou（Google DeepMind）/ コード: 記載なし
- **読んだ深さ・日付**: skim（手法・主要表・誤りの分析・プロンプトの付録 Table 7〜14）/ 2026-10-20。付録 E.2 以降の例は読んでいない
- 発端: ユーザー（10-20）「長コンテキストでの写しミス・法則の間違った一般化への対策として、これらのプロンプト手法を試してみたい」

## 一言で

問題を解く前に、**一段抽象的な問い（step-back question）か、背後の原理**をモデルに答えさせ、その答えを足場に元の問題を解かせる 2 段のプロンプト。few-shot の例は 1 本で足りる。

## 何をしたか（手法）

2 段に分かれる。

1. **抽象化（Abstraction）**: 元の問いから、より一般的な問いに言い換えさせるか、関わる原理を抜き出させる。
   - 物理・化学（Table 7）: 「You are an expert at Physics/Chemistry. You are given a Physics/Chemistry problem. Your task is to extract the Physics/Chemistry concepts and principles involved in solving the problem. Here are a few examples: Question: … Principles Involved: …」
   - 知識 QA・多段推論（Table 12）: 「You are an expert at world knowledge. Your task is to step back and paraphrase a question to a more generic step-back question, which is easier to answer.」
     - 例（TimeQA）: 「Which position did Knox Cunningham hold from May 1955 to Apr 1956?」→「Which positions have Knox Cunningham held in his career?」
2. **抽象に基づく推論（Abstraction-grounded Reasoning）**: 1 段目の出力を入れて元の問題を解かせる。
   - 物理・化学（Table 8）: 「…You are given a Physics/Chemistry problem and a set of principles involved in solving the problem. Solve the problem step by step by following the principles. … Question: … Principles: … Answer:」
   - 知識 QA（Table 14）: 元の問いの検索結果と、step-back の問いの検索結果の両方を渡す（RAG）。
- **別々の呼び出し**で、1 段目の出力を 2 段目のプロンプトに埋め込む。STEM では RAG を使わない。
- GSM8K だけは原理が簡単なので、原理と解答を 1 つの例にまとめた（1 呼び出しに近い形）。
- 復号は greedy。5 回の平均。採点は PaLM-2L による few-shot の同値判定（人手との一致 97〜99%）。

## 主要な数字（表・条件つき）

**条件（全表に共通）**: モデルは **PaLM-2L（instruction-tuned）・GPT-4（2023 版）・Llama2-70B**。いずれも**思考（長い reasoning trace）を持たない世代**で、出力は数百トークン規模。比較の相手は「素」「CoT（zero-shot）」「TDB（Take a Deep Breath）」。

MMLU 高校 物理 / 化学（Table 1）:

| 方法 | 物理 | 化学 |
|---|---|---|
| PaLM-2L | 66.4 | 70.9 |
| PaLM-2L ＋ CoT | 65.0 | 75.3 |
| PaLM-2L ＋ TDB | 65.7 | 73.8 |
| **PaLM-2L ＋ Step-Back** | **73.2** | **81.8** |
| GPT-4 | 69.4 | 80.9 |
| GPT-4 ＋ CoT | 82.9 | 85.3 |
| GPT-4 ＋ Step-Back | 84.5（CoT 比 +1.6） | 85.6（+0.3） |
| Llama2-70B → ＋ Step-Back | 51.9 → 64.8 | 55.7 → 66.7 |

知識 QA（Table 2・PaLM-2L）: TimeQA 41.5 → RAG 57.4 → **Step-Back ＋ RAG 68.7**。TimeQA Hard 40.4 → 62.3。SituatedQA 54.3 → 61.0（GPT-4 素 63.2 に届かない）。

多段推論（Table 3・PaLM-2L）: MuSiQue 35.5 → CoT 38.7 → Step-Back 42.6 → ＋ RAG 42.8。StrategyQA 82.8 → Step-Back 82.7（**RAG なしでは差なし**）→ ＋ RAG 86.4。

GSM8K（Table 4・PaLM-2L）: 素 75.8・1-shot 84.5・CoT 84.4・TDB 82.2・Step-Back 84.3 → **差なし**。

## 効いた要素 / 効かなかった要素

- **誤りの分析（MMLU 物理・PaLM-2L）**: Step-Back は素の誤りの 20.5% を直し、**11.9% を新しく壊す**。残った誤りを 5 型（原理・事実・計算・文脈の喪失・推論）に分けると、**原理の誤り（抽象化の段の失敗）は少数で、90% 以上が推論の段**（推論と計算が最大）。
  - 論文の結論も「推論の段が律速として残る」。
- TimeQA（Step-Back ＋ RAG）: 素の誤りの 39.9% を直し、5.6% を壊す。残りの誤りは推論が半分強、検索の失敗が ~45%。step-back の問いそのものはほとんど失敗しない。
- **few-shot の例の数**: 1〜5 本で頑健。1 本で足りる（著者は「抽象化は文脈内で教えやすい」と読む）。
- **効かない場所**: 原理が簡単な問題（GSM8K）・抽象化しても得る情報が無い問い（「2000 年の米大統領は」）。強いモデルに CoT を付けた後では得が小さい（GPT-4 で +0.3〜1.6）。

## このコンペへの転用

事実（論文）と解釈（示唆）を分ける。

- **条件の違い**（論文の数字を根拠に使う前に、モデルの大きさ・年・トークン長を書く）:
  - 論文は 2023 年の**思考なしのモデル**・数百トークンの出力・知識 QA と高校物理。私たちは Qwen3.8-27B の **xhigh（思考 61k）・1 本 ~5 万トークン**で、思考の中で既に仮説と検証を繰り返している。
  - 得が大きかったのは「検索 / 想起の足場」が効く課題（TimeQA +27）。計算・手続きが主の GSM8K では 0。強いモデルに CoT を付けた後の上乗せは +0.3〜1.6。
  - 示唆: 長い思考を持つモデルでは、抽象化は思考の中で自発的に起きている公算が高く、**上乗せは論文より小さい側**に見積もる。
- **論文の誤りの分析は、私たちの AN027 と同じ形**:
  - 論文では残りの誤りの 90% 以上が推論の段で、原理の段は少数だった。
  - AN027 では、取れていない 29 キーのうち **22 キー（76%）で正しい規則が思考に一度は出ている**。外れの主因は、手の実行（盤の書き写し）と手の検証（自分の写しとの照合で正しい案を捨てる）だった。
  - 示唆: step-back が狙う「原理の誤り」は、私たちの外れの中では少数派。**「写しミス」には直接は当たらない**。
- **当たりうる母集団**（AN027 の型から）:
  1. **「test が train に無い場合を含む」7 / 29**（例: 89565ca0 は区画を 6・5 と正しく数えたのに「train の出力は全部幅 4」で 4 に切った。88e364bc は斜めの角の接触）＝ **法則の間違った一般化**。
     - 示唆: step-back の問いを「train の全例と test 入力の両方を覆う一般の規則は何か・test は train とどこが違うか」にすれば、ここに当たる。ユーザーの言う「間違った一般化」の対策は、この型への手として読む。
  2. **「規則を見つけていない」8 / 29**: 原理の段が効く場所（論文の Llama2 / PaLM の素の得に近い）。ただし規則を見つけられない理由が抽象の欠如なのかは未確認。
  3. 写しミス（手の実行 8・正しい案を捨てた 6）: 1 呼び出しの step-back では当たらない。**2 呼び出しにして、2 段目を新しい文脈で始める**なら、2 段目の思考は短い位置から始まる。ただし手元の測定は、この経路の天井が小さい側を指す:
     - [exp079](../../../experiments/exp079/README.md) の recall（思考を 0〜100% で切って盤の行・セルを聞く）: 行の正答率 0.90 → 0.88（acc(1.0) − acc(0.25) = −0.038 [−0.092, +0.013]・事前登録の「平ら」）。写していない問いだけでは −0.062 [−0.143, 0.000]（事後の層別）。深い切り口で増えたのは**入出力の取り違え**（input を聞いて同じ例の output を返す）で、位置の数え違いではない
     - [exp080](../../../experiments/exp080/README.md)（30k で区切る・学習なしの InftyThink 型）: 要約を持って新しい文脈で続ける summary_v2 は **Δ −0.064（−0.115〜−0.010）**・問題の本文を思考に差し込み直す reinject は **Δ +0.023（−0.017〜+0.070）** → どちらも本番に入れない（SOFT）
- **ARC への写し方の候補**（どれも未試行）:
  - **(a) 1 呼び出し・指示の 1 段落**: 「Your response:」の前に「まず一歩引いて、座標を使わずに変換の一般原理を 1〜2 文で述べ、train の全例で成り立つかと、test 入力が train と違う点（大きさ・物体の数・train に無い配置）を挙げ、原理がそこへどう延びるかを決めてから盤を作れ」。
    - 経路は exp072 / exp074 / exp093 と同じ hint で、費用は ~0 トークン。
    - 負け筋: 指示に従わない（exp074）・効いても揺れの内（exp072 −0.05・exp083 −0.075）。
  - **(b) 2 呼び出し（論文の形）**: 1 段目で原理だけを短く出させ（effort を下げるか、思考の上限を小さく）、2 段目の本番の直答に「Principles（別の分析の出力・誤りうる）」として渡す。2 段目は新しい文脈になる。
    - 負け筋: ①1 段目の誤った原理が誤導する（AN027 で事実のブロックが誤導した 6 / 29 と同じ経路）②1 段目のトークン分、12h の本数が減る（AN018）③**思考を捨てる側には負の前例がある**: exp039 で後段に前段の思考を持ち越した C が、持ち越さない Cn に 11 対 6 で勝った（予算の差と交絡・SOFT）。exp080 の要約を持って新しい文脈で続ける形も −0.064。
  - **(c) 原理を 2 枠目の多様化に使う**: 1 本目と違う原理を 2 本目に渡す（pass@2 の 2 枠目）。AN027 の「train ではいつも」で選んだ型（89565ca0・dbff022c）は、どちらの案も train を通るので、2 枠目の領分。
- そのまま使えないもの: RAG の部分（ARC には検索する知識が無い）。few-shot の例も、ARC では 1 例が数千トークンになり、思考の予算を食う（zero-shot の指示で代える）。

## 未確認・疑問

- 思考を持つモデル（o1 系・Qwen3 の thinking）で step-back を測った追試はこのページでは調べていない。強いモデルで得が縮む向き（GPT-4 ＋ CoT で +0.3〜1.6）は論文の表から読めるだけ。
- 「新しく壊す」率（物理で 11.9%）は、私たちの 1 本の正解率でも同じ規模で出うる。exp072 / exp083 の「揺れの内の負け」と区別するには、30 タスクでは分解能が足りない（雑音の幅 ±0.08）。
- 付録 E.2 以降（勝ち例・負け例の全文）は読んでいない。
