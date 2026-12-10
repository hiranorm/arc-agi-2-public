# 27B を学習で強く・短くする手法の調査（RFT・短い正解の SFT・長さ制御 RL・ARC の RL 事例・Unsloth の対応・小さいモデルの GRPO・AIMO）

> 調査 2026-10-10（ユーザー「強化学習の手法を調査したい。unsloth で Qwen3.8 27B の学習ができるみたい。いまは、うまくいった回答のうち短いものを学習させるのを試そうとしている」）。調査だけで、方針・次の手は変えていない。
> 関連: [exp030](../../../experiments/exp030/README.md)（27B の LoRA スモーク）・ideas の 2026-10-10「27B を学習で強くする方向」（RFT を採用・GRPO は見送り）・[AN009](../../analysis/AN009-2026-10-10-light-arms-under-budget.md)（L4 で効くのは「トークンあたりの精度」）・[qwen38-effort-2026-10](qwen38-effort-2026-10.md)・[landscape-2026-10](landscape-2026-10.md)（Nemotron の ARC データ）・[small-model-training-2026-10b](small-model-training-2026-10b.md)

表記: **[事実]** は出典で確認できたもの。**[解釈]** は筆者の推論。**[未検証]** は出典を直接確かめられなかったもの、または伝聞。
論文の読んだ深さ: abs = 要旨だけ、skim = 手法と主な表（WebFetch の要約越しに読んだ。数字を根拠に使うときは原典の表で確かめる）、記憶 = 今回は読み直していない（[未検証] と同じ扱い）。

## 先に結論

1. **「短い正解だけを 1 回 SFT」で縮むのは、強い推論モデルでは 5〜12% 程度**。5 本の論文で揃っている（§2-B）。「xhigh 61k と同じ精度を短い思考で出す」には、素の RFT 1 回では届かない見込みが高い [解釈]。大きく縮んだ例は 3 系統だけ:
   - ①**短く出すよう仕向けて生成し、学習のときは仕向けを外す**（few-shot・簡潔の指示・低い effort で生成 → 元のプロンプトで SFT）
   - ②**短い正解 対 長い解答の選好学習**（SimPO / DPO）
   - ③オンラインの長さ罰則（RL）か on-policy の自己蒸留
2. **RFT は「解けなかった本が上限まで走る」浪費に効かない**。ARC-AGI-2 では大半の試行が外れて上限（61k）まで使う。RFT は正解の本しか学習しないので、ここは触れない。効くのは次の 2 つ [解釈]:
   - 打ち切り → 強制回答の学習（Elastic Reasoning 型）
   - 誤答に負の信号を入れる DPO / RL
3. **危険は 3 つ**。
   - 難問の劣化: 短縮が ~2 倍を超えると難しいセットから落ちる。
   - 検証と「不確か」の表明が消えて OOD が落ちる: 最大 −40%。ARC の eval は training に対して OOD。
   - SFT による pass@k（≒ oracle）の低下。
   - 採否はローカル eval の **oracle と top-2 を、複数の上限（例 24k / 40k / 61k）で base と並べて**読む [解釈]。
4. **ARC-AGI-2 で、27B 級の推論モデルを RL / SFT して hidden で効いた公開例は無い**。
   - ARC-AGI-3 の Kaggle では「Qwen3.8 27B / Flash-Next への SFT・蒸留で意味のある改善なし」「Qwen3.6 27B への BC は public +2pt で hidden に移らず」という自己申告がある [事実・投稿本文]。
   - ARC で「思考を短く学習」した直接の証拠は Allspark（2026-09・training の dev 96 タスク）だけ。
5. **Unsloth は Qwen3.8-27B に公式対応**（SFT・RL）。ただし RL は docs 上まだ vLLM なし（HF generate）の経路。27B の GRPO の notebook は無い。
   - 公開されている 27B の RL 事例（U4AR・2×H100・自作 trainer）は collapse して改善なし（p = 0.71）。
   - 61k の思考の rollout を 1 GPU で回す RL は、公開の実証が無い領域。

## 1. 手元の事実との接点（調査の前から分かっていること）

- 27B の effort は精度を大きく動かす。直答で xhigh 25.75 対 low 13.0（[exp019](../../../experiments/exp019/README.md)）。low は 50% が思考の途中で止まり、xhigh は 0 / 170。
- ゲームでは low はトークンが 1.04 倍で**短くならなかった**（[exp018](../../../experiments/exp018/README.md)）→ 「指示で短く考えさせる」では短くならない。
- 直答の上限は 32k が悪く、40k と 61k は未分離（[exp022](../../../experiments/exp022/README.md)）。
- **[解釈]** ①の「低い effort で生成して短い正解を取る」は、手元の 27B では low の止まりと精度の半減があるので、どれだけ正解の本が取れるかを先に数える必要がある。
- **[解釈]** 「40k と 61k が未分離」は「上限を下げても大きくは落ちない」帯があることを示す。打ち切り回答の学習（§2-E）の伸びしろはこの帯の幅で決まる。

## 2. 短い正解で学習する手法（オフライン・SFT 系）

### A. RFT / 自己学習の基礎 —— 複数の正解からどう選ぶか

- **RFT**（Yuan+ arXiv:2308.01825・2023-08・skim）[事実]
  - 方法: k = 100 を温度 0.7 で引き、正解だけを残し、式の列が同じものは 1 本にまとめる。
  - 効く主因は「**異なる推論経路の数**」。重複除去で性能はほぼ同じのまま、学習が軽くなる。
  - 数字: LLaMA-7B GSM8K で 35.9 → 41.7。**33B では伸びない**（54.6 → 54.5・強いモデルほど経路の多様性が低い）。
- **STaR**（arXiv:2203.14465・abs）: 生成 → 正解だけで SFT → 反復。外した問題は正解を見せて根拠を書かせる（rationalization）[事実]
- **ReST-EM**（arXiv:2312.06585・2023-12・skim）[事実]
  - 正解の本数は 1 問 10 本まで（易問への偏りを防ぐ）。
  - **反復ごとに base から学習し直す**。
  - APPS では 2 回目の反復で下がった（小さい training set への過学習）。
  - pass@k は全ての k で改善した。
- **DART-Math**（arXiv:2407.13690・NeurIPS 2024・skim）[事実]
  - 素の棄却サンプリングだと、最難の問題の 51% で正解が 0 本になる。
  - 難しい問題ほど多く引く（Prop2Diff）と、MATH で +6.8〜6.9pt。

### B. 「最短の正解」を選んで SFT（いまの計画に一番近い系統）

| 論文 | 設定 | 縮んだ量 | 精度 | 出典 |
|---|---|---|---|---|
| Self-Training Elicits Concise Reasoning（Munkhbat+） | 1.5B〜8B・N = 16 から最短の正解 | **−12%**（素の BoN）／ few-shot で条件づけ ＋ BoN で −24〜36% | 相対 97〜103% | arXiv:2502.20122（2025-02・ACL Findings・skim） |
| Do NOT Think That Much（Chen+） | QwQ-32B・10 本 | 最短の正解の SFT は **−2%**／SimPO で −22%／FCS + Reflection（2 本目の正解まで残す）−45% | MATH500 は維持・AIME24 46.7 → 43.3 | arXiv:2412.21187（skim） |
| Correct, Concise and Complete（Rakotonirina+） | **Qwen3-8B thinking**・8 本から最短の正解 | **−9%** | 7 ベンチ平均 −0.2pt・AIME25 68.5 → 66.1 | arXiv:2601.02972（2026-01・skim） |
| O1-Pruner の SFT 基準 | QwQ-32B | −5.6% | — | arXiv:2501.12570（skim・最短を使ったかは [未検証]） |
| Don't Overthink it（Hassid+） | Qwen2.5-32B・S1 の 10 本から 1 本 | short 16.7k 対 random 17.7k（−6%） | 57.9 対 56.3（検定なし） | arXiv:2505.17813（skim） |

- **[事実] 選び方の細部**（Munkhbat）
  - 問題ごとに最短を選ばず、全体から短いものを選ぶと、相対精度 99.0 → 96.0。
  - 短縮は易しい問題（MATH Lv1〜2 で −20〜40%）に偏る。
  - **誤答の本は長いまま**。
- **[事実]** 2601.02972 は、Qwen3 の thinking モデル ＋ 最短の正解の SFT という**私たちに一番近い設定**。自己検証の回数が 7 → 0〜3 回に減った。
- **[事実] TOPS**（arXiv:2502.18080・NeurIPS 2025・abs）
  - 少量の seed で effort の出し分けを覚えさせ、**複数の effort で生成した中から最短の正解**を選んで自己改善する。
  - [解釈] Qwen3.8 は effort が組み込みなので、seed の段なしで同じ形が作れる（ただし §1 の low の止まり）。
- **[事実] Retro-Search**（arXiv:2504.04383・abs）: 本の中の「取らなかった分岐」を探して短い経路に書き換える。R1-distill-7B で −31%・+7.7%。探索に追加の推論が要る。

### C. トークン / ステップの圧縮（後から削った本で SFT）

- TokenSkip（2502.12067）・C3oT（2412.11664）・SPIRIT（2502.13260）・CTS（2505.17827）・CoT-Valve（2502.09601）・Self-Braking Tuning（2505.14604）。どれも abs で、−40〜60% で精度ほぼ維持と主張している [事実・abs]。
- **[事実]** long CoT は、ステップを並べ替えたり削ったりすると大きく劣化する。中身の誤りには鈍い（arXiv:2502.07374・abs）。
- **[解釈]** 後から削った本はモデル自身の分布から外れ、構造も壊しうる。ARC のグリッドの推論で「要らないトークン」を判定するのも難しい → 優先度は低い。

### D. 選好学習（短い正解 対 長い解答）

- **Kimi k1.5 の long2short**（arXiv:2501.12599・skim）[事実]
  - 比べた手法: model merge／最短棄却サンプリング（8 本の最短の正解で SFT）／DPO／long2short RL。
  - DPO の対: 正例は最短の正解。負例は**誤答と、正例の 1.5 倍以上長い正解**。
  - **トークン効率が最良だったのは RL**（RL > DPO > merge・定性的。Fig.7 の数字は未取得）。
- **[事実]** DAST（2503.04472）は難易度に応じた長さ予算で対を作る（−30% 超）。TL;DR（2506.02678）は短い・長いの比率を学習中に動かす（−40%）。どちらも abs。
- **[解釈]** RL なしで縮みを数倍にする一番直接の手段は、SFT の後に SimPO / DPO を 1 段足すこと（Chen: SFT −2% → SimPO −22%）。27B で 2 万トークンの対は、reference の logprob（事前計算で済む）と 2 本ぶんの activation が重い。

### E. 予算・打ち切りへの対応（「61k で強制回答」の運用に直結）

- **Elastic Reasoning**（arXiv:2505.05315・skim）[事実]
  - 思考と解答に別々の予算を持たせる。学習では思考を 1k で打ち切って `</think>` を強制し、解答を書かせる（GRPO）。
  - E1-Math-1.5B: 200 step。上限なしでも AIME24 は −32% トークンで、精度は 41.0 → 35.0。
  - E1-Code-14B: 30 step で LCB +0.3・−37% トークン。
  - 学習していない予算にも汎化した（予算に対して対数線形に伸びる）。
  - 元のモデルは 4k 未満で切ると 10% 未満に落ちる。
- **AnytimeReasoner**（2505.13438・abs）: 事前分布から引いた予算で打ち切り、その時点の回答に報酬を与える [事実]
- **TRSD**（arXiv:2603.13274・2026-02・abs）: 完全な本の回答分布を教師にして、**打ち切った prefix だけから**それを当てる学習。打ち切り時の精度が上がり、打ち切らなくても本が短くなる [事実]
- **s1 / budget forcing**（2501.19393）: "Wait" で延長する。延長の利得は不安定で、主に「上限を下げると天井が下がる」から来ている（2507.14419・abs）[事実]
- **[解釈・未検証] SFT 版の作り方**
  1. 正解の本を予算 B（例 24k / 40k）で切る。
  2. `</think>` を足して強制回答させる。
  3. その回答が正解だったものだけを学習データに混ぜる。
  - これで「上限で切られても答えを出せる」ことを、RL なしで教えられる可能性がある。オフライン版を検証した報告は見つからなかった。
  - 外れたタスクの浪費（結論 2）にも、これは部分的にしか効かない（正解の本しか使わないため）。

### F. 2026 年: on-policy の自己蒸留

- **CRISP**（arXiv:2603.05433・v7 2026-07・skim）[事実]
  - 「簡潔に」と指示した同じモデルを教師にし、生徒の rollout の上で reverse KL を最小化する。正解ラベルは不要。
  - Qwen3-8B（予算 30k）: MATH500 は維持で −32%、AIME24 76.2 → 75.0、AIME25 70.4 → 65.8。
  - 著者のまとめ: **短縮の sweet spot は ~2 倍で、それを超えると AIME から落ちる**。forward KL は ~100 step で崩壊した。
  - 費用: ~1.36 万問 × ~100 step、8×H200。
- **BIRD**（arXiv:2607.15736・skim）[事実]
  - 段 1: 簡潔の指示の下で生成し、正解だけを残して、**指示を外したプロンプトで** LoRA SFT を 1 epoch。
  - Qwen3-8B の段 1 だけで MATH500 86.2 → 88.2・3,099 → 2,057 トークン。
  - base の値が低いので、厳しい上限の下での改善として読む [解釈]。
- **劣化の報告**
  - 自己蒸留は不確かさの表明を抑え、in-domain は伸びても **OOD が最大 40% 劣化**する（arXiv:2603.24472・COLM 2026・abs）[事実]
  - 教師に解答を見せる自己蒸留は、thinking モデルの AIME / HMMT を最大 17%（相対）下げた。**劣化は長い rollout 予算で最も強い**（arXiv:2607.05184・abs）[事実]

### G. 危険と、論文が使った手当て

| 危険 | 証拠 [事実] | 手当て |
|---|---|---|
| 選択の偏り（短い正解は易問に偏る） | DART: 最難の 51% は正解 0 本／Munkhbat: 全体から選ぶと −3pt | 問題ごとに選ぶ・1 問の本数に上限（ReST-EM 10）・難問に多く引く（DART） |
| 探索の喪失（pass@k ≒ oracle の低下） | SFT を続けると pass@1 は上がるが pass@k は早く頭打ちになり下がる（WiSE-FT arXiv:2504.10478・COLM 2025） | 初期と最終の重みを 1:1 で平均（WiSE-FT で Best@K +5〜7%）・1 問に異なる正解を複数残す（RFT） |
| 早く止まることを覚える | 最初の正解で切る（FCS）と精度が落ち、検証を 1 回残すと戻る（Chen）／自己検証が 7 → 0〜3 回 | 検証を 1 回含む本を優先・短縮は ~2 倍まで（CRISP） |
| 自己生成データでの劣化 | 合成で実データを置き換えると崩壊し、積み増すと崩壊しない（arXiv:2404.01413）／ReST-EM の APPS で 2 回目に劣化 | 反復は base から学習し直す・LoRA で少ない epoch（BIRD は 1 epoch） |
| 短縮モデルは予算を増やしても伸びるか | Elastic は伸びる／自己蒸留の劣化は長い予算ほど強い／直接の測定はほぼ無い（CRISP も 30k の 1 点） | **自分で測る**: 上限 24k / 40k / 61k の曲線を base と並べる |

## 3. 長さを制御する RL（オンライン）

### GRPO 系の変種 —— 何を直すか

| 手法 | 変更 | 主張 | 出典 |
|---|---|---|---|
| Dr. GRPO | 応答長の正規化（1/\|o\|）と group の std 正規化を外す | 長い誤答の 1 トークンあたりの罰が薄まる偏りで、誤答が伸びる現象を止める | arXiv:2503.20783（skim） |
| DAPO | 次の 4 つ。<br>・clip-higher（上側 0.28）<br>・dynamic sampling（全問正解・全問誤答の group を捨てる）<br>・token 単位の loss<br>・overlong の罰か mask | Qwen2.5-32B base で AIME24 50 | arXiv:2503.14476（abs・中身は記憶） |
| GSPO | 比を sequence 単位で取る | MoE の RL が安定（Qwen3） | arXiv:2507.18071（abs） |
| SAPO | hard clip の代わりに温度で制御する滑らかな gate | 安定な期間が延びる（Qwen3-VL） | arXiv:2511.20347（検索要約） |
| CISPO | token の更新でなく IS の重みを clip する | MiniMax-M1 | arXiv:2506.13585（abs） |
| GFPO | G 本から短い、または reward / 長さの上位 k 本だけで学習 | Phi-4-reasoning 14B で GRPO の長さの水増しを 46〜85% 削る・精度の低下は有意でない | arXiv:2508.09726（ICLR 2026・skim） |
| ScaleRL | 40 万 GPU 時間の ablation | loss の集計・正規化・curriculum の違いは主に効率を変え、到達点はあまり変えない | arXiv:2510.13786（検索要約） |
| TIS | vLLM（生成）と学習側の確率のずれを min(ρ, C) で補正 | VeRL・slime に統合済み | Yao+ blog 2025-08（検索要約） |

- **[解釈]** dense 27B・LoRA・少数 step で効くのは次の 3 つ。GSPO / SAPO は MoE と長期の安定化策なので優先度は低い。
  - Dr. GRPO 型の正規化
  - DAPO の dynamic sampling と overlong の扱い
  - TIS（vLLM で生成するなら必須）
- **[事実]** TRL main の GRPOConfig の既定は `loss_type="dapo"`・`beta=0.0`・`importance_sampling_level="token"`（GSPO は `"sequence"`）・vLLM の IS 補正 on。Unsloth（unsloth-zoo）は loss_type に grpo / bnpo / dr_grpo / dapo / luspo / cispo / sapo / vespo を実装している。

### 長さ罰則・上限の RL —— 数字

| 手法 | 中身 | 規模 | 結果 [事実] |
|---|---|---|---|
| Kimi k1.5 の長さ報酬 | λ = 0.5 − (len − min)/(max − min)。正解に λ、誤答に min(0, λ)。**序盤は罰なしで学習し、途中から入れる** | — | k1.5-short: AIME24 60.8 @ ~3,272 トークン（arXiv:2501.12599・skim） |
| Arora & Zanette | 正解のときだけ 1 − α·σ((len − mean)/std)。mean / std は**問題ごとの正解から**計算 | R1-Distill 7B・~100 step・32k・4〜8 GH200 | MATH500 −37%（−2.2pt）・AIME24 −27%（−4.0pt）（arXiv:2502.04463・skim） |
| Fatemi+（Concise Reasoning via RL） | 冗長さは誤答の loss 最小化から生まれる → **解ける 8 問だけ**で短い RL を足す | R1-Distill 1.5B / 7B | 7B: 5,249 → 3,149（−40%）・平均精度 71.6 → 72.1・AIME24 53.3 → 51.7（arXiv:2504.05185・skim） |
| ShorterBetter | 報酬の基準を group 内の最短の正解の長さにする | 1.5B / 7B | −50〜80%・精度は維持（arXiv:2504.21370・abs） |
| ThinkPrune | 上限超えは報酬 0。上限を 4k → 3k → 2k と締める | 1.5B | 平均 10,355 → 3,574・精度は維持（arXiv:2504.01296・検索要約） |
| L1 / LCPO | プロンプトで目標長を指定し、外れを罰する | 1.5B・700 step | 同じ長さで S1 より最大 +20pt。**AIME24 は 40.2 → 27.3 で、長い予算でも元に届かない**（arXiv:2503.04697・skim） |
| LC-R1 / AdaptThink | 正解後の無駄な検算を罰する／難易度で思考なしを選ぶ | 1.5B〜 | −50% 前後・精度 −2〜+2.4（abs） |
| Frugal Thinking | 中程度に易しい問題を学習セットに残すと、暗黙の長さ正則化になる | Qwen3-4B-Thinking | 長さ ~1/2・AIME25 は維持（arXiv:2511.01937・検索要約） |

- **[解釈]** 長さ −30〜55% は精度 −0〜4pt の範囲で取れることが多い。ただし報告はほぼ 1.5B〜14B の数学。大きく縮めた手法（L1・Elastic）は**難しいセットで落としている**。ARC-AGI-2 は難しい側の分布なので、「難問を落とさずに縮める」は別に確かめる必要がある。

### SFT とフルのオンライン RL の中間

- **on-policy distillation**（Thinking Machines blog 2025-10-27・skim）[事実]
  - 生徒が rollout し、教師が各トークンに reverse KL を与える。
  - Qwen3-8B-Base で AIME24 74.4% を ~1,800 GPU 時間で達成（RL は 17,920 GPU 時間で 67.6%）。
  - [解釈] ARC-AGI-2 で 27B より強い open の教師は無い。使えるのは自己蒸留の形（§2-F）だけ。
- **SDPO**（arXiv:2601.20802・ICML 2026・検索要約）: 正解を見せた同じモデルを教師にする。LiveCodeBench で GRPO 41.2 → 48.8。答えを近道に使う leakage が失敗の型として報告されている（arXiv:2607.02502）[事実]
- **1-shot RLVR**（arXiv:2504.20571・abs）: 例 1 つで MATH500 36.0 → 73.6（Qwen2.5-Math-1.5B）[事実]
  - [解釈] 少数タスクで足りる根拠。ただし Qwen2.5-Math は「でたらめな報酬でも伸びる」系列で、27B の reasoning にそのまま当てはまらない。
- **SFT Memorizes, RL Generalizes**（2501.17161・abs）/ **RL's Razor**（2509.04259・abs）[事実]
  - RL は未見の変種に汎化し、SFT は記憶寄り。
  - 忘却は base からの KL で予測できる。自分のサンプルの SFT でもドリフトは起きる。
- **LoRA Without Regret**（Thinking Machines 2025-09-29・skim）[事実]
  - RL は rank 1 でも full FT と同等（8B）。最適な lr は full FT の ~10 倍。
  - LoRA は MLP を含む全層に付けること。
  - 外部の再現は割れている（GPT-OSS-20B では rank 1 が rank 64 に届かない）。
- **rollout を安くする工夫**
  - [事実] 上限を段階的に伸ばす（DeepScaleR: 8k → 16k → 24k）。
  - [事実] 上限を超えた本を次の反復で続ける partial rollout（Kimi）。
  - [事実] 非同期の off-policy（PipelineRL）。
  - [解釈] 上限を 61k から 8〜16k に切れば 1 step の費用は 1/4〜1/8 になる。代わりに長く考える必要のあるタスクで落ちる。

### Test-time RL

- **TTRL**（arXiv:2504.16084・NeurIPS 2025）: 64 本の多数決を擬似ラベルにして GRPO する [事実・検索要約]
- **TTC-RL**（arXiv:2510.04786・abs）: テスト対象に近い学習データから curriculum を自動で組み、RL する [事実]
- **[未検証]** ARC の demo 対の leave-one-out を報酬にする test-time RL の論文は、見つからなかった。
- **[解釈]** 27B × 長い思考 × タスクあたり数十 rollout は、Kaggle の 240 タスク・12h・4×L4 に収まらない。

## 4. ARC での RL・自己改善の事例

| 事例 | モデル・方法 | 報酬 | 結果 [事実] | 出典 |
|---|---|---|---|---|
| Barbadillo（ARC25） | BARC induction 8B・LoRA・TRL GRPO・ARC-AGI-1 training・H100 30h 超・~8,400 step | parse 不可 −1 ／ 実行不可 0 ／ 有効 1 ／ 1 + 8×（正解グリッド数）+ pixel score | ARC-AGI-1 eval pass@480: 22.25 → 27.0。**~5k step 以降、出力が上限 1,024 に張り付いて崩壊**。repetition penalty・報酬の簡素化・KL を上げる、どれも止まらなかった（KL は遅らせるだけ）。ARC-AGI-2 eval は素の BARC で 0.8% | https://ironbar.github.io/arc25/modeling/Iteration_24_RL_BARC/ |
| SOAR | Qwen2.5-Coder 7〜72B・進化探索 ＋ hindsight relabeling で反復 SFT | プログラムの実行結果 | 14B（ARC-train・3k samples）: finetune なし 29.29／正解だけ 34.67／一様な hindsight 32.38（**正解だけより下**）／多様性で選んだ hindsight 36.46。ARC-AGI-1 で 5 モデルを pool して 52.0%。ARC-AGI-2 の結果は無い | arXiv:2507.14172（v2 2026-03・本文の前半） |
| MiGrATe | BARC-8B・test 時にタスクごとの GRPO・1,024 本・64 step・A100 ~51 分 / タスク | train 入力上の Hamming 一致（部分点） | ARC-AGI-1 eval の pass@2: random sampling 20.75／**素の GRPO 17.75（random に負ける）**／MiGrATe 22.25 | arXiv:2508.08641 |
| **Allspark** | Inkling-Small（276B-A12B）・rank-32 LoRA・Tinker・72 step | exact 0.85 ＋ cell accuracy 0.15 − **長さ罰則**（5k 超から 5k ごとに 0.15・上限 0.30・step 36 から on）・上限 24,576 | ARC-AGI-2 **training** の dev 96 タスク: 単体 78.1% @ ~12.3k → 79.2% @ 10.8k（~12% 短く同等以上）・最大 81.6% | arXiv:2609.32913（2026-09-26） |
| NVIDIA NeMo Gym `nvarc` / `arc_agi` | transductive / inductive の環境（2026-04） | **test 出力の exact の二値だけ**（train 対は報酬に使わない） | Nemotron 3 Ultra の技術報告に ARC の記述は 0 件 → 効果は非公表 | https://github.com/NVIDIA-NeMo/Gym/tree/main/resources_servers/nvarc |
| Enigmata | Qwen2.5-32B・汎用パズルで RLVR | — | ARC-AGI-2 0.6% | arXiv:2505.19914（abs） |
| Imbue（進化探索・RL ではない） | Kimi K2.5 | fitness はセル単位の部分点 90%・完全一致にボーナス | public eval 12.1 → 34.0% | https://imbue.com/blog/2026-02-27-arc-agi-2-evolution |

- **[事実]** ARC Prize 2025 の技術報告（arXiv:2601.10904）に RL / GRPO の語は 0 件。上位は TTT と refinement loop。Poetiq・Berman・Pang は harness か進化探索。
- **[事実] ARC-AGI-3 の Kaggle 投稿**（#742835・2026-09・自己申告）
  - Qwen3.8 27B / Flash-Next への SFT・蒸留は「意味のある改善なし」。
  - Qwen3.6 27B への BC は public +2pt で、hidden に移らず。
  - Flash-Next の RL のパイプラインは動いたが、利得なし。
- **[事実] U4AR/qwen38-arc3-rl**（2026-09・ARC-AGI-3 の harness）: Qwen3.8-27B の LoRA RL は iter 2 で policy collapse（KL 6.4・生成が ~1.6k に縮んで 0 level）。最後の更新は「Terse と差なし p = 0.71」。
- **報酬設計の知見**
  - [事実] 公開の実装は exact の二値（NVIDIA）か、exact 主体 ＋ 小さい部分点（Allspark 0.85 / 0.15・Barbadillo）。部分点が優れることを示す ARC の ablation は無い。
  - [事実] RLVR で学習したモデルが、帰納課題で規則の帰納をやめ、外延的な verifier を通す形に走る報告がある（arXiv:2604.15149・abs）。
  - [解釈] train 対の通過だけを報酬にすると、lookup の hardcode が通る。
  - [解釈] ARC で RL が多様性を削る（oracle を下げる）懸念を否定する証拠は無い。MiGrATe では素の GRPO が pass@2 も oracle も下げた。

## 5. Unsloth と周辺ライブラリの Qwen3.8-27B 対応（2026-10-10 の main・docs）

### SFT

- **[事実] 公式対応**: https://unsloth.ai/docs/models/qwen3.8/train（日付表記なし）。Qwen3.8 は `qwen3_5` アーキテクチャで、fla のカーネルを使う（unsloth-zoo に vendor 済み）。初回は Gated DeltaNet のカーネルのコンパイルで遅い。
- **[事実] VRAM の公式値は少なく、ページ間で食い違う**
  - Qwen3.8 のページ: 「QLoRA は 24 GB・LoRA は > 36 GB」。
  - Qwen3.5 のページ（https://unsloth.ai/docs/models/qwen3.5/fine-tune）: bf16 LoRA の 27B は 56 GB。
  - どちらも文脈長の前提は書かれていない。
  - **QLoRA は Qwen3.5 のページで「全 Qwen3.5 で非推奨」**（量子化誤差が大きい）。一方、Qwen3.8 のページは QLoRA 前提の例。
- **[事実] QLoRA の既知バグ（修正済み）**: 事前量子化ミラーを transformers 5.4〜5.5 で読むと `linear_attn.in_proj_z` の `quant_state` が消えて落ちる（issue #10010・2026-10-02 close。上限を transformers 5.17.0 に上げる PR #11016）。
- **[事実] 依存のピン**: `transformers<=5.17.0`・`trl<=1.13.0`・`peft>=0.18.0`。
- **[事実] LoRA の対象**
  - `FastModel.get_peft_model` を target_modules なし・`finetune_attention_modules=True` で呼ぶと、`linear_attn.*`（GDN の射影）にも付く。
  - q / k / v / o / gate / up / down を明示列挙すると、GDN は対象外になる。
  - `finetune_vision_layers` の既定は True（テキストだけなら False）。
- **[事実] packing は hybrid で既定 off**（recurrent state と conv state が境界を越えて漏れるため）。実験的な opt-in（`UNSLOTH_EXPERIMENTAL_HYBRID_PACKING=1`）がある。
- **[事実] 公式 notebook は Kaggle 2×T4 の QLoRA 1 本だけ**（max_seq_length 1,024・r 8・peak reserved 23.7 GiB）。長い文脈の実測は無い。
- **[事実] 長文脈の既知問題**
  - Qwen3.5-4B / 9B の LoRA で、65,536 は通り、69,632 で grad_norm が inf（issue #4906・RTX PRO 6000・原因不明のまま close）。
  - Qwen3.5-35B-A3B（重み ~65 GiB）は 96 GB 1 枚・32k の 1 歩目で OOM（#12051・open）。
- **[事実] Block Swap**（PR #11832・2026-10-04）: 凍結した base の block を pinned host RAM から流し込む。統合メモリの GPU（DGX Spark の GB10 と読める [解釈]）と `fast_inference` では拒否される。

### RL

- **[事実] docs は `fast_inference=False`（vLLM なし）を案内**。例は `max_seq_length=2048`。27B の GRPO notebook は無い。
- **[事実] コードでは `qwen3_5` の vLLM colocate が 2026-09-14 に解禁**（PR #10891）。検証は Qwen3.5-2B の 3 step だけ。
- **[事実] 未対応の可能性**: standby（推論と学習でメモリを時分割で共有）と FP8 RL の対応モデル一覧に Qwen3.5 系は無い。長文脈の GRPO（Qwen3-8B QLoRA で 110k）も hybrid の数字は無い。

### 公開の 27B 学習事例: U4AR/qwen38-arc3-rl（2026-09-23〜24）

- **[事実] 構成**: Unsloth も TRL も使わない。transformers 5.17.0 ＋ PEFT 0.21.0 ＋ torchrun の自作 trainer。rollout は vLLM 0.17.2rc1（BF16・MTP 2・`--enable-lora`・sleep mode）。学習側は fla 0.5.2 ＋ causal-conv1d 1.7.0。
- **[事実] メモリ**: 2×H100 NVL 94 GB。**32k が H100 1 枚に載ったのは、層の入力を pinned CPU に置く自作の checkpoint を使ったから**（コメント:「64 層 × 32k × 5,120 の checkpoint 入力だけで ~21 GB、bf16 の重み ~54 GB の横には載らない」）。学習時のピークは ~74 GB。LM head は completion の位置だけを 2,048 行ずつ checkpoint 付きで計算。
- **[事実] ハイパラ**: LoRA r 32・α 64、lr 2e-5（後で 1e-5 → 5e-6 に下げた）、clip 0.2 / 0.28、advantage は Dr. GRPO 型。スクラッチの LoRA は self_attn と mlp だけで、GDN には付けていない。
- **[事実] 運用の罠**
  - prefix caching が有効だと `prompt_logprobs` が不正確。
  - `gpu-memory-utilization` は 0.92 以上で OOM。
  - **vLLM 形式の LoRA のキーを HF 形式に改名しないと、PEFT が黙って adapter を無視する**。

### その他のフレームワーク

- **[事実]** いずれも Qwen3.5 系に対応済み。27B ＋ LoRA ＋ 1 GPU のレシピはどれにも無い。
  - ms-swift: Qwen3.8 のベストプラクティスがある（GDN は Megatron の実装）。
  - verl: Qwen3.5 の GRPO・LoRA（Megatron-Bridge）。
  - NeMo-RL: 2026-04 に Qwen3.5 の GRPO・LoRA。
  - Liger: `apply_liger_kernel_to_qwen3_5`（fused linear CE）。

### LoRA を Kaggle に持ち込む経路

- **[事実] 公式 FP8**（`Qwen/Qwen3.8-27B-FP8`）は e4m3・block 128×128。`in_proj_qkv` / `in_proj_z` / `out_proj` は FP8、`in_proj_a` / `in_proj_b` / `conv1d` / `A_log` などは非量子化。
- **[事実] Unsloth の FP8 書き出し**（llm-compressor）は `linear_attn.*` を丸ごと除外するので、公式と除外リストが違う。除外リストが混ざった FP8 は vLLM で一部読み込みに失敗する（vLLM PR #41457）。[解釈] 公式と同じ形式で量子化し直すのが安全。
- **[事実] merge で MTP が消える**: transformers は `mtp.*` を読み込み時に捨てる。`merge_and_unload` → `save_pretrained` の出力に MTP は残らない（base から `mtp.*` をコピーし直した実例あり）。
- **[事実] vLLM の Qwen3.5 系 LoRA**
  - `in_proj_qkv` だけで `in_proj_z` を含まない部分 LoRA は、0.21〜0.27.1 で crash（#47639・修正 PR #47640 は 2026-08-19 merge）。
  - LoRA が有効だと GDN の射影は融合されない。
  - **[未検証] FP8 の base に LoRA を載せた serve と MTP の併用は、公式にも実測にも情報が無い**。

## 6. いまの計画（短い正解の RFT）への示唆 [解釈]

調査の結果を exp030 以降の RFT のデータ選びに当てたもの。採否は未定。ideas の「27B の学習（RFT / RL）」に 8 項目で転記済み（2026-10-10）。handoff へは反映していない。

1. **期待値を較正する**: 最短の正解の SFT 1 回では 5〜12% しか縮まない見込み。61k と同じ精度を短く出す狙いなら、生成の段で短い候補の分布を作るのが本体になる。
   - 方法: 1 タスクを複数の effort（＋簡潔の指示）で引き、指示も effort も外した元のプロンプトで学習する。
   - 根拠: TOPS・Munkhbat の few-shot ＋ BoN・BIRD。
   - 手元の low は止まりと精度の半減があるので、**effort ごとの正解の本数と長さを先に数える**。
2. **選び方は「タスク内の相対」**
   - 全体の長さの閾値は使わない。タスクの正解集合の中の最短（〜最短の 1.5 倍以内）を選ぶ。
   - 長い正解しかない難しいタスクも落とさない。1 タスクの本数には上限を置く。
   - 解き方の違う正解を 2 本程度残し、検証を 1 回含む本を優先する。
   - 根拠: Munkhbat D.3・DART・ReST-EM・RFT・FCS + Reflection・OOD の劣化。
3. **打ち切り → 強制回答の正解を混ぜる版を、1 因子の対照として並べる**（Elastic / TRSD の SFT 版・未検証）。いまの運用（61k で強制回答）と、40k / 61k が未分離という手元の事実に、一番直接に噛み合う。
4. **縮みが足りなければ、RL の前に SimPO / DPO を 1 段**
   - 正例: 最短の正解。負例: 誤答と 1.5 倍以上長い正解（Kimi の構成）。
   - 誤答の側に信号を入れる一番安い手段。
5. **オンライン RL をやるなら、短く切った少数の RL に限る**
   - 規模: 解けるタスク 8〜32 × 上限 8〜16k × 30〜100 step。超えたら 0（ThinkPrune 型）。
   - advantage は Dr. GRPO 型、dynamic sampling、TIS。
   - 根拠: Fatemi・Arora & Zanette・Elastic。
   - フル長（61k）の GRPO、GFPO（rollout を増やす方向）、Kaggle 上の test-time RL は見送り。
6. **計器**
   - 採否は、ローカル eval の oracle と top-2 を **24k / 40k / 61k の曲線で base と並べて**読む。短縮で oracle が下がる（多様性の喪失）のと、長い予算で伸びが残るかを見る。
   - WiSE-FT（base と 1:1 の重み平均）を安い腕として置ける。
7. **データの汚染**
   - `Nemotron-RL-ARC-AGI-v1` の train は半分（5,024 / 10,000 行）が public eval の task id を接頭辞に持ち、eval 120 を全部覆う。validation は eval そのもの [事実・調査 agent が全行を照合]。
   - NVARC の合成（`nvarc_full/0934a4d8/...`）も eval 由来を含む（既知: [small-model-training-2026-10b](small-model-training-2026-10b.md)）。
   - RFT に混ぜると、ローカル eval（public eval から選んだ 32 タスク）が測れなくなる → 使うなら eval 由来の行を除く。
8. **exp030 に関わる事実**（スモークの設計と並べて読むもの・設計は変えていない）
   - 27B の 32k の学習が 94 GB に載った唯一の公開例は、**層の入力を CPU に逃がす checkpoint** を使っていた。exp030 の見込み（~80 GB で 28k・G4 96 GB）は余裕が小さい側。
   - U4AR は causal-conv1d を入れていた。
   - Qwen3.5 系には 64k 超で勾配が inf の報告がある。
   - LoRA を Kaggle に持ち込むときの罠: merge で MTP が消える・FP8 の除外リスト・PEFT のキー名。

## 7. 小さいモデルでオンライン GRPO が効いた例（2026-10-11 追記）

> ユーザー「もっと小さなモデルでオンライン GRPO が効いた例はある？」。読んだ深さは項目ごとに付ける。Open-R1・STILL-3 は調べていない。

### ARC・グリッド・パズル（一番近い領域）—— 例は少なく、効果も小さい

| 事例 | モデル・方法 | 計算 | 結果 [事実] | 注意 |
|---|---|---|---|---|
| Barbadillo（2025-09〜11・skim） | BARC 8B・LoRA GRPO・ARC-AGI-1 training ~400 タスク | H100 30h 超・8,400 step | pass@480 22.25 → 27.0・1 本あたりの正解グリッド 1.34 → 4.60%（**~3.4 倍の鋭くなり**）・valid code 100 → 96.2% | 崩壊は最後まで解消しない（Iter30: KL・grad clip・128 本・repetition penalty・rank 1 のどれも効かず）。BARC の合成 100k で学習すると 10k step で 23.3 に戻る。ARC-AGI-2 の RL 結果は無い |
| MiGrATe（2508.08641・skim） | BARC 8B・test 時の GRPO | A100 で ~51 分 / タスク | pass@2: 推論だけ 20.25／**素の GRPO 17.75**／MiGrATe 22.25。oracle 29.5／27.0／30.0 | 素の GRPO は pass@2 も oracle も下げた |
| lewish（ブログ 2025-02-10・skim） | Qwen2.5-7B base・BARC 合成で GRPO | 8×H100 で数時間 | 合成の hold-out 3 → 27.9%・**re-arc は ~1% のまま** | 思考は出ず応答は ~200 トークンに縮む・形式点の hacking。R1-distill-7B は数字 1 つを当てに行く形に崩れた |
| Enigmata（2505.19914・skim） | Qwen2.5-32B・VC-PPO・ARC を含む 36 種 | — | ARC-AGI-1 6.0 → 32.8・**ARC-AGI-2 0.0 → 0.6** | — |
| Guru（2506.14965・skim） | Qwen2.5-7B / 32B base・6 ドメイン 92k 問 | 160 GPU × ~3 日 | ARC（avg@4・版は不明）7B 3.3・32B 7.6 | Zebra では base の pass@k の境界を広げた |
| Reasoning Gym（2505.24760・skim） | Qwen2.5-3B・GRPO | ~1,500 A6000 時間 | Cognition（ARC を含む）+2.0。他ドメインの RL で ARC は 6.49 → ~4.2 | curriculum は効く |
| Logic-RL（2502.14768・skim） | Qwen2.5-7B・REINFORCE++・Knights & Knaves 5k | 3,600 step | 0.19 → 0.89・OOD（8 人）0.01 → 0.67・応答 ~500 → ~2,000 | 始点の pass@1 が 0 でない課題 |
| ProRL（2505.24864・skim） | R1-Distill-1.5B・長期 RL | ~16k H100 時間 | Reasoning Gym の OOD: acre 6.0 → 58.6・game_of_life_halting 3.5 → 52.3 | **base が弱い課題ほど pass@k が広がる**（負の相関） |
| 比較: SOAR（RL ではない・反復 SFT） | Qwen2.5-Coder 7B / 14B | — | ARC-AGI-1: 7B 14.25 → 36.25・14B 19.87 → 42.75 | **ARC で小さいモデルを大きく伸ばした自己改善は SFT 型** |

### 数学・コードの小さいモデル（成功例は多い・計算は大きい）

| 事例 | base | 前 → 後 [事実] | 計算 |
|---|---|---|---|
| DeepScaleR（2025-02） | R1-Distill-1.5B | AIME24 28.8 → 43.1 | 3,800 A100 時間・文脈 8k → 16k → 24k |
| Tina（2504.15777） | R1-Distill-1.5B・LoRA | AIME24 23.3 → 43.3 | ~8 GPU 時間（~$9）。著者の仮説「LoRA は主に形式を学ぶ」 |
| Open-RS（2503.16219・abs） | R1-Distill-1.5B | AMC23 63 → 80 | A40×4・24h 未満。長く回すと不安定 |
| SimpleRL-Zoo（2503.18892） | Qwen2.5 0.5B〜32B base（zero-RL） | 7B 40.3 → 55.2 | 1 step 1,024 prompt × 8・上限 8k |
| AceReason-Nemotron（2505.16400） | R1-Distill-7B / 14B | 14B AIME25 50.2 → 67.4 | H100×128・8k → 32k |
| POLARIS | Qwen3-4B | AIME25 65.6 → 79.4 | ~7,700 H800 時間 |
| Phi-4-mini-reasoning（2504.21233） | 3.8B | AIME24 10 →（蒸留）30 →（SFT）43.3 →（DPO）50 →（RL）57.5 | — |
| Qwen3 の報告 | Qwen3-8B | RL 67.6（17,920 GPU 時間）対 **on-policy 蒸留 74.4（1,800 GPU 時間）**。pass@64 は RL で 90.0 のまま・蒸留で 93.3 | — |

- **[事実] 成功例のほとんどは、蒸留・SFT 済みで、始点の pass@1 が 20〜60% あるモデル**から始めている。
- **[事実] 効いた条件**
  - 難易度のフィルタ（全問正解・全問誤答の group を捨てる）。AceReason は難しい 2.2k 問が全 49k 問より良かった。pass 率 0 の問題は部分解のヒントを足す（QuestA 2507.13266）。
  - 文脈長の curriculum。
  - entropy の管理（clip-higher・温度・Clip-Cov / KL-Cov。entropy が 0 になると性能が頭打ち・arXiv 2505.22617）。
  - 報酬は二値。部分点・形式点は hacking を招いた（lewish・Barbadillo・SimpleRL-Zoo）。

### 懐疑側 —— RL は「鋭くする」のか「広げる」のか

- **[事実] Yue+（arXiv:2504.13837・NeurIPS 2025 Oral）**
  - RLVR は小さい k で base に勝ち、k が数十〜数百で base に抜かれる。学習中に pass@1 は 26.1 → 42.5、pass@256 は 66.3 → 64.3。
  - 蒸留は境界を広げた。
- **[事実] Spurious Rewards（2506.10947・abs）**: Qwen2.5-Math-7B はランダム報酬でも MATH500 +21.4（事前学習にある「コードで考える」の増幅）。Llama3・OLMo2 では起きない。
- **[事実] RL Squeezes, SFT Expands（2509.21128・ICLR 2026・abs）**: RL は誤った軌跡を圧縮し、SFT は正しい軌跡を広げる。
- **[事実] 反証**: ProRL（base がほぼ 0 の課題で広がる）・SimpleRL-Zoo（zero-RL で k = 128 まで差が残る）。
- **[解釈] 私たちの物差しでの読み**
  - 指標は pass@2 なので、鋭くするだけでも点になる。ただし上がるのは「base の oracle に既に入っているタスクを top-2 に引き上げる」分だけ。
  - 素の小さいモデルの ARC-AGI-2 の oracle はほぼ 0（手元: 35B-A3B 直答 4 / 120・exp027）で、鋭くする元が無い。
  - 27B の oracle と top-2 の差を詰める用途なら理屈は通るが、それは 27B 自体の RL になる。

### [解釈] このコンペへの読み

- **小さいモデル ＋ オンライン GRPO は、ARC-AGI-2 の道としては弱い。**
  - 効いた実例は多いが、全部「始点の pass@1 が 0 でない」課題。ARC で RL が伸ばしたのは ARC-AGI-1 の数 pt だけで、ARC-AGI-2 を動かした例は無い（Enigmata 32B でも 0.6%）。
  - 長い思考の小さい RL の実績は 3,800〜16k GPU 時間で、3 週間 × 1〜3 GPU（500〜1,500 GPU 時間）より 1 桁大きい。
- **残る形は 1 つ**: 思考なしで短く出す transduction モデル（NVARC 系 4B・16 トークン語彙）を SFT ＋ TTT 済みから始め、合成タスクで二値報酬の GRPO をかけて top-2 の選び方を鋭くする（rollout は 1k トークン以下）。
  - 先行例（Barbadillo・lewish）は崩壊と hacking で長く回せていない。
  - 測るなら RL なしの対照と並べ、読み方を事前に登録しておく: 「oracle 下降 ＋ top-2 上昇 → 鋭くなっただけ」「oracle も上昇 → 広がった」。

## 8. Kaggle の数学コンペ（AIMO）の主流（2026-10-11 追記）

> ユーザー「Math 系の Kaggle のコンペはどんな感じが主流？」。Discussion は CLI（`kaggle competitions topics show`）で本文を全文取得した。

### 一言で

**強い base（蒸留済みの推論モデル）を選ぶ → 必要なら強いモデルの本で長めの SFT（8〜10 epoch）→ 推論の工夫で稼ぐ**。

- 推論の工夫: 量子化・速いエンジン・投機的デコード・合意で早く止める・時間のバッファ・多数決。
- RL（GRPO / DPO）は入賞圏に出ているが、**役割は正解率を上げることではなく、SFT で伸びた長さを縮めること**（AIMO-2 の 2 位 DPO・9 位前後の GRPO）。
- AIMO-3 の入賞 5 チームは全員が学習なし。

### AIMO-1（2024・P100 か T4×2・9h で 50 問）

- **[事実] 1 位 Numina（private 29 / 50）**: https://huggingface.co/blog/winning-aimo-progress-prize （2024-07-11）
  - 学習: DeepSeekMath-Base-7B を、CoT の SFT → GPT-4 の TIR（正解だけ ~6 万件）の SFT。
  - 推論: 8bit ＋ vLLM で SC-TIR（48 候補 × 4 段）。
  - RL: KTO は SFT より数 pt 上だったが、時間切れで最終版に載らず。PPO / RLOO は効かず断念。
- **[事実] 2 位 CMU_MATH（22）**: 報酬モデルで重み付けした多数決。
- **[事実] 3 位（21）**: 学習なし。

### AIMO-2（2025-04 終了・**L4×4**・5h で 50 問・1 問ずつ出題）

- **[事実] 1 位 NemoSkills（NVIDIA・private 34 / public 33）**: arXiv:2504.16891・/discussion/574765
  - 学習（RL なし）: Qwen2.5-14B-Base を R1 の CoT 2.2M 件で 8 epoch SFT → TIR 15k 件で 400 step → CoT 版と TIR 版を 0.3 : 0.7 で線形 merge（maj@16 66.8 → 69.1・平均 15,834 → 12,489 トークン）。
  - 推論: TensorRT-LLM の FP8 ＋ ReDrafter（投機的デコード）で **L4×4 で 554 tok/s（BF16 は 210）**・~1.8 倍。ほぼ greedy。GenSelect は時間制約で Kaggle 版に入れなかった。
  - 早く止める: 最初の 5 本中 4 本が一致したら止める・12 本中 10 本が終わったら残りを捨てる。
  - 時間: 1 問 350 s ＋ 共有バッファから最大 +210 s。
  - 勝者の学び: **より強い最終 checkpoint は同じ予算で ~10% 長く書くので、時間内に収まらず出せなかった**。7B は CV で同等でも LB で負けた。
- **[事実] 2 位 imagination-research（private 31 / public 34）**: https://github.com/imagination-research/aimo2
  - 学習: R1-Distill-14B を 8 epoch SFT（正解率は上がるが長さも伸びた）→ **長さを縮める DPO**（~2k 対・4 epoch・8×A800 で 40h）。対は「chosen が正解」かつ「chosen の長さ < 比率 × rejected の長さ」。縮んだ幅は画像の表だけで [未検証]。
  - 推論: lmdeploy の W4 AWQ ＋ KV8（FP16 比 −55% の時間）・15 本・本ごと（最初の `\boxed{}`）とタスクごと（7 本中 5 本一致）の 2 段で早く止める。
- **[事実] 3〜5 位はほぼ学習なし**（R1-Distill-14B-AWQ）
  - 3 位: 4,096 トークンごとに枝を複製する分岐生成（5 → 10 → 14 本）。
  - 5 位: lmdeploy は vLLM 比 +28%。
  - 7 位: L4 は帯域が律速で、長い文脈では KV が重みより重い → int8 KV（int4 は精度が落ちすぎ）。
  - 21 位: R1-Distill-7B の SFT も GRPO も効かず。
- **[事実] Fast-Math-R1**（arXiv:2507.08267・全文・自称 8〜9 位相当・private 28）
  - 学習: **問題ごとに最短の正解を採って 10 epoch SFT**（7.9k 問・最大 24k）→ GRPO 50 step（cosine の長さ報酬 ＋ 長さ罰・最大 16k）。
  - 14B の AIME24（正解率 / 平均トークン）:

    | 段階 | AIME24 | 平均トークン |
    |---|---|---|
    | 元 | 63.3 | 9,590 |
    | ＋SFT | 65.2 | 10,268 |
    | ＋SFT＋GRPO | 66.0 | **7,932** |
    | 元 ＋ RL だけ | **60.9** | 7,255 |

  - 「長い SFT で精度・GRPO で効率」。**RL だけでは精度が落ちる。1 epoch の SFT では精度が急に落ちた**。
  - **いまの計画（最短の正解の SFT）と同じ形の Stage 1 は、単独では長さが縮んでいない**（9,590 → 10,268）。縮めたのは GRPO。

### AIMO-3（2025-11〜2026-04・H100×1・5h で 50 問）

- **[事実] 上位は団子**: 4 位まで 44.0・43.5 が 26 チーム・43.0 が 72 チーム（CLI の LB）。
- **[事実] 入賞 5 チームは全員 gpt-oss-120b を学習なしで使い、公開 notebook を改変**: vLLM・FP8 KV・8 本並列・Jupyter の道具・票 ＋ エントロピーの投票・4 本一致で止める（/discussion/702423 ほか）。
  - 2 位の主な改善: 答えの範囲をプロンプトに足す（最大の効果）・**票数を主、エントロピーを従**（エントロピーが主だと 1 本の自信過剰な誤答に乗っ取られる）・残りの本数で逆転できなければ止める・16 本に増やしても逓減。
- **[事実] ホストの総括**: gpt-oss-120b は強いが学習が難しく、学習に成功した参加者は少ない → 多くがハーネスとプロンプトに集中して団子になった。
- **[事実] 学習した例: FishMath（Sakana ほか・/discussion/693908・private 41.5）**
  - SFT: 強いモデルの本 22k で 10 epoch → pass@1 72.6 → 73.4。2 / 5 epoch では base より劣化。pass@16 の被覆は base が最高のまま。**自己蒸留だけでは効果ほぼ 0**。
  - GRPO（DAPO 系・70 step）: pass@1 は SFT と同等で、被覆は 92.3 → 90.2。**RL 版は出力が長く、5h に収めるには温度を 0.8 以下に下げる必要があった** → SFT 版を提出。
- **[事実]** Write-up 賞「Model Capability Dominates」: モデルの能力差はプロンプトの工夫の ~4 倍効く（/discussion/708484）。

### 他の Kaggle で RL が出た例

- **[事実]** Google Tunix Hackathon（Gemma・審査制）は上位 3 つとも RL（ルーブリック報酬・SFT → SimPO → GRPO・カリキュラム GRPO）。ただし SFT だけとの定量比較は無い。
- **[事実]** ARC Prize 2025 の NVARC は NeMo RL のフレームワークを使うが中身は SFT ＋ TTT。MindsAI は「beam の対の DPO は TTT ＋ AIRV と加法的でない」。
- **[事実]** Eedi・WSDM Cup・Konwinski・LLM 20 Questions の 1 位に RL 学習は無い（蒸留・SFT）。

### [解釈] このコンペへの持ち帰り

1. **学習は「同じ時間に収まる長さ」で評価しないと負ける**。AIMO-2 の 1 位も AIMO-3 の FishMath も、長くなった強いモデルを捨てた。私たちの予算は 1 タスク ~180 s（4×L4 で 12h / 240）で、AIMO-2（14B・~360 s / 問）よりかなり厳しい。
2. **最短の正解の SFT は Fast-Math の Stage 1 と同じ形**で、10 epoch 級が要り、それだけでは縮まなかった（縮めたのは後段の GRPO）。§2-B の「1 回の SFT で 5〜12%」と同じ向き。
   - 縮めるなら後段に長さ罰の GRPO か DPO（imagination-research）を置く。
   - RL を SFT なしで入れると精度が落ちる（Fast-Math）。
3. **自己蒸留だけでは効かない**報告が AIMO-3 にある（FishMath）。教師の強さが要る → Flash-Next の差を先に測る（ideas の 10-11 追記）と同じ結論。
4. **被覆（pass@k ≒ oracle）は SFT でも RL でも下がりがち**（FishMath・Yue）→ oracle と top-2 を両方追う物差しは妥当。
5. **L4 の推論の工夫は学習の利得と同じ桁**: FP8 ＋ 投機的デコードで 210 → 554 tok/s（AIMO-2 1 位・TensorRT-LLM）・int8 KV・エンジンの選択。手元は vLLM の MTP を G4 で 1.06〜1.09 倍（exp015）と測っている。TensorRT-LLM の ReDrafter は未検討。
6. **合意で早く止める・票数を主にする**は AIMO の全上位に共通。直答の 2 試行にどう移すかは別問題（ARC は 2 試行で、多数決の本数が少ない）。

## 未確認のまま残っている点

- Kimi の long2short の方法別の数字（Fig.7）。DAPO の 4 技法の中身（記憶）と、「DAPO の半分の step で同等」（CISPO・記憶）。
- 長さ圧縮で pass@k がどうなるか（報告が割れていて、検索要約止まり）。
- ARC-AGI-2 で thinking の本を RFT した公開例（見つからなかった）。
- FP8 の base ＋ LoRA の vLLM serve、RTX PRO 6000 / GB10 での 27B の学習の実測。
- ARC Prize の Qwen3.8-27B の検証（2026-10-01 の X 投稿・本文は読めず・検索スニペットのみ）。数字は [qwen38-effort-2026-10](qwen38-effort-2026-10.md) を正とする。

## 出典（取得 2026-10-10）

- 短い正解の SFT: https://arxiv.org/abs/2308.01825 ・ https://arxiv.org/abs/2203.14465 ・ https://arxiv.org/abs/2312.06585 ・ https://arxiv.org/abs/2407.13690 ・ https://arxiv.org/abs/2502.20122 ・ https://arxiv.org/abs/2412.21187 ・ https://arxiv.org/abs/2505.17813 ・ https://arxiv.org/abs/2501.12570 ・ https://arxiv.org/abs/2601.02972 ・ https://arxiv.org/abs/2502.18080 ・ https://arxiv.org/abs/2504.04383
- 圧縮・選好・予算: https://arxiv.org/abs/2502.12067 ・ https://arxiv.org/abs/2412.11664 ・ https://arxiv.org/abs/2502.13260 ・ https://arxiv.org/abs/2505.17827 ・ https://arxiv.org/abs/2502.09601 ・ https://arxiv.org/abs/2505.14604 ・ https://arxiv.org/abs/2502.07374 ・ https://arxiv.org/abs/2503.04472 ・ https://arxiv.org/abs/2506.02678 ・ https://arxiv.org/abs/2505.05315 ・ https://arxiv.org/abs/2505.13438 ・ https://arxiv.org/abs/2603.13274 ・ https://arxiv.org/abs/2501.19393 ・ https://arxiv.org/abs/2507.14419
- 自己蒸留と劣化: https://arxiv.org/abs/2603.05433 ・ https://arxiv.org/abs/2607.15736 ・ https://arxiv.org/abs/2603.24472 ・ https://arxiv.org/abs/2607.05184 ・ https://arxiv.org/abs/2504.10478 ・ https://arxiv.org/abs/2404.01413
- RL: https://arxiv.org/abs/2503.20783 ・ https://arxiv.org/abs/2503.14476 ・ https://arxiv.org/abs/2507.18071 ・ https://arxiv.org/abs/2511.20347 ・ https://arxiv.org/abs/2506.13585 ・ https://arxiv.org/abs/2508.09726 ・ https://arxiv.org/abs/2510.13786 ・ https://fengyao.notion.site/off-policy-rl ・ https://arxiv.org/abs/2501.12599 ・ https://arxiv.org/abs/2502.04463 ・ https://arxiv.org/abs/2504.05185 ・ https://arxiv.org/abs/2504.21370 ・ https://arxiv.org/abs/2504.01296 ・ https://arxiv.org/abs/2503.04697 ・ https://arxiv.org/abs/2506.14755 ・ https://arxiv.org/abs/2505.13417 ・ https://arxiv.org/abs/2511.01937 ・ https://thinkingmachines.ai/blog/on-policy-distillation/ ・ https://arxiv.org/abs/2601.20802 ・ https://arxiv.org/abs/2504.20571 ・ https://arxiv.org/abs/2501.17161 ・ https://arxiv.org/abs/2509.04259 ・ https://thinkingmachines.ai/blog/lora/ ・ https://arxiv.org/abs/2504.16084 ・ https://arxiv.org/abs/2510.04786
- ARC: https://ironbar.github.io/arc25/modeling/Iteration_24_RL_BARC/ ・ https://arxiv.org/abs/2507.14172 ・ https://arxiv.org/abs/2508.08641 ・ https://arxiv.org/abs/2609.32913 ・ https://github.com/NVIDIA-NeMo/Gym/tree/main/resources_servers/nvarc ・ https://arxiv.org/abs/2505.19914 ・ https://imbue.com/blog/2026-02-27-arc-agi-2-evolution ・ https://arxiv.org/abs/2601.10904 ・ https://arxiv.org/abs/2604.15149 ・ https://github.com/U4AR/qwen38-arc3-rl ・ https://huggingface.co/datasets/nvidia/Nemotron-RL-ARC-AGI-v1 ・ Kaggle ARC-AGI-3 Discussion #742835
- Unsloth と周辺: https://unsloth.ai/docs/models/qwen3.8/train ・ https://unsloth.ai/docs/models/qwen3.5/fine-tune ・ https://github.com/unslothai/unsloth/issues/10010 ・ https://github.com/unslothai/unsloth/pull/11016 ・ https://github.com/unslothai/unsloth/pull/7249 ・ https://github.com/unslothai/unsloth/issues/4906 ・ https://github.com/unslothai/unsloth/issues/12051 ・ https://github.com/unslothai/unsloth/pull/11832 ・ https://github.com/unslothai/unsloth/pull/10891 ・ https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl ・ https://unsloth.ai/docs/new/grpo-long-context ・ https://huggingface.co/docs/trl/main/en/grpo_trainer ・ https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen3.8_(27B)-Conversational.ipynb ・ https://swift.readthedocs.io/en/latest/BestPractices/Qwen3_8-Best-Practice.html ・ https://github.com/verl-project/verl/releases ・ https://github.com/NVIDIA-NeMo/RL/releases ・ https://github.com/vllm-project/vllm/pull/41457 ・ https://github.com/vllm-project/vllm/issues/47639 ・ https://huggingface.co/hotdogs/Qwen3.8-27B-abliterated-cyber-preview
