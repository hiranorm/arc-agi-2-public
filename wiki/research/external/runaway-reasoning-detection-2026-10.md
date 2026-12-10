# 長い思考の「壊れ・暴走・失敗」を生成の途中で検出する研究（2026-10）

> 調査 2026-10-27・ユーザー依頼。
> 目的: Qwen3.8-27B（思考の上限 61,440・4×L4・12h）で、上限に当たって外れる試行（手元 61 本中 正解 0）を 30〜40k の時点で見分けて打ち切り、浮いた計算を別のタスクに回せるか。手元の予備分析（直近 8k の "Wait/Hmm/Actually" の頻度 × 未回答 で AUC ~0.65〜0.73）を外の研究と比べる。

**読み方**: 各項の「出典」は論文・docs に書かれていること（abstract のみ読んだものはそう書く）。「解釈」は私の読み（このコンペへの当てはめ）。
数値は論文の自己申告で、追試の有無は確認していない。

---

## 0. 要点（先に結論）

1. **「上限まで走って外れる」を直接扱う研究は少ない。** 大多数の early-exit 研究は「正解に着いた後の考えすぎ（overthinking）」を切る向きで、**正解の試行を早く閉じる**ための信号（答えの収束・試し答えの confidence）を使う。私たちの目的（**外れる試行を捨てて計算を他へ回す**）に直接当たるのは、ループ検出（Circular Reasoning・2601.05693）、非収束の予測（Token Budget Saturation・2607.21433）、confidence で trace を落とす DeepConf（2508.15260）、parallel の枝刈り（STOP・Gambit・short-m@k）。
2. **ループ（同じ文・数字の繰り返し）は推論モデルで頻繁かつ吸収的。** 推論モデルはループ率が高く（LoopBench で最大 62%）、ループ開始時に**エントロピーがほぼ 0 に落ちる**。隠れ状態の CUSUM は文字列の繰り返しが見える **~1,300〜2,300 トークン前**に警告できる（FPR 0.24〜0.34）。
3. **テキストの表層だけの信号は弱い、というのが複数の論文の結論。** Hidden Error Awareness（2605.09502）は text-surface の分類器が AUROC 0.59（隠れ状態の probe は 0.95）、Token Budget Saturation はエントロピー・繰り返しの統計が probe に負ける（その probe も AUC 0.61）。手元の AUC 0.65〜0.73 は、文献のテキストのみの値と比べて低くない。
4. **一番重い否定的な結果: 「AUROC が高い probe は、多くが問題の難しさを測っているだけ」**（2609.03436・2026-09）。同じ問題の中で試行を比べると、公表の early-window probe（pooled 0.849）は**偶然と区別できない（0.496）**。試行を読まず「その問題の他の試行の正答率」を使うだけの基準が AUROC 0.873 を出す。→ 手元の AUC も**タスク内の AUC と、タスクだけの基準**で読み直す必要がある。ただし計算を他のタスクへ回す目的なら、難しさの信号も使える（解釈・§5）。
5. **固定の長さの上限は強い基準。** Shape of Overthinking（2605.27965）では、prefix からの打ち切りの方策が浅い深さでは固定の上限に大勝ちするが、深い所（12k 語）では固定の上限の方がわずかに上。→ 30〜40k で切る検出器は「**上限を 40k に下げただけ**」の対照と、同じ計算量で比べる必要がある。

---

## 1. 一覧（新しい順に近い・上位ほど目的に近い）

| # | 論文（年月） | 信号 | 必要なもの | 精度・節約（出典の値） | モデル・長さ |
|---|---|---|---|---|---|
| 1 | Circular Reasoning（2601.05693・2026-01） | 文ごとの最終層の隠れ状態 → 線形分類 → CUSUM | hidden state | 早期検出率 0.64〜0.76・FPR 0.24〜0.34・前倒し 1,306〜2,273 トークン | 7B〜32B の推論モデル、API モデル |
| 2 | Token Budget Saturation（2607.21433・2026-07） | 隠れ状態の probe 対 エントロピー・繰り返し | hidden state（基準は logprob・テキスト） | 150 トークン目で AUC 0.608±0.080・置換検定 p=0.063 | R1-Distill-Qwen-7B・AIME |
| 3 | CUSUM 型の監視 MGT-B（2607.20129・2026-07） | 不確かさ・繰り返し・局所変化の窓 → CUSUM → 巻き戻し再デコード | logprob（推定）＋ KV の巻き戻し | MATH-500 +1.67pt、Omni-MATH −0.07（移らず） | 量子化した小さい推論モデル |
| 4 | To Reason but Not to Stop（2610.19934・2026-10） | 「止まる/ループする」続きの隠れ状態の差の方向 | hidden state（steering） | 数値は abstract になし | 剪定した LRM 6 種 |
| 5 | Shape of Overthinking（2605.27965・2026-05） | 行ごとの「backtrack」ラベル（Qwen3-8B 自身が非思考モードで付ける）の集中 | テキスト ＋ 判定の LLM 呼び出し | 2k 語で残す正答率 73.5%（固定上限 10.0%）、12k 語では 79.4% 対 固定 80.6% | Qwen3-8B・AIME 6,000 trace |
| 6 | It's the Problem, Not the Path（2609.03436・2026-09） | 否定的な結果: pooled 対 タスク内の AUROC | — | pooled 0.849 → タスク内 0.496。難しさの代理 0.873 | Gemma-4 E4B・Ministral-3 3B・公開 R1 の 19 万本 |
| 7 | DeepConf（2508.15260・2025-08・Meta） | 窓 2,048 のグループ confidence（top-k logprob の負の平均） | logprob（top_logprobs ≥ 2） | Qwen3-32B・AIME24 で −56〜−67% トークン・+1.6〜+4.7pt。負け例 −4.4pt | Qwen3-8B/32B（32k）、GPT-OSS（130k） |
| 8 | Hidden Error Awareness（2605.09502・2026-05・ICML 2026） | 隠れ状態の線形 probe 対 テキスト表層 | hidden state | probe 0.95（最初の 1 ステップで 0.79）、テキスト 0.59、口頭の confidence は差なし | 1.5B〜72B ＋ R1 |
| 9 | Gnosis（2512.20578・2025-12） | 最終層の隠れ状態 ＋ 全層の attention map | hidden ＋ attention | 数学で AUROC 0.85〜0.96（logit entropy 0.79〜0.83）。prefix 40% で頭打ち近く | Qwen3 1.7B〜8B・gpt-oss-20B・12k |
| 10 | DEER（2504.15895・2025-04） | "Wait" の位置で試しの答えを書かせ、その確率の幾何平均 ≥ 0.95 で終了 | logprob ＋ 追加生成 | Qwen3-14B で長さ −43%（CR 57.1%）・正答率 82.8 → 83.7 | R1-Distill 1.5〜32B・Qwen3 1.7〜32B・QwQ |
| 11 | Dynasor / Certaindex（2412.20993・2024-12 / 2025-05） | 一定間隔で答えを強制して抜き出し、答えの一致率 | テキストのみ（＋ prefix cache） | 11〜29% 削減・正答率は同じ | R1-Distill 7/14/32B |
| 12 | Answer Convergence（2506.02536・EMNLP 2025） | 答えが変わらなくなる位置（ACR） | テキスト（＋ 学習版は活性化） | 数学で全ステップの ~60% で答えが固まる | 5 つの公開モデル |
| 13 | EAT（2509.26522・2025-09） | `</think>` を差し込んだときの次トークンのエントロピーの EMA 分散 | logprob（追加の forward） | 13〜21% 削減・正答率は同じ。1.5B の代理モデルで black-box も可 | MATH-500・AIME-2025 |
| 14 | Thought calibration（2505.18404・EMNLP 2025） | 隠れ状態の軽い probe | hidden state | in-dist −60%・out-of-dist −20% | 3 モデル・4 データ |
| 15 | Reasoning Models Know When They're Right（2504.05419・2025-04） | 途中の答えの正誤の probe | hidden state | 早期終了で −24% | （abstract に記載なし） |
| 16 | LYNX（2512.05325・2025-12） | "hmm/wait" の位置の隠れ状態の probe ＋ conformal | hidden state | AIME24 で 50% 超の削減で基準の正答率 | 1.5B〜32B の 3 系統 |
| 17 | Don't Overthink It / short-m@k（2505.17813・2025-05） | 長さ（先に終わった m 本で多数決） | なし（並列の終了順だけ） | 最短は最長より最大 +34.5pt。short-3@k は全予算で多数決以上 | QwQ-32B・R1-32B・R1-670B 等・32k |
| 18 | Underthinking（2501.18585・2025-01） | 考えの切り替え（"alternatively" 等）の頻度 | テキスト | 誤答ほど切り替えが多い。TIP で最大 +10.7pt（二次情報） | QwQ-32B-Preview・R1 |
| 19 | 並列の枝刈り: STOP（2604.16029・ACL 2026）・Gambit（2608.08020・COLM 2026）・Parallel-Probe（2602.03845）・DeepPrune（2510.08483） | 学習した prune token・隠れ状態の scorer・途中の答えの一致・判定モデル | 多くは hidden / 学習 | Gambit −68.5% トークン、Parallel-Probe −25.8%、DeepPrune −66〜88% | 1.5B〜20B |
| 20 | TRACES（2604.21057・COLM 2026）・PUMA（2605.17672・2026-05） | ステップの種類のタグ付け・冗長さの検出 ＋ 答えの検証 | テキスト（TRACES） | −20〜50%・平均 −26.2% | — |
| 21 | Thinking Past the Answer（2606.02835）・Are LRMs Interruptible?（2510.11713・ICML 2026） | 否定・注意: 早期終了は「有害な考えすぎ」を直さない。途中で止めて答えさせると漏れ・投げ出しが出る | — | 遅い更新で最大 −60% | — |

---

## 2. 目的に近いもの（ループ・非収束・暴走）

### 2.1 Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models
- Duan, Pang, Wei ほか（ICT/CAS）・arXiv 2601.05693・2026-01-09 ・ https://arxiv.org/abs/2601.05693
- **出典**:
  - ループを 2 種に定義: 数字のループ（繰り返し単位の長さ l × 回数 k > 500 トークン）と文のループ（文単位の繰り返し k > 3）。
  - LoopBench（700 問・高精度の算術と再帰的な推論の 7 種）で、推論モデルはループ率が高い（R1-Distill-Qwen-7B 合計 62.0%・gemini-2.5-pro が最低の 5.29%）。base / instruct はほぼ 0。T=0.1 では R1-Distill-7B が 92%、T=1.0 では最低 3.57%（温度で大きく変わる）。対象には Qwen3-8B/14B/32B・QwQ-32B・gpt-oss-20B・Phi-4-reasoning を含む。
  - 機序: 文のループは "But"・"Wait" のような**高エントロピーの分岐点（行き詰まり）から始まり**、ループ開始時に**エントロピーがほぼ 0 に落ち、最大 logit が急上昇**する（「硬い決定論への急な移行」）。意味の繰り返しが文字の繰り返しより先に来る。
  - 検出: 文ごとに最終層の隠れ状態を平均 → 線形分類のスコア → CUSUM。p 歩連続で閾値を超えたら介入。早期検出率（EDR）0.64（Qwen3-8B）〜0.76、FPR 0.24〜0.34（p=1 だと FPR は 50% を超えることが多い）。文字のループが見える前の平均で 36.5〜55.3 文 = 1,306〜2,273 トークン前に警告。
- **必要なもの**: 隠れ状態（検出器）。ただしエントロピーの崩落は logprob で見える。
- **解釈**: 手元の「上限に当たった 61 本」のうち何本が文字通りのループか（文の k>3・数字の k×l>500）を数えるのが最初の一手。ループに入った試行は文献上ほぼ戻らない（吸収的）。テキストの繰り返し検出は隠れ状態より ~1〜2k トークン遅いが、30〜40k の時点の判定には十分間に合う可能性がある。温度の依存が大きいので、私たちの温度で測る必要がある。

### 2.2 Token Budget Saturation and Mechanistic Early Detection of Reasoning Non-Convergence
- Oladri, Jawahar, Mohamed・arXiv 2607.21433・2026-07-23 ・ https://arxiv.org/abs/2607.21433 （abstract のみ）
- **出典**: R1-Distill-Qwen-7B・AIME 1983-2024。上限内に終わった生成（収束）は正答率 90.3%、上限を使い切った生成（非収束）は 6.6%、収束率 62.0%。隠れ状態の線形 probe（50〜300 トークン目）が、エントロピーと繰り返しの統計による基準を 9 中 8 の時点で上回る。層 20・150 トークン目で AUC 0.608（±0.080・5-fold）。置換検定 p=0.063 で「標本の大きさでは通常の閾値で確定できない控えめな信号」と著者自身が書く。計算の節約は測っていない。
- **解釈**: 「上限に当たった試行はほぼ外れる」は私たちの観測（61 本中 0）と同じ向き。予測は**生成の冒頭**で試していて弱い（0.61）。30〜40k の時点の予測は試していない。テキストのみの基準（エントロピー・繰り返し）の AUC は abstract に数値なし。

### 2.3 CUSUM-Shaped Inference-Time Monitoring and Targeted Re-Decoding（MGT-B）
- Ettifouri ほか・arXiv 2607.20129・2026-07（v2 09-02）・ https://arxiv.org/abs/2607.20129 （abstract のみ）
- **出典**: 不確かさ・繰り返し・局所の変化の重なる窓を、位置ごとの経験的な裾の確率に変え、CUSUM 型でリセットする賭けの因子を積む。警報で前の一貫した token と KV の状態に戻して制約付きで再デコード。MATH-500 +1.67pt（95% CI [+0.47, +2.80]・ランダム介入の対照は 54.60%）、Omni-MATH −0.07（移らない）。**繰り返しの罰則を単独で入れると悪化**。トークンは +5.14%。検索の要約によると「低エントロピーは自信ある前進にも自信あるループにもなりうる」ので不確かさと繰り返しを組み合わせる、という動機（要約経由・本文未確認）。
- **解釈**: テキストと logprob で作れる「CUSUM で連続した異常だけを拾う」設計は、手元の 8k 窓の頻度より誤警報に強い形。ただし効果は小さく、データセット間で移っていない。

### 2.4 To Reason but Not to Stop（剪定したモデルのループ）
- Nguyen ほか・arXiv 2610.19934・2026-10-14 ・ https://arxiv.org/abs/2610.19934 （abstract のみ）
- **出典**: 剪定で失われる正答率の多くは「推論できない」ではなく「止まれない」から。**正しい答えがすでに出た後にループに入る**ことが多い。止まる続きとループする続きの隠れ状態の差が共通の方向（答えに決める方向）になり、それを足す steering（TGAS・学習なし）で終了率と正答率が上がる。
- **解釈**: 量子化（私たちは FP8）でも同じ「止まれない」が起きていれば、上限に当たった試行の中に**途中で正解が出ていた**ものがあるかもしれない。上限に当たった 61 本の思考の中に、正しいグリッドが一度でも出ているかを数える価値はある（出ていれば「打ち切って答えを抜く」が効く。出ていなければ「捨てる」が正しい）。

### 2.5 The Shape of Overthinking: Backtracking Bursts in Long Reasoning Traces
- Rezazadeh, Gholami Davoodi・arXiv 2605.27965・2026-05-27 ・ https://arxiv.org/abs/2605.27965
- **出典**: Qwen3-8B の AIME 6,000 trace（平均 8,743〜9,646 語）。行ごとに Qwen3-8B 自身（非思考モード）が continue / stall / backtrack / exit を付ける（"wait" 等の単語の数えではない）。正解の trace は早い・孤立した修復、誤答は**中〜重度の backtrack が後半に固まって続く**（最後の区間の backtrack 開始率 正 0.046〜0.052 対 誤 0.160〜0.174）。prefix からの早期打ち切りで残す trace の正答率は AIME24 で 2k 語 73.5%（固定の上限 10.0%）・5k 語 68.2%（45.7%）・8k 語 73.9%（71.9%）・12k 語 79.4%（80.6%・**固定の上限の方が上**）。単独の高い backtrack の 1 区間は信頼できる信号ではない。評価は問題単位の leave-out（同じ問題の trace を学習から除く）で、タスク内の分析はなし。
- **解釈**: 手元の「直近 8k の Wait/Hmm 頻度」は、この論文の「後半の backtrack の集中」とほぼ同じ現象を単語で測っている。単語の数えより LLM の判定の方が精密だが、判定の呼び出しは計算を食う。深い所では固定の上限が強いという結果は、30〜40k の判定でも「上限を下げただけ」の対照が必須という意味。

### 2.6 Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs
- Wang ほか（Tencent）・arXiv 2501.18585・2025-01 ・ https://arxiv.org/abs/2501.18585 （abstract と要約）
- **出典**: QwQ-32B-Preview（と R1）。誤答ほど考えの切り替えが多い。"alternatively" 等の切り替えの token の logit を下げる TIP で正答率が上がる（最大 +10.7pt は二次情報）。
- **解釈（条件付き）**: 2025 年初めの 32B・数学。手元の Wait/Hmm 信号と同系統。検索で出た別の論文群（2504.12329 など）も「反省の語は誤答で多い、特に小さいモデル」で、**語の頻度 1 つでは雑音の多い予測子**という結論が多い。

---

## 3. confidence・logprob で trace を落とす

### 3.1 DeepConf: Deep Think with Confidence
- Fu, Wang, Tian, Zhao（Meta）・arXiv 2508.15260・2025-08-21 ・ https://arxiv.org/abs/2508.15260 ・ code: https://github.com/facebookresearch/deepconf
- **出典**:
  - token の confidence = 上位 k の logprob の負の平均。グループの confidence = 直前 n トークン（実験は 2,048）の窓の平均。trace の指標: 最低のグループ confidence・下位 10% のグループの平均・末尾 2,048 の平均。
  - online: 問題ごとに 16 本を最後まで書かせて閾値を決め（DeepConf-low は上位 10% を残す・high は上位 90% を残す）、以降の trace はグループの confidence が閾値を下回った時点で打ち切る。投票の一致率 τ=0.95 で停止。
  - Qwen3-32B（上限 32k）・K=512: AIME24 で多数決 84.8% に対し high 86.4%（−56.0% トークン）・low 89.5%（−66.8%）。BRUMO25 で low は −0.9pt。Qwen3-8B / AIME25 で low は −4.4pt。限界として「自信を持って間違える」trace を挙げる。GPT-OSS は上限 130k。
  - vLLM の実装: `vllm/v1/engine/logprobs.py`（窓の confidence の deque と `check_conf_stop()`）と `output_processor.py`（decode ループに 1 行の停止判定）の 2 ファイルだけを変更。要求ごとに `extra_body["vllm_xargs"]` で `enable_conf`・`window_size`・`threshold`。`logprobs=True` と `top_logprobs>=2` が要る。
- **解釈**: 
  - 「打ち切る対象 = 低 confidence の trace」で、私たちの目的（外れを捨てる）に一番直結した既存の手法。ただし**閾値を問題ごとに 16 本の完走で決める**のは、1 タスクに数本しか回さない私たちには使えない → ローカル eval の完走の trace から**全体で 1 つの閾値**を決める形に変える必要がある（論文の設定の外）。
  - 数学（答えが数字）・32k・多数決が前提。ARC のグリッドの答えで同じ分離が出るかは不明。
  - Circular Reasoning の「ループ開始でエントロピー → 0」と合わせると、**低 confidence の持続 = 迷い**、**異常に高い confidence の持続 ＋ 繰り返し = ループ**、の 2 つの負け筋を同じ logprob の窓で見られる（解釈）。

### 3.2 EAT: Entropy After `</think>`
- Wang, McInerney, Wang, Kallus・arXiv 2509.26522・2025-09（v3 2026-04）・ https://arxiv.org/abs/2509.26522 ・ code: https://github.com/xidulu/EAT
- **出典**: 思考の途中に `</think>` を付け足したときの次トークンのエントロピーが、正答率が頭打ちになる所で下がって安定する。EMA の分散の閾値で停止。MATH-500・AIME-2025 で 13〜21% 削減・正答率は同じ。1.5B の代理モデルが大きい black-box モデルの文字出力を読んで計算することもできる。
- **解釈**: 正解に着いたら止める向き。外れの検出には直接は使えない（エントロピーが安定しない = 答えに決まっていない、という裏返しは使えるかもしれない・未検証）。

### 3.3 Gnosis: Can LLMs Predict Their Own Failures?
- Ghasemabadi, Niu（Alberta）・arXiv 2512.20578・2025-12 ・ https://arxiv.org/abs/2512.20578
- **出典**: 凍結した backbone の最終層の隠れ状態と全層の attention map（5 層に 1 つ・256 の格子に縮約）を ~5M パラメータの予測器に入れる。数学の AUROC: Qwen3-4B-Thinking 0.96・gpt-oss-20B 0.85（Gemini 2.5 Pro の判定は 0.92 で上）・logit entropy は 0.79〜0.83。完走の生成だけで学習して prefix にも移り、40% を見た所でほぼ頭打ち。上限 12k。節約は定量化なし。
- **解釈**: AUROC は pooled（問題をまたいで）で、§4.1 の批判がそのまま当たる。**logit entropy（テキスト ＋ logprob で作れる）でも数学で 0.79〜0.83** という基準の値は参考になる（これも pooled）。

### 3.4 DEER: Dynamic Early Exit in Reasoning Models
- Yang ほか・arXiv 2504.15895・2025-04（v3 2025-09）・ https://arxiv.org/abs/2504.15895
- **出典**: "Wait" の位置で「final answer」を差し込み試しの答えを書かせ、各トークンの最大確率の幾何平均が λ=0.95 を超えたら終了。Qwen3 1.7〜32B を含む 11 モデル。Qwen3-14B で正答率 82.8 → 83.7・長さ 57.1%。GPQA-D は −2.5pt。難しいほど早期終了の率が下がる。試しの答えが長い（コード）と費用が大きい。vLLM 版あり。
- **解釈**: ARC のグリッドの答えは長い（数百〜千トークン）ので、試しの答えの費用はコード並みに重い。外れの検出には向かない（正解の早閉じ向き）。

### 3.5 Dynasor（Certaindex）・Answer Convergence
- Dynasor: Fu ほか（UCSD/Berkeley, Hao AI Lab）・arXiv 2412.20993・2024-12（v2 2025-05）・ https://arxiv.org/abs/2412.20993 ・ code: https://github.com/hao-ai-lab/Dynasor
  - **出典**: 一定間隔（例 64 トークン）で "Oh, I suddenly got the answer to the whole problem, Final Answer: boxed{" を差し込んで答えを抜き、窓内の答えの一致率が閾値を超えたら終了。"wait"・"hmm" を含む probe の答えは除外。R1-Distill 7/14/32B で 11〜29% 削減。SGLang に実装（scheduler ~500 行）。答えの文字列だけで、logprob は使わない。
- Answer Convergence: Liu, Wang・arXiv 2506.02536・EMNLP 2025 ・ https://arxiv.org/abs/2506.02536
  - **出典**: 数学では全ステップの ~60% で答えが固まる（ACR は GSM8K / MATH-500 で ~0.8、GPQA / AIME で ~0.9 の分布）。答えの一致による早期終了など 3 手法。
- **解釈**: 答えの抜き出しは**テキストだけ ＋ prefix cache** でできる唯一の系統。ARC では抜いた答え（グリッド）が「訓練ペアに合うか」を確かめられない直答の形なので、一致率は「迷っているか」の目安にしかならない。打ち切った試行から最後に 1 回だけ答えを抜けば、捨てる代わりに候補を残せる（§4.3 の注意付き）。

---

## 4. 否定的な結果・評価の罠

### 4.1 It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories
- Bulut・arXiv 2609.03436・2026-09-03 ・ https://arxiv.org/abs/2609.03436
- **出典**:
  - 試行を読まず問題も読まない「その問題の他の試行の leave-one-out の正答率」が、公開 R1 の 192,315 本で AUROC 0.873、GPQA-diamond で 0.917 → 内部状態の probe の公表値（0.79〜0.95）の範囲に入る。
  - 公表の early-window probe（David 2025・t=4 の隠れ状態）を再現すると pooled 0.849 だが、**同じ問題の中では 0.496（偶然）**、t=4〜512 の 10 点すべてで偶然。
  - 事前登録した難しさを揃えた検定で、早い窓の内部信号に難しさ以上の情報は検出されない。
  - 推奨: 問題だけの基準を並べる・問題内で評価する・prefix の価値を言うなら同じ総トークンで「やり直し」と比べる。
  - モデルは Gemma-4 E4B・Ministral-3 3B（4-bit MLX・上限 16,384）と公開データ。
- **解釈（重要）**:
  - 手元の AUC 0.65〜0.73 が、試行をタスクをまたいで混ぜた値なら、その大半は「難しいタスクは長く迷う」を測っている可能性がある。**タスク内の AUC**（同じタスクの試行どうしの順位）と、**タスクだけの基準**（例: そのタスクの他の試行の長さ・未完了率）を同じ表に並べること。
  - ただし目的が「計算を**別のタスク**に回す」なら、難しさの信号でも役に立つ。全試行が上限まで行くタスク（どうせ解けない）を早く見切ることが、タスク間の再配分そのものだから。逆に「同じタスクの別の試行を立て直す」なら、タスク内の情報が要る。どちらの使い方かで要る計器が違う。
  - この論文の検証は小さいモデル・早い窓（≤512 トークン）。30〜40k まで進んだ後の信号（ループ・未回答）は扱っていない。

### 4.2 Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal
- Yuan ほか・arXiv 2605.09502・2026-05・ICML 2026 ・ https://arxiv.org/abs/2605.09502 （abstract のみ）
- **出典**: 1.5B〜72B（Qwen・Llama・Phi）＋ R1。隠れ状態の線形 probe が trace の正誤を AUROC 0.95（最初の推論ステップで 0.79・R1 で 0.852）。同じデータで**テキスト表層の分類器は 0.59**。口頭の confidence は誤 4.55 / 正 4.87（5 段階）でほぼ差なし。probe で選ぶ best-of-N・steering・自己修正・patching はどれも誤りを直せなかった。
- **解釈**: (a) テキストだけの信号は弱い、(b) モデル自身に「うまく行っているか」と聞いても分離しない、の 2 点の否定。ただし AUROC は pooled（§4.1 の批判の対象）。probe 選択の best-of-N が効かなかった点は、「検出できても計算の振り向けで点が上がるとは限らない」の例。

### 4.3 途中で止めて答えさせることの注意
- Are Large Reasoning Models Interruptible?（Wu ほか・arXiv 2510.11713・ICML 2026）・ https://arxiv.org/abs/2510.11713 （abstract のみ）
  - **出典**: 途中で止めると、未完の推論が最終回答に漏れる（leakage）・時間の圧で推論を投げて誤答する（panic）。遅い時点の更新で最大 −60%。
- Thinking Past the Answer（Caldarella ほか・arXiv 2606.02835・2026-06）・ https://arxiv.org/abs/2606.02835 （abstract のみ）
  - **出典**: 正解の後も考え続けて答えを壊す「有害な考えすぎ」は、早期終了のような効率化では直らない。最初に正解が出た prefix で止めると最大 +21%（神託の上限）。
- **解釈**: 打ち切った試行から答えを抜くのは「捨てる」より得かもしれないが、抜いた答えの質は低い前提で扱う。

### 4.4 confidence と長さ（検索の要約・本文未確認）
- 「長い推論ほど calibration が悪くなる」系の報告が複数ある（"Don't Think Twice! Over-Reasoning Impairs Confidence Calibration"・EMNLP 2025 "Do Reasoning Models Know When They're Right?" では ECE は 10k トークン未満でほぼ平ら・それを超えると小さいモデルで悪化、など）。検索結果の要約のみで、本文・数値は確認していない。
- 長い思考ほど confidence の窓の平均が全体に下がる・上がる、という長さの交絡があるなら、30〜40k の時点で 8k の思考と同じ閾値は使えない（解釈・未検証）。

---

## 5. 隠れ状態の probe 系（参考・私たちの条件では使いにくい）

| 論文 | 出典の要点 |
|---|---|
| Reasoning Models Know When They're Right（Zhang ほか・2504.05419・2025-04） | 途中の答えの正誤の probe は較正がよく、未来の答えの正誤も先読みできる。早期終了で −24% |
| Thought calibration（Wu, Zhou, Bates, Jaakkola・2505.18404・EMNLP 2025） | 推論の木が伸びなくなる所を probe で判定。in-dist −60%・out-of-dist −20% |
| LYNX（Akgül ほか・2512.05325・2025-12） | "hmm/wait" の位置の probe ＋ split conformal で早すぎる終了の率を制御。数学で学習 → CommonsenseQA に移る |
| Real-Time Progress Prediction（Raaschou-Jensen ほか・2506.23274・v4 2026-05） | 隠れ状態に「どこまで進んだか」がある。fine-tune で進捗を出させ MAE 0.161（Qwen3-4B） |
| How Far Ahead Do LLMs Plan?（2602.02103・2026-02・検索の要約） | 冒頭の隠れ状態から長さを予測できるのは構造の規則的な課題だけ |
| Gambit（2608.08020・COLM 2026・abstract） | 思考単位の beam search で弱い軌跡を剪定・隠れ状態の scorer。−68.5% トークン |
| STOP / Cut Your Losses!（Bi ほか・2604.16029・ACL 2026・abstract） | 剪定の分類（信号が内部/外部 × 学習あり/なし）。学習する内部の prune token。GPT-OSS-20B の AIME25 84 → ~90%（同じ計算量） |

**解釈**: vLLM の標準の生成の API で、生成中の隠れ状態を外へ取り出す経路は私の知る範囲ではない（未確認）。model runner に手を入れる必要があり、MTP（投機）・TP4 と同時に動かす費用が大きい。さらに §4.1 の批判（pooled の AUROC は難しさ）がこの系統の数字に一番強く当たる。

---

## 6. vLLM で実装する条件

| 項目 | 出典 | 解釈・要確認 |
|---|---|---|
| logprobs | `SamplingParams.logprobs`（-1 で全語彙・`max_logprobs` 超は拒否）（docs stable） | DeepConf は `top_logprobs>=2`、実験は 20。21 本 × 6 万トークン × top-20 の転送の負荷は未測定 |
| **logprobs と MTP（投機）の併用** | V1 の初期は投機で logprobs 非対応だったという古い forum の記述のみ。現行版の明記は見つからず | **vLLM 0.30 ＋ MTP 2 で logprobs が返るか・速度が落ちないかは要実測**（本番は MTP 2） |
| 繰り返し検出 | `SamplingParams.repetition_detection`（`RepetitionDetectionParams`: `max_pattern_size`・`min_pattern_size`・`min_count≥2`）。検出で「生成を早く終える」（docs の v0.17〜v0.21 と stable に記載） | 0.30 にあるかは手元のソースで要確認（v0.21 の docs に載っているので有る公算・推論）。finish_reason の値は docs に明記なし。token の n-gram なので、言い換えの文のループは拾えない |
| 思考の予算 | `thinking_token_budget`: 予算で `</think>` を強制して回答へ（issue #54864）。RFC（2026-09-02）は「切って truncated にする」mode を提案中。maintainer は「usage の思考トークン数でクライアントが cancel すれば」と返答 | 打ち切り = クライアント側の abort で足りる。「打ち切って答えを書かせる」は `</think>` ＋ 回答の続きの生成（prefix cache で安い）で書ける |
| DeepConf の patch | 2 ファイルの変更・`vllm_xargs` で要求ごとに有効化（論文の付録・commit 31f09c6） | 0.30 の該当ファイルに当て直しが要る。最初はクライアント側で logprob を集計して abort する方が手軽（解釈） |
| 隠れ状態 | 標準 API では見つからず | §5 のとおり重い |
| Qwen の推奨 | Qwen3.5 の model card（二次情報経由）は思考モードで `presence_penalty` 1.5 を「繰り返しのループ防止」に推奨 | 手元の設定を確認。MGT-B（§2.3）では単独の繰り返しの罰則は悪化した |

---

## 7. 4×L4・同時 21 本・vLLM 0.30・テキスト（＋ logprob）で、すぐ試せそうな上位 3 つ

前提（全部に共通の計器）: ローカル eval の既存の trace（上限に当たった 61 本を含む）で**オフラインに**再生して判定を作る（GPU 不要）。各案を「**上限を 40k に下げただけ**」の対照と同じ総トークンで比べ、**タスク内の AUC とタスクだけの基準**（同じタスクの他の試行の長さ・未完了率）を同じ表に並べる（§4.1・§2.5）。

### 1. 文字列のループ検出（テキストのみ・GPU 費用ほぼ 0）
- **何をする**: 直近の窓で「同じ文（正規化した行）が 3 回を超えて出る」「同じ token 列の繰り返しの単位 × 回数 > 500」を数え、出たら打ち切る。手元の Wait/Hmm 頻度 × 未回答と OR / AND で組む。本番は vLLM の `repetition_detection`（0.30 に有れば）かクライアント側の abort。
- **根拠**: 推論モデルはループ率が高く（LoopBench 最大 62%・Qwen3 系を含む）、ループは行き詰まりの後に来て戻らない（Circular Reasoning）。剪定・量子化したモデルは「止まれない」が主な損で、正解の後にループすることもある（2610.19934）。上限まで行く試行の正答はほぼ 0（2607.21433 の 6.6%・手元 0/61）なので、上限に当たる試行の中のループは、捕まえれば精度を失わず計算を返せる。
- **最初に数えること**: 61 本のうちループを含む本数と、最初にループが出たトークン位置（30〜40k より前なら効く）。正解の試行での誤警報の数。ついでに思考の中に正しいグリッドが一度でも出ているか（出ているなら「切って答えを抜く」も試す）。
- **限界**: 言い換えのループ・数字だけ変わるループは拾えない。隠れ状態の検出より 1〜2k トークン遅い。温度で率が大きく変わる。

### 2. DeepConf 型の窓の confidence を logprob で（logprob が MTP と併用できれば）
- **何をする**: `logprobs`（top-k は 2〜20）を受け取り、2,048 トークン窓の「上位 k の logprob の負の平均」を流しながら集計。**低すぎる窓が続く（迷い）**と、**エントロピーがほぼ 0 の窓が続く ＋ 繰り返し（ループ）**の 2 種で打ち切る。閾値は問題ごとの 16 本の warmup ではなく、ローカル eval の完走の trace から全体で 1 つ決める（論文の設定の外であることを記録する）。CUSUM のように p 窓連続の時だけ発火して誤警報を抑える（2601.05693・2607.20129）。
- **根拠**: DeepConf は Qwen3-32B・32k で −56〜−67% トークンで正答率を保つか上げた（多数決が前提）。logit entropy だけでも数学で pooled AUROC 0.79〜0.83（Gnosis の基準）。ループ開始時のエントロピーの崩落は logprob で直接見える（2601.05693）。テキスト表層だけ（0.59）より強いのが文献の一貫した傾向（2605.09502）。
- **最初に確かめること**: vLLM 0.30 ＋ MTP 2 で logprobs が返るか・スループットが何 % 落ちるか（返らない・重いなら、この案は 1 本の小さい run で測ってから判断）。既存の trace に logprob が無いなら、ローカル eval の部分集合（30〜40 タスク）を logprob 付きで回し直す必要がある。
- **限界**: 「自信を持って間違える」は落とせない。ARC のグリッドで数学と同じ分離が出るかは不明。長さによる confidence のずれ（§4.4）があれば位置ごとの閾値が要る。

### 3. 試行ごとの判定ではなく、配分の方策として切る（長さのハザード ＋ 兄弟の試行）
- **何をする**: (a) 上限を 61k から下げた時の得失（下げた分の計算で他タスクに何本回せるか）を既存の trace で計算する。(b) 同じタスクの試行の状態を使う: 他の試行がすでに答えを出していて、この試行が T トークンで未回答なら切る（short-m@k の考え方）。全試行が T で未回答のタスクは、タスクごと見切って計算を他へ回す（ここでは難しさの信号そのものが役に立つ・§4.1 の解釈）。(c) 切る時に `</think>` を差し込んで 1 回だけ答えを書かせ、捨てる代わりに top-2 の候補として残す（安い・prefix cache）。
- **根拠**: 同じ問題では短い思考の方が正解しやすく、最短は最長より最大 +34.5pt、short-3@k は全予算で多数決以上（2505.17813・32B 級・32k）。深い所では固定の長さの上限が prefix の判定器に並ぶか勝つ（2605.27965・12k 語）。pooled の AUROC は難しさで説明されることが多い（2609.03436）ので、配分の判断に直接「難しさ」を使う方が、試行内の信号を作るより確実。
- **限界**: 答えが 1 つの数字でないので多数決の short-m@k はそのままは使えない。ARC で難しいタスクほど長く考えて当たるタスクがあるなら、長さで切ると取りこぼす（数学論文の注意: 難しい問題ほど長い思考が要る）。途中で答えさせた答えは質が低い（2510.11713）。

**3 案の順の理由**: 1 は GPU を使わず既存の trace だけで「天井（上限に当たる試行のうち捕まえられる割合）」が数えられる。2 は信号として文献で一番強いが、MTP との併用と logprob 付きの回し直しが前提。3 は判定器を作らずに配分の数字だけで得失が出せ、1・2 の対照（上限を下げただけ）を兼ねる。

---

## 出典の一覧（取得日: すべて 2026-10-27）

1. Duan et al., "Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models", arXiv 2601.05693 (2026-01) — https://arxiv.org/abs/2601.05693 ・ HTML https://arxiv.org/html/2601.05693
2. Oladri, Jawahar, Mohamed, "Token Budget Saturation and Mechanistic Early Detection of Reasoning Non-Convergence in Chain-of-Thought Models", arXiv 2607.21433 (2026-07) — https://arxiv.org/abs/2607.21433
3. Ettifouri et al., "CUSUM-Shaped Inference-Time Monitoring and Targeted Re-Decoding for Quantized Small Language Model Reasoning", arXiv 2607.20129 (2026-07) — https://arxiv.org/abs/2607.20129
4. Nguyen et al., "To Reason but Not to Stop: Understanding and Recovering Pruned Large Reasoning Models", arXiv 2610.19934 (2026-10) — https://arxiv.org/abs/2610.19934
5. Rezazadeh, Gholami Davoodi, "The Shape of Overthinking: Backtracking Bursts in Long Reasoning Traces", arXiv 2605.27965 (2026-05) — https://arxiv.org/abs/2605.27965 ・ HTML https://arxiv.org/html/2605.27965
6. Bulut, "It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories", arXiv 2609.03436 (2026-09) — https://arxiv.org/abs/2609.03436 ・ HTML https://arxiv.org/html/2609.03436
7. Fu, Wang, Tian, Zhao, "Deep Think with Confidence", arXiv 2508.15260 (2025-08) — https://arxiv.org/abs/2508.15260 ・ HTML https://arxiv.org/html/2508.15260v1 ・ https://github.com/facebookresearch/deepconf
8. Yuan et al., "Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal", arXiv 2605.09502 (2026-05) — https://arxiv.org/abs/2605.09502
9. Ghasemabadi, Niu, "Can LLMs Predict Their Own Failures? Self-Awareness via Internal Circuits", arXiv 2512.20578 (2025-12) — https://arxiv.org/abs/2512.20578 ・ HTML https://arxiv.org/html/2512.20578v2
10. Yang et al., "Dynamic Early Exit in Reasoning Models", arXiv 2504.15895 (2025-04) — https://arxiv.org/abs/2504.15895 ・ HTML https://arxiv.org/html/2504.15895v3
11. Fu et al., "Efficiently Scaling LLM Reasoning with Certaindex" (Dynasor), arXiv 2412.20993 (2024-12 / v2 2025-05) — https://arxiv.org/abs/2412.20993 ・ https://github.com/hao-ai-lab/Dynasor
12. Liu, Wang, "Answer Convergence as a Signal for Early Stopping in Reasoning", arXiv 2506.02536 (EMNLP 2025) — https://arxiv.org/abs/2506.02536
13. Wang, McInerney, Wang, Kallus, "Entropy After ⟨/Think⟩ for reasoning model early exiting" (EAT), arXiv 2509.26522 (2025-09) — https://arxiv.org/abs/2509.26522 ・ https://github.com/xidulu/EAT
14. Wu, Zhou, Bates, Jaakkola, "Thought calibration: Efficient and confident test-time scaling", arXiv 2505.18404 (EMNLP 2025) — https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.722.pdf
15. Zhang et al., "Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification", arXiv 2504.05419 (2025-04) — https://arxiv.org/abs/2504.05419
16. Akgül et al., "LYNX: Learning Dynamic Exits for Confidence-Controlled Reasoning", arXiv 2512.05325 (2025-12) — https://arxiv.org/abs/2512.05325
17. Hassid, Synnaeve, Adi, Schwartz, "Don't Overthink it. Preferring Shorter Thinking Chains for Improved LLM Reasoning", arXiv 2505.17813 (2025-05) — https://arxiv.org/html/2505.17813v2
18. Wang et al., "Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs", arXiv 2501.18585 (2025-01) — https://arxiv.org/abs/2501.18585
19. Bi et al., "Cut Your Losses! Learning to Prune Paths Early for Efficient Parallel Reasoning" (STOP), arXiv 2604.16029 (ACL 2026) — https://arxiv.org/abs/2604.16029
20. Gambit, arXiv 2608.08020 (COLM 2026・検索の要約のみ) — https://arxiv.org/pdf/2608.08020
21. Zheng et al., "Parallel-Probe: Towards Efficient Parallel Thinking via 2D Probing", arXiv 2602.03845 (2026-02) — https://arxiv.org/abs/2602.03845
22. "DeepPrune: Parallel Scaling without Inter-trace Redundancy", arXiv 2510.08483（検索の要約のみ） — https://arxiv.org/html/2510.08483
23. Belkhiter et al., "TRACES: Tagging Reasoning Steps for Adaptive Cost-Efficient Early-Stopping", arXiv 2604.21057 (COLM 2026) — https://arxiv.org/abs/2604.21057
24. Min et al., "Stop When Reasoning Converges: Semantic-Preserving Early Exit for Reasoning Models" (PUMA), arXiv 2605.17672 (2026-05) — https://arxiv.org/abs/2605.17672
25. Caldarella et al., "Thinking Past the Answer: Evaluating Harmful Overthinking in Large Reasoning Models", arXiv 2606.02835 (2026-06) — https://arxiv.org/abs/2606.02835
26. Wu et al., "Are Large Reasoning Models Interruptible?", arXiv 2510.11713 (ICML 2026) — https://arxiv.org/abs/2510.11713
27. Raaschou-Jensen, Fierro, Søgaard, "Real-Time Progress Prediction in Reasoning Language Models", arXiv 2506.23274 (v4 2026-05) — https://arxiv.org/abs/2506.23274
28. "Sampling-Efficient Test-Time Scaling: Self-Estimating the Best-of-N Sampling in Early Decoding" (ST-BoN), arXiv 2503.01422 (NeurIPS 2025・abstract のみ) — https://arxiv.org/abs/2503.01422v3
29. vLLM docs, SamplingParams（`repetition_detection`・`logprobs`・`thinking_token_budget`） — https://docs.vllm.ai/en/stable/api/vllm/sampling_params/
30. vLLM issue #54864 "[RFC]: Truncate mode for `thinking_token_budget`" (2026-09) — https://github.com/vllm-project/vllm/issues/54864
31. vLLM forum "Does the vLLM v1 support Speculative Decoding now?"（V1 初期の投機 × logprobs 非対応の記述・日付不明） — https://discuss.vllm.ai/t/does-the-vllm-v1-support-speculative-decoding-now/191
32. Qwen3.5 の思考モードの推奨設定（presence_penalty 1.5・二次情報） — https://github.com/ollama/ollama/issues/14493 ・ https://www.unsloth.ai/docs/zh/mo-xing/qwen3.5.md
