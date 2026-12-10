# exp149 — 27B（sft132）の思考を冒頭から制御する: 思考の冒頭に収束の文（TP）/ Wait・Hmm を bad_words で禁止（NW）・h1 × 事実あり × k1（Colab G4 × 2 並列）【10-28 生成（exp007 v109・CPU テスト 600 passed・plan_check 2 本）・事前登録 → 10-28 完了: **TP は閉じる（SOFT・この文だけ）= raw 5.2・D −15.8**・**NW は登録上 invalid（hmm が 4 残る）・実質は間（R_tok 0.92・D +1.0）→ どちらも本番に入れない**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp139](../exp139/README.md) / [exp143](../exp143/README.md): 思考の**途中**（40k / 50k）に収束の文を入れると、閉じた率 +0.5・続き −11k。ただし当たりは δ40 −0.083（sft132）で、壊すのは元が自然に閉じた本 → 止めた（SOFT）
> - [AN036](../../wiki/analysis/AN036-2026-10-27-steer-conv-breakeven.md): 1 試行が −17% 短くなると、12h の周 0 の被覆 0.72 → 0.91・δ 0 で +7 点（模擬）
> - [thinking-control](../../wiki/research/external/thinking-control-2026-10.md): Thinking Intervention は**冒頭**への差し込みが最も効く（R1-Qwen-32B で トークン −23%・正答 −0.8pt）・NoWait は思考 −27〜51%（R1 系・効用は保つ）
> - [exp145](../exp145/README.md): sft132 × 事実ありの h1 の k1 = raw 21.0・キー 29 / 46・上限 10・1 試行 39,234 トークン = **この実験の対照**
>
> 方向: ユーザー（10-28）「クリーンでもある 27B に集中しよう。thinking の序盤に収束文言を書くとかの思考制御派生は試したんだっけ？」→（冒頭と NoWait は未着手・logit_bias は MTP の下で効かない）→「進めよう」
>
> 既存記録の grep（`grep -rlnE "think_prefix|思考の冒頭|bad_words|NoWait|冒頭.{0,6}prefill" wiki/ experiments/*/README.md <memory>/`）:
> - ideas（10-27 の未着手の 2 項・10-28 の logit_bias の追記）・thinking-control・AN036・handoff の履歴だけ。exp097 / exp098 の当たりは「思考の冒頭 3,000 字」という計器の語
> - **思考の冒頭に文を入れた run も、bad_words で語を禁止した run も 0 本**

## 目的と仮説

- 外れの主因は「考えすぎて上限に当たる」側（AN035: 外れ 115 本のうち 80 本が上限）→ 閉じさせる・二度見を減らす向きが当たる
- **TP（冒頭の収束の文）**: 途中の差し込み（exp139 / exp143）と違い、探索の前に方針を置く。TI の結果では冒頭が最も効く
  - 負け筋: 冒頭で「早く決めろ」と言うと探索そのものが削れる（40k の時点は探索の後だった）。全部の本に効くので、元が自然に閉じた本も壊しうる
- **NW（Wait / Hmm の禁止）**: 二度見の入口の語を消す
  - 負け筋: ARC は train の例との照合（自己検証）が当たりに要る。別の語（"Actually"・"Let me re-check"）に置き換わるだけで長さが変わらない公算もある（exp139 の enc は Wait −0.066 / 1k 字でも長さに写らなかった）
- 本番に移せる形だけを測る:
  - TP = 本番の FP8 の chat template の `<think>\n` の直後に `think_prefix` を足しただけの template（空なら元と同じ文字列）を `--chat-template` で当て、要求ごとに `chat_template_kwargs` で渡す。思考の予算（`thinking_token_budget`）・reasoning parser・LoRA は今の chat の経路のまま
  - NW = 要求の `bad_words`。**`logit_bias` は MTP の検証（vLLM 0.32 の `RejectionSampler.apply_logits_processors`）で当たらない**ので使わない（ideas の 10-28 の追記・HARD）。bad_words は検証の側でも当たる（`apply_bad_words_with_drafts`）

## 設計（生成器 `experiments/exp007/build_colab.py` v109）

- PRESET `s65h1_direct_xhigh_obj_sft132_tp_k1` / `_nw_k1` = exp145 の `s65h1_direct_xhigh_obj_sft132_k1` と **THINK_PREFIX / BAD_WORDS・RUN_ID・EXP_DIR だけ**が違う（テストで確かめた）。同じ k1 の seed・直答 xhigh・思考 61,440・FP8 の 27B・FP8 KV・vLLM 0.30（Colab の既定）・LoRA sft132（sha 99c0e59b1e1a）・事実あり（labels_objects_v1）
- TP の文（`THINK_PREFIXES["conv_start_v1"]`・exp139 の conv を冒頭向けに言い換え）:
  > Plan: I will look for the rule that explains all of the training examples. As soon as I have a hypothesis that fits every training pair, I will verify it once against the examples and then write out the final output grid, without overthinking or re-checking it again.
- TP の template: [qwen38_27b_fp8_chat_template_thinkprefix.jinja](qwen38_27b_fp8_chat_template_thinkprefix.jinja)（sha a5a767ba38fb）= exp113 の本番の template（08a763ee5e33・HF の Qwen/Qwen3.8-27B-FP8 と同じバイト）の 168 行目だけが違う。jinja2 で描画を確かめた: 文なし / 空の文は元と同じ文字列・文ありは元 ＋ 文
  - TP は、予算の chain を 1 段だけにした（400 で文を黙って外さない）
- NW の語: `["Wait", "wait", "Hmm", "hmm"]`（vLLM は先頭の空白あり / なしの両方を禁止する）
- **preflight（止める条件・起動の後）**: ①TP: 空の文で prompt が変わらない・文ありで prompt が文のトークン数だけ伸びる（±2）・実際の要求の usage の prompt も同じ ②TP / NW: 本番と同じ要求（extras_chain の 1 段目 ＋ sampling・予算 1,536）が 400 にならず思考が返る ③NW: その思考に Wait / Hmm が 0
- notebook: `notebooks/exp149_obj_sft132_{tp,nw}_k1_colab_v109.ipynb`（G4 2 本並列・1 本 ~2h・~15 units ずつ）
- CPU テスト: exp007 **600 passed**（v109 の 5 項: 2 本の差は 3 つのキーだけ・template は 1 行だけ違う・文と語・配線・notebook）・plan_check（CONFIG → DATA → PLAN が CPU で通る・config の差は対照と意図したキーだけ = TP は chat_template / extras_chain / think_prefix(_name)・NW は sampling の bad_words / bad_words_name）
- 集計 [analyze.py](analyze.py)（`--dry` で exp145 の素 / sft138 を腕に見立てて配管を確かめた: C 21.0・39,234 トークン・上限 10 = exp145 と一致・腕の妥当性の検査は両方とも「届いていない」と正しく落ちる）
  - 記述: 対照（sft132）の思考の Wait / Hmm は 0.72 / 1k 字（素は 0.37）= adapter は二度見の語を素の ~2 倍使う
- 実施前レビュー: 対象外（推論の評価の PRESET の追加・学習コードではない）

## 事前登録（2026-10-28・回す前）

**主**（腕ごと・対照 C = exp145 の sft132 × 事実ありの k1）:
- **R_tok** = 1 試行のトークンの平均の比（腕 ÷ C）・キー 46 の対の bootstrap 95%
- **D** = raw（/33）の差（腕 − C）・帰無はタスクごとのラベルの入れ替え（exp145 で sd ~2.1）

| 条件 | 読み | 次の手 |
|---|---|---|
| 腕の妥当性が落ちた（TP: 文が prompt に入っていない / extras が 1 段目でない・NW: 思考に Wait / Hmm が残る） | 操作が届いていない | 判定しない（直して回し直す） |
| R_tok ≤ 0.85 かつ 上限 < 0.95 かつ D ≥ −2 かつ 解析率 ≥ 0.95 | **GO** | 土曜（10-31 09:00 JST）のリセットの後、本番の形（提出 kernel = exp140 の形に template ＋ kwargs / bad_words）で commit（L4・MTP 2・速さ・関門・上限の数・lp_diff）→ Submit |
| R_tok ≤ 0.85 かつ 上限 < 0.95 かつ −4 < D < −2 | 保留 | 同じ腕の k2 を足し、2 本の平均の D で読み直す |
| R_tok ≥ 0.97 または D ≤ −4 | 閉じる（SOFT・h1・sft132・事実あり・k1・G4・MTP なし） | 本番に入れない |
| それ以外 | 間 | 記録だけ |

**効果量のモデル**（線の置き方）:
- AN036 の模擬では、1 試行 −17% で被覆 0.72 → 0.91・δ 0 で +7 点。粗い模型（被覆 ∝ 1 / R_tok・上限 1）では、R_tok 0.85 の損益分岐の D は 21.0 × (0.85 − 1) ≈ **−3.2**（analyze.py が `breakeven_D` として出す）→ GO の線 D ≥ −2 は損益分岐の内側
- 見込み: TI の −23%・exp139 の conv の続き −11k（> 42k の本だけ）。NoWait の R1 系の −27〜51% は、Wait の頻度が 27B（exp139 で 0.38 / 1k 字）と違うので割り引く
- 計器の限界: D は 1 本対 1 本で帰無 sd ~2.1 → −2 未満の当たりの損は検出できない。小さな損は LB（提出）で確かめるしかない

**副（判定にしない）**: 上限に当たった試行の数・キーの当たり・思考の Wait / Hmm の頻度（1,000 字あたり）・TP と NW の差

**この計器に負けうる経路は写るか**:
- 写る: 1 試行の長さ（被覆の源）・当たりの大きな損（−4 以上）・上限に当たる本の数・解析の失敗・操作が届いたか（妥当性）
- **写らない**:
  - ①2 以下の当たりの損（分解能）
  - ②**本番の L4・MTP 2 の速さ**: NW では draft が Wait を出すと検証で弾かれる → 受理長が少し下がりうる。TP は prompt が ~60 トークン伸びるだけ（prefix cache に乗る）→ GO なら commit で受理長と tok/s を見る
  - ③12h の被覆（模擬の写像だけ）
  - ④本番の rescue / fill（強制回答）の経路に文 / 禁止を入れるか（GO なら commit の設計で決める）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab G4 `strat65h1_q27b_sft132_direct_xhigh_t61k_obj_tp_k1_v1` | TP（冒頭の収束の文） | 10-28 完了（33 / 33） |
| Colab G4 `strat65h1_q27b_sft132_direct_xhigh_t61k_obj_nw_k1_v1` | NW（Wait / Hmm の禁止） | 10-28 完了（33 / 33） |

## 結果（2026-10-28・`python3 experiments/exp149/analyze.py` → [runs/analysis.json](runs/analysis.json)）

| 腕 | raw（/33） | キー（/46） | 上限 | 1 試行のトークン | 解析率 | Wait / Hmm（/1k 字） |
|---|---|---|---|---|---|---|
| C（exp145 の sft132） | 21.0 | 29 | 10 | 39,234 | 0.978 | 3,164（0.72） |
| TP（冒頭の収束の文） | **5.2** | 7 | 0 → 正しくは 1（下の注） | 17,782 | 1.0 | 1,453（0.83） |
| NW（Wait / Hmm の禁止） | 22.0 | 29 | 6 | 36,113 | 1.0 | **4**（0.001） |

| 腕 | R_tok [95%] | D（帰無 sd・p） | 上 / 下 | 損益分岐の D | 妥当性 | 判定 |
|---|---|---|---|---|---|---|
| TP | 0.453 [0.289, 0.667] | **−15.8**（3.80・p < 1e-4） | 0 / 19 | −5.88 | 通過（prompt +57 トークン・全試行が extras の 1 段目・cfg の文） | **閉じる（SOFT）** |
| NW | 0.920 [0.782, 1.084] | +1.0（2.34・0.84） | 5 / 5 | −1.67 | **落ちた**（思考に hmm が 4 残る） | 登録上 **invalid**（下を参照） |

preflight: 両腕とも通過（TP: 空の文で prompt 9,480 = 元と同じ・文ありで 9,537 = +57・要求の usage も 9,537 / NW: 要求が 400 にならず・2,048 トークンの思考に Wait / Hmm 0）・LoRA の lp_diff 1,093 / 1,288（adapter は載っている）

### TP: 何が壊れたか（即時監査で限定・訂正した版）

- 当たりを失った 19 タスクのうち、得たタスクは 0
- **上限の数の注（訂正）**: 冒頭の文 57 トークンが思考の予算を食うので、TP の上限は 61,382（= 61,439 − 57）で来る。analyze.py の `CAP = 61439` は直していないので「0」と出た。正しくは 1 回目の try で 1（`3e6067c3`/1）・全部の try で 2。投げ直しのある試行は 2 → 5
- 失った 22 キーは 2 つの層に分かれる:
  - **短い層（< 5k トークン・10 キー）**: 規則を言葉でなぞり、"I will now write the final answer without overthinking it" のように書いて閉じる。座標の言及は 0〜30 個。例 `136b0064`（C は正解・TP は 1,934 トークンで、正解と 32 / 133 セル違う）
  - **長い層（≥ 10k トークン・10 キー）**: 座標を数百個計算したうえで外している（`16de56c4`/0 は 663 個・C は 218 個）。C より長いのに外したキーも 3（`3e6067c3`/1: 69k 対 25k・`cb2d8a2c`/0・`c4d067a0`）
- **機序は交絡していて切れていない**: C と NW の思考は 46 / 46 が "We need solv…" で始まる（素の 27B も 45 / 46）。TP は 0 / 46 で、文体ごと変わっている（"Need" 1,218 → 2・"Let me" 3 → 865）。①文の意味（「省け」）②一人称の散文を冒頭に置いたことでモデルの普段の思考の型から外れたこと、のどちらが当たりを壊したかは区別できない。「without overthinking を省けと読んだ」で説明できるのは短い層の半分だけ
- exp139 / exp143 との比較は**位置の効果として読めない**: 文言が違う（exp139 の conv は "commit to my single best hypothesis, check it once…"）うえに、途中の差し込みも δ40 −0.083 で元が自然に閉じた本を壊していた（冒頭の前提）
- Wait / Hmm の頻度（0.72 → 0.83 / 1k 字）: Wait は 0.58 → 0.53 で下がり、Hmm が 0.10 → 0.19 で上がった。長さが半分以下で文体も変わっているので、この比較からは機序を読まない
- 閉じる範囲（SOFT）: この文（conv_start_v1）・h1・sft132・事実あり・k1・G4・MTP なし。**「冒頭への差し込み」という手全体には広げない**。再開の条件: モデル自身の文体（"We need solve ARC task. Need find rule fitting all train pairs." のような・「省く」を含まない文）で入れる腕を h1 の部分集合で回し、文体と文意を切り分けてから。期限の内には回さない

### NW: 登録上は invalid・実質は「間」

- 事前登録の妥当性は「思考に Wait / Hmm が残る → 判定しない」。残ったのは **小文字の "hmm" が 4 回だけ**（`332f06d7`・`8f3a5a89`・`a395ee82`・`c4d067a0`・"? hmm" の形が 2・"; hmm." と "? hmm)" も）= 対照の 3,164 回から 99.9% 減。bad_words は決まったトークン列だけを禁止するので、別のトークンの切り方で漏れた公算（未確認）
- **規則どおり「判定しない」と記録する**。そのうえで、仮に 4 回を「届いた」と読み替えても、R_tok 0.92 は GO の線 0.85 の外で、D +1.0 は帰無の中 → 事前登録の「間 → 記録だけ」にしかならない。直して回し直しても判定は変わらない見込みなので、回し直さない
- 何が起きたか（副・判定にしない）: 1,000 字あたりの頻度は Actually 0.27 → 0.31・But 0.66 → 0.60・Let's 1.43 → 1.46・Alternatively 0.005 → 0.012 = **Wait が消えただけで、ほかの語にはほとんど置き換わっていない**（ただし妥当性の正規表現が拾わない "Hm" は 7 → 39・"But wait" は 125 → 0）。思考の文字数は 4,396k → 3,944k（−10%）・上限は 10 → 6
  - preflight の 1 本の思考の書き出しが電報体（"We need solve ARC-like. Need infer transformation..."）だったが、"Need" で始まる文は対照にもある（0.20 → 0.24 / 1k 字）= 文体が変わったとは言えない
- 当たり: 上 5 / 下 5（得た: 2c181942・3a25b0d8・53fb4810・78332cb0・edb79dae / 失った: 16de56c4・3e6067c3・581f7754・62593bfd・8f3a5a89）= 入れ替わりで、差は帰無の中
- 損益分岐（粗い模型）: R_tok 0.92 なら D −1.67 まで損をしない → 観測の D +1.0 は分岐の内側。ただし R_tok の 95% は 1.08 までかかり、本番の MTP の下では draft の Wait が検証で弾かれる分の受理長の低下が写っていない → **本番に入れる根拠にはならない**（事前登録どおり）

### 判定と次の手

- **TP: 閉じる（SOFT・範囲は上のとおり）**。本番に入れない
- **NW: 登録上 invalid（判定しない）・読み替えても間 → 本番に入れない**。回し直さない
- 2 軸のうち「1 本を短く」は、測った 1 つの文と 1 つの禁止語の組では当たりが出なかった（TP は文体と文意の交絡が切れていないので、冒頭への差し込みの手全体には広げない）。期限の内に残る線: exp148（1 歩を速く）

## 即時監査（agent・2026-10-28）

| 指摘 | 処置 |
|---|---|
| TP の上限 10 → 0 は計器のずれ（文 57 トークンが予算を食い、上限は 61,382・CAP は 61,439 のまま）。正しくは 1 回目 1 / 全部 2 | **受け入れ** → 表と本文を訂正。判定（D −15.8）は変わらない |
| 「セルを計算せずに書く」「冒頭は探索と盤の計算の両方を削る」は失った 22 キーの短い層（10）にしか当たらない。長い層 10 は座標を数百個計算して外す | **受け入れ** → 2 層に分けて書き直し |
| 文の意味と文体の変化（"We need solv…" で始まる率 46/46 → 0/46）が交絡 | **受け入れ** → 機序は「切れていない」と格下げ・再開の条件をモデル自身の文体の中立文の腕に変更（**保留** → ideas へ） |
| 「途中の差し込みでは同じ文が壊さなかった」は文言の違いと δ40 −0.083 の 2 点で誤り | **受け入れ** → 削除し、位置の効果として読めないと書いた |
| dbff022c は C も外したタスクで、「入力をほぼ写した」も誤り（入力と 32 セル違う） | **受け入れ** → 例を `136b0064`（C は正解）に差し替え |
| Wait / Hmm の頻度の比較は語ごとに逆向きで、長さ・文体と交絡 | **受け入れ** → 機序を読まないと注記 |
| NW の hmm の文脈の形・"Hm" 7 → 39 の逃げ道 | **受け入れ** → 本文に注記（判定は変わらない） |
| 「本番に移せる安い手は当たりが出なかった」は 1 つの文と 1 つの禁止語の組だけ | **受け入れ** → 範囲を限定 |

