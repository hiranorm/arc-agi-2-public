# exp101 — MTP の受理率を生成なし（teacher forcing）で計算する計器: stock の MTP × exp099 の思考 46 本（Colab・VRAM ≥ 80 GB）【10-21 実装・CPU テスト 14 passed・事前登録 → 実施前レビュー「修正後に投入」（🔴 1 = 一様平均は vLLM の受理率と別の量 → ラウンドの再生に）→ 直して再レビュー「投入可」（🟡 3 を直した）→ 実行はユーザー → **10-21 3 回目で完走: 関門は通過（3 量とも差 ≤ 0.0004）・greedy の段 1 の残り 0.050（HARD・段 1・一様平均）・段 1 では stock の probabilistic（0.873）が greedy の上限（0.861）を超える（受理長では同程度 = 即時監査で限定）・exp100 の検算は ±0.03 の中（粗い失敗だけを弾く）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp099](../exp099/README.md)（G4 の生成で stock の MTP 2 の受理長 2.364・位置 0.769 / 0.595）・[exp100](../exp100/README.md)（draft を分布から引く・実行中）
> 既存記録の grep（`grep -rn "teacher forcing\|受理率を生成なし\|mtp_tf" wiki/ experiments/*/README.md`）: なし

## 背景と目的

- 学習した MTP を評価するたびに G4 で生成の run（~10 units）を回すのは重い。また、学習の前に「どこまで伸びる余地があるか（天井）」を知りたい（着手前に天井 × 転移率）
- vLLM 0.30 の MTP 2 は **greedy の draft**（argmax）→ 段 1 の受理率 = 本番の分布 p'（温度 1 → top_k 20 → top_p 0.95）で draft の argmax が持つ確率 → **上限 E[max p']** は target の分布だけで決まる。学習で greedy を伸ばせるのは「greedy1 と ceil1 の差」の中だけ
- 既存の思考（本番の分布で引かれたトークン列）に target と MTP を teacher forcing で流せば、受理を生成なしで計算できる。段 2 は「段 1 が採られた状態」の標本（argmax q1 = 実際の次のトークンの位置 = p' から引かれた中で draft と一致した所）で条件付きに数える

## 設計（[mtp_tf.py](mtp_tf.py)・[build_nb.py](build_nb.py) → `notebooks/exp101_tf_acc_stock.ipynb`）

- target: HF transformers 5.20.2 の `Qwen3_5ForConditionalGeneration`（Kaggle の FP8 の checkpoint をそのまま・sdpa・GDN は flash-linear-attention）→ 最終の正規化の後の隠れ状態 h（vLLM が MTP に渡すものと同じ）
- MTP: `mtp.safetensors` の FP8 のブロック量子化を bf16 に戻し、vLLM の `Qwen3_5MTP` と同じ計算を自前で組む（fc([norm_e(embed(x_{i+1})), norm_h(h_i)]) → full attention の 1 層（出力ゲート・q / k の norm・部分 rotary 0.25）→ norm → target の lm_head）。embed / lm_head は target と共有（vLLM と同じ）
- 段 2 は vLLM と同じ形（attention の鍵 = 先の位置の段 1 の KV ＋ 自分の段 2 の KV）を厳密に計算（`exact_pass2`）
- データ: exp099 の思考 46 本 ＋ 投げ直す前の試行 4 本（`earlier`・vLLM の受理の数に入っている）＝ 50 系列・系列の長さの合計 315 万（評価した位置 264 万・本番のプロンプト・stock の MTP 2 で生成）。**組み直したプロンプトの長さは記録の prompt_tokens と 46 / 46 一致**・生成の組み直しは記録と 3 トークン以内（0〜3・即時監査で訂正）。系列 18,716〜79,147 トークン（46 本の合計 286 万・50 本で 315 万）
- **関門に使う量 = ラウンドの再生**（実施前レビュー 🔴）: vLLM の受理率は draft 1 回ごと（ラウンドの開始位置だけ）の平均で、難しい区間ほど開始位置が密 → 全位置の一様平均は高く出る（玩具で 0.05〜0.08）。greedy の draft では「受理 ⇔ 実際に出たトークン = draft」が厳密に成り立つので、hit1[i] = (argmax q1_i = x_{i+2})・hit2[i] = (argmax q2 = x_{i+3}) を残し、i = P − 1 から k1 = hit1・k2 = k1 and hit2・i += 1 + k1 + k2 で再生して round_pos1 / round_pos2 / round_acceptance_length を出す（hit は本ごとに npz）
- 参考の指標（全位置の一様平均・x_{i+1} が生成されたトークンの位置だけ）: ceil1 = E[max p']・greedy1 = E[p'(argmax q1)]・prob1_t = E[Σ min(p', softmax q1)]（draft を温度だけで引く）・prob1_p = E[Σ min(p', proc q1)]（draft にも top_k / top_p）・greedy2_cond・ceil2_cond → 位置 2 ≈ greedy1 × greedy2_cond・受理長 ≈ 1 + greedy1 + greedy1 × greedy2_cond
- CPU テスト [test_mtp_tf.py](test_mtp_tf.py)（10 → 14 → **18 passed**）: top_k → top_p が vLLM の集合と同じ・greedy / prob の定義・dequant のブロック・pass1 の attention が素朴な causal と一致・exact_pass2 が素朴な実装と一致（段 2 だけの causal とは違う）・プロンプトと生成の長さ
- 費用: G4 で ~1h（286 万トークンの target の forward ＋ MTP 2 段）・~9 units の見込み（H100 なら短い）

## 事前登録（2026-10-21・回す前）

1. **実装の検証（関門）**: **ラウンドの再生**の値（全 50 系列）が exp099 の生成の実測に合う —— round_pos1 が 0.769 の **±0.02**・round_pos2 が 0.595 の **±0.03**・受理長が 2.364 の **±0.05**。差の経路（vLLM は MTP が FP8 の W8A8 = 活性化も動的に FP8・KV も FP8・target の FP8 の数値の経路が HF と違う・組み直しのトークン）は記述。外れたら、この計器で学習の評価をしない（実装か前提を直す）。target の自己診断（p'(実際のトークン) = 0 の割合 < 0.01）が崩れたら 1 本目で止まる
2. **天井（学習の価値）**: ceil1 − greedy1 = greedy の段 1 で学習が取りうる上限。**< 0.03 なら greedy のままの学習は天井 ~0**（段 2 の ceil2_cond − greedy2_cond も同じく読む）→ 学習するなら probabilistic と組む前提に
3. **exp100 の検算（分布の同一性の傍証・exp100 の保留）**: prob1_t / prob1_p（一様平均）を exp100 の生成の実測の位置 1 = 0.845 と並べる。greedy の一様平均とラウンドの差（greedy1 − round_pos1）を同じ向きの補正として引いた値が 0.845 の ±0.03 に入れば「vLLM の probabilistic は理論どおりの q で棄却判定している」の傍証（どちらの形 = draft に top_k / top_p を当てるか、も分かる）。大きく外れたら本番に入れる前に短い生成の χ² を置く
- **学習の評価に使うときの注意**（実施前レビュー 🟡）: 学習データに exp099 の思考を入れると、この 50 系列での評価は in-sample になる → 学習は training のタスクの思考（exp032 / exp035）だけで、評価は exp099（eval の rand30）で分ける
- **この計器に負けうる経路は写るか**: 写る（学習した重みで greedy1 / prob1 が下がれば見える）。写らないのは 1 歩の重さ（G4 / L4 の速さ）と、学習した draft の下での思考の分布の変化（teacher forcing は stock の下で引いた列）→ 生成の計器（exp099 の preset）で最後に確かめる

## 実施前レビュー

`pre-run-reviewer`（10-21・1 回目）: 判定「修正後に投入」・🔴 1 / 🟡 4 / 🟢 4。自前の MTP の層は HF の `Qwen3_5DecoderLayer` ＋ rotary ＋ norm と乱数の重みで max|diff| 1.5e-6 で一致（レビューが確認）・vLLM の段 2 の鍵・cat の順・受け渡す hidden も一致。🔴 = 一様平均と vLLM のラウンドの受理率は別の量 → ラウンドの再生に替えた（関門をこれで判定）。🟡 = 投げ直す前の 4 本を足した・target の自己診断（1 本目で止める）・再開・学習と評価の分け方を明記。🟢 = use_cache=False・プロンプトの長さの assert・skip の件数・差の経路に W8A8。→ **再レビュー**（10-21・2 回目）: 判定「投入可」。ラウンドの再生と hit の位置合わせを、vLLM 式の MTP 2 の模擬（300 本）で照合 → 段 1 / 段 2 の受理が**模擬と完全に一致**（ラウンド数の差は終わりの境界の分だけ）。🟡 3 を直した: skip した本も毎回ファイルに書き `gate_valid`（skip 0 かつ 50 本）を残す・JSON は tmp → 置き換え（途中で切れても再開できる）・run.log は追記。🟢: 再開は run / limit / max_len の一致も要求・skip の行に試行の番号・npz に長さ・n1 の 0 割り・行に組み直した生成の長さ

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab `exp101_tf_acc_stock.ipynb` → `runs/tf_acc_stock_on_exp099/tf_acc.json` | stock の MTP × exp099 の 50 系列 | 1 回目: target の 1 本目の forward で止まった（下）→ 2 回目: 集計の鍵の名前の誤り（`KeyError: 'prob_t1'`・直して偽の target の通しのテストを足した・18 passed）→ **3 回目: 10-21 完走**（50 / 50・skip 0・`gate_valid` true・1 本 9〜81 s（典型 25〜30 s）= 全体 ~25 分 ＋ 読み込み 143 s・GPU 29.1 GiB） |

### 1 回目の失敗（10-21・Colab）と処置

- 止まった所: `finegrained-fp8 kernel unavailable: kernels is either not installed`（HF の FP8 の kernel は `kernels` パッケージ 0.17.2 以上 0.18 未満が要る）→ pip に `kernels==0.17.2` を足した
- **もっと危ない兆候（読み込みの報告）**: `model.language_model.layers.{0...63}.mlp.gate_proj.weight_scale_inv | UNEXPECTED`。原因: checkpoint の `quantization_config.modules_to_not_convert` に MoE の gate（`layers.N.mlp.gate`・`layers.N.mlp.shared_expert_gate`・dense の 27B には無い層）があり、HF 5.20.2 の `should_convert_module` は `re.match` の前方一致で比べる → `layers.N.mlp.gate` が `layers.N.mlp.gate_proj` に当たり、**64 層すべての gate_proj が量子化なしの nn.Linear になって FP8 の重みが scale なしで読まれていた**（kernels が入っていれば止まらずに壊れた target で走り、自己診断で 1 本目に止まるまで GPU を払っていた）
- 処置: 読み込みの前に config の一覧から `*.mlp.gate` / `*.mlp.shared_expert_gate` を外す（`clean_not_convert`）・読み込みの後に重い線形層（attention / GDN の射影・MLP）に素の nn.Linear が残っていないかを assert（`check_fp8_linears`）。CPU テスト 7: 実際の config と HF の関数で「元の一覧では gate_proj 64 層が FP8 にならない（再現）・外すと 0・lm_head / in_proj_a などは量子化しないまま」（14 passed）
- vLLM（本番）は同じ一覧で gate_proj を正しく FP8 にしている（本番の LB と受理率が正常 = 照合の仕方が違う）→ この罠は HF で読むときだけ

## 結果（10-21・3 回目・一次: `runs/tf_acc_stock_on_exp099/tf_acc.json`（summary・rows）・`run.log`・`tf_acc_hits/*.npz`）

**1. 関門（実装の検証）: 通過**

| 量 | 計器（ラウンドの再生・50 系列） | exp099 の生成の実測 | 差 | 許容 |
|---|---|---|---|---|
| round_pos1 | 0.7693 | 0.769 | +0.0003 | ±0.02 |
| round_pos2 | 0.5947 | 0.595 | −0.0003 | ±0.03 |
| 受理長 | 2.3641 | 2.364 | +0.0001 | ±0.05 |

- 自己診断: p'(実際のトークン) = 0 の割合 0.0014（< 0.01）・平均 log p' −0.393・重い線形層は全部 FP8Linear・プロンプトの長さ 50 / 50 一致・skip 0
- **何を検証したか**: greedy の draft では「受理 ⇔ 実際に出たトークン = argmax q」なので、再生が合うのは**自前の MTP の argmax が vLLM の MTP（FP8 の W8A8）の argmax と（ほぼ）全位置で一致している**こと。数値の経路の違いは argmax をほとんど動かさないので、ここまでの一致は予想の範囲（実装が違えば大きく外れる = 同義反復ではない）
- 一致は 3 量の 4 桁だけでなく、**ラウンドの数（1,118,105 対 vLLM の draft 数 ÷ 2 = 1,118,458・−0.03%）と受理トークン（1,525,163 対 1,525,486）まで**（即時監査・同じ実現の上の対の比較 → ±0.02 の許容は過大だった）
- p' の一部の検証（即時監査）: 全位置の hit1 の率 0.81074 対 E[p'(argmax q1)] = 0.81064 → HF の p' は vLLM が実際に引いた頻度に argmax の点で較正が合う
- **検証していないこと**: p' の形全体（top 20 の裾 = ceil1・prob1 が使う）と q の分布の形（softmax の値 = prob1 が使う）。関門は q の argmax だけを見ている

**2. 天井（学習の価値）**

| 量（全位置の一様平均） | 値 |
|---|---|
| ceil1 = E[max p'] | 0.861 |
| greedy1 = E[p'(argmax q1)] | 0.811 |
| **ceil1 − greedy1** | **0.050**（系列ごと 0.023〜0.066・中央値 0.050） |
| ceil2_cond − greedy2_cond | 0.883 − 0.804 = 0.080 |
| prob1_t = E[Σ min(p', softmax q1)] | 0.868 |
| prob1_p = E[Σ min(p', proc q1)]（draft にも top_k / top_p） | 0.873 |

- 事前登録 2: 0.050 ≥ 0.03 → greedy の学習の天井は ~0 ではない（段 1 で一様平均 +0.05 まで）。**ラベル: 段 1・一様平均の 0.050 は HARD**（決定的な draft の受理 = p'(d) ≤ max p' の構造上の上限・この p'（温度 1・top_k 20・top_p 0.95）とこの母集団で）。**段 2 の 0.080 は SOFT**（stock の hit1 の位置で条件付け → 学習で hit1 の集合が変わると条件も動く）。ラウンドの数え方での天井は未測定
- **段 1 では**: stock の MTP のままの probabilistic（0.868 / 0.873）が、greedy で学習が届きうる上限（0.861）を超える（系列ごとに prob1_p > ceil1 が 50 / 50）。**ただし受理長では同程度**（即時監査の粗い見積もり: greedy の天井 1 + 0.861 + 0.861 × 0.883 ≈ 2.62 − 一様とラウンドの差 0.098 ≈ 2.52 対 exp100 の実測 2.528・段 2 は greedy の天井 0.883 が probabilistic の実測の条件付き 0.683 / 0.845 = 0.808 を上回る）
- probabilistic の段 1 の残りは 0.127〜0.132（q = p' の到達できない上限まで）・greedy の 0.05 も argmax が全位置で合う緩い上限 → **どちらも転移率が未測定なので、大きさの比較は学習の価値を決めない**
- 学習の目的: 標準の MTP の学習（実際のトークンへの CE = 期待値で p' への forward KL）は argmax と Σ min の両方を動かす → 本番が probabilistic でも greedy でも効く。言えるのは「argmax だけを合わせる硬い目的は probabilistic の Σ min と揃わない」まで（初稿の「greedy の学習は効く経路が無い」は撤回）。**再開条件**: exp103 が LB で落ちて本番が greedy に戻ったら、greedy の 0.05 が主の天井に戻る
- 段 2 の probabilistic の受理（prob2_cond）は計器に無い → 学習した重みを probabilistic で評価するには足す（段 2 を「段 1 が採られた状態」で数えるには、probabilistic での段 1 の受理の重み付けが要る = 設計を先に）

**3. exp100 の検算（分布の同一性の傍証）**

- greedy の一様平均とラウンドの差 = 0.811 − 0.769 = 0.041（系列ごと 0.032〜0.051）
- 補正した prob1_t = 0.826・prob1_p = 0.831 → exp100 の実測の位置 1 = 0.845 との差 −0.019 / −0.014 → **事前登録の ±0.03 の中 = 傍証は通る**。ただしこの窓で弾けるのは「probabilistic が効いていない（≈ 0.769）」のような粗い失敗だけ → 言えるのは「大きく外れた q ではない」まで（「理論どおりの q で棄却判定」は言い過ぎ・即時監査）
- 補正の向き（未測定の仮説）: probabilistic は棄却が少ない → ラウンドの開始が難しい区間に偏る度合いが小さい → 本当の補正は 0.041 より小さいかもしれない。測るには位置ごとの prob1 を保存して Bernoulli でラウンドを再生する（再実行 ~25 分・ideas）
- どちらの形（draft に top_k / top_p を当てるか）は 0.005 の差で、補正の不確かさ（~0.01〜0.02）より小さい → **見分けられない**
- 限界: 系列が違う（exp100 の生成 k7 と exp099 の思考 k6・同じ rand30）・傍証であって出力の分布の検定ではない（見送った選択肢 2026-10-21 の (b)）

### 読み

- 計器は使える（MTP の実装は vLLM と argmax で一致・1 本 ~30 s で 50 系列 ~25 分）。学習した MTP の評価は、生成の run（~10 units）の前にこれで回せる
- MTP の頭の学習: 目的は CE（forward KL）で greedy / probabilistic の両方に効く形にし、評価は本番の draft の方式（exp103 が残れば probabilistic）で読む。probabilistic で評価するには段 2 の probabilistic の受理（prob2_cond）と位置ごとの prob1 の保存を計器に足す
- exp103 の提出（検算を前に置かない判断）に対して、この傍証は反対の向きの証拠を出していない（ただし弱い: 受理率が合うことは残差 (p' − q)+ の実装の正しさを意味しない・exp100 の正解率の懸念には何も言わない）

## 即時監査（agent・2026-10-21）

| 指摘 | 処置 |
|---|---|
| 関門はノートより強い: ラウンド数 −0.03%・受理トークン −323 まで一致・npz の再生は rows と 50 / 50 完全一致 | 受け入れ → 本文に足した |
| p' は argmax の点で較正が合う（hit1 の率 0.81074 対 greedy1 0.81064）・ただし p' の裾と q の分布の形は未検証 | 受け入れ → 本文に足した |
| 天井に HARD / SOFT が無い（段 1・一様平均は HARD・段 2 は SOFT） | 受け入れ → ラベルを付けた |
| 「probabilistic が greedy の天井を超える」は段 1 だけ・受理長では同程度（≈ 2.52 対 2.528） | 受け入れ → 限定 |
| 0.13 と 0.05 はどちらも転移率が未測定の緩い上限 → 大きさの比較は学習の価値を決めない | 受け入れ → 本文を直した |
| 「greedy の学習は効く経路が無い」は言い過ぎ（CE は両方に効く）・exp103 が落ちたときの再開条件が無い | 受け入れ → 撤回・再開条件を足した |
| exp100 の検算は粗い失敗だけを弾く・補正の向きの説明は未測定 | 受け入れ → 限定・追試（位置ごとの prob1 の保存 ＋ Bernoulli の再生）は ideas へ |
| トークン数（286 万は 46 本の合計）・組み直しの差（0〜3）・1 本の時間（9〜81 s）・CPU テストの件数 | 受け入れ → 訂正 |
| 学習した重み（FP8 に量子化し直す）で自前の層と vLLM の一致は未確認 | 保留 → 学習した重みの初回で G4 の生成 1 本と並べる（学習の EN の事前登録に入れる） |
