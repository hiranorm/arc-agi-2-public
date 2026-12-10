# exp107 — EAGLE-4 の drafter（Qwen3.8-27B 向け）の chain の受理を ARC の思考で生成なしに: exp099 の 50 本・stock の MTP 2 の対照つき（Colab・VRAM ≥ 80 GB・~1h）【10-21 実装・事前登録 → 実施前レビュー「投入可」（🟡 2・🟢 5 を全部直した）・CPU テスト 15 passed → **10-21 完走（G4）: 計器の関門 3 つ通過・EAGLE-4 の K 2 の受理長 2.402 対 MTP 2 2.519（−0.117・50 本すべてで負）・K 3 2.810 = 1.116 × MTP 2（線 1.225 の下）→ 打ち切り（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [eagle4-2026-10](../../wiki/research/external/eagle4-2026-10.md)（調査・最初の一手）・[exp104](../exp104/README.md)（probabilistic のラウンドの期待値の計器・vLLM に 1e-4 で一致・stock の MTP 2 の exp099 の受理長 2.5185）・[exp060](../exp060/README.md)（DFlash2 は L4・同時 21 で MTP 2 の 0.92 倍）・[exp036](../exp036/README.md)（MTP 3 は受理長 ×1.15 で速さ 0.94 倍）・[exp105](../exp105/README.md)（MTP の頭の自己蒸留・同じ速さの軸）
> 既存記録の grep（`grep -rln -i "eagle4\|eagle-4\|eagle4_tf" wiki/ experiments/*/README.md`）: 研究ノート eagle4-2026-10・ideas の 10-21 の項（この実験の元）だけ

## 目的

EAGLE-4 は B300 で MTP の 1.11〜1.65 倍（T 1・同時 512〜1）と報告されているが、ARC の思考（盤の数字の列・プロンプト ~2 万 ＋ 思考 ~6 万）・FP8 の target での受理は誰も測っていない。**L4 に持ち込む工事（vLLM の fork の wheel・chain ＋ FP8 KV・校正）の前に、受理だけで勝ち目があるかを生成なしで決める。**

## 設計（[eagle4_tf.py](eagle4_tf.py)・[build_nb.py](build_nb.py) → `notebooks/exp107_eagle4_tf.ipynb`）

- target の読み込み・系列の組み直し・p' = proc（温度 1 → top_k 20 → top_p 0.95）・ラウンドの期待値の考え方は exp101 / exp104 のまま（mtp_tf.py・mtp_tf2.py を import）
- **drafter を自前で組む**（EAGLE-4 の repo の sglang / vLLM の adapter を読んで書いた・コードは写していない。repo は source-available）: target の層 3 / 31 / 59 の**出力**（checkpoint の `eagle_aux_hidden_state_layer_ids` は sglang の流儀で層の出力 = vLLM の adapter は +1 して層の入力を取る）を forward hook で取る → 3 つを別々に RMSNorm → fc（3H → H）。層 0 = cat(norm(embed), norm(hidden)) → q / k / v（40 / 40 head・hd 128・RoPE θ 1e7）→ sliding window 4,096 → o_proj ＋ 残差 → norm → SiLU MLP ＋ 残差 → norm = 出力（norm_output = 次の段の hidden）。**埋め込みは target の**（vLLM / sglang は共有）・lm_head は drafter 自前。RMSNorm は Llama の形（x · w）
- **候補 head**: 低ランク（rank 128）で全語彙を採点 → 上位 128 → 候補だけ本物の lm_head で採点 → q は候補の上の softmax（vLLM の compute_logits = 候補の外が −inf）。greedy の draft は候補の上の argmax
- chain（段 1〜5）を teacher forcing: 根 i の段 d は位置 i + d − 1・入力 (x_{i+d}, 段 d − 1 の出力)・鍵 = 段 1 の KV の窓 [i − 4,095, i] ＋ 自分の chain の段 2..d → q_d は x_{i+d+1}。w_d = min(1, q_d(x) / p'(x))（probabilistic）・hit_d = 1{argmax = x}（greedy）。**chain の長さ K = 1..5 ごとにラウンドの期待値**（exp104 の DP を K 段に）
- **対照**: 同じ target の前向きの h で stock の MTP 2（exp104 の evaluate2 をそのまま）→ 同じ列・同じ回で EAGLE-4 と並べる
- 診断: ①最初の 2 本で「層の入力を取った」変種の段 1（配線の取り違えなら主より高い）②checkpoint の embed_tokens と target の埋め込みの一致 ③norm の重みの平均（Llama の形なら ~1）④段 1 で候補 head を通さない全語彙の q の Σmin と、全語彙の argmax が候補に入る率（候補の制約の損・論文は 98.2%）
- データ: exp099 の 50 本（exp104 の stock の基準と同じ・最長 ~8 万）。drafter は HF `EAGLE-Corp/Qwen3.8-27B-EAGLE4` の版 `f58a598`（10-19 更新・BF16 3.09B）を固定
- CPU テスト [test_eagle4_tf.py](test_eagle4_tf.py)（15 passed）: round_expect_k は K = 2 で exp104 と同じ・0 / 1 で greedy の再生（K = 3）と同じ・**本物の投機の標本化（chain K = 3・draft を q から・棄却は (p − q)+）の玩具で出た列からの期待値が実際の受理に合う（0.8065 / 0.6464 / 0.5178 対 0.8095 / 0.6495 / 0.5206）・別の q では外れる**・attend が根ごとの素朴な attention（窓・chain の鍵）と一致・**chain の段 1〜3 の w と hit が根ごとに段を回す素朴な drafter と全部一致**・候補 head（C = V で全語彙と同じ・候補の logits = 本物の lm_head）・MTP の対照が exp104 の evaluate2 を素で回した値と同じ・玩具の target（tuple を返す層・hook）で端から端まで
- 費用: G4 / H100 で読み込み ~10 分（27B ~3 分 ＋ drafter 6.2 GB）＋ 50 本 ~45 分 ≈ **~1h**

## 事前登録（2026-10-21・回す前）

1. **計器の正しさ（読む前の関門）**
   - 同じ回の MTP 2 の対照: prob_round の受理長（形 t）が exp104 の **2.5185 ± 0.002**・pos 0.8414 / 0.6771 ± 0.002（hook を足しても target が変わらない・同じ列）
   - 配線: 最初の 2 本で段 1 の greedy の受理が「層の出力」（主）＞「層の入力」（診断）・段 1 の prob の受理長 > 1.3（下回れば 1 本目で止まる assert）
   - 候補 head: 全語彙の argmax が候補に入る率 ≥ 0.95（論文 98.2%・下回れば候補 head の読み込みか向きを疑う）
2. **主（L4 に持ち込む工事に進むか）**: 同じ回の MTP 2（probabilistic・形 t）の受理長 AL_mtp と比べて
   - **GO（エンジンの可否 = chain ＋ FP8 KV・sm_89・offline の校正を CPU で読む → L4 のベンチ）**: **AL_e4(K = 2) − AL_mtp ≥ +0.10**、または **AL_e4(K = 3) ≥ 1.225 × AL_mtp**（≈ 3.09）
   - それ以外 → **打ち切り**（SOFT・この checkpoint を ARC の思考にそのまま使う形に限る）。再開条件: drafter を ARC の思考で学習し直す（exp105 の自己蒸留の結果で判断）・L4 の負荷の領域が変わる（同時を下げる構成）
   - 1.225 の根拠: exp036 で MTP 3 は MTP 2 の受理長 ×1.152 で速さ 0.94 倍 → L4・同時 21 で段を 1 つ足す 1 歩の重さ ≈ ×1.225（検証のトークンと GDN の段ごとの状態）。EAGLE-4 の draft の 1 段は MTP より軽い（層 0.44B ＋ 低ランクの head vs MTP 0.37B ＋ 全語彙の lm_head 1.27B）ので、この線は EAGLE-4 に厳しめ（draft の費用の差は模型に入れていない）。+0.10 は K = 2 で 1 歩の重さが同じなら速さ ×1.04（exp102 の +3.6% が 12h の模擬 +1.04 と同じ桁）
3. 副: greedy の draft の受理長（exp103 が LB で落ちて greedy に戻る場合）・段ごとの一様の受理（Σmin / greedy）・K = 4 / 5・候補の制約の損（全語彙の Σmin − 候補の Σmin）
- **この計器に負けうる経路は写るか**: 写る —— ARC の思考・長い文脈・FP8 の target の隠れ状態で drafter の受理が落ちる経路・候補 head の取りこぼし・段が深くなるほどの劣化。**写らない**: L4 の 1 歩の重さ（検証の幅・GDN の状態・draft の費用）・KV の容量（drafter の常駐 ~1.5 GB / GPU・vLLM の木は BF16 KV）・エンジンの可否・出力の分布の同一性・ハーネスの可変の深さ（T > 0 では前のラウンドで決める → 固定 K の値で代える）

## 実施前レビュー

`pre-run-reviewer`（10-21）: 判定「投入可」・🔴 0 / 🟡 2 / 🟢 5。構造は vLLM 本家の `llama_eagle3.py`・EAGLE-4 の vLLM / sglang の adapter・HF の config（f58a598 = main）・safetensors のヘッダと一致（fc_norm を chunk ごと・残差は正規化前の hidden・norm_output・窓 = 問いで終わる W 個・aux は層の出力・埋め込みは target・低ランクの採点の順と dtype）。全部直した: 🟡1 候補の logits を bf16 の bmm で出していた → vLLM の adapter は fp32 の logits → **fp32 に**（bf16 の丸めは min(1, q/p) の凹で w を下げ、EAGLE-4 だけを不利に測る・高エントロピーの位置で E[w] 0.97〜0.99）・🟡2 行ごとの GPU のピークを記録（`peak_gib`・H100 80 GB で最長 79k が OOM すると gate_valid が落ちる → **G4 を優先**）。🟢 1 本目の配線の assert を skip でない行で数える・再開時に code_sha1 も照合・**decision.go を計器の関門（MTP の再現 ±0.002・候補の再現率 ≥ 0.95・配線 out > in）との AND に**・読めた本数を assert（50）・embed の比較を行ごとに。直した後のテストで JSON に numpy の bool が混ざる不具合を拾って直した（tf.json に書いて読み戻すテストを足した）。code_sha1 `c9eead53c438`

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab `exp107_eagle4_tf.ipynb` → `runs/e4_on_exp099/` | EAGLE-4（段 1〜5）＋ stock の MTP 2 × exp099 の 50 本 | **10-21 完了**（G4・読み込み 241 s / 32.5 GiB・本体 32 分・skip 0・ピーク 62.3 GiB・code_sha1 `c9eead53c438`） |

## 結果（10-21・`runs/e4_on_exp099/tf.json` の summary）

### 計器の関門: 3 つとも通過

- 同じ回の MTP 2: prob の受理長 **2.5185**・pos 0.8414 / 0.6771 = exp104 と**全桁で一致**（hook を足しても target は変わらない・同じ列）
- 配線: 段 1 の greedy（最初の 2 本）「層の出力」0.773 ＞「層の入力」0.755（差は小さい = 隣の層の残差の流れは似ているので強い診断ではない。向きは repo の流儀と合う）・1 本目の K 1 の受理長 1.806 > 1.3
- 候補 head: 全語彙の argmax が候補に入る率 **0.9994**（論文 98.2%）・全語彙の q の Σmin 0.8274 対 候補の Σmin 0.8296（候補の制約の損は無い）
- ほか: drafter の checkpoint の embed_tokens は target の埋め込みと**完全に一致**（max_abs 0）・norm の重みの平均 0.64〜1.22（Llama の形 = ~1 の桁）

### 主: chain の受理（exp099 の 50 本・probabilistic = 形 t / greedy）

| chain の長さ K | EAGLE-4 prob の受理長 | 段ごとの受理率（ラウンド） | EAGLE-4 greedy | MTP 2（同じ回） |
|---|---|---|---|---|
| 1 | 1.811 | 0.811 | 1.760 | — |
| **2** | **2.402** | 0.793 / 0.608 | 2.289 | **2.519**（0.841 / 0.677）・greedy 2.364 |
| **3** | **2.810** | 0.778 / 0.586 / 0.446 | 2.642 | — |
| 4 | 3.090 | … / 0.328 | 2.880 | — |
| 5 | 3.283 | 0.758 / 0.555 / 0.412 / 0.313 / 0.246 | 3.042 | — |

- **K 2 − MTP 2 = −0.117**（系列ごとに −0.141〜−0.081・**50 本すべてで負**）・K 3 ÷ MTP 2 = **1.116**（線 1.225 の下）
- 段ごとの条件付きの受理（K 2）: 段 1 0.793 対 MTP 0.841・段 2 | 段 1 0.767 対 0.805 → **どの段でも MTP より低い**。K 5 の条件付き 0.758 / 0.732 / 0.743 / 0.758 / 0.786 は深い段で下がらないが、条件付きは生き残った（易しい）根に偏るので上がりやすい量で、無条件の Σmin は 0.830 → 0.675 と単調に落ちる（「自己回帰の利点」とは読まない・即時監査）
- タスク単位の bootstrap（2,000 回）: K 2 − MTP 2 の 95% 区間 [−0.121, −0.112]・K 3 ÷ MTP 2 [1.108, 1.124]（即時監査）。段 1 の w の差は思考の先頭 0〜2k で既に −0.032・32〜48k で −0.041 → 長い文脈は主因ではない
- 一様の Σmin（段 1〜5）0.830 / 0.758 / 0.716 / 0.691 / 0.675（MTP の段 1 0.868）
- greedy の draft でも K 2 は 2.289 対 MTP 2.364（−0.075）

## 判定（事前登録どおり）

- **計器の関門は通過 → 主を読む。GO の条件（K 2 − MTP ≥ +0.10 か K 3 ≥ 1.225 × MTP）は両方外れ → 打ち切り（SOFT）**。適用範囲: この checkpoint（f58a598）・ARC の直答の思考（exp099 の 50 本・本番のプロンプト）・FP8 の target・温度 1 / top_k 20 / top_p 0.95・chain（木は測っていない）
- 読み: この run の条件（ARC の思考・FP8 の target・温度 1）では、EAGLE-4 の 1 層は同梱の MTP より**段 1 から受理が低い**（0.79 対 0.84）。**原因（ARC のドメイン・FP8 の target の隠れ状態・この drafter の温度 1 での一般的な性質）は分けていない**（即時監査）。論文の同時 1 の利得の出どころ（木か低ランクの head か）は論文に ablation が無く推測。**本番の形が chain であることは repo のコードに根拠がある**: `eagle_harness/vllm/speculator.py` の docstring「logits processing reads each row's prefix (penalties, bad words, a thinking budget) is verified as chains instead」→ 本番は思考の予算を付けるので木は使われない
- **段を足す重さの線の訂正（即時監査）**: 事前登録の 1.225 は exp036 の第 1 段（MTP 3・同時 24）と第 2 段（MTP 2・同時 21）を混ぜた比（別 base の点を 1 本の比にした）。**同じ kernel・同時 21 の exp060（DFlash2 の k 3 対 MTP 2: 受理長 ×1.16・速さ 0.916）からは ≈1.27** でより厳しい → 判定は変わらない。exp060 の 2 点から 1 歩の時間を線形に置く（固定 0.025 s ＋ 検証 1 トークンあたり 0.0015 s）と、MTP 2 を 1 とした EAGLE-4 の速さは K 1 0.979・K 2 0.954・K 3 0.882・K 4 0.801 → **どの固定 K でも MTP 2 に負ける**（K 4 の受理長 3.090 は 1.227 × MTP 2 で数字の上では 1.225 を越えるが、段を 2 つ足す構成でこの線では読めない）。根を見て深さを選ぶ神託でも EAGLE-4 1.09 対 MTP（K ≤ 2）1.07 倍で差 ~2%（vLLM の chain には無い経路）。**今後の線は exp060 由来で置く**
- この計器で言えないこと: 木の受理（思考の予算を付ける本番では chain に落ちる）・draft の費用の差（EAGLE-4 の層と低ランクの head は MTP より軽いが、drafter 自前の KV（kv 40 head・GQA なし・窓 4,096 = 同時 21 で 1 段 ~1.7 GB の読み出し）を入れると軽いかは決まっていない。exp060 は「1 歩の時間は検証のトークン数でほぼ決まる」）・EAGLE-4 を ARC の思考で学習し直した場合・自前の drafter と repo のモデルクラスのビットの一致（CPU テストの照合相手は自分で書いた素朴な drafter = 独立の検証ではない。層の取り違え 1 つでは損 0.018 で、差 0.048 は説明できない）
- **再開条件**: 劣後の原因を分ける（ARC 以外の系列 5〜10 本・BF16 の target で数本 = G4）→ ドメインが主因なら ARC の思考で学習し直す（exp105 の自己蒸留の結果で道具の価値を判断）・思考の予算を外し、かつ同時を下げる構成（木が効く負荷）・新しい checkpoint で段 1 の受理が MTP を上回る

## 即時監査（agent・2026-10-21）

| 指摘 | 処置 |
|---|---|
| 数値は全部一致・K 2 の差は 50 / 50 負・タスクの bootstrap [−0.121, −0.112] | 受け入れ → 区間を本文に |
| 線 1.225 は exp036 の同時 24 と 21 を混ぜた比（別 base）→ exp060（同じ kernel・同時 21）なら ≈1.27・線形の 1 歩の時間でどの K でも負け | 受け入れ → 本文を直した・今後の線は exp060 由来で置く |
| 「draft が軽い → 線は厳しめ」は drafter 自前の KV を入れていない・exp036 の内訳は未検証の読み | 受け入れ → exp060 の証拠に差し替えた |
| 論文の利得の出どころ（木・head）は ablation が無く推測／chain が本番の形なのは speculator.py の「思考の予算があれば chain」 | 受け入れ → 本文を直した |
| 劣後を「ARC の思考」に帰属しているが、ドメイン・FP8 の target・drafter の一般的な性質を分けていない | 受け入れ → 「分けていない」と明記・再開条件の先頭に切り分け（ARC 以外の系列・BF16 の target）を置いた |
| 「深い段で下がらない = 自己回帰の利点」は生き残りの偏り | 受け入れ → 削った |
| 再開「同時を下げる」は思考の予算を外さない限り木にならない | 受け入れ → 条件に足した |
| 自前の drafter と repo のモデルクラスのビットの一致は未検証（独立の検証ではない） | 保留 → 結論は層の取り違え 1 つでは動かない大きさ。追試は再開するときに |
