# exp119 — 学習の器の候補 9B の当たりの関門: Qwen3.5-9B（対照）・Ornith-1.5-9B・NeoHorse-1-9B の直答を h1 の 33 タスク × 2 本（Colab G4 × 3 本並列）【10-23 設計・生成器 v95・事前登録 → 実施前レビュー「投入可」（🔴 0・🟡 4 を処置・CPU テスト 535 passed）→ 10-24 完了: **最良の raw 2.33（Spark 14.25・27B 18.25）= 9B の器は見送り（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。調査: [nine-b-reasoning-candidates-2026-10](../../wiki/research/external/nine-b-reasoning-candidates-2026-10.md)（tokenizer は Qwen3.8 とテキストで一致・9B の ARC の公開値は無い）。前提: [exp106](../exp106/README.md)（Spark-X2.6-4B の h1 の直答: raw 14.25 対 27B 18.25・同じ形の関門）・[exp115](../exp115/README.md)（Spark の学習データ・P_self 160）・ideas「学習の器を 9B に」
> 方向: ユーザー（10-23）「学習させるとしたら 9B も可能性は？ 9B を RL しているモデルが結構ある」→「作る。その上でモデルのリサーチから。ライセンスとベンチマーク。短くするのは微妙っぽいのでベンチマークを見たほうが良さそう」→ 調査の後「3 本目は NeoHorse」（見送った候補は ideas の見送った選択肢 10-23）
> 既存記録の grep（`grep -rln -i "qwen3.5-9b\|Qwen3_5\|ornith\|neohorse\|9B の" wiki/experiments/ experiments/*/README.md <memory>/`）: exp112（Qwen3.5-9B の FP8 は L4 の速さだけ）・ideas（10-23 の 9B の項）= **Qwen3.5-9B 系の ARC-AGI-2 の当たりは一度も測っていない**

## 目的

学習（RFT / SFT / DPO）の器を Spark-X2.6-4B から 9B に上げる価値があるか。9B の利点は ①27B の正解の本を同じ token id 列のまま学習に使える（tokenizer がテキストで一致）②vLLM 0.30 がそのまま載せる（plugin も attention の差し替えも要らない）③FP8 で L4 1 枚に載る。**ただし素の当たりが Spark を超えなければ、速さでも Spark に負けるので選ぶ理由が無い** → 学習の前に素の当たりを測る。派生 2 本（RL の Ornith・agent 向けの NeoHorse）は、素の 9B より良い出発点があるかを見る

## 設計（生成器 `experiments/exp007/build_colab.py` v95・ARM "q35_9b"）

| PRESET（notebook `experiments/exp119/notebooks/`） | 重み（HF・revision 固定） | license | 公表値（自己申告・調査より） |
|---|---|---|---|
| `s65h1_direct_q35_9b_n2`（`exp119_q35_9b_direct_colab_v95.ipynb`） | `Qwen/Qwen3.5-9B@c202236`（Qwen3_5ForConditionalGeneration） | Apache-2.0 | GPQA-D 81.7・HMMT Feb25 83.2・LCB v6 65.6 |
| `s65h1_direct_ornith15_n2`（`exp119_ornith15_direct_colab_v95.ipynb`） | `ornith-ai/Ornith-1.5-9B@489cb97`（同上） | MIT（タグ・LICENSE ファイル無し） | GPQA-D 86.4・HLE 道具なし 20.2（素 14.7） |
| `s65h1_direct_neohorse_n2`（`exp119_neohorse_direct_colab_v95.ipynb`） | `TokenRhythm/NeoHorse-1-9B@ba5b6e4`（Qwen3_5ForCausalLM・text だけ） | Apache-2.0 | LCB v6 65.14（素と同じ）・agent 系 +0.5〜+11 |

- **共通**: 直答（公式のプロンプト）× **2 本（k0, k1）**・解析のやり直し 2・思考の上限 61,440・1 要求 65,536・**BF16 をその場で FP8**（`--quantization fp8` = L4 に載せるときの形。~~27B の FP8 と同じ系統~~ → 即時監査で訂正: vLLM は **per-tensor の online FP8**（`Fp8PerTensorOnlineLinearMethod`）を選び、27B の公式 FP8 は **128×128 の block-scale**（`Fp8LinearMethod`）= 別の方式）・**FP8 KV**・qwen3 の reasoning parser・**template は repo の物**（`enable_thinking` が既定で on・末尾 `<think>\n`・effort の knob は無い → `chat_template_kwargs: {enable_thinking: true}` ＋ `thinking_token_budget`）・sampling は 27B と同じ（T 1.0・top_p 0.95・top_k 20 = Qwen3.5 の思考の推奨から **presence_penalty 1.5 を外した**形 = 27B / Spark に揃えた。小さいモデルが同じ文を繰り返して上限に当たる向きの交絡があり得る → 副の「思考の上限に当たった率」で見る）・同時 32・G4
  - text だけの NeoHorse には `--limit-mm-per-prompt` を付けない（画像の塔を持つ 2 本は 0 枚）
  - preflight: 思考が reasoning に分かれ・予算 64 で止まり・答えの中身（2, 3, 5, 7 の部分列 = spark と同じ緩い検査）がある
  - template: Qwen3.5-9B と NeoHorse は md5 一致・Ornith は過去の assistant の思考を残す枝だけが違う = **user 1 通の直答の描画は 3 本とも同じ**（実施前レビュー）。3 本とも generation_config は無い（黙って入る既定の sampling は無い）
- **対照（既存・回し直さない）**: Spark-X2.6-4B の h1（exp106・raw **14.25**・4 本の平均）・27B の h1（exp053 の k1 / k2・raw **18.25**）。PRESET は s65h1_direct_spark_n4 と RUN_ID・本数（2）・ARM・重み・保存先だけが違う（MAX_HOURS 4.0 は同じ）（テストで確認）。3 本の間の RCFG の差は重みだけ
- **対照との差**: 腕・量子化（Spark は BF16・27B は公式の FP8・9B はその場の FP8）・template（モデルごとの repo の物・Ornith の template は Qwen3.5-9B と sha が違う）・effort（27B は xhigh・Spark は template の high・9B は knob なし）
- 結果: `experiments/exp119/runs/colab/strat65h1_{q35_9b,ornith15,neohorse}_direct_t61k_n2_v1/`（読む前に env の server.variant が 3 本とも 0 = 既定の backend かを確かめる）
- **費用の見込み**: DL ~19 GB（~1 分）＋ 起動 ~5 分 ＋ 生成 92 試行 × ~66k（Spark の実測・やり直し込み）≈ 610 万トークン。9B の G4 の速さは未測定（Spark 4B の G4 は全体 ~1,320 tok/s・27B は ~800）→ ~1,000〜1,500 tok/s なら ~1.1〜1.7h → **1 本 ~10〜16 units・3 本で ~30〜48 units**（MAX_HOURS 4.0 で 1 本 ~36 units が上限・終われば早く解放）
- CPU テスト: `python3 experiments/exp007/test_exp007.py` → **535 passed**（v95 で追加 13: PRESET 3 本と Spark の対照の差・repo と revision の組・設定のセル → PLAN が 3 本で通る・RCFG（enable_thinking ＋ 予算の 1 段・sampling・その場の FP8・FP8 KV・revision 固定）・対照と Ornith の RCFG の差は重みだけ・MM の上限は画像の塔を持つ 2 本だけ・禁止の組（revision・repo・KV auto・1 回書き）は PLAN で止まる・preflight の中身の検査・notebook 3 本）

## 事前登録（2026-10-23・回す前）

**読みの単位**: raw（1 本の当たり・タスクの点・33 タスク・2 本の平均）。2 本の平均の SD は ~2 タスク → **差 2 タスク未満は読まない**（arc2 の規則）

- **主（9B の器の価値）**: 3 本のうち最良の raw を Spark の 14.25 と比べる
  - **最良の raw ≥ 16.25**（Spark ＋ 2）→ **9B を学習の器の候補にする**（27B の正解の本の SFT の段へ・Spark の段 2 と並べて決める）。**ただし 3 本の最良を選ぶので勝者の呪いがある**（真の値が 3 本とも 14.25 でも最良が +2 を超える確率 ~0.4・実施前レビュー）→ 器に決める前に、その 1 本に k2, k3 を足して **4 本の平均でも ≥ Spark ＋ 1** を確かめる
  - **最良の raw ≤ 14.25**（Spark 以下）→ 9B の器は見送り（SOFT・適用範囲「Qwen3.5-9B 系の 3 本・その場の FP8・直答・思考 61k・h1」）
  - 間 → 読まない（記録して相談）
- **副（出発点の選び方）**: 派生の raw − 対照（Qwen3.5-9B）の raw が **≥ +2** なら、その派生を学習の出発点にする（≤ −2 なら派生は害）。間なら素の 9B（license と再現性が一番確か）
- **副（判定にしない・全部 dump）**: 1 test input のトークン・思考の上限に当たった率・自然に終えた本の当たり / 打ち切りの当たり（exp115 の定義 = 最後の試行）・解析の率・G4 の生成 tok/s（running ≥ 24 の区間）・Spark / 27B とのキーごとの 2×2・2 本の票の top-2
- **この計器に負けうる経路は写るか**: 写る —— 当たりが低い・解析できない・思考が上限で打ち切られる（Spark の 55% と並べる）・その場の FP8 の目減り（27B の INT4 の並びと同じ注意）。**写らないもの**: 学習した後の当たり（器の価値は素の当たりで近似しているだけ）・L4×4 の速さ（9B は L4 1 枚 × 4 の DP の形が要る・未測定）・hidden・**public eval の混入**（派生の学習データは不明 → 高く出る向き）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab G4 `strat65h1_q35_9b_direct_t61k_n2_v1` | Qwen3.5-9B × k0,k1 | **完了**（1.07h・~9.5 units・variant 0） |
| Colab G4 `strat65h1_ornith15_direct_t61k_n2_v1` | Ornith-1.5-9B × k0,k1 | **完了**（1.78h・~15.9 units・variant 0） |
| Colab G4 `strat65h1_neohorse_direct_t61k_n2_v1` | NeoHorse-1-9B × k0,k1 | **完了**（2 セッション目で完走・1 セッション目 1792761015 は env の途中まで = 起動の前で止まった・1.0h・~8.9 units・variant 0） |

## 実施前レビュー（pre-run-reviewer・2026-10-23）

- 判定「投入可」・🔴 0・🟡 4・🟢 2 → 全部処置（テスト 535 passed・notebook を作り直した）
  - 🟡 sampling が Qwen3.5 の推奨から presence_penalty 1.5 を外している（27B に揃えた）のに EN が「推奨と同じ」と書いていた → 直し、上限に当たる率を交絡の検出に
  - 🟡 3 本の最良を 1 本の閾値と比べる勝者の呪い（帰無でも ~0.4 で通る）→ 器に決める前に k2, k3 を足して 4 本でも ≥ Spark ＋ 1
  - 🟡 preflight の厳しい正規表現（2\D{1,12}3\D{1,12}5）が説明つきの列挙で落ちうる → spark と同じ部分列の検査に
  - 🟡 MAX_HOURS 3.0 では速さが ~990 tok/s を割ると末尾のタスクが投げられない → 4.0（Spark と同じ）
  - 🟢 FP8 KV の既定の backend が起動しなければ黙って TRITON_ATTN に落ちる → 読む前に server.variant を確かめる（結果の行に書いた）。🟢 Ornith の template の差は多ターンの枝だけ → 設計に書いた
- 確かめられなかった点（未検証として扱う）: G4 で 3 本が起動するか（その場の FP8 で GDN の層・prefix cache × FP8 KV）・preflight が通るか・9B の G4 の tok/s・Ornith で vLLM がどちらの template を選ぶか・3 本並列の HF の匿名の rate limit・派生の学習データの public eval の混入

## 結果（10-24・`python3 experiments/exp119/analyze.py` → [analysis/direct.json](analysis/direct.json)）

- 3 本とも variant 0（既定の backend・NeoHorse は FLASHINFER）・`--quantization fp8 --kv-cache-dtype fp8`・起動 110 s・33 / 33 タスク × 2 本

| | raw（k0 / k1 → 平均） | 解析の率 | 盤の形が合う率 | 形が合ったときのマスの一致 | 思考の予算で切られた率 | 1 試行のトークン（解析のやり直し込み） | 当てたタスク |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 2.33 / 1.67 → **2.00** | 0.978 | 0.667 | 0.823 | 0.033 | 46,879 | 3 |
| Ornith-1.5-9B | 2.67 / 1.67 → **2.17** | 0.815 | 0.547 | 0.840 | 0.891 | 82,556 | 3 |
| NeoHorse-1-9B | 3.00 / 1.67 → **2.33** | 0.967 | 0.618 | 0.823 | 0.022 | 45,594 | 3 |
| Spark-X2.6-4B（exp106・4 本） | **14.25** | 0.940 | 0.809 | 0.917 | 0.505 | 66,395 | 23 |
| 27B（exp053 の k1 / k2） | 17.0 / 19.5 | 0.978 / 1.0 | 0.82 / 0.87 | 0.968 / 0.946 | 0.304 | 46,412 / 47,543 | 18 / 21 |

- 当てたタスクは 3 本とも易しい 3 つ（1818057f・1ae2feb7・2ba387bc・NeoHorse は 1818057f の代わりに 53fb4810）= Spark の 23 タスクの部分集合
- **採点と解析の計器は壊れていない**（生の例を開いた・即時監査で `pred` を正解と再判定して 6 run とも不一致 0・思考の末尾の圧縮率で見た反復のループは 9B の 2 本で 0）: 2ba387bc の Qwen3.5-9B の k0 は思考 37k 字で筋の通った推論（物体を数えて中空 / 中実に分け、行の順に並べる）→ 16 × 8 の盤 = 正解。外れの本も解析できて形が 0.55〜0.67 で合う。**量子化の経路がモデルを劣化させていないとは言えない**（下）。外れの生の例は開いていない
- **Qwen3.5-9B と NeoHorse は思考の予算が律速していない**: 予算に当たらず自分から止まる（3% / 2%・最後の試行の思考の中央値 37,567 / 35,617・Spark 51%・27B 30%）。自然に止まった試行の当たり 6 / 89・8 / 90 = 止まって外す
- **Ornith は予算が律速している可能性を否定できない**（即時監査）: 89% が予算に当たり、自然に止まった 10 本は 6 / 10・打ち切りの 82 本は 1 / 82（易しいタスクほど早く終わる選抜もあるので逆も言えない）。「素と同じ 2.17」は別の重みの比較で 1 因子ではない

## 判定（10-24・事前登録どおり）

- **主: 最良の raw 2.33 ≤ 14.25 → 9B の器は見送り（SOFT）**。適用範囲「Qwen3.5-9B 系の 3 本・その場の FP8（重み ＋ KV）・直答・思考 61k・h1・presence_penalty なし」
- 副（出発点の選び方）: 派生 − 素は +0.17 / +0.33 = 読まない
- Spark − 最良（NeoHorse）の差は task bootstrap の 95% CI で **[8.3, 15.75] タスク**（即時監査）= 分解能の外
- **未立証の問い / 再開条件**: ①**量子化の経路に対照が無い**（即時監査・重大）: 9B は per-tensor の online FP8 W8A8 ＋ 較正なしの FP8 attention（log: `Using uncalibrated q_scale 1.0 … with fp8 attention`）＋ FP8 KV、Spark は BF16 で警告なし。目減りの大きさは不明（27B の INT4 の −6 は別の base・別の方式で外挿に使えない）。G4 の 96 GB なら BF16 の 9B が載る → **再開条件を 2 本に分ける**: (a) BF16・FP8 KV なしの Qwen3.5-9B × 1 本（~10 units）で **≥ 16.25 → 器の候補に戻す** (b) BF16 − FP8 ≥ 2 タスク → per-tensor の online FP8 の経路は L4 用途で使えない（別の結論・exp112 の block-scale の 9B FP8 `lovedheart/Qwen3.5-9B-FP8` で置き換える）。差が 12 タスクあるので反転の見込みは低いと見る（推測）。**(a) は回さない**（10-24 ユーザー「9B の BF16 はやらなくていい。望み薄そう」）= 未立証のまま残す ②Spark の 14.25 は public eval の混入で高く出ている可能性（Spark の学習データは不明）—— その場合「9B が弱い」ではなく「Spark が見ている」になるが、器の選定（h1 で当たる方）の結論は変わらない
- 含意（推測）: **同じ Qwen3.5 系の 4B（exp120 の Qwen3.5-4B・FrogNano・empero）も 2 本 × h1 で ≤ 12.25 の公算が高い**（9B の素と派生 2 本が全部 ~2）。ただし exp120 は同じ FP8 の腕なので、回して低く出ても 9B の結論の追認にはならない → **exp120 は回さない**（10-24・ユーザー）
- ②Ornith の思考の予算を伸ばす（打ち切られた ~10 タスクだけ・max_model_len を上げて）—— 予算が律速なら Ornith だけ上がる。ただし上がっても 14.25 に届くには +12 タスクが要る

## 即時監査（agent・2026-10-24）

| 指摘 | 処置 |
|---|---|
| 「その場の FP8 = 27B の FP8 と同じ系統」は誤り（per-tensor の online 対 128×128 block） | **受け入れ**: 設計の行を訂正 |
| 量子化の経路（per-tensor の FP8 W8A8 ＋ 較正なしの FP8 attention ＋ FP8 KV）に対照が無い・INT4 の −6 は外挿 | **受け入れ**: 未立証①に書き、BF16 の 1 本を ideas に保留（~10 units） |
| 再開条件「BF16 で ≥ 8」は事前登録の通過線 16.25 と噛み合わない | **受け入れ**: (a) ≥ 16.25 で器 (b) BF16 − FP8 ≥ 2 で FP8 の経路の害、の 2 本に分けた |
| 「計器の故障ではない」は採点と解析までしか言えない | **受け入れ**: 本文を限定 |
| 「長く考えても当たらない」は Ornith については根拠不足（自然に止まった 6 / 10 対 打ち切り 1 / 82） | **受け入れ**: Qwen3.5-9B と NeoHorse に限定し、Ornith は予算が律速の可能性を残した（results の行も） |
| 「~47k で自分から止まる」はやり直し込みの値 | **受け入れ**: 表の列名と本文（思考の中央値 37,567 / 35,617）を直した |
| exp120 は同じ FP8 の腕なので、低く出ても 9B の追認にならない | **受け入れ**: exp120 は回さない（ユーザー）と並べて書いた |
| 所要時間と units は照合していない・外れの生の例は開いていない | 記録（判定に効かない） |
