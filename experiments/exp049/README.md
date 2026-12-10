# exp049 — Gemma 4 31B dense（RedHat の FP8-block）の直答を、27B と同じ運用点で h1 の 33 タスクに（Colab G4）【**完了: raw 3.33 / 33（27B 18.0・Gemma だけの当たり 0）→ 事前登録の ≤ 16 で見送り（SOFT）**。思考は上限 61k に一度も届かず 1 要求の最大 16.5k（中央値 11.4k）・検討の途中で終わる本が多い —— 原因（モデル自身か、vLLM の thinking budget × gemma4 parser か）は未分離。トークンあたりの当たりは 27B の ~0.68 倍。KV は報告値 445k だが系列で測った実容量は ~1.5M（27B と同程度）—— 即時監査で訂正】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp027](../exp027/README.md)（MoE の Qwen3.6-35B-A3B・Gemma 4 26B-A4B を同じ運用点で: 直答は 27B の 1/24 で見送り。31B dense は「26B-A4B が 27B の 0.7 倍以上なら回す」の条件で回していない —— 外した実質の根拠は未測定の速度の見込みだけ）

## 背景と目的

- ユーザー（2026-10-13）:「結構最近 RedHat が出してたこのモデル（RedHatAI/gemma-4-31B-it-FP8-block）試してみるのどうだろう？」→「うん、まずちょっと試してみたい。進めて」
- 土台のモデルを替えるのは、金線（41.81）との差を一度に動かしうる数少ない軸。31B dense の ARC の精度は未測定（exp027 の再開条件「外部の ARC-AGI-2 の値」は 10-13 の検索でも見つからない）
- モデル（[HF](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block)・revision d7242548・2026-04-03 作成 / 08-13 更新）: 重み・活性とも FP8・128×128 ブロック（LLM Compressor の FP8_BLOCK・compressed-tensors）。thinking あり の公表値（量子化後）: GPQA Diamond 86.87・AIME 2025 87.50・MATH-500 88.07。60 層 = sliding window 1,024 が 50 層 ＋ 全体 10 層（global は KV head 4 × 512・k_eq_v）→ 長い文脈の KV は軽い。思考は `enable_thinking` だけ（effort の knob は無い）
- 懸念: ①L4 では 27B の ~0.85〜0.9 倍の速度の見込み（未測定・MTP なし）②50 層が直近 1,024 しか見ないので、長い思考の途中でプロンプトの盤を参照するのは全体の 10 層頼み ③同じ Gemma 4 の 26B-A4B が直答で大敗（active 4B の MoE で 31B dense とは別物だが template などの癖は共通）

## 設計（生成器 `experiments/exp007/build_colab.py` v42・PRESET **"s65h1_direct_g4d31b"**）

- **exp027 の `s65h1_direct_g4a4b` との差**（テストで PRESET と RCFG の差を確かめた）: ARM（g4d31b）・重み（HF の FP8-block・revision 固定）・量子化（量子化済み → `--quantization` を外す・config は `fp8_block_prequant`）・template の版の記録（Google の 31B の HF の template `842da37` は exp027 で使った版と sha 一致 → 同じファイルを `--chat-template` で渡す）・保存先（exp049）・G4 の指定
- 同じもの: h1 の 33 タスク（strat65h1_v1）・1 試行・思考 61,440 で強制回答・1 要求 65,536・解析のやり直し 2・FP8 KV・`enable_thinking` True ＋ thinking budget・sampling（温度 1.0・top_p 0.95・top_k 64 = generation_config の既定）・reasoning parser gemma4・同時 32・preflight（予算 64 で思考が reasoning に分かれて答えが出る・最長のプロンプト ＋ 65,536 が窓に収まる）
- notebook: `experiments/exp007/notebooks/exp007_colab_v42_g4d31b.ipynb`（G4 1 本）。結果は `experiments/exp049/runs/colab/strat65h1_g4d31b_direct_t61k_v1/`
- 費用の見込み: 重みの DL ~33 GB ＋ install ~0.5h ＋ 33 タスク（~48 test input・1 要求 ≤ 65k）~1〜1.5h → **~12〜18 units**
- 実施前レビュー: 対象外（学習コードではなく、exp027 と同じ経路に腕を 1 つ足しただけ —— review-and-audit の規則）

## 事前登録（2026-10-13・回す前）

> 既存記録の grep（`grep -rn -i "gemma.\?4\|31b" wiki/experiments/ wiki/research/external/`）: exp027（26B-A4B の直答 120 推定 2.0 対 27B 47.3・31B は条件付きで未実施）・landscape（31B は ARC-AGI-3 Milestone 1 の 2・3 位）・ideas（MoE の 1 回書き・本数を稼ぐ）

- **対照**（既存・新しく回さない）: 27B の直答 xhigh 61k 1 試行（h1 の 33 タスク）= **raw 18.0 / 33**（120 推定 47.3）・G4 の速度（running 24〜32）534 tok/s
- **主**: raw（1 試行の正誤のタスク平均・33 タスク）を 27B の 18.0 と比べる。分解能は粗い（1 タスクで raw 1・exp027 と同じ）
  - **≥ 20（27B ＋ 2 以上）** → L4×4 で速度と本番の流れを測る commit に進む（速度の不利 ~0.85〜0.9 倍を越えうる）
  - **≤ 16（27B − 2 以下）** → 見送り（SOFT・適用範囲は「素のモデル・直答・61k・G4」）
  - 17〜19 → 読まない（速度は 27B より不利な見込みなので、並ぶだけでは土台を替える理由にならない。G4 の速度の比を記録して判断材料にする）
- **副（記録）**: G4 の生成 tok/s（running 24〜32 の中央値・27B の 534 との比）・1 test input のトークン・思考の上限に当たった率・解析できた率・空の止まり・exp027 の 26B-A4B との差
- **この計器に負けうる経路は写るか**: 写る（精度が低ければ raw が下がる・解析できない答えは外れ）。写らないのは L4×4 の速度（TP4・PCIe）と hidden —— 進むと決めても L4 の commit で測り直す

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| v42 | `exp007_colab_v42_g4d31b.ipynb`・G4 | 10-13 完走（0.55h・~4.9 units・33 / 33・variant 0・TRITON_ATTN） |

## 結果（2026-10-13・`runs/colab/strat65h1_g4d31b_direct_t61k_v1/`・G4・1 セッション 0.55h）

| | Gemma 4 31B（この run） | 27B の直答 xhigh 61k（対照・既存） |
|---|---|---|
| raw（1 試行・33 タスク） | **3.33**（当たり 1818057f・1ae2feb7・2ba387bc・e8686506） | **18.0** |
| 試行 / 解析できた率 | 46 / 1.00（1 回目 0.978） | — |
| 1 試行の生成トークン | 中央値 13,102・p90 15,824・最大 30,358（2 回の try の合計を含む） | 平均 48.7k（h1 の 46 試行・即時監査で再計算） |
| 思考（1 要求の reasoning_tokens） | 中央値 11.4k・最大 16.5k・**上限 61,440 に当たった試行 0** | 中央値 46.7k・上限に当たった率 39%（h1） |
| 生成の合計 | 608k | 2.24M（h1 の実測） |
| G4 の生成 tok/s（running ≥ 24 の中央値） | 614（67 区間） | 534（exp027 の記録）。局面を揃えて最初の 67 点で比べると 777.6 / 735.9（rest88a / b）→ 31B は 27B の ~0.79〜0.83 倍 |
| KV の容量（窓 86,016） | vLLM の報告値 445,468（最大同時 5.18）・**系列で測った実容量 ~1.49M**（同時 32 本で使用率の最大 62.9%） | 報告値 1,597,641（rest88 は使用率 99.9〜100% に張り付く） |

- **事前登録の判定: raw 3.33 ≤ 16 → 見送り（SOFT・適用範囲は「素のモデル・RedHat の FP8-block・FP8 KV（scaling なし）・TRITON_ATTN・直答・思考の上限 61k・enable_thinking・vLLM の thinking budget あり・G4」）**。対で見ると Gemma だけの当たりは 0・27B だけが 14 タスク。27B の 18.0 は h1 の層を 27B の当たりで作った in-sample で上限寄り（exp027 の即時監査）だが、差が大きく判定は変わらない
- 機構（記録・未分離）: 思考は上限に届かず短い（中央値 11.4k 対 27B 46.7k）。トークンあたりの当たりは 3.33 / 0.61M ≈ 5.5 タスク / 1M 対 27B 18.0 / 2.24M ≈ 8.0（~0.68 倍）。「負けの大半は短く考えて止まること」は**介入していないので言えない**（初稿の表現を撤回）: 支える材料 = 27B が当てた 24 試行のうち思考 ≤ 16.5k は 2 本だけ。反する材料 = 同じ Gemma 4 の 26B-A4B は思考の中央値 28.3k と 2.5 倍考えて raw 1.0。31B は 1818057f を 13.8k で当てていて、27B は同じタスクに 26k 使っている
- **思考の終わり方**: 末尾の 200 字にまとめの語（final / answer / ready）がある本は 0 / 46・疑問や再確認（「Let me re-check the input again.」「Wait, no.」）で終わる行は 14 / 46・計算の途中で切れる本もある（2c181942 は「14 - 6 = 8.」）。**モデルが自分で思考を閉じたのか、vLLM の thinking budget の処理と gemma4 parser の組み合わせが早く閉じさせたのかは、保存したデータでは区別できない**（raw に token id・終わりの印が無い）
- G4 の速度は局面を揃えると 27B の ~0.79〜0.83 倍（事前の見込み 0.85〜0.9 と同じ向き）
- KV（初稿の「445k で 27B の ~1/3.6・L4 の同時本数で不利」は**撤回**）: 報告値 445k は sliding window の層の解放を見込まない最悪値と読める（kv cache group sizes [16,16,16,16,16,32]）。この run では同時 32 本が走り、13:31:27〜13:39:27 に生成 302k トークンで使用率 42.6 → 62.9% → 実容量 ~1.49M / 100%（27B の報告値 1.6M と同程度）。27B の rest88 は使用率 99.9〜100% に張り付いていて、窮屈なのはむしろ 27B 側
- **再開条件**: ⓪**thinking_token_budget を外して同じ要求を 3〜5 タスクに出し、思考の長さの分布が変わるか**（~1 unit・計器の切り分け —— 変われば、この run は計器が思考を短くしていた）①Gemma 4 31B に思考を延ばさせる方法（思考の印を抑えて "Wait" を足す budget forcing など）で、同じ 33 タスクの raw が 27B に近づく見込みが立ったとき ②ARC で SFT した Gemma 4 の重みが出たとき ③外部の ARC-AGI-2 の値が 27B 級を上回ったとき

## 追記: 思考は正しく出ているか・effort（2026-10-13・ユーザーの問い）

- **思考の分離は正常**: 46 試行すべてで reasoning が空でなく（5.3k〜24k トークン）、本文に `<|channel>` などの思考の印の漏れは 0。preflight（予算 64）でも思考が reasoning に分かれて答えが本文に出た。template は `enable_thinking` で system の先頭に `<|think|>` を入れる形（Google の 31B の HF の最新と同じ版）
- **思考の終わり方が不自然（機構の候補）**: 46 本の思考の最後 200 字に「final / answer / ready」などのまとめの語は 0 本。「Let me re-check the input again.」「What if the target color for Col 20 is 2?」など検算の途中で思考を閉じ、本文で「To solve this puzzle, ...」と答えを書き始める。予算（61,440）には届いていない。**原因はモデル自身の癖か、vLLM の thinking budget の処理と gemma4 parser の相互作用か、区別できない**（即時監査で格下げ —— 初稿は「モデルが自分から閉じている」と書いた）
- **effort**: Google の公式の prompt formatting の文書では、Gemma 4 の思考は ON / OFF の 2 値で、"high / low" の固定のパラメタは置かない方針。低くしたいときは system の指示（"LOW" の例・思考 ~20% 減）で促す形。Bedrock の `reasoning.effort`（low / medium / high）はプラットフォーム側の機能で、モデル自体の knob ではない公算（中身は未確認）。この run の `enable_thinking` は既定の思考 = 公式の最大側
- → 再開条件の①（思考を延ばさせる）は具体化できる: 思考を閉じたところで本文を捨て、思考の末尾に "Wait," を足して続けさせる（s1 の budget forcing）。既存の raw の思考の続きから回せる（exp048 と同じ /v1/completions の作り）

## 即時監査（agent・2026-10-13）

主の数字（raw 3.33 対 18.0・当たり 4 タスク・解析率 1.00・生成 608k・速度 614）は一次データの再計算と一致。見送りの判定は残る（Gemma だけの当たり 0・27B だけ 14）。

| 指摘 | 処置 |
|---|---|
| KV の「445k・27B の 1/3.6・L4 で不利」はこの run の系列が反証（同時 32 本で使用率 63%・実容量 ~1.49M）。handoff・guardrails・results に転記済み | 受け入れ → 撤回して 4 か所を直した |
| 「負けの大半は短く考えて止まる」は介入なしの推測。26B-A4B は 2.5 倍考えて raw 1.0 | 受け入れ → 「言えない」に格下げし、支える・反する材料を並べた |
| 思考の途中で終わる原因は、モデルか vLLM の thinking budget × gemma4 parser か区別できない | 受け入れ → 本文と追記の節を直し、再開条件に ⓪「budget を外して 3〜5 タスク」（~1 unit）を足した |
| 27B の対照の数字が rest88 の値（6.2 万・67%・2.9M）で、比べた h1 の値ではない | 受け入れ → h1 の実測（48.7k・39%・2.24M・8.0 / 1M・比 ~0.68）に差し替えた |
| 「速く見える」は外し、局面を揃えた比（~0.79〜0.83）を書く | 受け入れ → 表に書いた |
| 思考の 5.3k〜24k は 2 回の try の合計を含む。1 要求の最大 16.5k・中央値 11.4k | 受け入れ → 訂正 |
| 適用範囲に FP8-block 量子化・scaling なしの FP8 KV・TRITON_ATTN が抜けている | 受け入れ → 範囲に足した |
| 27B の 18.0 は in-sample で上限寄り | 受け入れ → 判定の行に書いた（判定は変わらない） |
| 設計の差分の列挙に direct_sha の違い（exp041 の画像の経路だけの変更）が漏れている | 記録（画像なしの文字列は全 test input で同じとテストで検査済み —— 交絡の可能性は低い） |
