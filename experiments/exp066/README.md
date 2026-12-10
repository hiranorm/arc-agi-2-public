# exp066 — Nemotron 3.5 Bolt 74B-A9B 24GB の直答と 1 回書きを、27B と同じ運用点で h1 の 33 タスクに（Colab G4）【**v58 直答: raw 1 / 33（27B 18.0）・速度比 R 1.88 → 事前登録の ≤ 9 で見送り（SOFT）**。予算の強制値の patch で preflight は通った・思考の 78% が上限 61k で打ち切り・ただし自然に閉じた 10 本も 1/10 → 負けは打ち切りより能力の不足（即時監査で帰属を訂正）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。モデルの調査: [nemotron-3.5-bolt-2026-10](../../wiki/research/external/nemotron-3.5-bolt-2026-10.md)。前提: [exp027](../exp027/README.md)（A3B / A4B の MoE は G4 で 27B の ~1.7〜1.8 倍の速さだが直答の当たりは 1/12〜1/24 → 見送り）・[exp049](../exp049/README.md)（Gemma 4 31B）・[exp050](../exp050/README.md)（Muse Glimmer-30B）・[exp023](../exp023/README.md)（27B の 1 回書き xhigh 61k の h1）

## 背景と目的

- ユーザー（2026-10-16）:「NVIDIA から新しいモデルが発表されていたので、Colab で直答と 1 回書きを試してみれるようにしたい。期待しているのは、精度が若干下がって、速度が上がること」
- モデル: `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`（2026-10-15 公開・revision c6cc2e8）。Mamba-2 40 ＋ MoE 40（top-k 9・active 9B）＋ attention 8 層（KV head 2）・experts は IQ2_XXS（2 bit）・Mamba は NVFP4・24.1 GB。思考は `enable_thinking`（effort の knob は `medium_effort` だけ）
- 土台を替える / 速い腕を足すのは、12h の時間の使い方（現行の軸 ①）を一度に動かしうる。A9B は exp027 の A3B / A4B より active が 3 倍で、公表値（GPQA 86.4 対 Qwen3.6-35B-A3B 83.4）も上 —— ただし公表値は ARC を予測しない（exp049）
- **懸念**: ①**L4（sm_89）にはこの経路で載らない**（b12x の kernel は SM120 / SM121 だけ）—— Colab で見合っても、L4 の経路（GGUF ＋ vllm-gguf-plugin・llama.cpp・自前の FP8）を別に探す必要がある ②2 bit の量子化は推論の重いベンチほど落ちる（BF16 → 24GB で HLE −3.4・SciCode −3.5）③**public eval の汚染の疑い**: NVIDIA の `Nemotron-RL-ARC-AGI-v1` は train の半分が public eval 由来。Bolt / Super 3.5 の RL に入ったかは不明 → ローカル eval が hidden より高く出うる（L4 で動かない間は LB で確かめられない）

## 設計（生成器 `experiments/exp007/build_colab.py` v55・ARM "bolt"）

- **環境**: vLLM は model card の docker image と同じ commit の nightly（`0.32.0rc1.dev100+g77154ca61`・wheel の extra `[b12x]` で b12x 1.5.1・torch 2.13.0 cu130）を**別の venv**（`/content/vllm032_venv`）に入れ、`vllm download-kernels`。0.30 の venv には触らない。G4（compute_cap 12.x）でなければ install の前に止める
- **サーバ**: card の `vllm serve` の引数（`--trust-remote-code`・b12x の linear / MoE・FlashInfer の attention と mamba・SSM / conv の状態 bf16・`--mamba-cache-mode align`・FP8 KV・chunked prefill・`VLLM_USE_V2_MODEL_RUNNER=1`）＋ reasoning parser は repo の plugin `ultra_v3`（同じ版を `ultra_v3_reasoning_parser_c6cc2e8.py` に置き、DL した物と sha を照合）。同時 32（他の腕と同じ・card は 1）・画像は送らない・variant は 1 つだけ（遅い構成に黙って落とさない）
- **要求**: `chat_template_kwargs: {"enable_thinking": true}` ＋ `thinking_token_budget` 61,440・1 要求 65,536・温度 1.0・top_p 0.95（top_k なし = card）。chat template は repo の物（`bolt_chat_template_c6cc2e8.jinja` に写し）
- **preflight（止める条件）**: 予算 64 で思考が reasoning に分かれ・64 + 8 以下で止まり・答えが content に出る（3 seed まで）—— 直答に加えて 1 回書きでも回す。LiLiCorr の腕は投機的デコードで予算が効くかも

| PRESET（notebook `experiments/exp007/notebooks/`） | 中身 | 対照（既存・回し直さない） | 対照との差 |
|---|---|---|---|
| `s65h1_direct_bolt`（`exp007_colab_v55_bolt_direct.ipynb`） | 直答・1 試行・解析のやり直し 2・FP8 KV | 27B の直答 xhigh 61k（h1 の 33 = `exp019/runs/colab/strat65h1_rep32_q27b_direct_xhigh_t61k_v1` ＋ rest88a / b）**raw 18.0** | モデル・extras（effort の代わりに enable_thinking）・sampling（top_k なし）・vLLM の版。exp049 / exp050 の直答と同じ PRESET の形（RUN_ID・ARM・重み・保存先・MAX_HOURS だけが違う —— テストで確認） |
| `s65h1_oneshot_bolt`（`_bolt_oneshot.ipynb`） | 1 回書き（`transform` を書かせて train で検証）・**1 本（k0）**・FP8 KV | 27B の 1 回書き xhigh 61k の k0（`exp007/runs/colab/strat65h1_q27b_n2_t61k_xhigh_fp8kv_v1`・2 本の oracle@1 = **16 / 33**） | 同上 ＋ 本数（2 → 1・Colab の既定の ~15 units に寄せる・k0 どうしで読む） |
| `s65h1_direct_bolt_lili_k1`（`_bolt_direct_lili.ipynb`・任意） | 直答 ＋ LiLiCorr（draft 7・棄却標本化 standard・drafter は revision 4c6a561 を固定で DL）・k1 | `s65h1_direct_bolt`（k0） | 投機的デコード・seed（k1 = 当たりの 2 本目を兼ねる。棄却標本化は出力の分布を変えない）—— **2 因子**: 速度は seed の違い（出力の長さの分布）も混ざるので、wall ではなく生成 tok/s の率で読む |

- 結果: `experiments/exp066/runs/colab/<RUN_ID>/`（`strat65h1_bolt_direct_t61k_v1`・`strat65h1_bolt_n1_t61k_fp8kv_v1`・`strat65h1_bolt_direct_t61k_lili_k1_v1`）
- 回し方: G4 で notebook を開いて「すべてのセルを実行」。**直答と 1 回書きは 2 本並列でよい**（別の notebook・別の RUN_ID）。LiLiCorr は 3 本目（任意）
- **費用の見込み**: setup（nightly の install・24 GB の DL・b12x の準備）~0.4〜0.6h ＋ 生成（27B の h1 の直答は計 2.24M トークン・G4 で ~0.8h → Bolt が 1.5〜2 倍なら ~0.4〜0.55h）→ **1 本 ~0.8〜1.2h ≈ 7〜11 units**。2 本で ~15〜22・3 本で ~22〜33。MAX_HOURS 3.0 は上限（~27 units / 本）で、終われば解放する
- 実施前レビュー: 学習コードではない（推論の計測リグ）が、install の経路（nightly ＋ b12x）とサーバの引数が新しいので `pre-run-reviewer` に通した（結果は下）
- CPU テスト: `python3 experiments/exp007/test_exp007.py` → 375 passed / 0 failed（v55 で追加: bolt の直答 = g4d31b の直答と arm・handle・sampling・量子化の印・parser の印・install の印だけが違う／1 回書き = 27B の 1 回書き xhigh と arm・handle・extras・sampling・量子化・parser・install だけが違う／LiLiCorr = 直答と speculative・k_offset だけ／禁止の組（game・KV auto・revision 未固定・effort・q27b に lilicorr7）は install の前に止まる／PRESET 3 本の差／notebook 3 本）

## 事前登録（2026-10-16・回す前）

> 既存記録の grep（`grep -rln -i "nemotron\|bolt\b\|b12x\|IQ2" wiki/ <memory>/`）: Nemotron の ARC の SFT / RL データ（landscape・ideas: RL の train の半分が public eval 由来）・Nemotron-3-Nano-30B-A3B の Kaggle の重み（landscape・未測定）。Bolt・b12x・IQ2 は初出

- **主**（直答）: raw（1 試行の正誤のタスク平均・33 タスク）を 27B の **18.0** と、G4 の速度比 **R** = 生成 tok/s（running ≥ 24 の最初の 67 点の平均・局面を揃えた比 = exp049 の作法）を 27B の直答（rest88a の 776）と比べる
  - **raw ≥ 15 かつ R ≥ 1.5** → L4 の経路の調査に進む（research の 4 案: GGUF ＋ vllm-gguf-plugin・llama.cpp・自前の FP8・b12x 以外の IQ2 の経路を待つ）。ユーザーの期待（「精度が若干下がって、速度が上がる」）がこの帯
  - **raw ≤ 9（27B の半分以下）** → 見送り（SOFT・適用範囲「24GB 版・直答・思考 61k・enable_thinking・G4」）。exp027 では速度 1.7〜1.8 倍が当たりの 1/12 を覆さなかった
  - それ以外 → 読まない（raw × R の代理と、トークンあたりの当たりを記録して相談）
- **主**（1 回書き）: k0 の oracle（train 全一致かつ test 正解のタスク数・33）を 27B の k0 の **16** と、R を 27B の 1 回書き（同じ run の 823）と比べる
  - **≥ 13 かつ R ≥ 1.5** → 同上 / **≤ 8** → 見送り（SOFT）/ それ以外 → 読まない
- **副**（LiLiCorr・任意）: 速度比 R_lili = k1（LiLiCorr）÷ k0 の生成 tok/s（同じ作法）・受理長（vllm_spec の行）。**R_lili ≥ 1.2** なら L4 の経路の調査で drafter も持っていく・< 1.0 なら同時 32 では外す（DFlash2 の調査と同じ向き —— 同時が多いと効きにくい）。当たりは k0 と合わせて 2 本の oracle も記録
- **記録**: 1 test input の生成トークン・思考の上限（61,440）に当たった率（**usage の reasoning_tokens は bolt では 0 で保存される**（実施前レビュー）→ summary の think_cut 系は無効。raw の思考の本文を tokenizer で数え直して出す）・**思考の終わり方**（まとめで閉じるか・途中で閉じるか —— exp049 の即時監査）・解析できた率・空の止まり・KV の実容量（系列で: 生成の積分 ÷ 使用率の増分）・exp027 の A3B との差・`medium_effort` は使っていない（既定 = 最大）
- **この計器に負けうる経路は写るか**: 写る（当たりが低ければ raw / oracle が下がる・解析できない答えは外れ）。**写らないもの**: L4×4 の速度（TP・PCIe・そもそも b12x が動かない）・hidden・**public eval の汚染**（Nemotron の ARC の RL データが入っていれば高く出る向き —— 進むと決めても hidden の検算が要る）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| v55 direct / oneshot / lili | `exp007_colab_v55_bolt_*.ipynb`・G4 × 3 | 10-16 **3 本とも停止**（1 回目は HF の DL が 429・2 回目は思考の preflight）・生成 0 件 |
| v57 direct / oneshot / lili | `exp007_colab_v57_bolt_*.ipynb`・G4・RUN_ID `_v2` | 10-16 **また停止**。生の出力は Drive の **`runs/colab (1)/`**（Drive の同期が作った重複フォルダ）に `*_v2/bolt_preflight.*.json` で残っていた → 10-17 に原因を確定（下） |
| v58 direct | `exp007_colab_v58_bolt_direct.ipynb`・G4・RUN_ID `_v3` | **10-17 完了**（1.23h・~10.9 units）・出力は Drive の `runs/colab (1)/strat65h1_bolt_direct_t61k_v3/` |
| v58 oneshot / lili | 同 `_bolt_oneshot` / `_bolt_direct_lili` | 未実行（直答の結果から回さないことを勧めた —— 下） |

## v55 の停止（2026-10-16）と v57 の直し

- **1 回目**: HF のダウンロードが `429 Too Many Requests`（3 本並列の DL・xet の CDN）→ v57 で並列を 4 に絞り、429 なら 120 / 240 / 360 s 待って再試行
- **2 回目**（ユーザーの貼った出力）: サーバは起動した（220 s・窓 86,016 で最大同時 95.6・**KV の報告値 8,226,474 トークン** = 27B の G4 の 1.6M の ~5 倍）。思考の preflight は 3 seed とも `reasoning_tokens 63`（予算 64 で止まっている）・**content が空**・`completion_tokens 1024`・finish length → assert で停止
- **読み**: 予算は効いていて、思考を閉じた後の ~960 トークンが答えとして返っていない。候補は 2 つで、手元の記録では区別できない（Drive に preflight の全文もサーバのログも同期されていなかった）:
  1. **強制で `</think>` が入った後、モデルが `<think>` を開き直す** → parser（`deepseek_r1` の派生）は出力の最初の `<think>` で切り、その後に `</think>` が無ければ全部を思考に入れる → 答えが空。usage の reasoning_tokens 63 は、vLLM の数え方（出力の `<think>` から数える）と合う
  2. 閉じた後に、復号すると空になるトークン（特殊トークン）を出し続ける
  - 確かめたこと: `<think>`（12）・`</think>`（13）は特殊トークンではない（`special: false`）→ 文字列から消えて parser が見失う経路は無い
- **v57 の直し**: ①bolt の要求に `logit_bias {"12": -100}`（prompt が `<think>\n` で思考を開いているので、出力に `<think>` は要らない —— 候補 1 を潰す・config が変わるので RUN_ID は `_v2`）②preflight の合格に「答えに 2, 3, 5 が並ぶ」を足す（候補 2 の空の列で通さない）③**assert の前に** `bolt_preflight.<session>.json` へ生の出力を保存: 予算 64（禁止あり）・予算 64（禁止なし = v55 と同じ）・予算なし（4,096）の 3 つで、token id の頭と末尾・`<think>` / `</think>` の位置・思考と答えの頭と末尾・usage
- 次の起動で読むこと: 禁止なしの例で `<think>` を開き直していれば候補 1 が確定・禁止ありで通れば v57 で本測定に進む。予算なしで自然に閉じて答えるかも記録する（本番で予算に当たらない試行の振る舞い）
- 実施前レビュー: v57 の差分は preflight の診断・要求の 1 項目・DL の再試行で、v55 のレビューの範囲の中 → 通していない（CPU テスト 379 passed）

## 実施前レビュー（pre-run-reviewer・2026-10-16）

- 判定: 修正後に投入。🔴 1 件（同じ根で 2 か所）・🟡 2・🟢 3
- 🔴 **nightly の usage の reasoning_tokens は bolt で 0**（template が `<think>\n` を prompt 側に置き、`count_reasoning_tokens` は出力の `<think>` から数える）→ 思考の preflight の `0 < _rt` が 3 seed とも落ち、setup を払った後に必ず止まる／投機の preflight は 0 で素通りする → **直した**: 0 でも思考の文字列を /tokenize で数え直す・投機の preflight も bolt は数え直して `0 < _rt` と答えの有無を条件に（テストに 1 件追加）
- 🟡 試行ごとの reasoning_tokens も 0 で保存され、think_cut 系の summary が 0 に張り付く → direct.py は変えず（既存 run の config の sha を動かさない）、事前登録の「記録」に「raw から数え直す」と書いた
- 🟡 EN が無い → この README（レビューの最中に書いた）
- 🟢 3 件は取り込んだ: max_position_embeddings を llm_config も見る・0.32 の統計の行（間に Preemptions などが入る）を拾う正規表現・chat template の sha も assert
- 確かめられなかった点（未検証として扱う）: G4 でのサーバの起動時間（b12x の JIT・起動待ちの上限 2,400 s）・mamba-cache-mode align と同時 32 で状態が KV を圧迫するか（起動後の max_concurrency を見てから速度を読む）・plugin の parser が thinking budget の token id の初期化より先に読まれるか（直した preflight で止まる）・投機 ＋ 予算が実機で 68 以下に収まるか
- 確かめたこと（レビューの記録）: nightly の wheel の METADATA（torch 2.13.0・flashinfer 0.7.0.post1・b12x 1.5.1）・`uv pip compile` で解決できる・引数（--linear-backend など）と `NemotronH_Omni_Reasoning_V3`・`LiLiCorrDraftModel` が wheel にある・parser / template の sha が HF の固定 revision と一致・最長のプロンプトが窓に収まる

## v57 の停止の原因（2026-10-17）と v58 の直し

- **生の出力**（`runs/colab (1)/strat65h1_bolt_direct_t61k_v2/bolt_preflight.1792138820.json`・1 回書きの `_n1_..._v2` も同じ）: 予算 64 の 2 例（禁止あり / なし）とも、**token id の 63 番目（= 予算に当たった位置）から最後まで id 0（`<unk>`）**。`</think>`（13）も `<think>`（12）も一度も出ない。予算なし（4,096）では id 0 は出ない（思考は 4,096 で閉じずに length）
  - → EN の候補 1（`<think>` の開き直し）も候補 2（空になるトークン）も外れ。v57 の `<think>` の禁止は効きも害もない（残した）
- **機構**（vLLM 77154ca のソースを読み、該当の kernel を numpy の fp32 で再実装して再現 —— [topp_split_sim_77154ca.py](topp_split_sim_77154ca.py)）:
  1. V2 runner の予算（`vllm/v1/worker/gpu/sample/thinking_budget.py`）は、予算に当たると強制トークン（`</think>` = 13・tokenizer で確認）の logit に **1e9** を書く（logits は fp32 に写してから）
  2. 続く top-p は、top_k なし・p < 1・batch ≤ 64 の行を **split の経路**（`_topp_sb_*`）で処理する。pivot の logit を `log(pivot) + log Z + M` で出すが、**M = 1e9 では fp32 の刻みが 64** なので `1e9 − 7.7` が `1e9` に丸まる
  3. 残す条件は厳密な `x > pivot_logit` → 強制トークン自身（1e9）も切られ、行が全部 −inf → 標本化の argmax が **id 0**。`</think>` が出ないので次の位置もまた強制 → 0 が続く
  - 再現: 正規の logit（N(0, 3)・131,072 語）の id 13 に 1e9 → 残る語 **0**／1e6・1e5・1e4・1e3 → 残る語 1（強制トークンだけ）／強制なし → 10,493 語（通常の top-p）
  - **27B（Kaggle の本番・Colab の各腕）は踏まない**: top_k 20 があり、split の経路（p だけの行）を通らない。踏むのは「top_k なし ＋ top_p < 1 ＋ thinking_token_budget」の組（bolt の card の sampling）
- **v58 の直し**: install の後に venv の `thinking_budget.py` の強制値を `1.0e9` → `1.0e4` に置き換える（1 か所を assert・`ENV["force_patch"]`・install の印 `nightly:…+force1e4` → config が変わるので RUN_ID `_v3`）。1e4 なら fp32 の刻みは ~1e-3 で pivot は M − 7.7 に残り、他の語は exp(−1e4) = 0 で出ない。V1 runner の同じ値（`thinking_budget_state.py`）は bolt では使わない（`VLLM_USE_V2_MODEL_RUNNER=1`）ので触らない
- 確かめていないこと（未検証）: GPU の Triton で同じ丸めが起きること（numpy の fp32 での再現と、観測の形 = 予算の位置から 0 が続く、の一致まで）。v58 の preflight（予算 64 で閉じて答えに 2, 3, 5）が通れば確定する
- CPU テスト: 380 passed / 0 failed（v58 で 1 件追加: patch の文字列・印・V2 runner）。実施前レビューは通していない（差分は install の後の 1 行の置き換えで、v55 のレビューの範囲の中 —— v57 と同じ扱い）
- **費用**: v55 / v57 で setup ~0.2h × 6 本の停止（~10 units 級）を払った。v58 は 1 本目（直答）を先に回して preflight を通るのを見てから 2 本目を回すと、外れたときの損が 1 本分で済む

## 結果（v58 直答・2026-10-17）

一次データ: Drive の `runs/colab (1)/strat65h1_bolt_direct_t61k_v3/`（`summary.json`・`vllm_series.*.json`・`raw/*.json.gz`・`bolt_preflight.*.json`・`run.log.*`）。思考のトークンは Bolt の tokenizer（revision c6cc2e8）で数え直した（usage の reasoning_tokens は 0 —— 実施前レビュー）

- **予算の patch は効いた**: preflight は 1 回目で通過（予算 64 → `</think>` が位置 63・答えに素数の列・finish stop）・本測定の raw に `<unk>` 0 件 → **v57 の原因は「強制値 1e9 の大きさ」までは実機で確定**。split top-p の経路そのものは切り分けていない（1e9 に依存する別の fp32 の経路でも同じ観測になる —— 即時監査。確定させるなら未 patch で top_p 1.0 か top_k ありの preflight を 1 回）。禁止あり / なしの 2 例は token id の列まで同一 → `<think>` の禁止は無関係とも読める
- **主（直答）: raw 1 / 33**（当たりは 2ba387bc だけ）対 27B 18.0 / 33 → **事前登録の「≤ 9 → 見送り」**
- **速度比 R = 1.88**（running ≥ 24 の最初の 67 点の平均 1,462.7 tok/s ÷ 27B の 776）・ピーク 1,645・同時の最大 32・KV の使用率の最大 16.4%（KV は余っている）
- 1 試行（解析のやり直し込み）の生成 74.4k トークン（中央値 63.0k・最大 131k）・解析率 0.826（1 回目 0.739）・要求 58 本で計 342 万トークン
- **思考の終わり方**: 最後の試行 46 本のうち **36 本（78%）が上限 61,440 で打ち切り**（中央値 61,439・全 58 試行では 47）。打ち切られた 36 本は正解 0（解析できない 8 本は行の長さが揃わない盤面で、解析器が当たりを隠しているのではない）。最後の 2 万字の一意の行の割合は中央値 0.98 → **言えるのは「字句単位の長い繰り返しではない」まで**（この指標は盤面の行の書き出しを数えてしまい、自然に閉じた本の方が低い 0.83 —— ループの計器として機能していない。8f215267 の末尾ではモデル自身が「I'm going in circles.」と書いている → 意味の上での堂々巡りは否定できない）。`maybe` 4,221・`Actually` 3,428・`Wait` 2,306 回
- **負けの帰属（即時監査で訂正）**: **思考を自然に閉じた 10 本も正解は 1**（27B が当てたタスクに限っても 1 / 7）→ 打ち切りは負けの経路の一つで、考え切っても外している = 能力の不足が主。「上限で切られたから外れる」とは言えない
- **トークンあたりの当たり**: Bolt 1 / 3.42M ≈ 0.29 / 100 万トークン 対 27B 18 / 2.24M ≈ 8.0 → **~1/27**。速度 1.88 倍を掛けても、同じ G4 時間の当たりは 27B の **~1/15**（**桁の目安**: Bolt は当たり 1 件の点推定で 95% 区間は 0.03〜5.6 件・27B の h1 は 27B の当たりで層を作った in-sample で上限寄り → Bolt に不利な向きの偏り。判定は変わらない: 当たり率が 9/33 でも 1 以下になる確率は ~4e-4）
- 判定: **見送り（SOFT・適用範囲「Nemotron 3.5 Bolt 24GB 版・直答・思考 61k・enable_thinking・top_k なし（card）・`<think>` の logit_bias −100・同時 32・FP8 KV・vLLM 77154ca ＋ 予算の強制値の patch・G4」）**。27B との差はモデル・sampling・vLLM の版・強制値・logit_bias が同時に動いている（採否には効かない）。ユーザーの期待（「精度が若干下がって速度が上がる」）のうち速度は当たり（1.88 倍）、精度は「若干」ではなく ~1/18
- 再開条件: ARC で後学習した Nemotron 系の重みが出たとき。~~思考を短くする設定（`medium_effort`）で当たりが戻るなら~~ **根拠不足で外す（即時監査）**: 自然に閉じた本でも 1 / 10 → 打ち切りを減らしても当たりは戻らない見込みのほうがデータと整合。public eval の汚染の疑い（Nemotron-RL-ARC）は、当たりが低いので問題にならなかった
- **上限を上げれば届くか（ユーザーの問い 10-17「いいところまで思考が進んでいたら、速いので上限を高くするのも手」）→ 届く見込みは薄い**: 強制の答えも含めた 46 本のうち、**出力のサイズが合うのは 19 本（41%）**・完全一致 1・サイズが合いセルの 9 割以上が一致 8（入力の写しでも高く出る近さを含む）。27B（h1 の一部 17 本）はサイズ 16 / 17・完全一致 13 → Bolt は規則の見立ての段階で外れている（上限を延ばす交換は見送り）
- ユーザーの補足（10-17）: 公式の位置づけは「Qwen3.8 27B の 4 bit と Qwen3.6 35B-A3B の 4 bit の間」だったはず（**ユーザーの記憶・未確認**）→ 難問では 27B より弱い、という今回の結果と同じ向き
- ユーザーの判断（10-17）: **見送りで合意**
- **1 回書き・LiLiCorr は回さないことを勧める**: 1 回書きの事前登録（≤ 8 で見送り）に対し、同じモデルの直答が 1 / 33。~~27B では直答と 1 回書きの当たりは同じ桁~~ **根拠を差し替え（即時監査）: 弱いモデルで経路を替えた効きは exp027 の A3B で ~1.7 倍（直答 4.0 → ゲーム 6.7・120 推定）→ 1 → 13 には ~13 倍が要り、見込めない**。LiLiCorr は速度だけの副で、主が見送りなら読む意味が無い（各 ~10 units の節約）

## 即時監査（agent・2026-10-17・v58 直答の結果）

| 指摘 | 処置 |
|---|---|
| 主の数字（raw 1/33・18.0・R 1.88・打ち切り 36/46・~1/27・~1/15）は一次データで再現・判定は揺れても動かない（P(≤1 \| 9/33) ≈ 4e-4） | 維持 |
| 「ループではない」は計器が機能していない（盤面の行を数える・自然に閉じた本の方が低い）・8f215267 は「going in circles」 | 受け入れ → 「字句の長い繰り返しではない」までに限定 |
| 負けを打ち切りに帰属しすぎ: 自然に閉じた 10 本も 1/10（27B が当てたタスクで 1/7） | 受け入れ → 帰属を「能力の不足が主」に訂正・ヘッダ・results・handoff も直した |
| 再開条件「medium_effort で戻る」は根拠不足 | 受け入れ → 外した・ideas の該当項目の優先度を下げた |
| v57 の原因を「確定」は言い過ぎ（patch は 1e9 の大きさが原因までしか示さない・split top-p の経路は未切り分け） | 受け入れ → 本文・results・handoff を「大きさまで確定・経路は未切り分け」に。切り分ける追試（未 patch で top_p 1.0 / top_k あり）は Bolt が見送りなので行わない（他のモデルで top_k なし ＋ 予算を使うときに preflight で踏む —— guardrails に 1 行） |
| ~1/15 は点推定（当たり 1 件）・27B 側は in-sample で上限寄り | 受け入れ → 桁の目安と明記 |
| 適用範囲に logit_bias・top_k なし・同時 32・FP8 KV が漏れている | 受け入れ → 追記 |
| 1 回書きを回さない根拠が 27B の比の外挿 | 受け入れ → 弱いモデルの経路替えの効き（exp027 の ~1.7 倍）に差し替え。結論は同じ |
| 事前登録の「記録」の KV の実容量・exp027 の A3B との差・空の止まりが結果に無い | 一部受け入れ → 空の止まりは 0（summary）。KV の実容量と A3B との差は、見送りで速度の腕として続けないため出さない（再開するなら同時 64〜96 で R と一緒に測る） |
