# exp016 — ゲームの serving を SGLang に（G4 で精度と prefix の全外れの率）【1 回目 損あり → tools の描画を揃えた 2 回目 損なし → L4 の commit へ】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。関連: [ideas](../../wiki/experiments/ideas.md)「ゲームの serving を vLLM から SGLang に替える」（wheel の確認の結果）・[exp015](../exp015/README.md)（vLLM の上の速度の手は薄い・MTP の腕でターンの 56% が prefix の全外れ）・[exp012](../exp012/README.md)（L4 の詰まりの主因は全外れの再 prefill）

## 背景と目的

- 律速はゲームの本数（AN006）。vLLM 0.30 の上の速度の手（INT4・MTP・TP2 × 2）は薄い（exp015）。L4 の詰まりの主因は、KV の追い出しの後の prefix cache の全外れ（vLLM の mamba の 'align' は「ブロック境界まで当たるか全外れか」の 2 値）
- SGLang の mamba の radix cache（`--mamba-radix-cache-strategy extra_buffer`）は中間の状態を持てる方式で、全外れの率そのものを変えうる
- ユーザー決定（2026-10-08）: wheel の確認から進める → 確認済み（下）→ 「G4 用の SGLang の腕の notebook の準備に進めてよい」

## GPU なしで確かめたこと（2026-10-08・詳細は ideas）

- `huikang/arc3-sglang-v0520`（sglang 0.5.20・cp312・torch 2.13 cu130・197 wheels）
- `sglang_kernel` 0.4.7 の共通カーネル: fatbin 39 個すべてに sm_89（L4）の SASS
- `flashinfer_jit_cache` 0.6.18: 汎用の module に sm_89 の SASS・Qwen3.8-27B の full attention（head_dim 256）× bf16 q × FP8（e4m3）KV の decode / prefill が事前ビルドにある
- `sglang` 0.5.20: `Qwen3_5ForConditionalGeneration`・tool parser `qwen3_coder`・reasoning parser `qwen3`・`--mamba-radix-cache-strategy`（no_buffer / extra_buffer）・GDN の層は sm_89 では triton 実装
- 思考の予算: 要求の `max_thinking_tokens` → custom logit processor（`thinking_budget`）の経路がある。**有効にする起動フラグなどの細部は未確定** → preflight で確かめる
- 未確認: FP8 の block 量子化の重みの行列積の sm_89 の経路（triton の見込み）・triton の JIT が Kaggle で通るか・速度
- 注: このセッションでは SGLang のソースを読む途中で安全分類器の誤検知による中断が続いた → ソースを追う作業は打ち切り、不明点は notebook の preflight で確かめる方針にした

### 実装のために足した確認（2026-10-08 午後・同じ wheel・起動引数の定義と OpenAI 互換の層だけを grep）

- 起動引数（`srt/arg_groups/fields/`）: `--enable-cache-report`・`--mamba-radix-cache-strategy`（auto / no_buffer / **extra_buffer** / extra_buffer_lazy）・`--kv-cache-dtype fp8_e4m3`・`--context-length`・`--max-running-requests`・`--enable-custom-logit-processor`・`--attention-backend`。`--disable-cuda-graph` は CLI に無い
- **思考の予算**: 要求の `max_thinking_tokens` は `--enable-strict-thinking`（思考中の token の絞り込み・別の挙動）が要る → 使わない。chat の要求は `custom_logit_processor`（直列化したクラス）と `custom_params` を受け、`--enable-custom-logit-processor` で有効。組み込みの `Qwen3ThinkingBudgetLogitProcessor` は**旧 Qwen3 の語彙の id**（151667 / 151668）で Qwen3.8 には使えない → 重みの tokenizer から id を取ってサブクラスを作る
- **組み込みの予算のクラスは毎ステップ・毎要求で prompt + output の全トークンをリストに組み直して走査する**（ゲームの prompt は ~26k・最大 ~100k）→ 同時 32 で decode を遅らせうる。出力だけを数える `__call__` に差し替えた（生成のプロンプトが `<think>` で終わるので出力の長さ = 思考の長さ・vLLM の `thinking_token_budget` と同じ数え方）
- **usage の形が vLLM と違う**: `reasoning_tokens` は `completion_tokens_details` でなく usage の直下。cached は 0 のとき `prompt_tokens_details` ごと省く → ハーネスをそのまま使うと思考のトークン（`turns_think_cut`・持ち越しの率）と全外れ（0 が None になる）が記録されない → `game.usage_tokens` で吸収
- assistant の `reasoning_content` は要求のモデルにある（`ChatCompletionMessageGenericParam`）。ログ: `Prefill batch, #new-seq, #new-token, #cached-token, token usage, #running-req, #queue-req` / `Decode batch, #running-req, … gen throughput (token/s)`
- wheelhouse（Kaggle の dataset）: `requirements.lock.txt`（204 パッケージ・wheel はすべてある）＋ lock の外に `flashinfer_jit_cache`・`cuda_tile`

## 設計（build_colab v20・実装済み）

- notebook: [build_colab.py](../exp007/build_colab.py) v20 → `exp007/notebooks/exp007_colab_v20_sgl.ipynb`（PRESET `rep32_game_sgl_k2` を焼いたもの）。CPU テスト: exp007 166・game 100（偽の SGLang で preflight の関門がそれぞれ落ちること・予算のクラスの強制の順（overlap の 1 トークンの遅れあり / なし）・wheel の名前の直し・ログの系列の解析を含む）
- RUN_ID `rep32_q27b_game_e2_b48k_sgl_fp8kv_k2_v1`（`exp011/runs/colab/`）。PRESET は `rep32_game_k2`（vLLM の FP8 の対照）と **ENGINE だけ**が違う（rep32 × 2・k = 2, 3・思考 8k / ターン 12,288 / エピソード 49,152 / 20 ターン）。MAX_HOURS だけ 3.0 → 3.5（install と起動の分・config のハッシュの外）。処理としてはほかに、予算の実装（自前の logit processor 対 vLLM の `thinking_token_budget`）・思考を送るキー・game.py の版が違う

| 部分 | 中身 |
|---|---|
| install | `huikang/arc3-sglang-v0520` を kagglehub で取り、`/content/sglang_venv`（uv・py3.12）に `--no-index -r requirements.lock.txt ＋ flashinfer_jit_cache` で入れる（vLLM の venv に触らない・失敗したら止める）。**Kaggle の dataset はファイル名の `+` を落とす**（`torch-2.13.0cu130-…`）→ `+` を戻した名前の symlink の dir を find-links にする（`ENV.sgl_wheels_renamed`） |
| サーバの起動 | `python -m sglang.launch_server`・`--max-running-requests 32 --context-length 110592 --kv-cache-dtype fp8_e4m3 --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-cache-report --mamba-radix-cache-strategy extra_buffer --enable-custom-logit-processor`。variant 0 が起動しなければ `--attention-backend triton`（どちらで動いたかは env の `server.variant`）。G4 の assert |
| 思考の予算 | 起動前に、サーバの venv で tokenizer から `<think>` / `</think>` / 改行の id を取り、出力の長さで数えるサブクラスを dill で直列化（`ENV.thinking_budget_ids`・スクリプトの版 `clp_sha` は config に入る）。overlap scheduling で processor から見える出力が 1 トークン遅れるので、要求ごとに状態を持って 改行 → `</think>` を 1 回ずつ強制する（遅れを見込み 1 つ手前から）。要求ごとに `custom_logit_processor` ＋ `custom_params.thinking_budget`（ターンの予算）。直列化した文字列は config のハッシュの外（RCFG には `"@thinking_budget"` を置き、`game.turn_extras` が差し替える） |
| preflight（だめなら止める・`ENV.sgl_preflight`） | ① 予算 64 で `reasoning_tokens`（`</think>` 込み）が 1〜66 かつ content に `</think>` が無い（二重の強制を検出） ② 実タスクの 2 ターン目（道具の出力を返した後）で cached > 0 ③ tool call が `python` として解析される（seed を替えて 3 回まで）④ 前のターンの思考を `reasoning_content` で渡した要求と渡さない要求の prompt の差 ≥ 思考のトークンの 0.5 倍（持ち越しが黙って落ちない・tool の履歴が描画できる） |
| ハーネスの shim（game.py `d2ea523d3aff`） | `engine: "sglang"` のとき: 思考を **`reasoning_content` だけ**で送る（両方は送らない —— 二重に描画される経路を作らない）・予算は `turn_extras`・usage は `usage_tokens`。vLLM の経路は送る JSON も記録も従来と同じ（CPU テストで既定の挙動を固定） |
| 記録 | ターンごとの `cached_tokens`（全外れ = 0）・`sglang_series.<session>.json`（Prefill の new / cached・Decode の running / usage / gen tok/s）・`sglang.log.head` / `.tail` / 全体の gz・env（probe・起動の行・preflight） |

## 事前登録（2026-10-08・結果の前に固定）

> 既存記録の grep（`grep -rln -E "sgl_k2|rep32_game_sgl|sglang_series|Qwen38ThinkingBudget|enable-cache-report" wiki/ experiments/*/README.md <memory>/`）: handoff とこの EN だけ（どちらも今日の計画の記述）。SGLang の腕を回した記録は無い

- **物差し**: exp015 と同じ。FP8 の 4 本（k = 0..3・vLLM）。統計量 S = タスクで足した「腕の 2 本の top-2 − FP8 の 4 本から作る 6 組の top-2 の平均」（[analyze_arms](../exp015/analyze_arms.py) の入れ替え検定・20,000 回・片側 p）。副指標: 正解のエピソード数で同じ検定。主の差は**同じ k の FP8 k23（top-2 24.00・正解のエピソード 32 / 64）**との差
- **損なし → 土曜のリセット後に L4 の commit（速度・全外れの率）へ**: FP8 k23 との top-2 差 ≥ −2 **かつ** S と正解のエピソードの検定がどちらも p > 0.10
- **損あり → この組（sglang 0.5.20・G4・この checkpoint）は使わない**: 差 < −2 **かつ** S か正解のエピソードのどちらかで p ≤ 0.10
- それ以外は判定不能 → 保留（rep32 × 2 の 2 回目 k = 4, 5 を足すかを、L4 の枠と一緒に決める）。−2 の線は FP8 どうしでも ~19% で越える
- **run が無効になる条件**（精度の判定をしない・直してやり直す）: preflight のどれかで停止／content に `</think>` を含むターンが全ターンの 1% を超える（raw から事後に数える・予算の強制の崩れ）／`turns_extras_not_first` > 0（予算の経路が 400 で外れた = 別の腕）／`reasoning_carry_ratio` < 0.8（持ち越しが落ちた = exp011 の関門と同じ線）／variant 1（triton）で動いた場合は精度は読むが速度は読まない
- **記述（判定に使わない）**: turn ≥ 1 の全外れの率（cached = 0）と当たりの割合（cached / prompt）。参考に並べるのは vLLM の INT4 単独 0.071 / 0.768・MTP 0.559 / 0.325（**別の重み・別の腕で 1 因子の比較ではない**・FP8 単独の記録は無い）。G4 は KV に余裕があり（FP8 k23 の KV 最大 54%）、追い出し由来の全外れはそもそも少ない見込み → G4 の全外れの率で SGLang の利得は読まない。読むのは「前のターンの生成まで当たるか」（vLLM は exp012 で当たらない）＝当たりの割合が vLLM の ~0.77 を明確に超えるか。速度: Decode の gen tok/s（running ≥ 16 の中央値）を FP8 k23 の 499.8（running ≥ 16）/ 642.8（= 32）と並べるだけ
- `turns_think_cut` の率も並べる（予算の強制の仕方が vLLM と違う: 改行 → `</think>` を強制。FP8 k23 は 142 ターン）
- game.py の版: 腕は `d2ea523d3aff`・FP8 k23 は `4916196fff6c`。差は SGLang の経路だけで、vLLM の経路の挙動は CPU テストで同じと確かめた（同じ版どうしの比較ではないことは記録しておく）
- 注: preflight が rep32 の先頭タスクの turn 0 の prefix を radix cache に入れるので、本番のそのタスクの turn 0 の cached は膨らむ（判定・記述とも turn ≥ 1 で読むので効かない）
- この計器に負けうる経路は写るか: 写る（テンプレート・parser・予算・持ち越しの崩れは top-2 と正解のエピソードに出る・持ち越しは carry の率でも見える）。**写らないもの**: L4（sm_89）のカーネルと速度・KV の詰まり・Kaggle での triton の JIT

## 実施前レビュー（`pre-run-reviewer`・2026-10-08）

- 判定: **修正後に投入・🔴 2・🟡 2・🟢 3** → 🔴 2 件・🟡 2 件・🟢 2 件を直した（CPU テスト 162 → 166）
  - 🔴 Kaggle の dataset のファイル名から `+` が消えていて（`torch-2.13.0cu130`・`flashinfer_jit_cache-0.6.18cu130` など 5 件）、lock の `==2.13.0+cu130` に当たらず uv が必ず失敗する（レビューが uv の dry-run で再現）→ `+` を戻した名前の symlink の dir から入れる
  - 🔴 SGLang 0.5.20 は overlap scheduling が既定で有効で、processor から見える `output_ids` が 1 トークン遅れる → 当初の版は予算に達したとき 改行・改行・`</think>`・`</think>` を強制し、2 つ目の `</think>` が content と次のターンの履歴に入る（対照で予算に当たるのは ~24% のターン）。preflight ① の上限 68 はこれを通していた → 要求ごとの状態で 1 回ずつ強制・① を ≤ 66 に締め・content の `</think>` を検査・事前登録の無効条件に追加。`--disable-overlap-schedule` は L4 の本番の速度と揃わなくなるので選ばなかった
  - 🟡 予算のクラスが config のハッシュの外 → `clp_sha` を RCFG に／🟡 MAX_HOURS 3.0 では install と起動で最後のエピソードが始まらない恐れ → 3.5
  - 🟢 `uv venv --clear`（途中で止めた後の再実行）・ログの系列に `mamba usage` / `mamba num` / `full token usage` を足した。🟢 preflight が先頭タスクの turn 0 を cache に入れる → 事前登録に注記
- レビューが確かめた一致: vLLM の経路の挙動は v19 と同じ（exp012 の提出 notebook も engine を渡さず vLLM の経路）・対照の vLLM が generation_config から上書きしたのは temperature / top_k / top_p だけで、どれも要求で明示（レビューは「SGLang は既定で読まない」としたが、実際の sglang.log は `sampling_defaults: 'model'` で同じ 3 つを読んでいた —— 値が同じなので結果には効かない・即時監査）・`reasoning_effort` は template に渡し直される・assistant の `arguments`（文字列）は dict に直される・モデルの template は `reasoning_content` しか読まない
- 未検証のまま（G4 の初回で見る）: 1 トークンの遅れの実在（直した版は遅れ 0 / 1 のどちらでも正しく動くことを CPU で確認）・Colab の kagglehub が `+` の無い名前で展開するか（どちらでも動く）・G4 × FP8 KV × extra_buffer の起動・速度・`seed` が効くか。修正の差分は中程度（install と予算のクラス）で、再レビューには通していない

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| G4 1 回目（10-08） | `exp007_colab_v20_sgl.ipynb` | **INSTALL の最後で NameError**（`wh_dir`・レビューの 🔴1 を直したときに代入を消した。uv の install 自体は通った）→ 例外フックで解放。セル単位の未定義名の検査は vLLM の分岐の定義で通していた → SGLang の install の分岐をスタブで実際に通すテストを追加（CPU テスト 167）・再生成 |
| G4 2 回目（10-08） | 同じ notebook（session 1791430273） | **完走**: install 117 s・起動 321 s（variant 0）・preflight 4 つ通過・生成 58.3 分（対照 64.7 分）・32 / 32 タスク・エラー 0 → `exp011/runs/colab/rep32_q27b_game_e2_b48k_sgl_fp8kv_k2_v1/` |

## 結果（2026-10-08・[analyze_sgl.py](analyze_sgl.py) → `runs/sgl.json`）

### 有効性（事前登録の無効条件）

- preflight: ① 予算 64 → `reasoning_tokens` 66・content に `</think>` なし ② 2 ターン目 cached 4,096 / prompt 4,268 ③ `python` の tool call ④ 思考あり / なしの prompt の差 1,025 ＝ 思考 1,026 トークン
- content に `</think>` を含むターン 0 / 645・`turns_extras_not_first` 0・`reasoning_carry_ratio` 0.977・variant 0 → **無効条件に当たらない**
- 予算の強制は vLLM と同じ点で効いている: 予算に達したターンは vLLM が `reasoning_tokens = think − 1`（`</think>` を数えない）で 141 / 600、SGLang が `think + 2`（強制した改行と `</think>` を含む）で 110 ＋ `think + 1` 2 = 112 / 645。予算を超えたターンは 0。analyze_arms の `turns_reasoning_gt8000` = 102 はこの数え方の差（8,001〜8,002）で、超過ではない
- サーバ: `max_running_requests` が **30**（要求の 32 から mamba の状態の枠 151 で削られた）・KV **799,843 トークン**（vLLM の FP8 は G4 で ~1.63M）・空き 16 GiB。系列で `full token usage` 最大 0.99・`mamba usage` 最大 0.79。待ち行列の最大 27 は起動直後の Prefill の 1 行だけで、Decode の行では ≤ 3（32 本に枠 30 なので 2 は構造上いつも出る）・retract 0 件

### 精度（事前登録の判定）

| | FP8 k01（vLLM） | FP8 k23（vLLM・主の対照） | **SGLang k23** |
|---|---|---|---|
| top-2 | 22.67 | 24.00 | **20.17** |
| oracle | 22 | 23 | 19 |
| 正解のエピソード | 38 / 64 | 32 / 64 | **27 / 64** |
| 検証済み / false pass のエピソード | 48 / 10 | 46 / 14 | 46 / **19** |
| 終わり方（budget / finish / max_turns） | 13 / 48 / 3 | 18 / 43 / 3 | 12 / 48 / 4 |
| トークン / エピソード・平均ターン | 27,847・9.50 | 28,952・9.38 | 28,293・10.08 |

- FP8 k23 との差: top-2 **−3.83**・正解のエピソード −5
- 入れ替え検定（FP8 の 4 本が物差し）: S = −3.22（帰無の 5〜95% [−3.44, +3.36]）・**p 0.061**／正解のエピソード: −8.0・**p 0.034**
- **判定: 損あり**（差 < −2 かつ 正解のエピソードの p ≤ 0.10）→ 事前登録どおり、この組（sglang 0.5.20・G4・この checkpoint・この予算の実装）は使わない。**SOFT**（1 回の run・S 単独では p 0.061 で 10% の線の内側）
- タスク: FP8 の 2 run の top-2 がどちらも 1 なのに SGLang で 0 になったのは 5 タスク（4a21e3da・53fb4810・6e453dd6・edb79dae・eee78d87。エピソード単位の FP8 の正解は 3/4・4/4・2/4・4/4・2/4 で、4 本全部正解は 2 タスクだけ）。**うち 3 つ（6e453dd6・edb79dae・eee78d87）は exp015 の MTP 1 回目が落とした 4 タスクと同じ**、INT4 単独も edb79dae・eee78d87・53fb4810 を落としている。逆に FP8 の 3 run の中で SGLang だけが当てたのは e8686506（INT4 単独・INT4 ＋ MTP も 1 エピソードずつ当てている）
  - 読み（判定ではない）: 「FP8 以外の腕がそろって落とすタスク」がある。① FP8 の 4 本がこれらのタスクで上振れしている（k23 の 24.00 は 4 本の中の上側）② これらのタスクが数値の小さな違いに弱い（正解までの道が細い）のどちらとも合う。① なら「FP8 対 ほかの腕」の比較は全体に負の側へ偏る。**FP8 の 4 本を物差しにした FP8 以外の腕は 5 本すべてで S が負**（MTP 1 回目 −4.39・INT4 ＋ MTP −2.72・INT4 −3.72・MTP 2 回目 −0.89・SGLang −3.22・同じ物差しなので互いに独立な証拠ではない）。この「損あり」の規則が FP8 どうしで発火する率は約 12%（差 < −2 だけなら約 22%・即時監査が同じ帰無で測った）。MTP は top-2 差で 1 回目 −5.00 → 2 回目 −1.50（S では −4.39 → −0.89）で、2 回目はこれらのタスクを全部当てている
- false pass のエピソードが 19（FP8 10〜14）と多い

### 記述（判定に使わない）

| | FP8 k23（vLLM） | SGLang |
|---|---|---|
| Decode の gen tok/s（running ≥ 16 の中央値・点の取り方が違う → 下の注） | 499.8 | 673.6（時間加重 644・1.29 倍／平均では 1.08 倍） |
| 満員の gen tok/s | 642.8（running 32） | 705.4（running ≥ 30） |
| エピソードの壁時計の中央値 | 24.5 分 | 21.2 分（0.87 倍） |
| turn ≥ 1 の全外れの率 / 当たりの割合 | 記録なし（vLLM の INT4 単独 0.071 / 0.768） | **0.019 / 0.890** |

- SGLang は**前のターンの生成まで prefix に当たる**: 当たりの割合 0.89 は vLLM の INT4 単独（同じ G4・別の重み）の 0.77 より高い。Prefill の行の合計で cached 15.1M 対 新しく計算 2.1M。全外れはほぼ起きない（KV 0.99 まで詰まっても 1.9%）
- 速度は G4 の参考で、同時本数も 30 対 32 と違う（1 因子の比較ではない）。**1.35 倍は計器に依存する**（即時監査）: SGLang の系列は 40 decode ステップごとの点、vLLM は 10 秒ごとの点で、SGLang は速い区間の点が多い。時間で重みを付けると running ≥ 16 の中央値 644 対 500（1.29 倍）・平均 570 対 527（1.08 倍）、run 全体の生成トークン / 分では 1.08 倍。利得の大きさは **1.08〜1.29 倍の幅**で読む

### 次の手（SOFT）

- **判定どおり、SGLang は L4 の commit に持ち込まない**。判定の範囲は「sglang 0.5.20・G4・この checkpoint・この予算の実装・**このハーネスの shim（入力の描画）**」。prefix の当たり（0.89・全外れ 1.9%）は L4 の詰まりの主因に効く向き、速度は G4 で 1.08〜1.29 倍 → 損の判定が揺れの裾か入力の差だったなら取り逃がす利得は大きい
- **1 因子の対照になっていない**（即時監査）: turn 0 の prompt_tokens が全 64 エピソードで SGLang だけ **+11 トークン**（FP8 の k01 と k23 の差は 0）→ モデルが見る入力（system / tools / kwargs の描画）が同じでない。tool call のターンの content も SGLang は `"\n\n"`（426 / 645）・vLLM は `""` で、ハーネスはそのまま履歴に戻す
- **再開の条件（検証すべき問い）・優先順**: ⓪ **+11 トークンの出所と `"\n\n"` の扱いを CPU で特定する**（両方の engine の描画を同じ要求でトークン列で diff・テンプレートが lstrip するか）→ 差があれば揃えた版で回す（最も安く、損の候補として最初に切る）① **FP8 の追加の seed（k = 4, 5・vLLM）**: 物差しの上振れを確かめる（INT4・MTP の判定にも効く・SGLang の 2 回目より先）② SGLang の 2 回目（rep32 × 2・k = 4, 5・⓪ を揃えた版で・G4 ~1.2h）で、差が −2 以上に戻るか。どれも G4 の Colab で、Kaggle のクォータを使わない
- 損が本物で ⓪ でも消えないなら、候補の機序は sm_120 の FP8 KV の attention の実装の違い・GDN の triton 実装・サンプリングの経路（seed・top-k の実装）。G4 で FP8 KV を外した（bf16 KV）SGLang の腕で 1 因子ずつ切れる

## 再開の条件 ⓪: 入力の差の出所（2026-10-08・CPU・ユーザー「⓪はすぐ回して」・[render/](render/README.md)）

- HF の `Qwen/Qwen3.8-27B-FP8` の `chat_template.jinja`（sha1 `08a763ee5e33` = Kaggle の重みと一致）で、要求を手元で描画して記録の prompt_tokens と照合した
- **+11 の出所は system の tools の 1 行**: SGLang は要求の tools を pydantic の `model_dump()` で template に渡す → JSON に `"strict": false` と `"defer_loading": null` が入り、キーの順が `description, name` になる。この形で描画すると turn 0 は 6 / 6 タスクで記録と一致（vLLM の形でも vLLM の記録と一致）
- **それ以外の描画は同じ**: raw から game.play と同じ規則で全ターンの要求を組み直すと、記録との差は vLLM 138 / 138・SGLang 149 / 149 ターンで 0（8 タスク）。tool call のターンの content `"\n\n"` は template の `render_content(...)|trim` で消える・思考の持ち越しは両方とも `reasoning_content` として描画される（vLLM は `reasoning` を内部で読み替えている）
- → 1 回目の SGLang の腕は「エンジン ＋ **毎ターンの system の tools の定義が少し違う**」の 2 因子。損の候補として、数値の経路（FP8 KV・GDN・サンプリング）と並ぶ
- **直し方**: template の `{{- tool | tojson }}` の 1 行を、tools を vLLM の形（`type` / `name, description, parameters`）に組み直してから tojson する式に替え、SGLang に `--chat-template` で渡す。public eval の 120 タスク × tools の形 3 通り（SGLang の dump・defer なし・vLLM の形）で、元の template ＋ vLLM の形と**文字列で完全一致**（不一致 0）

## 追試 v21: ① FP8 の追加の seed ② tools を揃えた SGLang の 2 回目（2026-10-08・G4 × 2 本並列で完走）

> 既存記録の grep（`grep -rln -E "rep32_game_k4|sgl_tf|fp8kv_k4_v1|chat_template_fix|TEMPLATE_FIX" wiki/ experiments/*/README.md <memory>/`）: exp015 の MTP の 2 回目（`mtp3_fp8kv_k4_v1`・別の腕）だけ。FP8 の k = 4, 5 と揃えた SGLang の run は無い

- notebook v21（[build_colab.py](../exp007/build_colab.py)・CPU テスト exp007 175 / game 100）: `exp007_colab_v21_fp8_k4.ipynb`（PRESET `rep32_game_k4`・vLLM の FP8・k = 4, 5・G4 ~1.2h）／`exp007_colab_v21_sgl_tf_k4.ipynb`（PRESET `rep32_game_sgl_tf_k4`・SGLang ＋ 直した template・k = 4, 5・G4 ~1.2h）。G4 × 2 本並列でよい
- SGLang の腕の変更: `--chat-template`（起動前に重みの template から 1 行だけ替えて書く・sha1 を env に）・RCFG に `chat_template_fix`・**preflight ⑤**: 実タスクの turn 0 の prompt_tokens が「元の template ＋ vLLM の形の tools」をサーバの venv の tokenizer で描画した数と一致しなければ止める。ほかは 1 回目と同じ（予算のクラス・preflight ①〜④）

### 事前登録（結果の前に固定）

- **物差しを FP8 の 6 本（k = 0..5・3 run）にする**。統計量 S6 = タスクで足した「腕の 2 本の top-2 − FP8 の 6 本から作る 15 組の top-2 の平均」・入れ替え検定はタスクごとに 8 本（FP8 6 ＋ 腕 2）を交換可能とみなす（20,000 回・片側 p）。正解のエピソード数でも同じ。主の差 D = 腕の top-2 − FP8 の 3 run の top-2 の平均
- **② 揃えた SGLang**（判定の対象）: 損なし = D ≥ −2 かつ S6・正解の検定がどちらも p > 0.10 → L4 の commit（速度・全外れの率）へ／損あり = D < −2 かつ どちらかの p ≤ 0.10 → SGLang は閉じる（SOFT・範囲: sglang 0.5.20・G4・この checkpoint）／それ以外は判定不能。無効条件は 1 回目と同じ ＋ preflight ⑤
  - 副指標（判定に使わない）: 同じ k の FP8 k45 との top-2 差・1 回目（揃えていない・k23）と 2 回目の 4 本をまとめた S6（2 回目は template も違うので、まとめた値は参考）
- **① FP8 k45**（物差しの確認・それ自体の採否は無い）: FP8 の 3 run の top-2 を並べる。k23 の 24.00 が上側の裾か（k45 ≤ 22 なら「1 回目の対照が上振れ」の向き）。既存の腕（INT4・INT4 ＋ MTP・MTP 2 回・SGLang 1 回目）の S6 を記述として再計算する（**既存の判定は書き換えない**・変わるなら VN の材料）
- この計器に負けうる経路は写るか: 写る（top-2・正解のエピソード）。写らないもの: L4・速度の 1 因子の比較（同時本数が 30 対 32）
- 物差しの版: FP8 k45 の game.py は `d2ea523d3aff`、k01・k23 は `4916196fff6c`。差分は SGLang の経路と `reasoning_tokens` の読み方の fallback（記録だけ）で、vLLM の経路の挙動は同じ（実施前レビューが差分で確認）

#### 実施前レビュー（`pre-run-reviewer`・2026-10-08・v21）

- 判定: **投入可・🔴 0・🟡 0・🟢 3**。② の config は前回の SGLang と `k_offset`・`chat_template_fix` だけが違う。SGLang の template の読み込み（`.jinja` の前処理・描画に失敗したときの平らな形での再描画）を通しても、直した template ＋ SGLang の形は元の template ＋ vLLM の形と 120 タスク・645 ターンで不一致 0。transformers 5.12.1 で `PF_RENDER` を実行すると bf45cf4b で 3,119（vLLM の記録 3,119・SGLang の 1 回目 3,130）→ ⑤ は通る見込み
- 処置: 🟢 物差しの game.py の版の注記 → 上に追加／🟢 ⑤ はトークンの数だけ（列の sha は記録しない・CPU で文字列一致を確認済み）→ 直さない／🟢 S6 の解析コードが未実装 → run の後に analyze_sgl.py へ足す
- 未検証のまま: G4 での `--chat-template` 付きの起動・⑤ の実機での通過・2 本並列で G4 が 2 台取れるか
### v21 の結果（2026-10-08・[analyze_v21.py](analyze_v21.py) → `runs/v21.json`）

- 実行: ① FP8 k45（`rep32_q27b_game_e2_b48k_fp8kv_k4_v1`・variant 0・KV 1,627,282・生成 59.9 分）② 揃えた SGLang k45（`rep32_q27b_game_e2_b48k_sgl_tf_fp8kv_k4_v1`・起動 321 s・preflight ①〜⑤ 通過・⑤ は turn 0 = 3,119 = vLLM の描画・生成 63.4 分）。どちらも 32 / 32 タスク・エラー 0
- 有効性（②）: `</think>` の漏れ 0 / 601・`turns_extras_not_first` 0・carry 0.972・variant 0・⑤ 一致 → **無効条件に当たらない**

| | FP8 k01 | FP8 k23 | **FP8 k45** | SGLang k23（1 回目・tools の描画が違う） | **SGLang k45（揃えた）** |
|---|---|---|---|---|---|
| top-2 | 22.67 | 24.00 | **24.50** | 20.17 | **24.00** |
| oracle | 22 | 23 | 24 | 19 | 24 |
| 正解のエピソード | 38 | 32 | 35 | 27 | **36** |
| 検証済み / false pass のエピソード | 48 / 10 | 46 / 14 | 46 / 11 | 46 / 19 | 49 / 13 |
| 平均ターン・トークン / エピソード | 9.50・27,847 | 9.38・28,952 | 8.98・27,622 | 10.08・28,293 | 9.39・28,504 |
| turn ≥ 1 の cached = 0 の率 / 当たりの割合（**エンジンをまたいで比べられない**・下の注） | — | — | 0.17 / 0.71 | 0.019 / 0.89 | 0.000 / 0.77 |
| turn ≥ 1 の実質の全外れ（cached < 0.5 × 前の prompt・即時監査） | — | — | **17.2%** | 7.4% | **19.0%** |
| run 全体の生成トークン / 分 | 28,066 | 28,639 | 29,513 | 31,059 | 28,774 |

- **① 物差し**: FP8 の 3 run は 22.67 / 24.00 / 24.50（平均 23.72）。**k23 の 24.00 は上側の裾ではなかった** → 「物差しの上振れ」の仮説は支持されない
- **② 揃えた SGLang（事前登録の判定）**: D = +0.28・S6 +0.48（帰無の 5〜95% [−3.38, +3.02]・p 0.59）・正解のエピソード +1.0（p 0.67）→ **損なし → L4 の commit へ**。分解能は ~2 タスク（帰無の sd ~1.95・片側 90% の下限 ~−2.0）→ 言えるのは「2 タスクを超える損は見えない」まで。副指標: 同じ k の FP8 k45 との top-2 差 −0.50・**事前登録した副指標「SGLang の 4 本（1 回目 ＋ 2 回目）対 FP8 の 6 本」は top-2 −1.86（p 0.10）・正解 −7（p 0.16）**（template が違う run を混ぜた参考値・即時監査が計算）
- 既存の腕の S6（記述・**既存の判定は書き換えない**）: SGLang 1 回目 −3.36（p 0.055）／正解 −8（p 0.028）・MTP 1 回目 −4.52（p 0.012）・MTP 2 回目 −1.02（p 0.30）・INT4 −3.86（p 0.033）／正解 −9（p 0.014）・INT4 ＋ MTP −2.86（p 0.083）。6 本の物差しでも INT4 の損は残る
- **1 回目の損の読み**: 1 回目（tools の描画が違う）−3.36 → 2 回目（揃えた）+0.48。tools の 1 行の差が損の原因だった、という読みと**合う**が、**揺れとは分けられていない**: 2 run の差を直接入れ替え検定すると Δ top-2 +3.83・両側 p 0.14、config が k だけ違う MTP の 1 回目 → 2 回目でも +3.5 動いた（即時監査）。tools の描画は「原因候補」のまま
- タスク: SGLang だけが 1 回目に落とした 4a21e3da・6e453dd6 は 2 回目で当たった。**53fb4810（FP8 5/6）・edb79dae（FP8 6/6）は SGLang が 2 run とも 0/4**（INT4 も 0/2）、2 回目は a395ee82（FP8 4/6）も 0/2。合計の損なしはタスク単位の損なしを意味しない —— 数値の経路に弱いタスクで負け、ほかの勝ち（e8686506・97d7923e など）で相殺されている可能性は残る（事後の選択なので仮説どまり・L4 の commit で同じタスクを当てるかを記述として並べる）
- **速度（記述）**: run 全体の生成トークン / 分は 1 回目 1.08 倍・2 回目 0.97 倍（同じ k の FP8 との比・SGLang 2 本の平均は FP8 3 本の平均の 1.04 倍）→ **run 全体では 1 と区別できない**。一方 decode の系列の中央値（running ≥ 16）は 662 対 530 で 1.25 倍のままで、食い違いは未説明（64 エピソードを ~2 波で回すので run 全体の指標は最後の長いエピソードに支配される）。同時本数は SGLang 30 対 vLLM 32
- **prefix の当たり（記述・即時監査で訂正）**: 初稿の「vLLM 17% 対 SGLang 0%」は**計器の見かけ**。SGLang の radix cache は全エピソードに共通の system / tools の先頭（~896 トークン）をいつも持つので cached = 0 にならない（turn 0 の cached = 896 が 31 / 64）。vLLM の align は 1,568 刻みでしか当たらず外れれば 0。部分的にしか当たらなかった SGLang の 133 ターンは cached / 前の prompt の中央値 0.08 で実質は全外れ。**cached < 0.5 × 前の prompt で数えると SGLang 19.0% 対 vLLM 17.2%（< 0.1 × で 13.4% 対 17.0%）→ G4 では全外れは減っていない**。SGLang の 1 回目は同じ定義で 7.4% で、run 間でも 7 → 19% と動く。turn ≥ 1 で新たに prefill した量は 3.54M 対 4.12M（0.86 倍）。KV は SGLang 0.80M 対 vLLM 1.63M・SGLang は decode の点の 17.5% で full token usage ≥ 0.9 → 1 因子の比較ではない
- 残る機構: SGLang は前のターンの生成まで当たる（前の prompt ＋ 生成まで当たったターン SGLang 404 / 537・vLLM 1 / 511）。当たる位置が深いことと全外れが減ることは別の話で、後者は G4 では示されていない

### 次の手（SOFT）

- 事前登録の判定は「損なし → L4 の commit へ」。**ただし着手の根拠（利得の見込み）は即時監査で弱くなった**: G4 で速度は run 全体 ~1 倍・実質の全外れは減っていない（19.0% 対 17.2%）・KV は約半分（L4 では追い出しが SGLang に不利に出うる）。残る材料は「前のターンの生成まで当たる」（新たな prefill 0.86 倍）と decode の系列の 1.25 倍（未説明）だけ → **L4 のクォータを hybrid v2 と分け合う前に、残る天井 × 転移率を見積もり直す**（planning-and-records の着手の規則）
- L4 の commit をするなら: SGLang ＋ 揃えた template で、ゲームの速度（**エピソード / 時間 の 1 つ**）と全外れの率（**cached < 0.5 × 前の prompt**・cached = 0 は使わない）を vLLM の運用点（exp012・同時 24）と並べる。L4 の壁: sm_89 の kernel（共通カーネル・FP8 KV の事前ビルドはある）・triton の JIT・mamba の枠で同時本数が削られる（G4 で 32 → 30・L4 は KV も小さい）・TP4 の通信。計測リグの設計と事前登録は commit の前に別に書く
- 1 回目の損が tools の描画由来か揺れかを分けたいなら、揃えていない SGLang を k45 で回す（G4 ~1.2h）。L4 の判断には要らないので優先度は低い

## 即時監査（agent・2026-10-08）

| 指摘 | 処置 |
|---|---|
| 数値（top-2・正解のエピソード・検定 p 0.061 / 0.034）と規則の適用は再現 → 損あり・SOFT は残る | — |
| 「ENGINE だけが違う」は誤り: turn 0 の prompt が全 64 エピソードで +11 トークン・tool call のターンの content が `"\n\n"` のまま履歴へ・max_running 30 対 32・KV 0.80M 対 1.63M | 受け入れ → 次の手に ⓪（CPU で描画の diff）を最優先で追加・判定の範囲に「このハーネスの shim」を追加 |
| 機序の候補に入力の差が入っていない | 受け入れ → ⓪ を機序の候補より先に |
| FP8 以外の腕は 5 本すべて S が負・規則の FP8 どうしの発火率 ~12% → 物差しの上振れと損を分ける情報が無い | 受け入れ → 本文に追記・FP8 の k = 4, 5 を SGLang の 2 回目より先に（保留 → ideas） |
| 速度 1.35 倍は計器の点の取り方に依存（時間加重 1.29・平均 1.08・run 全体 1.08） | 受け入れ → 1.08〜1.29 倍に格下げ（本文・results） |
| 「FP8 の 4 本で全部正解の 5 タスク」は 2 run の top-2 で選んだもの（4/4 は 2 タスク） | 受け入れ → 文言を直した |
| e8686506 は INT4 系も 1 本ずつ当てている | 受け入れ → 直した |
| MTP の「−5.00 → −0.89」は別の指標の並置（top-2 差 −5.00 → −1.50・S −4.39 → −0.89） | 受け入れ → 直した |
| 待ち行列 27 は起動直後の 1 行だけ（Decode では ≤ 3・retract 0） | 受け入れ → 直した |
| SGLang も generation_config を読んでいた（値は同じ） | 受け入れ → レビューの節を直した |
| results の「= FP8 の上振れ」は寄せすぎ・見出しと handoff が古い | 受け入れ → results・見出し・handoff を直した |
| 未確認: +11 トークンの出所・`"\n\n"` をテンプレートが吸収するか・full token usage の意味 | 保留 → ⓪ で解消（出所は tools の model_dump・`"\n\n"` は trim で消える）。full token usage の意味は未確認のまま |

## 即時監査（agent・2026-10-08・v21）

（下に追記）

| 指摘 | 処置 |
|---|---|
| 判定（D +0.28・S6 p 0.59・正解 p 0.67 → 損なし）は再現。分解能は ~2 タスク | 受け入れ → 本文に分解能を添えた |
| 事前登録した副指標（SGLang 4 本 対 FP8 6 本）が報告に無い: −1.86（p 0.10）・正解 −7（p 0.16） | 受け入れ → 本文に追加 |
| results の「物差しの上振れは否定」は言い過ぎ（1 本足しただけ） | 受け入れ → results を「支持されない」に |
| 1 回目の損が描画由来か揺れか: 2 run の差 p 0.14・MTP の同設定でも +3.5 動いた | 受け入れ → 本文に定量を追加・handoff と見出しの因果の示唆を弱めた（保留: 揃えていない SGLang の k45 → ideas） |
| 53fb4810・edb79dae を SGLang は 2 run とも 0/4（FP8 5/6・6/6）・a395ee82 も | 受け入れ → 本文に追加（L4 の commit で記述として並べる） |
| **全外れ 17% 対 0% は計器の見かけ**（SGLang は共通の先頭が残り cached = 0 にならない）。実質 19.0% 対 17.2% | 受け入れ → 本文・results・handoff の「17% 対 0%」を取り下げ・L4 の事前登録の定義を cached < 0.5 × 前の prompt に |
| 「G4 で速度の利得は無い」は言い過ぎ（run 全体 0.97〜1.08・decode の系列 1.25 倍と食い違い） | 受け入れ → 「run 全体では 1 と区別できない・食い違いは未説明」に |
| 表の run 全体のトークン / 分の列ずれ（28,639 は k23） | 受け入れ → 直した（k01 28,066） |
| ⓪ は再現（v21 の 2 run の全ターンでもトークン数の差 0・turn 0 は 64 / 64）。照合は数の一致で列の一致ではない | 受け入れ（限定として記録） |
| 未確認: SGLang の実質の全外れの機序（LRU か mamba の枠か）・vLLM が G4 で 17% 外れる理由・decode 1.25 倍と run 全体 ~1 倍の食い違い | 保留 → L4 の commit の設計で計器に入れるかを決める |
