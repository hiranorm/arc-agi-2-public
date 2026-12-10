# exp140 — exp134（exp068 ＋ sft132 の LoRA）の vLLM を 0.30.0 → 0.32.0 に上げた提出 kernel（L4×4・commit → Submit）【10-27 生成（`build_v032.py`）・CPU テスト 10 passed・事前登録 → **10-27 09:00 UTC push**（ユーザー「push してよい」・version 1・RUNNING）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp134](../exp134/README.md): 土台（sft132・commit で関門 1〜5 を通過・同じ 22 キーで上限に当たる本 7・tok/s の中央値 367.5・lp_diff +118.7）
> - [exp095](../exp095/README.md): 0.32.0 の FP8 KV は L4×4 で起動し、速さ R 1.007（版だけの得なし）・wheelhouse `hiranorm/vllm032-cp312-wheelhouse`（198 本・install 166 s）
> - [exp096](../exp096/README.md): 0.32.0 で `thinking_token_budget` の preflight が通った（G4・NVFP4 の KV・精度の害は −0.11 を超えて見えない）
> - [exp137](../exp137/README.md): 本番の knob（TRITON_ATTN・サンプラー・prefill の塊）はどれも候補に届かない → 起動の引数は exp134 のまま
>
> 方向: ユーザー（10-27）「1.007 倍でもバージョンは新しくしておいたほうがいい… 提出版に載せたい。後半でもっと差が出るかわからないのが懸念」
>
> 既存記録の grep（`grep -rln "vllm032-cp312-wheelhouse\|0.32 に上げ\|v032" wiki/ experiments/*/README.md <memory>/`）:
> - exp095（速さと容量のベンチ）・exp096（Colab G4 の精度）・handoff だけ
> - **0.32 を提出の kernel（LoRA・tool parser・rescue・fill の経路）で回した記録は無い**

## 目的と仮説

- exp134 と 1 因子（vLLM の版）だけ違う提出 kernel を作り、0.32 で本番の経路が壊れないことを commit で確かめる
- 速さの得は期待しない（exp095 の 1.007 は exp137 の揺れ 3.6% の内）。上げる理由は、ユーザーの懸念（12h の後半で版の差が出うる）と、新しい版の修正を取り込むこと
- 負けうる経路:
  - ①0.32 で LoRA（Qwen3.5 の構造・r16）・`qwen3_coder` の tool parser・`--enable-prompt-tokens-details`・`thinking_token_budget` のどれかが起動しない / 黙って違う挙動になる
  - ②transformers 5.17 → 5.19（0.32 の lock）で chat template の展開が変わり、プロンプトのトークン列が変わる
  - ③FlashInfer 0.6.18 → 0.7.0 の数値の経路で、思考の長さや当たりが変わる（commit の 22 キーでは小さな差は見えない）

## 設計（[build_v032.py](build_v032.py) → `notebooks/exp140_v032_sft132_l4.ipynb`・kernel `hiranorm/arc-agi2-exp140-v032-sft132-l4`）

- exp134 の生成器（[exp134/build_lora.py](../exp134/build_lora.py)）の出力に、次の差分だけを当てる
  - ①`submit_main.install()`（game_submit_main が `sm.install()` で呼ぶ）: 探す wheel を `vllm-0.32.0-*.whl`・import の確かめを `vllm 0.32.0` に。wheelhouse の dir の `requirements.lock` で offline に入れる仕組みは同じ
  - ②metadata の dataset: `aihelpme/kcc-vllm0300-wheelhouse` → `hiranorm/vllm032-cp312-wheelhouse`
  - ③INTRO・kernel の slug
- 同じもの: 起動の引数（util 0.92・prefix cache・FP8 KV・MTP 2・同時 21・予備の variant・`VLLM_USE_FLASHINFER_SAMPLER=0`・libcuda のリンク）・adapter（sft132・sha 99c0e59b1e1a）・要求の側のコード（直答・rescue・tail・fill）・docker（57e612b4）・model
- CPU テスト [test_exp140.py](test_exp140.py)（**10 passed**）:
  - exp134 の notebook との差はセル 0（INTRO）と 4（submit_main）だけ
  - submit_main の差は 3 行で、どれも 0.30.0 → 0.32.0 の置き換え。0.30.0 はどのコードセルにも残っていない
  - game_submit_main と main のセルは exp134 と同一（LoRA の節・sampler 0）
  - metadata は wheelhouse だけが違う・全セルの構文・247 KB・生成物が最新
- 実施前レビュー: 対象外（学習コードではない・版の指定の 3 行と dataset の差し替え）
- 費用: commit ~85 分（exp134 の commit 5,076 s）＋ 0.32 の install ~3 分 → L4×4 のクォータ ~3h

## 事前登録（2026-10-27・push の前）

### commit の関門（exp134 の 1〜5 と同じ ＋ 版の 6・7）

1. variant 0（MTP 2・同時 21）で LoRA 付きで上がる・`lora.sha` = 99c0e59b1e1a・`served_model_name` = q27b_base
2. LoRA が効いている: |lp_diff| ≥ max(10, 5 × |lp_floor|)、または生成が素と adapter で違い素と素で同じ
3. smoke・rescue・本番の要求で error 0・`short_room` 0
4. running ≥ 16 の生成 tok/s の中央値 ≥ 290・adapter が学習していないタスクの試行の解析率 ≥ 0.70
5. fill が発火して errors 0
6. **版**: install の assert を通る（vllm 0.32.0 が import できる）・起動ログの `Initializing a V1 LLM engine (v0.32.0)`
7. **プロンプトが同じ**: lora_preflight の `n_tokens_full` = **1,342**（exp134 と同じ task 00576224）。違えば chat template の展開が変わった = Submit しない（原因を先に調べる）
- 1〜7 を通れば Submit の候補（どの枠で出すかはユーザーと決める）

### 版の差の記録（判定にしない）

- tok/s の中央値 ÷ exp134 の 367.5。**0.93 未満**（exp137 の揺れ 3.6% の 2 倍より下）なら、Submit の前に原因を見る（起動ログの graph の mode・KV の容量・受理率）
- lp_sum の base と adapter を exp134（−973.90 / −855.15）と並べる（数値の経路の差の大きさ）
- 同じ 22 キーで思考の上限に当たった本（exp134 は 7）・当たり（8）・1 試行のトークン（52.2k）。1 キー 1 本の数え上げなので読まない（大きく崩れたときだけ見る）
- KV の容量（exp134 の起動ログ）・受理率（0.701）・起動の秒数（540 s）

### LB の読み（基準 B = exp068 の 3 本の平均 40.56）

- exp134 との差は版だけ → **LB の差は ±4 の中なら読まない**（単発の分解能の下・SOFT）
- LB − exp134 ≤ −4 → 0.32 の本番の経路に害の候補。12h の後半の KV の圧（commit に写らない）を疑う

### この計器に負けうる経路は写るか

- 写る: 起動しない・LoRA が載らない・プロンプトが変わる・要求の error・遅さ（1.5h の範囲）
- **写らない**:
  - 12h の後半（KV が満杯に近い区間・prefix の当たり方）の版の差 = ユーザーの懸念そのもの。LB でしか見えず、単発の ±4 では小さな差は読めない
  - 当たりの小さな差（22 キー）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `arc-agi2-exp140-v032-sft132-l4` v1 commit | 上の関門 1〜7 | 10-27 09:00 UTC push（ユーザー「push してよい」）→ **COMPLETE（wall 1.50h）・関門 1〜7 通過**・出力は `runs/commit_v1/` |

## commit の結果（2026-10-27・`runs/commit_v1/`・[analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json`）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. variant 0 で LoRA 付き | variant 0・起動 530 s（exp134 540 s）・launches 1・restarts 0・`lora.sha` 99c0e59b1e1a・`served_model_name` q27b_base | 通過 |
| 2. LoRA が効いている | lp_diff **+120.6**・床 0.0・生成は素 ≠ adapter・素 = 素 | 通過 |
| 3. smoke・rescue・error | smoke 短い 88e364bc#0（prefix 13,597）・長い f931b4a8#0（prefix 36,710）とも ok・本番の rescue 4 本（解析 3・error 0）・short_room 0・`stats.errors` 0 | 通過 |
| 4. 速度・解析率 | running ≥ 16 の生成 tok/s の中央値 **374.2**（server_log の式・exp134 367.5 の **1.018 倍**・ブロック bootstrap の 95% 区間 ~[0.97, 1.06]・線 290）・MTP の受理率 0.708（Σ Accepted ÷ Σ Drafted・同じ式で exp134 0.701）・未学習のタスクの試行の解析率 **13 / 16 = 0.81**（読めない 3 本は上限に当たった本で rescue が 2 本を救った） | 通過 |
| 5. fill | started 6・done 6・errors 0 | 通過 |
| 6. 版 | install ok（244 s・assert 通過）・起動ログ `Initializing a V1 LLM engine (v0.32.0)`・cudagraph は PIECEWISE（0.30 と同じ・FlashInfer × MTP の制約） | 通過 |
| 7. プロンプトが同じ | `n_tokens_full` **1,342**・保存している先頭 256 トークンが exp134 と一致・本番の共通 27 キーの `prompt_tokens` も全件一致（即時監査: ids は先頭 256 しか保存していない = 全長の一致は未確認） | 通過 |

**版の差の記録（判定にしない）**

| | exp134（0.30） | exp140（0.32） |
|---|---|---|
| lp_sum base / adapter | −973.90 / −855.15 | −972.61 / −851.99（差 1.3 / 3.2 = 数値の経路の差・同じ版の素 = 素は 0） |
| KV の容量（トークン）・最大の同時 | 1,097,313・10.30 | 1,108,097（+1.0%）・10.41 |
| 同じ 22 キーで上限に当たった本 / 当たり | 7 / 8 | 9 / 6 |
| 思考トークンの平均 / 中央値（22 キー） | 51.2k / 57.8k | 49.9k / 56.4k |
| 連続の思考トークンの対の符号（exp140 が短い / 長い） | — | 8 / 9（seed は同じでも生成は 29〜151 文字目で分岐 = 実質は独立な 22 本どうし） |
| **上限に当たった本のうち、答えの部分も 4,096 で切れた（finish = length）** | **0 / 7** | **4 / 9**（exp130 1 / 15） |
| 全体の解析率（rescue の前） | 27 / 28 = 0.964 | 26 / 30 = 0.867 |
| stall_frac・stall_prompt0・prefix_hit の中央値 | 0.017・3・2.8 | 0.033・10・1.9（定義は未確認） |
| commit の打ち切りで見捨てた本 | 0 | 2（main・開始 775 s / 2,816 s・exp130 も 2） |

- 上限 7 → 9・当たり 8 → 6 は 1 キー 1 本の数え上げで、連続量の符号は 8 対 9・平均は 1.3k 短い → **読まない**（事前登録どおり・「差なし」ではなく検出力なし。平均と中央値は上限で圧縮される）
- 見捨て 2 本（即時監査で訂正）: 775 s に始まった 1 本は 13e47133#0 の**やり直し**（本番が上限 → 答えも 4,096 で length → rescue も解析できず → `parse_retries` で seed を変えて投げ直し → 締切）。2,816 s の 1 本は 7c66cb00#0 の終了で空いた席に入った本で、並びの変化の分。exp134 は 71.4 分で全部終わった（見捨て 0）（`stats.tok_s` 276.8 対 307.7 は、見捨てた本のトークンを数えない式なので速さの比較に使わない）
- **上限の後の length（即時監査の重大な指摘・判定は保留）**: exp140 の 4 本は、思考が上限で切られた後、答えの部分で "We need answer only final output grid. Need solve…" と推論を続け、9.7k〜12k 文字で 4,096 に当たった（exp134 の上限の 7 本は 51〜2,703 トークンで stop）。事前登録の負けうる経路①（`thinking_token_budget` が黙って違う挙動になる）に当たりうる
  - 版の差とは言えない: 4 / 9 対 0 / 7 は Fisher の片側 p 0.069。過去の commit 19 本のプールは 28 / 281 ≈ 0.10 で、exp054 4 / 12・exp021 5 / 24 もある（版はまちまち）。thinking budget と reasoning parser のコードは 0.30 と 0.32 で同じ（ソースの照合）= 機序の候補は数値の経路だけ
  - 本番での費用: 1 本ごとに rescue（~100 s）。rescue も失敗するとやり直し（~4,000 s の席）
  - 1 因子で切る追試: 上限に当たった本の思考（同じ接頭辞）を固定し、0.30 と 0.32 で `</think>` 以降だけを n 本ずつ生成して length の率を比べる → ideas
- **判定: 関門 1〜7 を通過 → Submit の候補**（関門の定義の上で。上の length の率は関門に無い）。速さの得は 1.018（exp137 の揺れの内）= 版だけの得は無いまま。12h の後半の版の差（ユーザーの懸念）は commit に写らない（事前登録の限定のまま）
- LB の読みは事前登録のまま（exp134 との差 ±4 の中なら読まない）
- **10-30: LB 42.50（57755789）= exp134（39.72）に +2.78 → ±4 の中 = 読まない（SOFT・単発）。害の線（≤ −4）には遠い = 0.32 の本番の経路に害の証拠は無い**（台帳の verdict）

## 即時監査（agent・2026-10-27）

判定: 関門 1〜7 の数値はすべて一次データと一致・「0.32 で本番の経路が起動して回る」は残る。格下げ 3 点

| 指摘 | 処置 |
|---|---|
| 「トークン列が完全一致」は先頭 256 だけの照合 | 受け入れ → 本文を「長さ一致・先頭 256 一致・本番 27 キーの prompt_tokens 一致」に直した |
| 見捨て 2 本のうち 1 本（775 s）は 13e47133#0 のやり直し（上限 → length → rescue 失敗 → 投げ直し） | 受け入れ → 本文の帰属を直した（やり直しの開始時刻はログに無い = 推定） |
| **上限の後の finish = length が 4 / 9（exp134 0 / 7）・全体の解析率 0.867 対 0.964 が記録から落ちている**（事前登録の経路①に直結） | 受け入れ → 表と本文に足した（自分でも rows で 4 / 9・0 / 7・exp130 1 / 15 を確認）。版の効果かは保留 → 接頭辞を固定した 0.30 / 0.32 の対の追試を ideas へ |
| 対の符号 8 対 9 は「差なし」ではなく「検出力なし」（生成は序盤で分岐） | 受け入れ → 本文を直した |
| stall_frac・stall_prompt0・prefix_hit の変化が無い | 受け入れ → 表に並べた（定義は未確認・判定にしない） |
| tool parser は直答の経路で一度も呼ばれていない | 記録だけ（本番の直答の経路は tool を使わない） |
