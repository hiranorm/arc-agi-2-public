# exp106 — Spark-X2.6-4B（XHToken・4B）の直答と 1 回書きを、27B と同じ運用点で h1 の 33 タスク × 4 本（Colab G4 × 2 本並列）【10-21 生成（v84）・CPU テスト 468 passed・事前登録 → 実施前レビュー「修正後に投入」（🔴 1 = plugin の AutoWeightsLoader の引数が 0.30 に無い → install で置き換え）→ 直した → v86 で 10-21 完了: **1 回書きは同じ GPU 時間で 27B に −6.6〜−7.8・直答は G4 の同じ時間で並ぶ（m 1.72・−0.9〜+0.25）・本番への向きは未確定 → 閉じる（SOFT・検証不能 ＋ 資源時間）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。モデルの調査: [spark-x26-4b-2026-10](../../wiki/research/external/spark-x26-4b-2026-10.md)。前提: [exp049](../exp049/README.md)（Gemma 4 31B 3.33）・[exp050](../exp050/README.md)（Muse Glimmer-30B 5.5）・[exp066](../exp066/README.md)（Nemotron Bolt 1 / 33・予算の強制値と split top-p の罠）・27B の h1 = 18.0（直答）/ 1 回書き k0 の oracle 16
> 既存記録の grep（`grep -rln -i "spark-x\|XHToken" wiki/ experiments/*/README.md`）: research の調査ノートだけ

## 背景と目的

- ユーザー（10-21）:「ひとつ気になるモデルが出てきた」→（調べた結果を見て）「1（計測を作る）。早いなら複数 seed アンサンブルパターンもあるかも。プログラムの場合も数打たせるパターンがありそう」
- Spark-X2.6-4B は 4B・sliding 512 ＋ full の hybrid（full は 9 / 36 層）→ 計算は 27B の ~1/6〜1/7・KV は桁で軽い。自己申告の AIME 2026 91.2（Qwen3.5-9B 88.2）。**ARC の値は無い**。公表値は ARC の直答を予測しなかった（exp049 / 050 / 066）
- 効きうる経路は**速さ**だけ: 1 本の当たりが低くても、同じ GPU 時間で本数を数倍打てば、**複数 seed の票（直答）**や**train で検証できるプログラムの数打ち（1 回書き = oracle が train 全一致で選べる）**で 27B に並ぶ可能性 → 1 本の当たり（raw）だけでなく、**同じ GPU 時間に揃えた当たり**で読む

## 設計（生成器 `experiments/exp007/build_colab.py` v84・ARM "spark"）

- **重み**: HF `XHToken/Spark-X2.6-4B`（revision 2f1d811 固定・BF16 のまま = 量子化しない・~8 GB）
- **環境**: vLLM 0.30（27B と同じ Kaggle の wheelhouse の venv）＋ **外部の plugin**（`XHToken/Spark-plugin@3e1040e`・vLLM 81efe78 から vendor した `Spark2_5ForCausalLM`・config・tool parser）を `experiments/exp106/spark_plugin_3e1040e.tar.gz` から `--no-deps` で入れる（tar の sha を照合・入れた後に `register()` して vLLM の registry に載るかを確かめる・載らなければ install のセルで止まる）。plugin の import（`Attention` の `per_layer_sliding_window`・`get_rope`・`_CONFIG_REGISTRY`）は 0.30.0 のソースにあることを CPU で確認
- **サーバ**: `--trust-remote-code`・util 0.90・prefix cache・**reasoning parser qwen3**（card と同じ・`<think>` = id 3 / `</think>` = id 4 は普通のトークン）・**chat template は repo の物**（`experiments/exp106/spark_chat_template_2f1d811.jinja` に写し・DL した物と sha を照合）・FP8 KV（既定の backend が起動しなければ TRITON_ATTN）・同時 32（他の腕と同じ）・text だけのモデルなので `--limit-mm-per-prompt` を付けない
- **要求**: `chat_template_kwargs: {enable_thinking: true, reasoning_effort: "high"}`（template の knob は high / low だけ・xhigh は template が例外）＋ `thinking_token_budget` 61,440・1 要求 65,536・温度 1.0・top_p 0.95・**top_k 20**（card は top_k なしだが、①exp066 の「予算の強制値 1e9 と split top-p で id 0 が出続ける」罠を避ける ②27B と運用点を揃える → **card の運用点との差として記録**）
- **preflight（止める条件）**: 予算 64 で思考が reasoning に分かれ・64 + 8 以下で止まり・答えが content に出て「2, 3, 5」が並ぶ（3 seed まで）—— 直答と 1 回書きの両方

| PRESET（notebook `experiments/exp007/notebooks/`） | 中身 | 対照（既存・回し直さない） | 対照との差 |
|---|---|---|---|
| `s65h1_direct_spark_n4`（`exp007_colab_v84_spark_direct.ipynb`） | 直答・**4 本（k0..3）**・解析のやり直し 2・FP8 KV | 27B の直答 xhigh 61k: k0 = `exp019/runs/colab/strat65h1_rep32_q27b_direct_xhigh_t61k_v1` ＋ rest88a / b（**raw 18.0**）・k1 / k2 = `exp053/runs/colab/strat65h1_q27b_direct_xhigh_t61k_k{1,2}_v1` | モデル・extras（effort の代わりに enable_thinking ＋ reasoning_effort high）・plugin・本数。PRESET は exp066 の bolt の直答と RUN_ID・本数・ARM・重み・保存先だけが違う（テストで確認） |
| `s65h1_oneshot_spark_n4`（`exp007_colab_v84_spark_oneshot.ipynb`） | 1 回書き（`transform` を書かせて train で検証）・**4 本**・FP8 KV | 27B の 1 回書き xhigh 61k（`exp007/runs/colab/strat65h1_q27b_n2_t61k_xhigh_fp8kv_v1`・k0 の oracle **16 / 33**・2 本） | 同上 ＋ 本数 |

- 結果: `experiments/exp106/runs/colab/<RUN_ID>/`（`strat65h1_spark_direct_t61k_n4_v1`・`strat65h1_spark_n4_t61k_fp8kv_v1`）
- 回し方: G4 で 2 本並列（別の notebook）
- **費用の見込み**: setup（0.30 の install ＋ plugin ＋ 8 GB の DL）~0.3h ＋ 生成（33 タスク × ~1.2 test × 4 本 × 平均 ~40k ≈ 630 万トークン・4B の G4 の速さは未測定 = 3,000〜5,000 tok/s なら 0.35〜0.6h）→ **1 本 ~0.7〜1h ≈ 6〜9 units**・2 本で ~12〜18。MAX_HOURS 4.0 は上限（実施前レビュー 🟡）
- CPU テスト: `python3 experiments/exp007/test_exp007.py` → **468 passed**（v84 で追加 13: spark の直答 = g4d31b の直答と arm・handle・extras・sampling・量子化の印・parser・plugin・template だけが違う／1 回書き = 27B の 1 回書き xhigh（同じ本数）と同じ鍵だけが違う／禁止の組（game・KV auto・revision 未固定・effort・投機・0.30 以外）は install の前に止まる／install と template の照合と preflight の文字列／PRESET 2 本の差／notebook 2 本）

## 事前登録（2026-10-21・回す前）

> 読みの単位: **同じ GPU 時間**。速さの比 R = G4 の生成 tok/s（running ≥ 24 の最初の 67 点の平均 = exp049 の作法）を 27B の直答（rest88a の 776）・1 回書き（823）と比べる。1 本あたりのトークンの比も合わせて「27B の 1 本の時間で Spark が何本打てるか」= **m = R × (27B の 1 本のトークン ÷ Spark の 1 本のトークン)** を出す

- **主**（直答）: 1 本の当たり **raw**（4 本の平均・33 タスク）と、**m 本の票の当たり**（m を 1〜4 に丸め・4 本の中から m 本の全組み合わせの平均で top-2 = 公式の 2 枠・票が同数なら先の本）を 27B の **raw 18.0 / top-2（k0..2 の 3 本の票）**と比べる
  - **m 本の top-2 ≥ 27B の 1 本の top-2（= raw の 2 枠）− 2 タスク かつ m ≥ 3** → L4 の経路の調査（plugin が Kaggle の 0.30 で動くか・L4 の TP / DP の形・複数 seed の票の設計）に進む
  - **raw ≤ 2 かつ 4 本の top-2 ≤ 4** → 見送り（SOFT・適用範囲「Spark-X2.6-4B・直答・思考 61k・effort high・top_k 20・G4」）
  - それ以外 → 読まない（raw・m・票の当たりを記録して相談）
- **主**（1 回書き）: **oracle@m**（m 本のうち train 全一致かつ test 正解のプログラムがあるタスク数・train 全一致で選べる = 数打ちの上限）と、**選んだ 2 本の当たり**（train 全一致の本から 2 つ = 公式の 2 枠）を、27B の k0 の **16**（1 本の oracle）と比べる
  - **選んだ 2 本の当たり（m 本）≥ 14 かつ m ≥ 3** → 同上
  - **oracle@4 ≤ 6** → 見送り（SOFT）
  - それ以外 → 読まない
- **副**: 1 test input の生成トークン・思考の上限（61,440）に当たった率・思考の終わり方・解析できた率・KV の実容量（系列で）・train 全一致の偽陽性（train は通るが test は外れ）の率（数打ちの選び方の天井）・exp066 / 049 / 050 との並び
- **この計器に負けうる経路は写るか**: 写る（当たりが低ければ raw / oracle が下がる・速さが出なければ m が小さい）。**写らないもの**: L4×4 の速さ（4B を TP1 × 4 で回す形は未測定）・hidden・**public eval の混入**（学習データの記述が無い → 高く出る向き。進むなら hidden の検算＝提出が要る）・plugin が Kaggle の L4 で動くか

## 実施前レビュー

`pre-run-reviewer`（10-21）: 判定「修正後に投入」・🔴 1 / 🟡 4 / 🟢 2。plugin が vLLM に渡すキーワード引数を 0.30.0 のソースと AST で照合（Attention・QKV / Column / Row / MergedColumn・RMSNorm・VocabParallelEmbedding・WeightsMapper・get_rope は一致）・rope の入れ子（full 0.25 / sliding 1.0）・sliding window の扱い（full が混ざると CacheConfig の窓は None）・重みの名前（融合済みの q_k_v_proj・gate / up の stack・lm_head は checkpoint に無い）・head ごとの gate・exact gelu・tokenizer / template（BOS 0・EOS 1・`<think>` 3 / `</think>` 4）・qwen3 の parser と予算（V2 runner・強制値 1e9 は 27B と同じ経路）を確認
- 🔴 plugin（vLLM 81efe78 から vendor）は `AutoWeightsLoader(self, skip_prefixes=...)` → 0.30.0 の `AutoWeightsLoader` は `ignore_unexpected_prefixes` だけ（`**kwargs` なし）→ 重みの読み込みで TypeError・2 本とも起動しない → **install で plugin の 1 行を `ignore_unexpected_prefixes=` に置き換え**（1 か所を assert・読み直し・RCFG の plugin に `+awl030`。tie は 0.30 が自動で扱い、lm_head は checkpoint に無い）。手元で実際の plugin の tar に同じ置き換えを当てて確かめた
- 🟡 同じ種類のずれを起動の前に止める → [plugin_kwcheck.py](plugin_kwcheck.py)（AST で plugin の vLLM の呼び出しのキーワードを、入っている vLLM の署名と照合・install で `kwcheck []` を assert）
- 🟡 preflight は 512 トークン未満で sliding window と full 層の長い距離を通らない（実装の誤差で「解けない」と誤読しうる）→ **~3k トークンの先頭の合言葉を答えさせる preflight**（3 seed で 2 回以上・プロンプトが 2,048 トークン以上）
- 🟡 新規の投入の締切（MAX_HOURS − 1.5h）で小さいタスクが切れる見込み → MAX_HOURS 4.0（上限）。読む前に summary の完了が 33 か確かめ、足りなければ再開してから読む
- 🟡 preflight の正規表現が説明つきの答えを落とす → 本文の数の列が 2, 3, 5, 7 をこの順に含むかで
- 🟢 qwen3 の parser は思考中の `<tool_call>`（Spark の語彙に普通のトークンとしてある）で思考を終えたとみなす → 1 回書きで「content が空・解析できない」の率を finish と並べて記録・多ければ生の出力を開く。🟢 残差の流れが vLLM は bf16（HF は fp32）→ 記録だけ
- 直した差分は置き換え・照合・preflight の追加で小さい → 再レビューは通していない（CPU テスト 468 passed・置き換えは実物の tar で確認）
- 確かめられなかった点（未検証として扱う）: GPU での forward と HF との数値の一致・sm_120 で FP8 KV ＋ sliding ＋ head 256 の backend・wheelhouse の vLLM が tag と同じソースか・uv の sdist のビルド・速さ

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| `exp007_colab_v84_spark_direct.ipynb`（G4） | 直答 × 4 本 | 10-21 **install の照合で停止**（下）・生成 0 件 |
| `exp007_colab_v85_spark_direct.ipynb`（G4） | 直答 × 4 本 | 10-21 **サーバが起動しない**（config の rope・下）・生成 0 件 |
| `exp007_colab_v86_spark_direct.ipynb` / `_spark_oneshot.ipynb`（G4） | 直答 / 1 回書き × 4 本（RUN_ID `_v2`） | 1 回書き: **10-21 完了**（33 / 33・94 分・~14.6 units）／直答: **10-21 完了**（33 / 33・2.64h・~23.5 units） |
| `exp007_colab_v84_spark_oneshot.ipynb`（G4） | 1 回書き × 4 本 | v85 に置き換え（同じ install なので同じ所で止まる） |

## v84 の停止（10-21）と v85 の直し

- 止まった所: install の `plugin_kwcheck`。照合の対象を `spark2_5*.py` の glob にしていて、**tool parser（`spark2_5_tool_parser.py`）まで照合した** → tool parser は 0.30 に無い `vllm.entrypoints.openai.engine` を import するので `ModuleNotFoundError`（DeltaToolCall・FunctionCall・DeltaFunctionCall）
- 読み: tool parser は `--tool-call-parser spark25` を渡さない限り読まれない（`register()` は `ToolParserManager.register_lazy_module` で遅延の登録だけ・0.30 にある）。モデルの実装（`spark2_5.py`）の vLLM の import 14 個は 0.30.0 のソースに全部ある（CPU で確認）
- v85: 照合はモデルの実装（`spark2_5.py`）だけ・出力を 2,000 字まで残す。RCFG・RUN_ID は v84 と同じ（結果はまだ無い）。v84 の notebook は Colab で開いているかもしれない → v85 の名前で書いた（CPU テスト 468 passed）

## v85 の停止（10-21）と v86 の直し

- 止まった所: `vllm serve` の config の読み込み（variant 0 / 1 とも）: `validate_rope` で `AttributeError: 'float' object has no attribute 'get'`
- 原因（手元で再現）: plugin の `Spark2_5Config` は層の型ごとの入れ子の `rope_parameters`（`{"full_attention": {...}, "sliding_attention": {...}}`）を持つ。0.30 の venv の **transformers 5.17** は `PretrainedConfig.__init__` の `convert_rope_params_to_dict` で、入れ子の一番上に `rope_theta`（float）を足す → `validate_rope` が入れ子と判定して値を回し、その float に `.get` して落ちる。transformers 5.20.2 では落ちない（plugin は新しい transformers を前提）。uv で 5.17.0 の venv を作り、実物の config.json で再現 → 直しで 5.17 / 5.20 の両方が同じ入れ子（full 0.25 / θ 5e6・sliding 1.0 / θ 1e4・rope_type default）になることを確認
- v86: install で [spark_config_rope_patch.py](spark_config_rope_patch.py)（`convert_rope_params_to_dict` を「入れ子のまま各層の dict に rope_type を補うだけ」に差し替え・partial_rotary_factor を検証の無視に）を plugin の config に足す（sha を照合・1 回だけ）・**config だけを venv の transformers で組んで入れ子と full 9 層を assert**（サーバの起動の前に止まる・ノートの probe の文字列を手元の 5.17 で実行して通ることを確認）。RCFG の plugin の印が `+awl030+rope517:<sha>` に変わる → RUN_ID を `_v2` に。CPU テスト 468 passed
- 教訓: 外部の plugin（vendor 元の vLLM / transformers の版を前提）は、import と引数の照合だけでは足りない —— **config を組む・重みを読む**の段も install の後に小さく通す

## 結果: 1 回書き（10-21・`python3 experiments/exp106/analyze.py oneshot` → [analysis/oneshot.json](analysis/oneshot.json)）

- 完了 33 / 33・132 本（4 本 × 33）。起動 100 s・KV 277 万トークン（同時 32 で最大 42% = KV 律速ではない）。preflight（予算 64・合言葉）は通過
- **速さ**: G4 の生成 tok/s（running ≥ 24 の最初の 67 点 = 事前登録の作法）**1,791.5 対 27B の 1 回書き 822.7 → R = 2.18**。1 本のトークン 57,393 対 57,677（ほぼ同じ）→ **m = 2.19**。ただしこの 67 点は開始から 11 分の文脈の短い窓で、**run 全体の壁時計では m ≈ 2.6**（Spark 132 本 5,660 s 対 27B 66 本 7,391 s・積分の生成 tok/s 1,338 対 515。27B は途中で KV 99.9%・waiting 6 で詰まった）→ **m = 2.2〜2.6**（どちらでも事前登録の m ≥ 3 は外れる）。トークンの比 ≈ 1 は両方とも大半が思考の予算で止まった結果で、モデルの冗長さの比ではない（予算を変えれば m も変わる）
- **思考の上限（61,440）に当たった本 Spark 96 / 132 = 73%（27B 44 / 66 = 67%）**（即時監査で訂正: 最初に書いた 24% / 7.6% は 1 要求の上限 65,536 に当たった率 = finish length）。差は**自然に思考を終えた本の質**: 自然に終えた本の正解 Spark 16 / 36（44%）対 27B 18 / 22（82%）・打ち切られた本の train 全一致 Spark 5 / 63 対 27B 17 / 38
- 解析できた率 81%（27B 97%）。終わり方: stop ＋ コードあり 100・length でコードなし 25・length ＋ コードあり 7。length でコードの無い本を 1 つ開くと（13e47133 の k3）、思考が 61,440 で打ち切られた後も content で推論を続けて残り 4,096 を使い切っていた（27B は打ち切られた 39 本のうち 38 本がコードを出す）= 27B に合わせた割り振りが Spark に不利な交絡の候補。ただし打ち切られた本の train 全一致は 5 / 63 で、救えても全一致 ~2 本の大きさ
- **当たり（m 本の全組み合わせの平均・test input ごとの割合の和）**:

| 本数 m | Spark の oracle | Spark の top-2 | 27B の oracle | 27B の top-2 |
|---|---|---|---|---|
| 1 | 4.92 | 4.92 | **15.5** | **15.5** |
| 2 | **7.72** | **7.72** | 21.0 | 21.0 |
| 3 | 9.67 | 9.67 | — | — |
| 4 | 11.0 | 11.0 | — | — |

  （train 全一致の予測が 2 種類を超える test input は 0 → oracle と top-2 は**定義の上で同じ値**（top-2 は独立の証拠ではない）。summary の oracle 11 / 33・oracle_at_k [3, 7, 10, 11]（k0 からの累積）。本ごとの oracle は Spark k0..3 = 3 / 6 / 6 / 4.67・27B k0 / k1 = 17 / 14。false pass は 5 タスク（27B も 5）・本数の率で全一致の本のうち test を外したのは Spark 7 / 26 = 27% 対 27B 6 / 36 = 17%）
- **同じ GPU 時間の比較**: Spark の m ≈ 2.2〜2.6 本 ≈ **7.7〜8.9** 対 27B の 1 本 **15.5** → **−6.6〜−7.8**（タスクで対にした bootstrap: 2 本 − 1 本 −7.78 [−12.3, −3.3]・3 本 − 1 本 −5.83 [−10.8, −0.8]）。Spark の 4 本（27B の ~1.5〜1.8 本分の時間）は 11.0 で 27B の 1 本に −4.5 だが **CI [−10.0, +1.0] は 0 をまたぐ**（4 本 − 27B の 2 本は −10.0 [−16.5, −3.5]）
- **事前登録の判定**: GO の条件（選んだ 2 本 ≥ 14 かつ m ≥ 3）は外れ（m 2.19・7.7）。見送りの条件（oracle@4 ≤ 6）にも当たらない（11）→ 事前登録の上は「**それ以外 = 読まない（記録して相談）**」。**以下は事後に足した読み**: 同じ GPU 時間（m 2.2〜2.6）の差 −6.6〜−7.8 は分解能（2 タスク）の 3 倍以上で CI も 0 をまたがない → **1 回書きの数打ちは負ける側と読む（SOFT・適用範囲は下）**。1 本あたりの伸びは 2.8 → 2.0 → 1.3（比 ~0.68）で、この比のまま足すと漸近 ~13.8 < 15.5 —— **m > 4 は未測定**（届くか届かないかは測った点の外）
- 注意（この読みが崩れうる所）: ①同時 32 は 27B と揃えた値で、Spark は KV が 42% しか埋まっていない（waiting 0）→ 同時を上げれば R は上がりうる（未測定）。m ≥ 4 の領域は差の CI が 0 をまたぐので、そこで「負ける」は分解能の外 ②effort high・top_k 20（card の運用点ではない）③**大半の本（73%）が 61k で打ち切られ、打ち切られた本はほぼ当たらない**（上限を上げると 1 本が重くなり m は下がる・思考 / 答えの割り振りの交絡は上）④public eval の混入は高く出る向き（それでも負けている）⑤**重みは Spark BF16 対 27B FP8**（速さの比に入っている）⑥Spark だけが当てたタスクが 2 つ（62593bfd・e8686506・27B の 2 本では 0）→ 置き換えでは負けるが、27B に混ぜる補完の向きはこの EN では閉じていない
- **再開条件**: 同時を上げて R ≥ 4（m ≈ 4 で 4 本の点が等時間になる）か、思考 / 答えの割り振りを変えて解析できた率 ≥ 95%、か Spark の思考の短い運用点（effort low・予算を下げる）で自然に終える率が上がるとき → 8 本で m > 4 の伸びを測る
- **適用範囲**: Spark-X2.6-4B・1 回書き・思考 61k・effort high・top_k 20・同時 32・G4・strat65h1 の 33 タスク

- **思考を伸ばせば覆るか（事後の推定・ユーザーの問い 10-21）**: 自然に思考を終える率（10k ごとの hazard）は Spark が上限の手前でも ~0.10（40〜50k 0.09・50〜61k 0.10）・27B は 0.19。遅く終えた本（40〜61k）の当たりは Spark 9 / 21（43%）・27B 13 / 16（81%）。上限を 61k → ~122k に倍にすると、Spark の打ち切り 96 本のうち ~47%（1 − 0.9⁶）≈ 45 本が終わり、楽観的に 43% が当たって +~19 本 → 1 本の oracle 4.9 → ~9。一方 1 本のトークンは ~57k → ~90k で m は 2.6 → ~1.6 → **同じ時間で ~11〜12 対 27B の 15.5（楽観でも −4）**。打ち切られた 96 本のうち、他の本で解けているタスクの本は 17 だけ（残りは 4 本とも解けないタスク）→ 伸ばしても届かない側（SOFT・未測定の外挿）。**同じ計算は 27B の方が効く向き**（終える率が 2 倍・遅く終えた本の当たり 81%）→ 速さの軸の得を 27B の思考の上限に回す筋（ideas の 56k / 66k / 71k）の方が先

## 結果: 直答（10-21・`python3 experiments/exp106/analyze.py direct` → [analysis/direct.json](analysis/direct.json)）

- 完了 33 / 33・4 本 × 46 test input = 184 attempt（要求 226 = 解析のやり直し込み）。解析できた率 0.94（1 回目 0.77）・思考の上限で切れた率 0.55（27B 0.30）・finish length 0.02
- **対照は 27B の k1 / k2**（exp053・同じ設定の 1 本ずつ・**MTP なし**・FP8 KV・同時 32）。事前登録に書いた k0 の raw 18.0 は h1 の層を定義した引きで対照に使えない（VN001・exp053 の設計）→ k1 / k2 に置き換えた（**事前登録からの変更**・k1 17.0 / k2 19.5 の平均 18.25 は 18.0 とほぼ同じ）
- **速さ**: 生成 tok/s（running ≥ 24 の最初の 67 点）1,842.8 対 27B 763.5 / 755.9 → **R = 2.43**。1 本（1 タスクの全 test input・やり直し込み）のトークン 92,550 対 65,484（Spark は思考が長く、やり直しも多い）→ **m = 1.72**。壁時計（Spark 132 本 2.64h 対 27B 33 本 ~1.95h）は 27B の run が 46 要求しか無く終盤に同時が落ちるので 27B に不利（使わない）
- **当たり（m 本の全組み合わせの平均・票の top-2 = 答えの数の多い順・同数は先の本）**:

| 本数 m | Spark の raw | Spark の票の top-2 | 27B の raw | 27B の票の top-2 |
|---|---|---|---|---|
| 1 | 14.25 | 14.25 | **18.25** | **18.25** |
| 2 | 14.25 | **18.5** | 18.25 | 23.0 |
| 3 | 14.25 | 18.5 | — | — |
| 4 | 14.25 | 19.0 | — | — |

- **同じ GPU 時間（m ≈ 1.7〜2）**: Spark の 2 本 18.5 対 27B の 1 本 18.25 → +0.25（タスクの bootstrap 95% CI [−3.8, +3.9]）。ただし測った m は 1.72 → 2 本目を 72% のタスクにだけ回すと 17.3 で **−0.9**・やり直しを数えない運用点（1 回目の答えだけ・m ≈ 2.03）なら 17.83 で −0.4 → **点推定 −0.9〜+0.25・並ぶ（分解能の中）**（即時監査）。2 本では答えが高々 2 種類で top-2 = 2 本の和集合（票は働いていない）。3 本 +0.25 [−3.9, +4.1]・4 本 +0.75 [−3.8, +5.0]・4 本 対 27B の 2 本 −4.0 [−9.0, 0.0]。1 本の質は 27B の 0.78 倍（14.25 対 18.25）で、速さ 2.4 倍で埋めて並ぶ形
- 当たったタスク（どれかの本）: Spark 23 対 27B（2 本）24。Spark だけ 2（62593bfd・e376de54）・27B だけ 3（a6f40cea・db0c5428・dbff022c）。補完: 27B の 1 本 ＋ Spark の 1 本の和集合 21.19（費用は 27B の 1.58 本分）対 27B を 1.58 本分に内挿 21.0 → 混ぜる得も見えない（即時監査の計算）
- トークンの内訳: Spark は 1 回目 52.8k ＋ やり直し 13.6k（20.5%）・27B は 44.2k ＋ 2.8k（5.9%）。1 回目に思考 61,440 に当たった attempt 101 / 184 の当たり 13・自然に終えた 83 本は 67 が正解。summary の top2 18.0 は k の小さい 2 本の pass@2（組 (0, 1)）で、analyze の 4 本の票 19.0 とは定義が違う
- **事前登録の判定**: GO の条件（m 本の top-2 ≥ 27B − 2 かつ **m ≥ 3**）は m = 1.72 で外れ・見送りの条件（raw ≤ 2 かつ 4 本の top-2 ≤ 4）にも当たらない → **「読まない（記録して相談）」**
- **事後の読み（SOFT・即時監査で直した）**: G4 の同じ時間では**並ぶ**（負けは示していない）。本番に移したときの向きは**未確定**: ①本番の 27B は MTP 2 だが、1.40 倍は L4 の値（G4 の MTP は 1.06〜1.09 倍 = exp015）で、G4 の R に L4 の倍率を掛けるのは別 base の外挿。L4 では Spark の R も変わる（帯域律速で重みが 3.4 倍軽い・DP の形・KV の中央値 25% 対 27B 56〜60% で同時を上げる余地）→ 向きも未測定 ②思考の上限で切れる率・やり直しの費用は m（トークンの比）にすでに入っている（m の外で不利に数えると二重計上）。残るのは 12h の締切で長い要求が切られる尾だけ（未測定）③public eval の混入は**検査していない**（同じ h1 で Gemma-4 26B-A4B 1 / 33・Qwen3.6 35B-A3B 2 / 33 なので 4B で 14.25 は高い事前の見込みはあるが、27B の混入も同じく未検査）
- **結論（SOFT）**: 乗り換えの理由にならない。exp106 は閉じる。**却下の理由は「負ける」ではなく「検証不能 ＋ 資源時間」**: G4 では並ぶだけで、得を言うには L4 で plugin が動くか・L4 の R・hidden（混入）の検算が要り、締切（11-02）までに 27B の速さの軸（exp103 / 105 / 107）と資源を取り合う
- **適用範囲**: Spark-X2.6-4B・直答・思考 61k・effort high・top_k 20・同時 32・BF16・G4・h1 の 33 タスク・やり直し 2・対照は 27B の MTP なし
- **再開条件**: **L4 で Spark の生成 tok/s を測ったとき**（exp036 のリグ・DP / TP の形 1 つ = MTP の論法の反証の条件）・Spark の hidden に近い値（ARC Prize の検証・第三者の評価）が出る・Spark に MTP / 投機が付く・同時を上げて R ≥ 4（m ≥ 2.8）を短い部分集合で確かめたとき・思考の上限で切れた本の延長で 1 本の質が上がったとき（ideas）

## 即時監査（agent・2026-10-21・1 回書きの節）

| 指摘 | 処置 |
|---|---|
| 「思考の上限 24% / 7.6%」は finish length（1 要求の上限）の率の取り違え → 思考の上限は 73% / 67% | 受け入れ → 本文・results の行を直した。差は自然に終えた本の質（44% 対 82%） |
| m = 2.19 は最初の 11 分の窓 → 壁時計で m ≈ 2.6（27B は KV で詰まった） | 受け入れ → m = 2.2〜2.6 と併記（GO の判定は変わらない） |
| 「m ≈ 9 で届く」は外挿・漸近 ~13.8 の可能性もある | 受け入れ → 「m > 4 は未測定」に |
| 4 本 − 27B 1 本 −4.5 の CI [−10.0, +1.0] は 0 をまたぐ・「m を 2 倍にしても負ける」は分解能の外 | 受け入れ → 本文を直した |
| oracle = top-2 は定義の上で同じ（2 種類を超えるのは 0） | 受け入れ → 本文を直した |
| false pass は率で（27% 対 17%） | 受け入れ → 併記 |
| 「負ける側」は事後の読み・再開条件が無い・BF16 対 FP8 の交絡 | 受け入れ → 明記・再開条件と注意⑤を足した |
| length でコードが無いのは、思考の打ち切りの後に content で推論を続けて使い切る（1 本で確認）= 割り振りの交絡 | 受け入れ → 本文に（25 本が全部同じ機序かは未確認） |
| Spark だけが当てたタスク 2 つ（補完の向きは閉じていない） | 受け入れ → 注意⑥。追試は ideas（保留） |
| 同時を上げたときの R（1 本だけ短い部分集合で） | 保留 → ideas（再開条件の 1 つ） |

## 即時監査（agent・2026-10-21・直答の節）

| 指摘 | 処置 |
|---|---|
| 「本番の MTP の分で負ける側（m ~1.2・−3）」は L4 の倍率を G4 の R に掛けた別 base の外挿（G4 の MTP は 1.06〜1.09 倍）・L4 の Spark の R も未測定 | 受け入れ → 「向きは未確定」に・再開条件に「L4 で Spark の R を測る」を足した |
| 不利な向き②（切れる率・やり直し）は m にすでに入っている = 二重計上 | 受け入れ → 本文を直した |
| ③混入は未検査・27B も同じく未検査 | 受け入れ → 「検査していない」と明記・閉じる理由を「検証不能」に分類 |
| 測った m は 1.72 → 2 本の値 18.5 は上端・点推定は −0.9〜+0.25 | 受け入れ → 本文を直した |
| 2 本の top-2 は和集合（票は働いていない） | 受け入れ → 明記 |
| 閉じる理由は「負ける」ではなく「検証不能 ＋ 資源時間」・適用範囲の行が無い | 受け入れ → 直した（results の行も） |
| 補完（27B 1 本 ＋ Spark 1 本の和集合 21.19 対 27B 1.58 本分の内挿 21.0）も得なし | 受け入れ → 本文に |
| analysis/direct.json の spark_finish_length 0.0 は直答では attempt の側にある値を見ていない | 受け入れ → analyze.py を直した |
