# exp114 — 本番の 27B（exp068）を TensorRT-LLM で回す提出 kernel（検証 兼 提出・L4×4）【10-22 計画（ユーザー「土曜以降で検証兼提出のノートを Kaggle に用意しておくのは？ +9% とかでも取ったほうがいいし、LB じゃないと 12h での効果は結局わからない。優先度は中」）→ ユーザー「0 → 作って良い・1 → push してよい」→ **段取り 1 完了: 本番の image（Python 3.12.13）で offline の install が通った**（5.44 GB・270 本・torch 2.14.0+cu130・MPI 動作・TRT の import は libcuda が無いだけで落ちる = CPU では想定どおり）・段取り 0 の Colab notebook を生成（CPU テスト 17 passed）→ **10-22 段取り 0 完了: 関門 1 不通過（TRT の `thinking_token_budget` は one-model の MTP で黙って捨てられる = 21 / 21 本で `</think>` 0 回・vLLM は 21 / 21 本で 2,047）→ 段取り 2 に進まない（TRT の提出 kernel は今の版で作らない・SOFT）。副: T ÷ V は 9B の 21 本で 1.08・6 本で 0.96 = **本数で変わる**（即時監査で「長い文脈で消える」から訂正）**】

> 実験ノート（EN）。前提: [exp112](../exp112/README.md)（L4 1 枚・9B の block FP8 で区間の中の decode ×1.12・灰色）・[tensorrt-llm-2026-10](../../wiki/research/external/tensorrt-llm-2026-10.md)・[AN033](../../wiki/analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（本番の 1 歩 = 98 ms ＋ 44 ms × 文脈の和）
> 既存記録の grep（`grep -rln -i "exp114\|trtllm-serve\|tensorrt" wiki/ experiments/*/README.md`）: exp112・research・ideas だけ

## 本番の harness が vLLM に依存している所（exp068 の notebook・14 の code セル・~19 万字）

`thinking_token_budget`（11 か所）・`/tokenize`（10）・`/metrics`（3）・rescue の `/v1/completions`（8）・`chat_template_kwargs`（6）・`reasoning_content`（6）・`--speculative-config` と server の variant

## ソースで確かめたこと（10-22・TensorRT-LLM v1.4.0rc1 / vLLM v0.30.0）

- vLLM の `thinking_token_budget`: 思考のトークン（最後の `<think>` から数える）が予算に達したら、reasoning parser の終わりの文字列（qwen3 = `</think>` の 1 トークン）を logits で強制（`vllm/v1/worker/gpu/sample/thinking_budget.py`）
- **TRT-LLM 1.4.0rc1 にも `thinking_token_budget` がある**（試作・`CompletionRequest` / `ChatCompletionRequest` の両方・`--reasoning_parser` が要る）: 同じく「予算を使い切ったら終わりの列を強制する」Python の logits 処理器（`llmapi/thinking_budget.py`）
- 未確認の危険: ①one-model の MTP の経路は「logits を編集する口が無い」と書かれ（`spec_sampler_base.py`）、min_length などは 400 で拒否するが、logits 処理器は拒否の一覧に無い → **MTP と併用して本当に効くかは未確認**（黙って効かない恐れ）②logits 処理器のある要求は in-graph のサンプリングを外れる（`sampler.py` の `_request_bypasses_in_graph_sampling`）→ **21 本全部に付けると遅くなる恐れ**
- 自前の 2 段（`</think>` で止めて足して続ける）は、この構造で TRT の KV の再利用が無効（`modeling_qwen3_next.py`: snapshot の方針が設定されるまで block reuse を切る）→ 上限に当たった本（~半分）で ~6〜7 万トークンの prefill をやり直す → +9% を食う公算 → 使わない

## 段取り（案）

0. **Colab L4 1 枚・9B で思考の上限の挙動と費用を測る**（安い・数 units）: TRT ＋ MTP 2 ＋ `thinking_token_budget`（小さい予算 2,048）で ①予算ちょうどで `</think>` が強制されるか ②付けた / 付けないで速さ ③vLLM の同じ要求と並べる。ついでに長い文脈の傾き（8 本 × 24k・vLLM に max-num-batched-tokens 8192）
1. **wheelhouse**（CPU・クォータを使わない）: Kaggle の CPU kernel（internet あり）で TRT-LLM 1.4.0rc1 ＋ torch 2.14.0+cu130 一式を `pip download` → offline の install と import を試し、MPI（mpi4py ＋ openmpi のライブラリ）の有無を見る → その kernel の出力を提出 kernel に attach
2. **提出 kernel**: exp068 の notebook にパッチ。server の variant の先頭に TRT（trtllm-serve・TP4・MTP 2・FP8 KV・同時 21）を足し、**起動しない / preflight を通らない → exp068 の vLLM の variant 0 に落とす**（提出が壊れない）。harness との間に薄い proxy（`/tokenize` と `/metrics` を vLLM と同じ形で返す）
3. **Kaggle の commit**（土曜 10-24 09:00 JST のクォータの戻りの後・~3h）→ 関門 → 提出（優先度 中: exp110 の後）

## 段取り 1 の結果（10-22・kernel `hiranorm/trtllm140rc1-cp312-wheelhouse` v1・CPU・`runs/wheelhouse_v1/report.json`）

- 環境: 本番と同じ docker image（`57e612b4…`）・Python 3.12.13・**image に OpenMPI の system の library がある**（`libmpi.so.40` ほか・`ldconfig`）
- `pip download`: tensorrt_llm 1.4.0rc1（1.89 GB）・torch 2.14.0+cu130（529 MB）・nvidia の CUDA 13 の library 群ほか **270 本・5.44 GB**（153 s）＋ mpi4py 4.1.2 / openmpi 5.0.11 の wheel。sdist は `llist-0.7.1.tar.gz` の 1 本だけ（offline の install の中で build が通った = image に compiler がある）
- offline の install（`venv --without-pip` ＋ image の pip に `--python`・`--no-index --find-links`）: **rc 0（286 s）**
- 確かめ: `torch 2.14.0+cu130 / CUDA 13.0` ✓・`mpi4py` が Open MPI 5.0.11 を読む ✓・`import tensorrt_llm` は `libcuda.so.1` が無くて落ちる（GPU の無い CPU kernel では想定どおり・GPU の kernel で確かめる）。image の sitecustomize が `wrapt` を探す警告（venv に無い）→ 害なし・提出 kernel では wheelhouse に wrapt を足すか無視
- 出力: `/kaggle/working/trtllm140rc1_cp312_wh.zip`（無圧縮・5.85 GB）→ 提出 kernel に `kernel_sources` で attach（kernel の出力の zip は展開されない公算 → 起動時に unzip・~1 分）

## 段取り 0（Colab L4・`notebooks/exp114_colab_budget_longctx_l4.ipynb`）

- 生成器 [build_colab0.py](build_colab0.py)・ベンチ [bench0.py](bench0.py)（exp112 の bench を引き継ぎ、即時監査の直し: 5 秒ごとの /metrics の系列で区間の中の速さを直接数える・本文の全文と iteration stats の全部を保存・vLLM にも `--max-num-batched-tokens 8192` と `--reasoning-parser qwen3`）・入力は exp112 の `prompts_v2.json`（短い順の 21 キー）
- 腕（順は T9b → V9b → V9 → T9 → T4L → V4L → V9L → T9L = 対ごとに先後を入れ替える）:
  - ① 9B の block FP8・21 本 × 3,072（ignore_eos）: T9 / V9（上限なし）・**T9b / V9b（`thinking_token_budget` 2,048）**。上限の後も ignore_eos で 3,072 まで続ける = 4 腕の長さが揃う
  - ② 長い文脈: T4L / V4L（4B・8 本）・T9L / V9L（9B・6 本）× 24,576（窓 32,768・1 本の文脈 ~4.5k → ~29k）
- CPU テスト [test_exp114_bench0.py](test_exp114_bench0.py)（17 passed: 偽のサーバで 3 腕・計器の系列・上限の warmup・本物のコマンド・腕・KV の見積もり・notebook の compile・埋め込みの一致・定義前の名前・順・gzip・関門 0）
- 費用: 起動 8 回（5〜10 分）＋ ① 4 × ~3 分 ＋ ② 4 × 8〜16 分 → **~2〜2.5h**（L4）

## 事前登録（段取り 0・2026-10-22・回す前）

**計器**: 区間の中の全体の速さ = TRT は iteration stats（`numGenRequests` = 本数・`numContextRequests` = 0 の歩）の（本数 ＋ 受理）の和 ÷ 時刻の幅・vLLM は 5 秒の系列のうち running = 本数・prompt_tokens の増え 0 の区間の generation_tokens の差 ÷ 時間。上限の位置 = 生成の本文をトークンに直した最初の `</think>` の前のトークン数（`budget_check.json`）

**関門（段取り 2 = 提出 kernel を組むか）**:
1. **上限が効く**: T9b の 21 本すべてで最初の `</think>` が 2,048 ± 3 トークン（MTP の 1 歩 = 最大 3 トークンの行き過ぎを許す）かつ `</think>` が 1 回だけ（V9b も同じ形か並べる）。外れたら → TRT の上限は MTP と併用で効かない = **段取り 2 に進まない**（MTP を切ると速さの得が消える）
2. **上限の費用**: T9b ÷ T9（区間の中の速さ）≥ **0.95**
3. **主: T9b ÷ V9b（区間の中・両方とも上限つき = 本番の形）≥ 1.08** → 段取り 2 へ。1.03〜1.08 は灰色（ユーザーと決める）・< 1.03 → 進まない
- 副（判定にしない）: 長い文脈の傾き（1 歩 = 定数 ＋ 傾き × 文脈の和・TRT は iteration の timestamp と numGenKvTokens・vLLM は 5 秒の系列と KV の使用）→ 9B の傾きの比 b_TRT ÷ b_vLLM と、AN033 の本番の形（98 ms ＋ 44 ms / M）に当てた 37k での速さの比の見込み。壁時計の比（prefill の設定を揃えた後）。受理長
- **この計器に負けうる経路は写るか**: 写る —— 上限が効かない・上限の処理で遅くなる・長い文脈で差が縮む。写らない: TP4 の all-reduce・27B の形・Kaggle の offline の install（段取り 1 が見る）・正解率

## 結果（段取り 0・10-22・Colab L4・`python3 experiments/exp114/analyze0.py` → `runs/analysis0.json`・一次: `runs/colab/budget_longctx_l4_v1/`）

8 腕すべて完走（error 0・計器の poll の失敗 0）。

**関門 1（上限が効く）= 不通過**（`budget_check.json`）:

| 腕 | 最初の `</think>` が 2,048 ± 3 | `</think>` 0 回 | 1 回だけ | 思考のトークン |
|---|---|---|---|---|
| T9b（TRT ＋ MTP 2 ＋ 予算 2,048） | **0 / 21** | **21 / 21** | 0 | —（3,072 まで思考のまま） |
| V9b（vLLM ＋ MTP 2 ＋ 予算 2,048） | 21 / 21 | 0 | 18（3 本はモデル自身がもう 1 回 `</think>` を書いた） | 2,047（全本） |

- 処理器が logits に一度も触れていない直接の証拠（即時監査）: **T9 と T9b（同じ seed）の本文が 7 / 21 本で 3,072 トークンの最後まで文字単位で一致**（残りは冒頭か終盤で分かれる = バッチの非決定性・2,048 の位置では分かれない）。V9 と V9b は ~2,048 トークンの位置で分かれる
- 機序（一次資料 = TRT-LLM v1.4.0rc1 の source・推論を含む）: completions の経路は `add_thinking_budget_logits_processor` で処理器を付ける（`serve/openai_server.py`）。one-model の MTP は forward の中で guided decoder → `sample_and_accept_draft_tokens` の順にサンプルし、ユーザーの logits 処理器を呼ばない（`_torch/speculative/mtp.py`）。`spec_sampler_base.py` の docstring が「logits を書き換える口が無い」と書くのは min_length などについてで、**logits 処理器を捨てると明記した文は無い**（拒否の一覧にも無い → 黙って無視される、は source からの推論）。**MTP を外した TRT ＋ 予算の対照は回していない** → 原因を MTP に帰す点は実験で切り分けていない
- warmup（予算 32）の本文は `ids[0][:2048]` の切った prompt なので `<think>` は**生成の側**に出ている（"assistant\n<think>\n…"）。それでも強制されない → 「prompt の中の `<think>` が処理器の `token_ids` に入らない」という別経路は除外できる（即時監査）
- vLLM 側の上限の費用: V9b ÷ V9 = 0.986（~1.4%）
- **関門 2・3 は読めない**: T9b ÷ T9 = 1.006・T9b ÷ V9b = 1.106 は数字の上では線（0.95・1.08）を越えるが、**T9b は上限が付いていない = 処理器を呼ばない本と同じ**（費用 0 は当然）→ 「本番の形（上限つき）での比」にならない。事前登録の判定に使わない

**副: 速さ（区間の中・事前登録の計器）**:

| 対 | 本数 × 長さ | 文脈の和 [M] | TRT tok/s | vLLM tok/s | **T ÷ V** | 1 歩 [ms] T / V | 受理長 T / V |
|---|---|---|---|---|---|---|---|
| T9 / V9 | 21 × 3,072 | 0.09〜0.15 | 622.3 | 573.9 | **1.084** | 87.6 / 95.7 | 2.60 / 2.62 |
| T9b / V9b（上記の注意つき） | 21 × 3,072 | 0.09〜0.15 | 625.7 | 565.9 | 1.106 | 87.5 / 96.1 | 2.61 / 2.59 |
| T4L / V4L | 8 × 24,576 | 0.03〜0.21 | 316.8 | 292.1 | **1.085** | 64.0 / 70.5 | 2.53 / 2.57 |
| T9L / V9L | 6 × 24,576 | 0.02〜0.16 | 207.6 | 215.7 | **0.962** | 74.6 / 72.5 | 2.58 / 2.61 |

- 1 歩 = a ＋ b × 文脈の和（腕の中で当てた）: T9L 66.5 ＋ **91.7** / M（se 0.3）対 V9L 65.2 ＋ **80.7** / M（se 1.1）・T4L 53.5 ＋ 85.5 対 V4L 60.8 ＋ 80.0。短い 21 本の腕では T9 77.1 ＋ 84.0（se 5.5）対 V9 84.9 ＋ 86.6（se 10.7）
- **腕の中で文脈の和を 5 つに分けた比**（即時監査で再集計・自分でも再実行して一致）:

| 腕 | 文脈の和 [M]（短い → 長い） | T ÷ V |
|---|---|---|
| 9B・21 本 | 0.095 → 0.155 | 1.061 / 1.090 / 1.097 / 1.088 / 1.087 |
| 4B・8 本 | 0.030 → 0.215 | 1.108 / 1.113 / 1.111 / 1.093 / 1.013 |
| 9B・6 本 | 0.022 → 0.155 | 0.962 / 0.967 / 0.961 / 0.956 / 0.962 |

- 読み（**即時監査で訂正**・初稿は「長い文脈では TRT の得が消える」）: 9B の 6 本は**いちばん短い区間（21 本の腕より文脈が短い）ですでに 0.96 で平ら** → 負けは文脈の長さではなく、**本数（21 → 6）と一緒に動いた設定（max_seq_len 16k → 32k・CUDA graph の batch 21 → 6）**による。TRT の 1 歩の定数の得（21 本で ~8 ms）は本数に依存し、6 本では消える。21 本の腕の中では文脈とともに縮まない（ただし文脈の和の幅は 0.06 M と狭い）。4B の 8 本は最後の区間で 1.01 に縮む = 長い文脈で縮む兆しは 4B にだけある。傾きの向きは腕で変わる（21 本: T 84.0 対 V 86.6・6 本: T 91.7 対 V 80.7・歩ごとの OLS の se は自己相関で過小）
- 本番の形（21 本前後 × 文脈の和 0.5〜1.3 M）での比は**未測定**。初稿の外挿（21 本の定数 ＋ 6 本の傾きで 0.6 M → 1.01）は別の base を混ぜた当てで、21 本の腕の中の傾きを使うと 1.07 になり結論が逆転する → **使わない**
- exp112 の「vLLM 214 ms/M」は今回の 6 本の腕で 81・21 本の腕で 87 ± 11。vLLM の設定（max-num-batched-tokens・reasoning parser）も変わっていて、差のすべてを計器に帰すのは未確定
- 壁時計: T9 146.6 s 対 V9 158.2 s（×1.079・prefill の設定を 8,192 に揃えた後）。exp112 の 1.185 からの差は prefill の設定のほかに生成長（6,144 → 3,072）も変わっていて、全部を prefill に帰せない

## 判定（事前登録どおり）

- **関門 1 不通過 → 段取り 2（TRT の提出 kernel）に進まない**（事前登録どおり）。「PyTorch backend・one-model の MTP 2・`/v1/completions`・token id の prompt」の設定で `thinking_token_budget` が効かない = **この設定では HARD**（測定 21 / 21・warmup・T9 と本文が一致）。本番は思考の上限（61,440）が無いと、上限に当たる ~47% の本（AN032）が 65k まで走る。MTP を切ると（vLLM の 27B・L4×4 で）×1.40（exp036）を失う見込みで、TRT の MTP の得は測っていない
- **閉じる範囲（SOFT）**: 「TRT-LLM 1.4.0rc1 の上の設定で本番の 27B を回す提出 kernel」だけ。速さの副は閉鎖の理由に**使わない**（本番の形の比は未測定・即時監査）
- **閉じていない（保留 → ideas）**: ①上限を自前の 2 段（max_tokens で止めて `</think>` を足して続ける）で作る案（再 prefill の秒数 × 上限に当たる率 ~47% が未測定）②two-model の MTP（`two_model_spec_dec.py`）で処理器が通るか ③MTP を外した TRT で予算が効くか（原因の切り分け）
- 再開条件: ①TRT の新しい版で投機の経路が logits 処理器を通す（または MTP なしで効くと分かり、原因が MTP の経路だと確かめる）**かつ** ②9B の **21 本 × 長い生成**（文脈の和 ≥ 0.5 M）で T ÷ V ≥ 1.08 を測る。②は 2 段の案を開けるときにも先に要る
- 段取り 1 の wheelhouse（kernel `hiranorm/trtllm140rc1-cp312-wheelhouse`・5.85 GB）は残す（消さない）

**この計器に写らなかったもの**: TP4 の all-reduce（TRT の得がそこで増えるか減るか）・27B の形（GDN の層の比が 9B と違う）・Kaggle の L4×4 の実機

## 即時監査（agent・2026-10-22）

`en-auditor`: 関門 1 の不通過は残る（T9 と T9b の本文が 7 / 21 本で全文一致 = 処理器が logits に触れていない直接の証拠を追加）。数字（速さの表・傾き・壁時計）は `analyze0.py` の再実行で一致

| 指摘 | 処置 |
|---|---|
| 重大: 「長い文脈では TRT の得が消える」は帰属が逆。9B の 6 本は文脈の短い区間ですでに 0.96 で平ら = 本数 21 → 6（と max_seq_len・CUDA graph の batch）の交絡 | 受け入れ（自分でも区間の再集計を回して一致）→ 副の読みを書き直した・タイトル・results・handoff・研究ノートの行も直した |
| 重大: 閉鎖の理由の片方（本番への外挿 1.01）は別の base を混ぜた当てで、21 本の傾きなら 1.07 で逆転 | 受け入れ → 外挿を使わない・閉じる範囲を「この版・この設定の提出 kernel」に狭めた・2 段の案は保留へ |
| 重大: 原因を MTP に帰す対照（MTP なしの TRT ＋ 予算）が無い・source に「logits 処理器を捨てる」と明記した文は無い（推論） | 受け入れ → 機序の段落を「推論を含む」に・HARD の範囲を設定で明示・MTP なしの対照を ideas の保留に |
| 限定: exp112 の 214 ms/M を「計器の誤り」と帰属したのは、vLLM の設定も変わっていて未確定 | 受け入れ → 本文と exp112 の訂正リンクを直した |
| 限定: 壁時計の 1.185 → 1.079 を prefill だけに帰せない（生成長も変わった） | 受け入れ → 直した |
| 出典: ~50% は AN032（47%）・×1.40 は exp036（vLLM・27B） | 受け入れ → 直した |
| 確かめられなかった: `_execute_logit_post_processors` の本体・L4 の clock の低下（T9L は V9L の後） | 記録だけ（腕の中の比が平らなので、副への影響は小さい見込み） |
