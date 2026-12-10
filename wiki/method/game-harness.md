# ゲームハーネス（v1）—— 27B に Python REPL を渡して train で検証しながら解かせる仕組み

> 関連: [index](index.md) · [budgeted-inference](budgeted-inference.md)（予算の下での形の比較）· [results](../experiments/results.md) · [exp011](../../experiments/exp011/README.md)（設計と rep32）· [exp012](../../experiments/exp012/README.md)（L4×4 と単体提出）· [exp013](../../experiments/exp013/README.md)（画像）· [exp015](../../experiments/exp015/README.md)（MTP・INT4）· [exp016](../../experiments/exp016/README.md) / [exp017](../../experiments/exp017/README.md)（SGLang）· [exp018](../../experiments/exp018/README.md)（effort）· [exp020](../../experiments/exp020/README.md)（直答との比較）· [AN007](../analysis/AN007-2026-10-08-second-candidate-population.md)（false pass）· [AN008](../analysis/AN008-2026-10-08-unverified-episodes.md)（未検証の落ち方）

**ステータス**: v1 は単体提出（exp012 v2・SGLang 版 exp017）と hybrid v1（exp014）で使用済み。いまの主軸は直答（exp021〜）。ハーネス v2 の設計の土台としてこのページを書く（2026-10-11 時点のコード）

## 一言で

1 タスク = 1 つの「ゲーム」。train の各ペアが「レベル」で、モデルは状態の残る Python REPL（道具は `python` 1 本）で盤面を調べ、`transform(grid)` を書いて `check(transform)` を呼ぶ。全レベルを再現した transform の test 出力だけが「検証済みの答え」になり、提出ではその多数決で 2 attempts を埋める。

## 全体の構成

```
Kaggle kernel（L4×4・12h）                                     ※ Colab では runner.run_eval が同じ job を回す
 └ game_submit_main.main            exp012/game_submit_main.py
    ├ 最初に fallback の submission.json（全部 test input のコピー）を書く
    ├ vLLM サーバを起動（TP4・FP8 重み・FP8 KV・prefix caching・tool parser qwen3_coder・reasoning parser qwen3）
    ├ run_episodes: (タスク, 周) を同時 24 本で投げる。周 0 = 全タスク 1 エピソード → 周 1 … 締切まで
    │   └ job = game.play(...)      exp011/game.py：1 エピソード（multi-turn の会話）
    │        ├ ターンごとに /v1/chat/completions（tools = [python]）
    │        └ Repl（子プロセス・1 エピソード 1 つ）でコードを実行し、出力を tool の返事として会話に追記
    └ 10 分ごと・最後に submission.json を書き直す（submit_main.build_submission: 検証済みの多数決）
```

標準ライブラリだけで書いてある（vLLM は別プロセスのサーバ）。notebook には `%%writefile` で `synth.py`・`runner.py`・`submit_main.py`・`game.py`・`game_submit_main.py` を書き出して import する（生成器は [build_game_submit.py](../../experiments/exp012/build_game_submit.py)・Colab は [build_colab.py](../../experiments/exp007/build_colab.py) の MODE "game"）。

## 1 エピソードの流れ（`game.play`）

### 最初の会話（turn 0 のプロンプト）

- **system**: `synth.SYSTEM_PROMPT`（ARC の説明 1 行）＋ゲームの規則と API の説明（[game.py](../../experiments/exp011/game.py) の `SYSTEM_PROMPT`）。要点:
  - 各 train ペアがレベル。1 つの transform が全レベルを再現したら、その test 出力が検証済みの答えになる。test は最後のレベルで判定を返さない
  - 使える API の一覧（下の表）。「自前のループで出力を比べるな、`check` だけがレベルをクリアして答えを記録する」
  - 標準ライブラリだけ（numpy なし）・ファイル / 子プロセス / ネットワークなし
  - 「トークンの予算は限られる。長く考えるより早くコードを走らせよ」
  - 全レベルをクリアしたら（または手の答えを出したら）`finish()`
- **user**: train を `Level i (training example i)` として入出力のグリッド（数字を空白区切り）、test を `Test input j (final level, no feedback)` として並べ、「`python` を使って始めよ」。画像（exp013）は既定で付けない

### REPL に入っている API（子プロセスの `_NS`）

| 名前 | 中身 |
|---|---|
| `train` / `test` | タスクのデータ（test は input だけ）。コピーを渡すので書き換えても判定は壊れない |
| `show(grid)` / `diff(a, b)` | 表示・違うセルの列挙（最大 30） |
| `objects(grid, bg=0, diag=False)` | 同色の連結成分（color・cells・bbox） |
| `Canvas` | 盤面の編集（resize・set・fill_rect・flood_fill・paste・copy・show） |
| `check(transform)` | 全 train の入力に transform を当て、レベルごとに CLEARED / FAILED（大きさ違い・違うセル数と最大 30 セル）を表示。全部通れば「検証済みとして記録した」と表示。**実行中は `train` / `test` を名前空間から外す**（transform が train を引いて答えを写せないように。1 回書きと同じ定義） |
| `submit(grid, j)` | 手で作った test の答え（未検証）を記録 |
| `finish()` | エピソードを終える |

### 1 ターン

1. **このターンの上限を決める**: `mt = min(turn_max_tokens 12,288, 残りの予算, max_model_len − 推定プロンプト − 512)`。`mt < min_turn_tokens 4,096` なら終える（予算切れ = `budget`、窓 = `context`）
2. **思考の上限**: `think = max(512, min(turn_think 8,000, mt − answer_reserve 4,096))` を `thinking_token_budget` に差し込む。reasoning_effort は medium（exp018 で low / xhigh は損）
3. **送る**: 会話全体＋`tools=[python]`・`tool_choice="auto"`。サンプリングは temperature 1.0・top_p 0.95・top_k 20。seed は (タスク, k, ターン) で決定的。400 が返ったら extras（effort → thinking 予算）を順に外して投げ直す
4. **応答を処理する**:
   - tool call がある → 各 call の `code` を REPL で実行し、出力（4,000 文字で切る: 頭 70%・尻 25%）を `role: tool` で返す
   - tool call は無いが ```python がある → 最後のブロックを実行して `user` で返す
   - どちらも無い → `NUDGE`（「python を使え」）を `user` で返す
5. **親が判定し直す**: 子の `check` が記録したイベント（train の出力・test の出力・ソース）を受け取り、**親が自分の持つ train の正解で照合する**（子の表示は案内でしかない）。全一致なら `verified` に積む
6. **終わる条件**: `finish()` が呼ばれた（`finish`）・コードを走らせないターンが 2 回続いた（`idle`）・20 ターン（`max_turns`）・予算 / 窓（上の 1）・締切（提出では `deadline` でそこまでの結果を残す）

### 会話の持ち方

- **追記だけ**（先頭を書き換えない）。prefix cache を崩さないため（ARC3 AN043 の知見）
- **前のターンの思考を残す**（`keep_reasoning=True`）。assistant のメッセージに `reasoning` を入れて送り、chat template が描画する。持ち越しの率は残差で 0.97（`_carry`）。持ち越さない腕は正解 4 対 10 で負け（exp012 v15）、直近 1 ターンだけは判定不能で保留（v16）
- 窓の見積もりは文字数で: 道具の出力・プロンプトは 1 文字 1 トークン、本文は 1/3、tool の引数は 1/2（グリッドの文字列は実測 0.69〜0.96 トークン / 文字）
- `max_model_len` = 16,896 ＋ 49,152 ＋ 20 × 2,048 を 4,096 に切り上げた 110,592

### エピソードの終わり

- 検証済みがあれば、**最後に検証された** transform の test 出力がそのエピソードの答え（`test_pred`）
- 検証が無ければ答えは無い。計器として、モデルが定義した 1 引数の関数を最大 5 個 `check` し直す（`auto_check`）が、**答えには使わない**（分析用の helper も拾ってしまう計器 —— AN008 の即時監査）
- 手の答え（`submit`）は `manual_pred` に残るが、**提出ファイルには入らない**（`ranked_with_manual` は集計だけで使う）

### REPL（子プロセス）の囲い

- `python -I -u` の子プロセス。環境変数は PATH などだけ（KAGGLE_KEY などを渡さない）・`RLIMIT_AS` 4 GiB・BLAS 1 スレッド・cwd `/tmp`
- audit hook: 子プロセス・削除・ネットワーク・ctypes を拒否。パスに solution・/kaggle・/content・Drive などを含む open / listdir を拒否・書き込みの open を拒否
- 1 セル 30 秒。時間切れ・異常終了なら作り直す（変数は全部消えると伝える）
- 漏れの印: transform が `train` / `test` を参照した（`train_refs`）・train から作ったグローバルの表を参照した（`data_refs`）・囲いの内部の名前を書いた（`SUSPICIOUS`）。答えには影響させず、層別に使う

## 答えの組み立て（`submit_main.build_submission`）

- test input ごとに、検証済みのエピソードの test 出力を**票の多い順**（同票は k の小さい方）に並べ、30×30 以内のものから 2 つ
- 足りない枠は **test input をそのままコピー**（fallback）。検証済みが 1 つしか無いタスクの attempt 2、検証が無いタスクの両方がこれになる
- hybrid v1（exp014）では、NVARC の後の残り時間でゲームを回し、`[ゲームの 1 位, それと違う NVARC の 1 位]` で統合した

## 提出（rerun）での回し方

| 項目 | 値（exp012 v2） | 理由・メモ |
|---|---|---|
| 同時本数 | 24（`max_num_seqs`） | KV の容量（FP8 KV で ~1.44M トークン）の中で |
| 投げる順 | タスクの JSON の長さの短い順（`by_size`）・周 0 を全部投げてから周 1 | 時間が足りなければ重いタスクが fallback になる |
| 周の上限 | 4 | 実際は 49k の予算で周 1 はほぼ回らない見込み（exp012） |
| 締切（T0 = kernel の開始） | 新規停止 10.2h → 新しいターンを始めない 10.8h → 見捨てる 11.15h | 1 ターン 12k は L4 で最大 ~17 分 |
| サーバの予備 | FP8 KV → FP8 KV ＋ TRITON_ATTN → BF16 KV（同時 16） | 起動しなければ次の構成。通信エラー 8 連続で再起動（次の構成から） |
| commit（Save & Run） | rep32 以外の eval 88 を 2.6h・1 周 | 速度（エピソード/h）と当たりを `game_l4_log.json` に |

## 設定値の一覧（Colab の PRESET と Kaggle で共通）

| キー | 値 | 意味 |
|---|---|---|
| `episode_tokens` | 49,152 | 1 エピソードの生成（completion）の合計の上限。実際は 45,056 を超えたところで止まる（次のターンが 4,096 未満になる） |
| `turn_max_tokens` / `turn_think` | 12,288 / 8,000 | 1 ターンの上限と、その中の思考の上限 |
| `answer_reserve` / `min_turn_tokens` | 4,096 / 4,096 | 思考の後に残す分 / これ未満ならターンを始めない |
| `max_turns` / `max_idle_turns` | 20 / 2 | |
| `cell_timeout` / `tool_output_chars` | 30 秒 / 4,000 文字 | |
| `keep_reasoning` | True | 前のターンの思考を送る |
| reasoning_effort | medium | |
| KV | FP8 | |

## 実測でのエピソードの形（数字の正は各 EN）

rest88（exp020・Colab G4・176 エピソード）と rep32（exp011・64 エピソード）の `game_stats`:

| | rest88 | rep32 |
|---|---|---|
| 終わり方 budget / finish / max_turns | 110 / 52 / 14 | 13 / 48 / 3 |
| ターンの平均・1 エピソードのトークン | 10.8・3.85 万 | 9.5・2.78 万 |
| check を呼んだ / 検証に届いた | 71 / 59 | 51 / 48 |
| 検証済みのうち test を外した（false pass） | 31 | 10 |
| 思考が上限 8k で切れたターン | 566 / 1,900 | 125 / 608 |
| 手の答え（`submit`） | 0 | 0 |
| プロンプトの最大 | 6.9 万 | 6.2 万 |

- 道具の使い方の崩れは無い（tool_invalid 3 / 1,900・code_block 0・NUDGE 1）。parser と template は正しく動いている
- 難しい側（rest88）では、**予算切れが 6 割・check に届かないエピソードが 6 割**。AN008（rep32）では、check なしで終わった本のほとんどが `transform` を一度も書いていなかった
- **検証済みでも半分は外れ**（rest88 で 59 中 31）。train で決まらない曖昧さを片方に決めて外す型がある（exp013 追試・AN007）
- 手の答えの経路は、どちらの集合でも一度も使われていない

## なぜ効くと考えられるか

- **検証できる**: train の出力が見えているので、transform の正しさの必要条件（train の全再現）をモデル自身が道具で確かめられる。直答（出力グリッドを直接書く）にはこれが無い
- **直せる**: check の差分（どのセルが違うか）を見て、同じ会話の中で仮説を直せる。1 回書き（1 発でプログラム）は直せない
- **答えを選べる**: 検証済みの transform だけを答えにするので、多数決の母集団がきれい（未検証の出力で枠を汚さない）
- **止められる**: 検証できたら `finish()` で止まる。易しいタスクで予算を使い切らない（rep32 で finish 48 / 64）

## このコンペでどう効くか（予算の下で）

- 予算の物差しは [budgeted-inference](budgeted-inference.md)。ゲームは 1 タスク ~7.5 万（2 エピソード）で、L4 の 1 タスクの予算（~2.9〜3.6 万）の 2 倍以上を使う → 被覆が律速
- ゲームは壁時計で生成の中央値の速度より 1.08〜1.30 倍遅い（AN010）。主因は**再 prefill**: vLLM の hybrid（GDN）の prefix cache は「前のプロンプトのブロック境界まで当たるか全外れか」で、ターンの間に KV が追い出されると ~4 万トークンを prefill し直す（exp012 v2: ターンの 25% が全外れ・前のターンの壁時計 ≥ 700 秒でほぼ必ず）
- SGLang は部分的な再利用で新しい prefill が 702 対 vLLM 4,164 / ターン（exp017）だが、L4 では KV が半分（0.75M 対 1.44M）。12h の後半（KV が律速する局面）は未測定
- 実 LB: 単体 16.11（exp012 v2）・SGLang 版 15.00（exp017 1 本目）。直答単体の見込みより下（AN009・AN010）

## 効かない / 悪化する条件

- **予算が足りないタスク**: 規則に届く前に 4.5 万で切れる。思考が 8k で切れるターンが rest88 で 3 割あり、1 ターンで進める量も削られている。予算を 32k に下げると正解 6 対 10（exp012 v14・方向は機序どおり・大きさは判定不能）
- **train で決まらない曖昧さ**: 検証は必要条件でしかない。難しい集合ほど false pass が増え、検証済みの多数決が外れる
- **transduction 向きのタスク**（プログラムに書きにくいが答えは見える）: `submit` の経路はあるが使われず、提出にも入らない。直答だけが取るタスク 15 対 ゲームだけ 5（exp020）は、この層の取りこぼしと矛盾しない（未分離）
- **長い会話の文脈**: 持ち越した思考で文脈が 6〜7 万まで伸び、1 トークンが高くなる（t(c) = a + b·c）。KV の追い出し → 全外れ → 再 prefill の連鎖
- **effort を変える**: low は偽の合格が増え、xhigh は予算切れが増えた（exp018・この予算で）

## 1 回書き＋直し（`exp007/harness.py`）との違い

- exp007 の refine は「1 回書きのプログラムを走らせ、train の差分を user で返して最大 K 回書き直す」。道具は無く、ハーネスが差分を作って渡す
- ゲームは、モデルが自分で調べ方を選ぶ（show・objects・小さな実験）。差分の表示は `check` が同じ形で返す
- refine は同じトークンで 2 本足す対照に −1.31（exp007）、ゲームは同じ実トークンの 1 回書きに +13.3（exp011 rep32）

## 実装

| 部品 | ファイル | 主な関数 |
|---|---|---|
| 1 エピソード・REPL・集計 | [exp011/game.py](../../experiments/exp011/game.py) | `play`・`Repl`・`_CHILD`（子の API と囲い）・`view_messages`（思考の持ち越し・SGLang の `reasoning_content`）・`turn_extras`・`game_stats` |
| 提出 kernel | [exp012/game_submit_main.py](../../experiments/exp012/game_submit_main.py) | `main`・`start_server`・`run_episodes`（周・4 段の締切・再起動）・`speed`・`dump` |
| 提出ファイル | [exp007/submit_main.py](../../experiments/exp007/submit_main.py) | `build_submission`・`check_submission` |
| 多数決・再開・保存（Colab） | [exp007/runner.py](../../experiments/exp007/runner.py) | `ranked_attempts`・`run_eval`・`RunStore` |
| プロンプトの部品・実行 | [exp007/synth.py](../../experiments/exp007/synth.py) | `grid_to_text`・`chat`・`run_transform` |
| SGLang 版 | [exp017/sgl_l4_main.py](../../experiments/exp017/sgl_l4_main.py) | |
| CPU テスト | [exp011/test_game.py](../../experiments/exp011/test_game.py)・[exp012/test_exp012.py](../../experiments/exp012/test_exp012.py) | |

## ここから出たアイデア（ハーネス v2 の設計の入口）

書き下して見えた、v1 の構造上の空き:

- **未検証のタスクの枠が空いている**: 検証が無いタスクと、検証済みが 1 つしかないタスクの attempt 2 は test input のコピー。そこに直答の答え（や `submit` の答え）を入れれば、検証済みの枠を壊さずに足せる。段階式（[exp028](../../experiments/exp028/README.md)）・直答の答えを道具で確かめる案（[ideas](../experiments/ideas.md) のハーネス 10-11 追記）と同じ方向
- **`submit` は使われていない**（0 / 240 エピソード）: プロンプトと API の説明のトークンを払っているだけ。v2 では外すか、直答の答えを渡して「train の規則と合うか」を道具で確かめさせる形に変える
- **予算の使い方**: 予算切れの本は transform を書く前に切れている（AN008）。早く仮説を書かせる（最初の数ターンで check を 1 回呼ばせる）か、届かないエピソードを早く見切る
- **false pass**: 検証済みの票が割れたときに、train で決まらない曖昧さを 2 枠に分ける案（[ideas](../experiments/ideas.md)・AN007 で優先度を下げた）
- **再 prefill**: 持ち越す思考を短くする（直近 1 ターン・v16 で保留）か、SGLang の部分的な再利用。どちらも KV と精度の交換で、L4 の 12h で測っていない

## 参考

- ARC3 の Duck（Tufa Labs）・da-fr の REPL ハーネス（[landscape-2026-10](../research/external/landscape-2026-10.md)・[flash-next-on-4xl4](../research/external/flash-next-on-4xl4.md)）
- 設計時の見送った案（盤面操作だけ・Duck の素の移植）は [ideas](../experiments/ideas.md) の「見送った選択肢」2026-10-05
