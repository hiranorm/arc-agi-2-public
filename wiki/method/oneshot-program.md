# 1 回書き —— 27B に `transform(grid)` を 1 発で書かせ、train で検証して test に当てる

> 関連: [index](index.md) · [budgeted-inference](budgeted-inference.md) · [game-harness](game-harness.md)（同じ検証を multi-turn で）· [direct-answer](direct-answer.md) · [results](../experiments/results.md) · [exp007](../../experiments/exp007/README.md)（導入・本数と深さ・差分で直す refine）· [exp023](../../experiments/exp023/README.md)（xhigh）· [exp024](../../experiments/exp024/README.md)（xhigh の L4 提出）· [exp028](../../experiments/exp028/README.md)（段階式）· [AN007](../analysis/AN007-2026-10-08-second-candidate-population.md)

**ステータス**: 単体提出は medium で LB 6.11（土台にならない）・xhigh 24k の提出（exp024）は LB 待ち。段階式の第 1 周（exp028・「間」）の候補

## 一言で

1 要求でプログラム（`def transform(grid)`）を書かせ、親が別プロセスで train の入力に当てる。train の出力を全部再現したプログラムだけを「検証済み」とし、その test 出力の多数決で 2 attempts を埋める。直すターンは無い（1 回書いて終わり）。

## 仕組み

### 1 要求（[exp007/synth.py](../../experiments/exp007/synth.py)・[runner.py](../../experiments/exp007/runner.py) の `score_sample`）

- **プロンプト**（`build_messages`）:
  - system: 「You are an expert at solving ARC-AGI puzzles. … Grids are lists of rows; each cell is an integer color 0-9.」
  - user: train を `Example i / Input (HxW): / Output (HxW):` でグリッドを数字の空白区切りで並べ、「全部の入力を出力に写す規則を見つけ、`def transform(grid)` を書け・train の出力を全部正確に再現すること」→ test の入力を並べ、「` ```python ` のコードブロック 1 つで答えよ（helper 可）」
  - ライブラリの指示は 2 版: `stdlib`（numpy なし・提出の既定）/ `numpy`
- **effort と思考の上限**: medium（exp007〜）/ xhigh（exp023〜）。思考の上限 24,000（`thinking_token_budget`）・`max_tokens` 28,672。xhigh 61k の腕も測った（exp023 の A）
- **コードの取り出し**（`extract_code`）: `def transform(` を含む最後の ```python ブロック。本文に無ければ思考からも拾う（`code_src` = content / reasoning）
- **実行と検証**（`run_transform`・`evaluate`）: 子プロセス（`python -I`・`RLIMIT_AS` 4 GiB・BLAS 1 スレッド・10 秒）で train と test の入力に当てる。train を全部再現 = `all_train`。test 出力は 0〜9 の長方形のグリッドだけ残す

### 答えの組み立て（[exp007/submit_main.py](../../experiments/exp007/submit_main.py) の `build_submission`・`runner.ranked_attempts`）

- test input ごとに、**train 全一致のプログラムの test 出力**を票の多い順（同票は k の小さい順）に並べて上位 2 つ。30×30 を超えるものは飛ばす
- 足りない枠は test input のコピー（fallback）。train を通らないプログラムの出力は使わない（「未検証の出力も 2 枠目に」は見込みの比較だけ・budgeted-inference）

### 提出 kernel（LB 6.11 の版・exp024 は effort だけ xhigh）

| 項目 | 値 |
|---|---|
| サーバ | vLLM 0.30・TP4・FP8 重み・同時 16・窓 49,152 |
| 周 | 1 周 = 全タスクに 1 本（タスクの JSON の短い順）→ 周 2 … 最大 16 周を締切まで |
| 締切 | rerun 10.9h・猶予 900 s |
| サンプリング | temperature 1.0・top_p 0.95・top_k 20・seed は (タスク, k) で決定的 |

### 差分で直す refine（[exp007/harness.py](../../experiments/exp007/harness.py)・採用していない）

- 1 回書きが train を通らなかった本だけ、各ペアの PASS / FAIL・違うセル（最大 40）・出力のグリッド（最大 2 つ）を user で返して、最大 K 回書き直させる。コードが無い本は思考の末尾 8,000 文字を見せて「コードだけ書け」と救う
- 同じ程度のトークンで本数を 2 本足す対照に −1.31（exp007）→ 採用していない。multi-turn の一般形がゲーム（[game-harness](game-harness.md)）

## 実測での形（数字の正は各 EN）

- medium 24k（eval 120・N=8）: プログラム単体の top-1 20.17・hybrid の net +7.42（exp007）。単体提出の LB **6.11**（手元より ~3pt 低い）
- **xhigh 24k は medium 24k より大きく上**（h1 の 120 推定 35.6 対 11.9・+23.7）。**train 全一致のうち test の誤り（false pass）は 9% 対 48%**・97% が思考の上限で強制（exp023）
- xhigh 61k × 2 は 120 推定 54.2（直答 61k 47.3・ゲーム 40.8）だが、1 タスクのトークンが多く L4 の見込みでは直答より下（exp023 Q2・未決）
- 1 本 ~2.6 万トークン（xhigh 24k）で、L4 の 1 タスクの予算（~2.9〜3.6 万）に収まる —— 全タスクに届く唯一の形（budgeted-inference の「1 タスクのトークン < 予算」の領分・上限 21.5% で頭打ち）
- 本数と深さ: 同じ時間なら 24k × 本数が 48k × 2 本より良い（medium・exp007）

## なぜ効くと考えられるか

- **検証できる**: train の出力が見えているので、プログラムの正しさの必要条件をハーネスが機械的に確かめられる。直答には無い
- **安い**: 1 本が予算に収まる。train を通れば止められる（段階式の第 1 周）
- **xhigh で検証の質が上がる**: false pass が 48% → 9% に落ちる（medium は train に合わせ込んだ雑なプログラムが多い）
- **多数決が効く**: 独立に書いた検証済みのプログラムが同じ test 出力を出せば確度が上がる

## このコンペでどう効くか（予算の下で）

- 全タスクに届くが、1 本の精度の上限（xhigh 24k × 1 で ~21.5%）で頭打ち。予算が余っても、本数を足す（2 本・4 本）方向の伸びは小さい（AN009: medium は 1 / 2 / 4 本で上限 8.6 / 11.9 / 13.6）
- 直答との組み合わせ（段階式: 1 回書き → 不通過だけ直答）は被覆 1 で直答 +2 タスク・予算の下では s に対して鋸歯で「間」（exp028）
- ゲームの前段の模擬（exp038）で分かった「早い検証は信用できる・問題は検証の率」は、1 回書き xhigh の低い false pass（9%）と同じ向き

## 効かない / 悪化する条件

- **思考の上限が短い**: xhigh 24k は 97% が上限で強制。切られて書けない本が多く、不通過の 22 本は全部上限で切られ、train の一部だけ通る近い外れは 3 本（ideas）→ 直すより続きを考えさせる方が向き
- **effort medium**: false pass が半分で、多数決が外れに寄る
- **transduction 向きのタスク**: プログラムに書けないタスクは取れない（直答が取る層）

## 実装

| 部品 | ファイル | 主な関数 |
|---|---|---|
| プロンプト・取り出し・実行・検証 | [exp007/synth.py](../../experiments/exp007/synth.py) | `build_messages`・`extract_code`・`run_transform`・`evaluate`・`chat` |
| 1 本の採点・多数決・再開と保存 | [exp007/runner.py](../../experiments/exp007/runner.py) | `ask`（400 で extras を外す）・`score_sample`・`ranked_attempts`・`run_eval`・`summarize` |
| 提出 kernel | [exp007/submit_main.py](../../experiments/exp007/submit_main.py) | `main`・`run_generation`（周・締切・再起動）・`build_submission` |
| 生成器 | [exp007/build_submit.py](../../experiments/exp007/build_submit.py)・[exp024/build_oneshot_xhigh_submit.py](../../experiments/exp024/build_oneshot_xhigh_submit.py)（pull した版の effort だけ差し替え） | |
| refine（不採用） | [exp007/harness.py](../../experiments/exp007/harness.py) | `feedback`・`make_refine_job` |
| Colab の測定 | [exp007/build_colab.py](../../experiments/exp007/build_colab.py)（MODE 既定） | PRESET（s65h1_oneshot_xhigh・rest88a/b_oneshot_xhigh など） |

## ここから出たアイデア

- **直答の答えを 1 回書きで確かめる**（ハーネス v2 の (b) の安い版）: 直答の答えを見せて「train を再現し、test でこの答えを出す transform を書け」と 1 回書きで頼む。ゲームより 1 本が短く、xhigh の検証の質（false pass 9%）を使える。ただし AN011 で、全タスクに一律に足す支出（ゲーム 1 エピソード・直答の 2 本目）は L4 の予算では +2 タスクに届かなかった。(b) の費用がどこまで小さければ元が取れるかは CPU で出せる（未測定）（[ideas](../experiments/ideas.md) のハーネスの項に記録）

## 参考

- exp007 の即時監査（本数と深さ）・exp023 の即時監査（帰無の較正・h1 の偏り）
