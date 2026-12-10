# method/ — 手法の解説

> 関連: [results](../experiments/results.md) · [ideas](../experiments/ideas.md) · [sota-models](../research/external/sota-models.md) · [analysis](../analysis/index.md) · [index](../index.md)

**採用した手法・採用を検討している手法が「何をやっているのか」を書く場所。**
結果（効いたか）は書かない。仕組み（なぜ効くはずか）を書く。

目的は 2 つ:

1. **ユーザーがこのコンペで動いているものを理解する。** config のキーだけ見ても何が起きているか分からない状態を作らない。
2. **説明する側（LLM）の理解を深める。** 手法を第一原理から書き下すと、前提・効かない条件・データとの噛み合わせが露出する。
   **そこから新しい実験アイデアが出る。** 出たら [ideas](../experiments/ideas.md) に転記する。

## 他のディレクトリとの境界

| | 何を書くか | 例 |
|---|---|---|
| **method/** | 手法そのものの仕組み・前提・このコンペでの効き方 | Focal Loss の定義と γ の効果、TTA が分散を下げる理屈 |
| strategy/ | 目標到達に向けた全体方針・優先順位・資源配分（[運用](../strategy/index.md)） | モデル改善と教師改善のどちらに資源を使うか |
| research/ | 外で誰が何を使って何位だったか（出典つきの事実） | 「過去コンペ 1st は ArcFace を採用」 |
| analysis/ | 手元のデータ・OOF を見て分かったこと | クラス分布の偏り、誤分類の傾向 |
| experiments/results | その手法を**この設定で試した結果** | exp003-002 CV 0.812 → LB 0.795 |

research/ に「1st が使っていた」と書いたら、**その手法を実際に持ち込むときに method/ のページを起こす。**

## いつ書くか

- **手法を提案するとき / 採用を決めるとき。** 実装より先に書くと、前提の破れが実装前に見つかる。
- 公開解法・論文の手法をこのコンペに持ち込むとき（研究の引き写しで終わらせず、**このデータでどう作用するか**まで下ろす）。
- 行き詰まったとき（→ 心構え 3）。すでに採用している手法を書き下すと、効かない理由の候補が出ることがある。
- ユーザーから「これは何をしているのか」と聞かれたとき。回答をその場限りにせず、ページに残す。

## ページの作り方

- 1 手法 1 ページ。ファイル名は `method/{手法名}.md`（例: `focal-loss.md`, `arcface.md`, `tta.md`, `pseudo-labeling.md`）。
- 先頭に `> 関連:` パンくずを置き、実際に使っている exp の [results](../experiments/results.md) 行や、
  根拠になった [research/](../research/external/prior-art.md) / [analysis/](../analysis/index.md) のページへ相互リンクする。
- 図が要るなら analysis/ と同じ運用で `scripts/` から出し、`data/outputs/` のパスで参照する（wiki に画像を置かない）。

## 書き方の型

```markdown
# {手法名}

> 関連: [index](index.md) · ...

**ステータス**: 候補 / 採用（exp003 以降） / 不採用（→ [guardrails](../experiments/guardrails.md)）

## 一言で
1〜2 文。何を変える手法か。

## 仕組み
何をやっているかを第一原理から。式が本体なら式を書く（変数の意味も添える）。
「〜を改善する」で止めない。**入力の何が、どう変換されて、損失/予測がどう変わるか**まで下ろす。

## なぜ効くと考えられるか
効く条件を明示する。何が成り立っているときに効くのか。

## このコンペでどう効くはずか
汎論で終わらせない。**このデータ・この評価指標・この制約**に結びつける。
根拠になる EDA があれば [analysis/](../analysis/index.md) へリンクする。

## 効かない / 悪化する条件
前提が破れるケース。反証とセットで書く。実測で確認できたら [guardrails](../experiments/guardrails.md) へ 1 行転記。

## 実装
どの exp のどのファイル・どの config キーか。ハイパラの意味と探索範囲。計算コスト（学習時間 / メモリ / 推論時間）。

## ここから出たアイデア
書きながら思いついたこと。[ideas](../experiments/ideas.md) へ転記したら、そのリンクを残す。

## 参考
論文 / 実装 / Discussion（URL と日付）。
```

- **書けなかった箇所を空欄のまま残す。** 「なぜ効くか」が埋まらない手法は、理解していないまま採用しようとしている。
- 実測で分かったことはここに書かず、[results](../experiments/results.md) / [guardrails](../experiments/guardrails.md) へ。
  method/ 側にはリンクだけ張り、**説明が実測と食い違ったらページを直す**。

## ページ一覧

| ページ | ステータス | 一言で |
|---|---|---|
| [budgeted-inference](budgeted-inference.md) | 物差しとして使用中（exp022〜）・段階式は候補 | hidden は L4 のトークン総量の予算。27B の推論の形（直答・1 回書き・ゲーム・段階式）を「被覆 × 精度」と順で比べる仕組みと、見込みの LB が鋸歯状に動く理由 |
| [game-harness](game-harness.md) | v1 は提出で使用済み（exp012・014・017）・v2 の設計の土台 | 27B に Python REPL を渡し、train = レベルとして `check(transform)` で検証しながら解かせる。1 エピソードのターン・予算・思考の持ち越し・REPL の囲い・答えの組み立て・提出での回し方と、実測で見えた空き |
| [direct-answer](direct-answer.md) | 採用（27B の土台・exp021〜） | 公式と同じプロンプトで test input ごとに 1 要求・xhigh・思考 61k で強制回答・本文の最後のグリッドを解析。検証なし。L4 では 1 タスク ~9.2 万で被覆が律速 |
| [oneshot-program](oneshot-program.md) | 単体は LB 6.11（medium）・xhigh は LB 待ち・段階式の候補 | `transform` を 1 発で書かせ、子プロセスで train に当てて全一致だけを検証済みに・test 出力の多数決で 2 attempts。xhigh で false pass 48% → 9%。1 本が予算に収まる唯一の形 |
| [kv-calibration-merlin-qsa-host](kv-calibration-merlin-qsa-host.md) | 検討中（exp163 段 C） | 10 位の構成で K を変えたときの KV の較正: `KV_BYTES` の中身（固定の buffer ＋ GPU blocks）・448 → 384 で空く ~1.87 GB・3 つの knob と host の上限 |
