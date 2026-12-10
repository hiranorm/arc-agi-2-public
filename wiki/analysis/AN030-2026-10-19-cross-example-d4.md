# AN030 — train の出力どうしが回転 / 反転（＋ 色の置き換え）で一致する、という example 間の事実（2026-10-19・CPU）

> 発端: ユーザー（10-19・[low_accuracy_tasks](low_accuracy_tasks.md) から 269e22fb を見て）「example の output を回転させると一致する。example 間の事実シリーズだわ。example の output をコピーできたら、回転させてもう終わりにできるタイプ。ただこれ直答だと大変そう」
> 一次データ: [AN030_cross_example_d4.json](AN030_cross_example_d4.json)・[cross_example_d4.py](../../scripts/cross_example_d4.py)
> 関連: [AN029](AN029-2026-10-19-new-color-invariant.md)（example 間の事実: 新しい色）・[AN023](AN023-2026-10-18-facts-v2-candidates.md)（事実 v2 の候補 ① 回転 / 反転の対応 = 対の中・物体の単位）・[AN028](AN028-2026-10-19-write-error-ops.md) と [exp085](../../experiments/exp085/README.md)（答えを操作で書く）

## 269e22fb の中身（確かめた）

- train 5 対の出力は全部 20×20。**5 枚とも同じ模様の回転 / 反転**（2 色・train 2 だけ色が 0 / 3 で、色を置き換えると一致）
- **test の正解 2 枚も、どの train の出力からも「回転 / 反転 ＋ 2 色の入れ替え」で作れる**（test 0 = train 0 の 90° 回転 ＋ 7 ↔ 8・test 1 = train 3 の 90° 回転 ＋ 8→6 / 7→5 など）。入力は模様の一部（8×10〜16×8）で、向きと色は入力から決める
- 直答（事実入り）は **0 / 26・全部が上限に当たった**（[low_accuracy_tasks](low_accuracy_tasks.md)）。模様を生成する規則を探して思考が尽きる型

## eval / training での広がり

| | タスク | train の出力どうしが D4 ＋ 色の置き換えで一致 | test の正解 = train の出力の D4 ＋ 色の置き換え |
|---|---|---|---|
| eval | 120 | **1**（269e22fb） | **2 キー / 172**（269e22fb の 2 つ） |
| training | 1,000 | 84 | 82 キー / 1,076（大半は 1×1〜3×3 の小さい出力・色の置き換えだけ） |

## 読み

- **eval で効く母集団は 1 タスク（269e22fb）だけ**（public eval の 1 / 120 ≈ 0.8pt 相当・hidden も同じ分布なら 240 タスクで ~2）。天井は小さいが、当たれば 1 タスク丸ごと（上限に当たる本を 1 つ減らす分の時間も浮く）
- **事実として渡すだけでは直答は書き切れない公算が大きい**（ユーザーの見立てどおり）: 分かっても 20×20 = 400 セルを回転して色を替えて打ち直す必要がある。直答の書き写しは 30×30 級で外れやすい（AN028・exp079）
- **答えを操作で書く形と組むと効く**: 「Example k の OUTPUT を写して回転 / 反転し、色を置き換える」の 1 操作があれば、書き写しが消える（ユーザーが canvas の案で挙げた rotate / blit / copy の語彙）。exp085 の edits（test input の写し ＋ cell / rect / line / row）にはこの操作が無い
- 事実の 1 行（例 `Example 1 OUTPUT = Example 0 OUTPUT rotated 180°`）は該当タスクにしか出ないので、ほかのタスクのトークンは 0
