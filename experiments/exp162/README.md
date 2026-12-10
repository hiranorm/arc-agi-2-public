# exp162 — 締切後の対照: public 10 位の notebook（W4A16 ＋ REAP448）をそのまま Late Submission【11-06 LB 79.31 = 再現】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。出典: [writeup-10th](../../wiki/research/competition/writeup-10th-amn-reap448-host-kv.md)（notebook = `nisshokuitsuki/arc-prize-2026-solution`・repo は CC-BY-4.0）
> ユーザー決定（11-05）: 「対照は push していいよ」「448 は同じ結果になることの確認で、枠とかないから提出までしてもいいかな」

## 目的

自前 REAP（K = 384 など）の差を読む基準を、私たちの提出で持つ。10 位の LB 77.22 / 78.06 が私たちの環境でも再現するかの確認を兼ねる。

## 処置と対照

- **処置なし**: notebook は `kernels pull` の版（= 公開 kernel の最新版 **v2**・`albucino…fp8ple` の一体型）とバイト一致（sha256 先頭 `e020f5a408761b582bd6`）。v1（Intel W4A16 ＋ `arc-fp8-ngram-table` を実行時に組み立て）とはモデル入力が違う（即時監査で判明）。変えたのは `kernel-metadata.json` の id / title / is_private だけ。docker image `37c64f7d…`・`NvidiaL4` は元の値のまま
- commit は `KAGGLE_IS_COMPETITION_RERUN` が無いと placeholder を書くだけ（GPU をほぼ使わない）。**commit は何も測らない**。rerun で初めて engine が動く
- 入力: `nisshokuitsuki/arc-merlin-wheels`・`nisshokuitsuki/arc-solution-files`・`dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple`・`dfranzen/albucino-qwen3-8-flash-next-drafter`・`nisshokuitsuki/arc-az-focus-override`
- 実行前の確認: 外部への通信は localhost だけ（grep・notebook の本文だけ。wheels と `engine_patches` は範囲外）。`curl` なし。`pip install` は offline の wheel を `uv pip install --no-index --no-deps` で入れるものがある（リスト形式で当初の grep に写らなかった）。通信がないことの実質の根拠は `enable_internet: false`

## 事前登録（LB の読み）

計器に写る負け経路: rerun の落ち（0 点 / エラー）は写る。hidden のログは出ないので原因は分からない。**黙って劣化する経路（`fallback_env` で同時 48/36/20・文脈 131,072 に落ちる・`stall_restart`・締切時の salvage）は点の低下としてしか写らない**（即時監査で追記）。

| LB | 読み |
|---|---|
| 72〜84 | 再現（10 位の 2 本 77.22 / 78.06 ＋ 4 位の同系の SD 4.29 から ±~6）→ K の実験の対照にする |
| 66〜72 | 低い引きか環境差。もう 1 本出してから判断（K の実験の前に） |
| < 66 または エラー | 再現せず。何が違うかを先に調べる（image・入力の階層・late の環境） |

- 読みの限界: LB 1 本の SD は ~4（n の小さい推定・4 位の別構成から）。public の 120 は固定なので、これは実行の揺れとインフラの揺れで、タスク標本の揺れは含まない（private への外挿では別に ~3.7pt 乗る。即時監査で訂正）
- late の点は順位に載らない

## 走らせ方

- 11-05 push: kernel `hiranorm/arc-agi2-exp162-amn-reap448-l4`（commit 完了後にユーザーが Submit）

## 結果（11-06）

- **LB 79.31**（提出 58015175・rerun はエラーなし・private は未発表で空）。事前登録の **72〜84 = 再現**
- 10 位の同じ構成の 4 本（77.22 / 78.06 / 77.64 / 83.06・平均 78.995・SD 2.73）との差は **+0.32** = 差は読まない（SOFT・n = 1）。4 本は著者の申告で、後ろ 3 本は締切後。事前登録の時点で見ていた 2 本（77.22 / 78.06）は上流の WRITEUP の古い版で、当初この節もその 2 本で書いた（即時監査で更新）
- **版の注意**: 83.06 は著者が v1 と明記。私たちは v2。78.06 / 77.64 の版は不明で、77.22 は v1 より前（LB の日付 11-01）。v1 と v2 が数値として同じかは未確認
- 参考: 私たちの締切前の public 最高（exp157 v2 50.56）に +28.75。ただしこの差は**構成全体の差**で、モデル・重み・engine・harness が同時に違う。どの要素が何点かはこの 1 本では分からない
- 参考: 締切時点の public LB に置くと 7 位 80.56 と 8 位 78.89 の間（late なので順位には載らない・比較先は締切前の点）

## 判定

**再現 = 「この土台は私たちの環境でも壊れていない」。exp163 の土台として採用**（事前登録どおり）。帯の検出力は弱く（SD 4 なら真の平均 72 で 50%・70 で 31% が帯に入る）、言えるのは環境由来の損が ~6〜8pt 以上ではないことまで。**段 C の 1 因子の対照ではない**（下の監査の表）。

**言えないこと**: ①hidden の結果なので log がなく、tok/s・完走タスク数は見えない ②private は未知 ③K 384 との 1 本対 1 本の差は ±4 を超えても読めない（±4 は 1 対 1 の差の 0.7〜1.2σ・95% 幅 ±6.6〜±11.1）④フォールバックの段など、hidden の実際の運用点

## 即時監査（agent・2026-11-06）

| 指摘 | 処置 | 内容 |
|---|---|---|
| 比較先「2 本」が古い | 受け入れ（上流の commit `48f95349` を自分で確認） | 本文を 4 本に更新。[writeup-10th](../../wiki/research/competition/writeup-10th-amn-reap448-host-kv.md) に訂正リンク |
| 「そのまま」の相手が曖昧 | 受け入れ（source が v2 と一致・v1 と不一致を自分で確認） | 本文に明記。5 本（著者 4 ＋ exp162）を 1 標本に数えるのは v1 / v2 の同一性が前提 = 保留 → [ideas](../../wiki/experiments/ideas.md) |
| `pip install` なしは誤り | 受け入れ（source を確認） | 本文を訂正 |
| 「タスク標本の揺れも含む」は誤り | 受け入れ | 本文を訂正。4 位の SD 4.29 はタスク独立の上限 3.81 を超え、n = 5 の過大か共通モード（インフラ）か = 未分離 |
| 黙って劣化する経路が計器の記述にない | 受け入れ | 本文に追記。hidden では測れない |
| 「±4 未満は読めない」の裏が証拠を超える | 受け入れ | 本文・handoff を訂正。参考の 95% 幅（SD 2.37 / 4 を既知として計算）: 1 対 1 ±6.6 / ±11.1・1 対 5 ±5.1 / ±8.6・4 対 5 ±3.1 / ±5.3 |
| K の 1 因子の対照ではない | 受け入れ | 段 C は K・順位の出所・`KV_BYTES`・`MAX_SEQS` が動く。[exp163](../exp163/README.md) 段 C に、判定線の事前登録と運用点の対照を宿題として追記 |
| 固定 seed の反復 SD は K の差のノイズを過小評価しうる | 保留 | 上の 95% 幅は下限寄りと読む。local の seed 違いは 89.17 / 83.89 |
| > 84 の読みが未定義 | 受け入れ（結果に影響なし） | 今回は帯の中。次の事前登録では上側も書く |
| late と締切前でインフラが違いうる（late 平均 79.52 対 締切前 77.22） | 保留 | n = 1 対 3 で読めない。自前の締切前の点と late の点を比べるときの注意 |
| 事前登録が結果より前か検証できない（git なし・mtime は 11-06） | 記録だけ | 傍証は退避した handoff の「返ったら EN の事前登録で読む」。帯の中身の当時の版は残っていない。11-06 に結果を書く前の EN と results にはすでに帯があり「結果（未）」だった（11-06 のセッションで確認）が、LB の返却より前だったことまでは証明しない |
