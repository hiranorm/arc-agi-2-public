# handoff — 現在地と次の 1〜3 手（**上書き運用**）

> 🔴 **会話の開始時にまずここを読む。** ここは「今の現在地」だけを持ち、セッション終了時に**書き直す**（追記で伸ばさない・目標 10 KB）。
> 書き直しで消える前の版は [history/](history/) に `handoff-YYYY-MM-DD.md` で退避する（消さない）。**退避の前に同名のファイルが無いか確かめる**。
> 地図は [index.md](index.md)。提出と LB の台帳は [experiments/submissions.csv](experiments/submissions.csv)（`private_lb` 列あり）。

## 現在地（2026-12-10 JST）

**コンペは終了。締め作業も済んだ。** 結果は **private 40.83・93 位 / 3,543・🥈 銀**（public 50.56・69 位）。順位とメダルは 12-09 に API で取った公式の値。final は exp157 v2（数えられた方）と exp127（12-09 にユーザーが画面で確認）。

- 前の版: [history/handoff-2026-12-10.md](history/handoff-2026-12-10.md)（11-06 の版。締切後の追試 exp163 の段取りが残っている）
- 現行 ST（最後の版）: [ST002](strategy/ST002-2026-10-27.md)

### 締め作業でやったこと（2026-12-09〜10）

| 何を | どこに |
|---|---|
| 最終結果（private 順位表・メダル線・shake-up）と上位の writeup 45 本の横断 | [final-results-and-top-writeups-2026-12-09](research/competition/final-results-and-top-writeups-2026-12-09.md)・一次資料は `data/reference/final_writeups_2026-12-09/`・LB の生データは `data/inputs/kaggle/2026-12-09/` |
| 台帳に `private_lb` 列（`sync_submissions_csv.py` を直した） | [submissions.csv](experiments/submissions.csv) |
| 振り返り（事実表 → 記事 → スライド → PDF） | [reports/retro/](../reports/retro/article.md)（`facts.md`・`article.md`・`slides.md`・`arc-agi-2-retro.pdf`・計算は `scripts/`） |
| 転用できる学びを shared_knowledge と template へ | `~/ws/kaggle_workspace` の commit d252832 と 9386f68（12-10 に訂正: 「勝者の構成で測る」は後知恵 → その時点で公開されている一番強い使い方で測る・金線が公開情報で説明できなければ土台を探す。ソロなら期間をフルに・時間も資源も足りなければチームを ARC3 に続く 2 例目に・帯の中の public↔private ≈ 0 を 2 コンペで・CV を序盤に確かめるを 3 例目で 等） |
| git へ移行 | 正本 = この repo（`~/ws/arc-agi-2`・github.com/hiranorm/arc-agi-2・private）。Drive は `kaggle_experiments/old/arc2/` に凍結し、`experiments/*/runs` と `exp133/weights` だけそこに残る → `bash scripts/link_warehouse.sh`。Drive の元の場所には `MOVED.md` だけ |
| 公開用リポジトリ | `~/ws/arc-agi-2-public`（github.com/hiranorm/arc-agi-2-public）。README（英語）・最終 notebook・FP8 への焼き込み・蒸留の SFT・スライド。**今は private。ユーザーが中身を確かめてから public にする** |

## ▶️ 次の 1〜3 手（どれもユーザーの判断待ち）

1. **公開用リポジトリを確かめて public にする**（ユーザー）。中身は README・`solution/`・`slides/` だけ。コンペのデータ・生ログ・重みは入れていない
2. ~~`~/ws/kaggle_workspace` の 3 commit を push する~~ → **12-10 に push 済み**（d252832・3e2a6aa・9386f68）。同じ repo にある別の未 commit の変更（.gitignore・`ops/environment-traps.md`・readings）は触っていない
3. ~~（任意）`shared_knowledge/ops/environment-traps.md` に Kaggle の罠 3 件を足す~~ → **12-10 に足して push 済み**（kaggle_workspace 03957a8）。別の未 commit の変更も、内容ごとに分けて commit・push した（5d2f998・84acaf6）

## 走っているもの

- なし

## 締め作業で分かったこと（詳しくは振り返りと最終結果のノート）

- **上位との差は土台**: 上位の大半は Qwen3.8-Flash-Next を train で検算する多ターンの REPL agent として回していた。私たちは Flash-Next を直答で測って閉じた（exp118）。上位の構成は締切後まで分からないが、当時公開されていた一番強い使い方（ARC3 の agent）も測らなかった。締切後に 10 位の notebook を差分なしで出した exp162 は private 89.17
- **もう 1 つのミスは時間とチーム**（ユーザー 12-10）: 約 7 か月のうち本腰は残り 1 か月・ソロ。ソロなら期間をフルに、時間も資源も限られるならチームを組む。総じて Flash-Next を見落としたうえではソロ 1 か月でそこそこの所まで（振り返り §13）
- **同じ系統の中では public が private を写さない**: public 最高の exp157 v2 は private 40.83、出さなかった exp161 は 46.25。どの 2 本でもメダルは銀のまま
- 揺れは 1 本の SD で public 2.95・private 3.23。自作の手で public と private の両方で線を越えたのは事実のブロック（exp058）だけ
- 未確認のまま残るもの: [facts.md §9](../reports/retro/facts.md)
