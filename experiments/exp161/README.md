# exp161 — 11-02 の Submit の仕込み: exp157 v2 の見捨てを 11.90h / 11.50h にした 2 版（L4×4 commit → 11-02 に 1 本を Submit）【11-01 生成・CPU テスト all ok・06:08 UTC に 2 本とも commit push → **関門 1〜11 を 2 本とも通過**（見捨て 11.8935h / 11.4916h）・exp155 は Timeout なしで 39.31 → 11-02 は ab1190 を勧める】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp157](../exp157/README.md) v2（11-01 Submit 57861092・見捨て PID 1 + 11.80h）・[exp155](../exp155/README.md)（見捨て 11.80h の本番の検定・採点待ち）。
> ユーザー（11-01）「結果一つでも帰ったら明日の提出だけ考える」→ 結果を見てから commit すると Submit が ~1.5h 遅れるので、両方を先に commit しておく（「今 43 時間残ってる。push してよい」）

## 目的

11-02 の枠（00:00 UTC に戻る）で、exp155 の結果に合わせて **commit 済みの版を Submit するだけ**にする（handoff 10-31 の段取り）:
- exp155 が通常の帯で返った → **ab1190**（見捨て PID 1 + 11.90h・余白 ~685 → ~325 s・模擬 +0.3）
- exp155 が Timeout → **ab1150**（11.50h）
- exp157 v2 の LB が exp155 より 4 以上低い → 土台を exp156 に替える（この 2 版は使わない・作り直し）

## 設定

- [build_abandon.py](build_abandon.py): exp157 v2 の notebook（push した版と md5 一致 aae194c1…）の cell 13 の `ABANDON_PID1_H = 11.80` の 1 行だけを書き換える。metadata は id / title / code_file だけ（入力・docker image・NvidiaL4 は exp157 v2 と同じ）
- kernel: `hiranorm/arc-agi2-exp161-ab1190-l4`・`hiranorm/arc-agi2-exp161-ab1150-l4`（それぞれ version 1）
- [test_exp161.py](test_exp161.py) all ok: 差は 1 行だけ・metadata の差は 3 キーだけ・差し込みの関数をその値で実行すると abandon_h = 目標 − (年齢 12.8 s ＋ 10 s) / 3600 の切り捨て（11.8936 / 11.4936・exp157 v2 は同じ式で 11.7936）
- 実施前レビュー: **設定値 1 つの変更なので対象外**（.claude/rules/review-and-audit.md「設定値だけの変更は対象外」）
- 資源: commit 2 本 × ~1.5h（exp157 v2 は 5,253 s）× L4×4 の 2 倍速 ≈ クォータ ~6h（残り 43h）

> 既存記録の grep（`grep -rln -E "11\.90h|11\.5h|ab1190|ab1150" wiki/handoff.md wiki/experiments/{ideas,results}.md experiments/exp15[5-7]/README.md`）: handoff と exp155 / exp157 の段取りの行だけ（この 2 版の予定）。見捨て 11.90h / 11.50h を commit した記録は無い

## 事前登録（11-01・push の前）

**commit の関門**（exp157 v2 の関門 1〜11 と同じ・関門 8 だけ目標の値を読み替え）: errors 0・焼き込み版（variant 0）で起動・置き場 NFS・v0.32.0・ログの起点 = PID 1・A のログ 4 行・BUFFSIZE・**abandon_pid1 が ok で abandon_h = 目標 − (pid1_age_s + 10) / 3600（± 0.0001）**。commit は 12h を走らないので、見捨ての時刻そのものは commit では検定できない（本番の検定は exp155 の LB = 11.80h だけ）。
**この計器に負けうる経路は写るか**: 見捨てを遅らせた分の Timeout（12h を超える）は commit に写らない（写るのは差し込みが目標の値を書くことまで）。11.90h は exp155（11.80h）の結果に依存して選ぶ。

| 版 | 関門を全部通る | どれか外れる |
|---|---|---|
| ab1190 / ab1150 | 11-02 の候補（exp155 の結果で 1 本を選ぶ） | その版は出さない（もう一方か exp157 v2 の再提出） |

## runs

| run | 中身 | 状態 |
|---|---|---|
| commit ab1190 | kernel `hiranorm/arc-agi2-exp161-ab1190-l4` v1 | **11-01 06:07:50 UTC push**（ユーザー「push してよい」）→ COMPLETE（log_end 5,437 s）→ `runs/commit_ab1190/`・[analyze_commit.py](analyze_commit.py) `ab1190` → `analysis.json` |
| commit ab1150 | kernel `hiranorm/arc-agi2-exp161-ab1150-l4` v1 | **11-01 06:08 UTC push** → COMPLETE（log_end 5,445 s）→ `runs/commit_ab1150/`・`analysis.json` |

## 結果（11-01・commit・一次データ: `runs/commit_<tag>/analysis.json`・[analyze_commit.py](analyze_commit.py) = exp157 の写しで関門 8 の目標だけ読み替え）

| | ab1190 | ab1150 | exp157 v2（参考） |
|---|---|---|---|
| 関門 1〜11 | **全部通過** | **全部通過** | 全部通過 |
| 見捨て abandon_h（pid1_age） | **11.8935**（13.2 s） | **11.4916**（20.2 s） | 11.7936（12.8 s） |
| 生成 tok/s（running ≥ 16 の中央値） | 391.4 | 388.7 | 385.7 |
| 起動 / 重みの読み込み | 420 s / 32.3 s | 430 s / 40.1 s | 410 s / 28.9 s |
| merge_preflight の lp_sum | −892.2 | −890.9 | −899.1 |

- KV 1,205,157 トークン（2 本とも）・commit の当たりは 9 / 9（揺れが大きい・採否に使わない）
- **exp155（11.80h）の LB = 39.31・Timeout なし**（台帳の verdict）→ 事前登録の「通常の帯」の下だが Timeout ではない。点の低さは見捨ての時間と逆向きの機序を持たない（時間を足すだけ）ので、**11-02 は ab1190 を勧める**（11.90h の余白 ~325 s は exp155 の n=1 の通過と exp153 の kill の下端に頼る・Timeout ならその枠を失うだけで final は既存の採点から選べる）
