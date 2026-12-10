# exp155 — final の 2 本目の候補: exp152（vLLM 0.32 ＋ sft126）＋ 見捨てをコンテナの起動（PID 1）から 11.80h（L4×4・commit → Submit）【10-31 生成（`build_final2.py`・CPU テスト all ok）・事前登録 → 実施前レビュー 投入可（🔴 0・🟡 2 を直した）→ **10-31 00:06 UTC push → commit COMPLETE・関門 1〜9 通過（abandon_h 11.7931・GPU でもログの起点 = PID 1）→ Submit 待ち**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp153](../exp153/README.md): CPU の Kaggle kernel は **PID 1 の年齢 11.996〜12.005h で止められた**（起点は PID 1 の前後 ~15 s）。**PID 1 より前の時間を数えるかは未検定**（その run は push → PID 1 が ~1 分）
> - [AN037](../../wiki/analysis/AN037-2026-10-30-tail-abandon.md): 見捨て 11.15h → 11.8h で模擬 +1.76（SOFT・素の 27B の材料・LB では読めない大きさ）
> - [exp152](../exp152/README.md): 0.32 ＋ sft126（exp127 と版だけ違う）・未 push
>
> 既存記録の grep（`grep -rln -iE "abandon_pid1|pid ?1 の年齢|11\.8h|11\.80h|見捨て.*12h" wiki/ experiments/*/README.md <memory>/`）: AN037・exp153・handoff・ideas・results（どれも 10-30〜31 のこの流れ）と、古い EN（exp009 / 054 / 065 / 082 / 088 / 110 = 11.8h などの語の一致・見捨てを PID 1 から測った記録ではない）。**見捨てを 11.15h より後に置いた提出は無い**

## 目的

1. final の 2 本目の候補を作る（exp152 ＋ 見捨て 11.80h）
2. **10-31 の Submit そのものを、11.80h が 12h を超えないかの検定にする**: rerun はログが出ないが、Notebook Timeout なら LB の行がエラーで返る。exp153 で未検定の「PID 1 より前を数えるか」を、本番の環境（L4×4・hidden データ・240 タスク）で 1 回通す
   - 採点の待ちは 18〜26h → 10-31 の昼に Submit すれば 11-01 の昼〜夕方に返り、final を選ぶ前に分かる

## 設計（[build_final2.py](build_final2.py) → `notebooks/exp155_final2_l4.ipynb`・kernel `hiranorm/arc-agi2-exp155-final2-l4`）

- exp152 の notebook との差（[test_exp155.py](test_exp155.py)）: INTRO・main を呼ぶセル（cell 13）の `direct_submit_main.main(CFG)` の直前に ABANDON_BLOCK を足すだけ（消えた行 0）・metadata は slug だけ
- ABANDON_BLOCK: PID 1 の年齢 a（`/proc/uptime` − `/proc/1/stat` の starttime / CLK_TCK）を読み、`CFG["rerun"]["abandon_h"] = 11.80 − (a + 10 s) / 3600`（切り捨て）。main の T0 はこの直後なので、見捨て = PID 1 の起動 + 11.80h − 10 s 以下
  - 読めない・a が 0〜11h の外（PID 1 がコンテナのものでない等）→ 書き換えない（今の本番と同じ T0 + 11.15h）
  - **事前登録（exp153）からの逸脱**: 「T0 から 11.15h より前にはしない」の下限は外した。下限を残すと、PID 1 → T0 が 0.65h を超える異常時に 12h を超える側へ倒れるため（a が 0.65〜11h なら見捨ては T0 + 11.15h より早くなる = 超えない側）
  - 記録: `abandon_pid1` = {wall・pid1_cmd（先頭 120 字）・pid1_age_s・abandon_h・base_h・ok / error}（`LOG.cfg` に残る → 関門 9 をファイルだけで再計算できる）
  - 新規停止 9.0h・fill の余白 300 s（`t_abandon − 300 s − 今` で上限を決める）は変えない → fill は見捨てが延びた分だけ自動で長く使う
  - commit は `CFG["commit"]`（見捨て 1.5h）のままで、計算した値を `abandon_pid1 {...}` と印字するだけ（`LOG.cfg` にも残る）
- 見捨ての時刻の式（exp153・即時監査の後）: 12h − (起点の差 ≤ 13.8 s ＋ 見捨ての後 ~12 s ＋ ポーリング ≤ 30 s ＋ 余白 10 分) = 11.818h → 11.80h
- 費用: commit ~1.5h → L4×4 のクォータ ~3h。exp152 の push の代わりに入れる（commit の中身は exp152 と印字 1 行だけ違う = exp152 の関門 1〜7 をそのまま読める）

## 事前登録（2026-10-31・push の前）

### commit の関門

- exp152 の関門 1〜7（同じ値）
- 8. ログに `abandon_pid1 {'ok': True, …}`・`pid1_age_s` が 5〜120 s・`abandon_h` = 11.80 − (pid1_age_s + 10) / 3600 ± 0.0001
- 9. 最初のセルから main までの時間（`abandon_pid1` の行のログの time − pid1_age_s）が 1 s 未満の差（ログの time の起点 = PID 1 の確かめ・exp153 は CPU だけ）
- 記録: push の直前の時刻（秒）と PID 1 の起動（ログの 0）の差 = L4 の割当 ＋ image の pull ＋ キューの待ちの上限（exp153 の未検定の材料）

### Submit（10-31 の枠）の読み

- **主（安全）**: LB の行が返る（エラーでない）→ 11.80h は本番の rerun で 12h を超えなかった（n = 1）→ final の 2 本目に 11.80h を入れてよい
- Notebook Timeout（エラー）→ 11.80h は超えうる → **final は 11.15h の版で選ぶ**（exp127 か exp152 系の 11.15h）。PID 1 より前を数えている公算が高いと読み、記録する
- その他のエラー → 原因を切り分けるまで 11.80h は入れない
- 点: exp127（44.86）との差は ±4 の中なら読まない（版と見捨ての 2 因子が違う・模擬の +1.76 は分解能の下）

### 写らないもの

- 1 回の rerun で通っても、PID 1 より前の時間のばらつき（キュー・割当の混み）で別の回に超える可能性は残る（n = 1）。余白 ~11 分がそのばらつきを吸う、と置く
- 見捨ての後の時間（240 タスク・同時 21 本の見捨て）は commit（同時 ≤ 21・見捨て 1.5h）でしか見えない

## 実施前レビュー

- pre-run-reviewer（10-31）: **投入可・🔴 0**。見捨てが PID 1 + 11.80h を超えるコードの経路なし（`t_abandon` は main の先頭で 1 回だけ決まり、`abandon_h` を読むのは cell 8 だけ・見捨ての判定は最大 ~30 s 遅れる）
- 🟡 2 件を直した: ①年齢の上限 2h の fallback（11.15h）は、PID 1 → main が 2h を超えたとき 12h を超える側に倒れる → 上限を 11h にした（11h 未満は計算値）②関門 9 をファイルで読めない → `wall` と `pid1_cmd` を記録に足した。🟢 テストの形（Linux の開発機で落ちる）も直した。直した後のテスト all ok（年齢 2.2h・11h 超・cmdline の 3 ケースを足した）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| commit v1 | kernel `hiranorm/arc-agi2-exp155-final2-l4` version 1 | **10-31 00:06:47 UTC（epoch 1793405207）push**（ユーザー「exp148 と exp155 を push して。GPU 復活してる」）→ **COMPLETE（wall 1.51h）・関門 1〜9 通過**・出力は `runs/commit_v1/` |

## commit の結果（2026-10-31・`runs/commit_v1/`・[analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json`）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1 variant・LoRA | variant 0・sha 59b22adf0ecc・rank 16・served q27b_base・起動 1 回 | ✅ |
| 2 LoRA が効く | lp_diff +107.6（exp127 +104.5・exp140 +120.6） | ✅ |
| 3 errors | 要求 0・rescue 0（発火 2・解析 2）・short_room 0・tail 0 | ✅ |
| 4 速さ・解析 | running ≥ 16 の tok/s 中央値 357.8・未学習の解析 14 / 16 | ✅ |
| 5 fill | 発火 3・完了 3・errors 0 | ✅ |
| 6 版 | 起動ログの v0.32.0 | ✅ |
| 7 プロンプト | n_tokens_full 1,342・ids が exp140 と同じ | ✅ |
| 8 見捨ての差し込み | `abandon_pid1` ok・PID 1 の年齢 14.7 s・rerun の abandon_h **11.7931** = 11.80 − (14.7 + 10) / 3600・PID 1 の cmdline は exp153（CPU）と同じ sh | ✅ |
| 9 ログの起点 | `abandon_pid1` の行のログの time 14.70 s 対 PID 1 の年齢 14.7 s → **GPU（L4）でもログの time の起点 = PID 1**（exp153 は CPU だけ） | ✅ |

**記録（判定にしない）**
- tok/s 357.8 = exp140 の 0.956（0.93 以上）・受理率 0.678（exp127 0.683・exp140 0.708）・KV 1,108,097（exp140 と同じ）・起動 530 s
- 共通の 26 キー: 上限 10（exp127 8・exp140 9）・当たり 5（exp127 5・exp140 7）。全 27 キー: 当たり 6（exp127 は 32 キーで 6）。**これで出す / 出さないを決めない**（exp152 の事前登録どおり）
- 上限の本の答えの length: 1 / 10（exp127 1 / 8・exp140 4 / 9）
- **見捨ての後の時間（GPU・同時 1 本の見捨て）**: 閾値 T0 + 5,400 s ≈ ログ 5,414.7 s → 本体の終わり 5,438.2 s（+23.5 s・ポーリング ≤ 30 s の内）→ nbconvert の終わり 5,446.0 s（**+31.3 s**）。式の内訳（見捨ての後 ~12 s ＋ ポーリング ≤ 30 s = 42 s）の中
- **push → PID 1 の起動 = 1,755.7 s（29 分）**: 内訳（枠の待ちか、割当・image の pull か）は**未分離**（即時監査で「枠の待ちを含む」の帰属を取り下げた）→ exp148 の first_cell（push は 4 s 違い）と並べて切り分ける。exp153 の未検定（PID 1 より前を数えるか）は動かない

**判定: 関門 1〜9 を通過 → 10-31 の枠で Submit の候補**

**Submit の読み（即時監査で書き直した・Submit の前）**
- 行が返り、**かつ点が通常の帯（exp127 44.86 の ±4 の中・下回るなら原因を見る）** → この提出は 12h の中で完走した。ただし rerun が見捨ての時刻まで走ったことは観測できない（server dead・例外・fill が t_abandon − 300 s より前に尽きる = ~11.71h で終わる経路がある）。点の帯は「見捨てまで走った」の間接の条件
- **対象を分ける**:
  - **exp155 そのもの**を final に選ぶ: 採点は 240 タスクを 1 回の rerun で処理する → 行が返れば public と private は同じ run で決まっていて、Timeout の危険は残らない（final の再実行が無い前提・一次資料は未確認）
  - 11.80h を入れた**新しい** notebook（例: exp148 の GO の設定を載せた 11-01 の版）: n = 1 の通過と余白 ~685 s（PID 1 から予想される終わり ≈ 42,501 s 対 exp153 の kill の下端 43,186 s）に頼る。割当 → PID 1 を数えるかは依然として未検定
- Timeout → 「11.80h は超えうる（**原因は未分離**: PID 1 より前を数える・同時 21 本の見捨ての後の時間・kill の揺れ・rerun 機の差）」と記録し、final は 11.15h の版で選ぶ
- 危険側の未確認の材料: [landscape](../../wiki/research/external/landscape-2026-10.md) の「runtime 表示に最大 ~10 分のノイズ」（出典を discussion で見つけられていない）。安全側: 689054 の staff 投稿（キューで 15h 超待った提出も完走なら採点 = キューは 12h に数えない示唆）

## 即時監査（agent・2026-10-31）

en-auditor が analyze_commit.py を再実行（analysis.json とバイト一致）・関門 1〜9 を一次データで再現した。関門 9 は server up と stats.t0 からの独立の検算でもログの 0 = PID 1（±0.05 s）

| 指摘 | 処置 |
|---|---|
| 「行が返れば 11.80h は 12h を超えなかった」は、rerun が見捨てまで走った前提（早く終わる経路がある） | **受け入れ** → 点が通常の帯にあることを間接の条件として読みに足した（Submit の前） |
| 「final の 2 本目に 11.80h を入れてよい」の対象が分かれていない（exp155 そのものは同じ run で採点済み・新しい notebook は n = 1 に頼る） | **受け入れ** → 読みを 2 つに分けた。11-01 の版の判断に効く |
| push → PID 1 の 29 分を「枠の待ち」と帰属した根拠が無い | **受け入れ** → 未分離に直した。exp148 の first_cell で切り分ける（保留） |
| Timeout の枝で「PID 1 より前を数える公算が高い」と帰属するのは対立仮説を切っていない | **受け入れ** → 「原因は未分離」に直した |
| landscape の「runtime 表示に ~10 分のノイズ」は余白 ~11 分に対して危険側の材料（出典未確認） | **保留** → 読みに材料として書いた。出典の確認は ideas へ |
| 見捨ての後 +31 s は同時 1 本の実測だけ | **受け入れ**（既に「同時 1 本」と書いてある）→ exp148 の終わりの時刻で 2 点目 |


## LB（11-01）

**39.31**（57824214・exp127 44.86 に −5.55）・**Timeout なし**。事前登録の「通常の帯（44.86 ± 4）」の下 = 原因を見る側。原因は未分離（SOFT）: 揺れ（sft 系 5 本の平均 42.17・SD 2.58 で −1.1 SD・exp127 は 5 本の最大）／rerun が見捨ての前に終わった（観測できない）／0.32 × sft126 の組（LB 未測定）。見捨てを遅らせて点が下がる機序は無い。→ 11-02 は [exp161](../exp161/README.md) の ab1190（台帳の verdict）
