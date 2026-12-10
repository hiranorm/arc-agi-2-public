# exp009 — hybrid 提出のパイプライン（NVARC → 残り時間で 27B のプログラム合成 → 統合）

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)、提出と LB は [submissions.csv](../../wiki/experiments/submissions.csv) が正。
> 関連: [exp007](../exp007/README.md)（27B のプログラム合成・速度・hybrid の net）・[ST001](../../wiki/strategy/ST001-2026-10-02.md)

## 背景と目的

- 主軸（ST001）は NVARC に LLM のプログラム合成を足す hybrid。だが NVARC（docker image `320043e1…`・Python 3.11）と 27B の vLLM（wheelhouse は cp312・image `57e612b4…`）が同じ notebook に同居できず、hybrid の提出を作れていなかった
- 2026-10-04: Kaggle の GPU キュー待ちが ~8h → **Kaggle は提出だけに使い、提出を検証として使う**（ユーザー）。hybrid の提出の仕組みを作り、提出ごとに時間の配り方を変えて出せるようにする
- 同居の解き方: 公開 kernel `ayodejiibrahimlateef/arc2-v42-docker169-dynamic-l4` が NVARC（我々とほぼ同じコード）を image `57e612b4…`（Python 3.12）で回している。依存は kernel `konstantinboyko/unsloth-2025-9-7-torch-2-8-0-py3-12-patched`（unsloth 2025.9.7・torch 2.8 cu128・transformers 4.55.4）と dataset `konstantinboyko/flash-attn-2-8-2`。これをシステムの Python に入れ、27B は exp007 と同じ wheelhouse の venv（torch 2.13・別の site-packages）に入れる

## 設計（`hybrid_main.py`・`build_hybrid.py` → `notebooks/exp009_hybrid.ipynb`・`hiranorm/arc-agi2-exp009-hybrid`）

1. notebook の開始時刻 T0 から 12h。NVARC の依存を install（`uv pip`）
2. `hybrid_main.main`: fallback（test input）の submission.json を書く → 27B の venv を裏で作り始める（NVARC と並行）
3. NVARC: 本番（`hiranorm/learned-from-aimo` v2 ＝ `koushikrudra/failed-in-aimo`・LB 29.72 と同値の系統）の 4 ファイルを `nvarc_src/` に保存し、2 か所だけパッチ（重みの場所を `NVARC_MODEL_DIR`・per-task 上限 1200s を `NVARC_CAP_S`）。starter.py を `--end-time T0 + nvarc_end_h` で subprocess → `nvarc_submit.py` で NVARC の 2 attempts → **NVARC だけの統合を書く**
4. 残りが `q27b_min_left_h` 以上なら 27B（exp007 の提出と同じ: 24k・同時 16・周単位）。順は `nvarc_missing_first`（NVARC が答えを出せなかったタスクから）。10 分ごとに統合を書き直す
5. 統合（test input ごと）: train を全部通ったプログラムがあれば [プログラムの 1 位, NVARC の 1 位（違う grid）]、無ければ NVARC の 2 つ（`[[0]]` は未処理の印として使わない）、どちらも無ければ test input
- commit（Save & Run）は NVARC の starter.py と同じ eval 4 タスクで両方の段を通す（NVARC 0.9h まで → 27B 1.9h まで）。`exp009_hybrid_log.json` に内訳と 27B の行
- CPU 自己テスト `test_exp009.py`（統合 6・notebook の中身・main の流れを差し替えで）

## 事前登録: 提出 v0（2026-10-04・結果を見る前に固定）

- **設定（preset v0）**: NVARC は本番どおり（終了 T0 + 11.83h・上限 1200s）。27B は NVARC が早く終わり、生成の締切（T0 + 11.8h − 15 分）まで 0.75h 以上残るときだけ。**点を落とさずに、py3.12 の NVARC・vLLM との同居・統合の提出が hidden の rerun で通るかを確かめる提出**
- **読み方**: LB が NVARC の通常の幅（同系統の本番 6 回で 27.22〜30.56・run 間 std 1.6pt）の **≥ 26 → 仕組みは OK**（以後、時間の配り方を変えた v1 以降を出す）。**20〜26 → py3.12 の stack で NVARC が遅くなった / 一部が落ちた疑い**（commit の NVARC の 4 タスクの時間と Reload score を本番と比べる）。**< 20 か Error → 仕組みが壊れている**（v0 のまま直す）
- commit で見ること（Submit の前）: install の時間・NVARC の 4 タスクの時間と Reload score（本番の commit と同じ 4 タスク）・vllm venv の完成・27B の 4 タスクの生成（エラー・train 全一致）・統合の内訳
- 予想: LB 27〜31（NVARC と同じ）。27B は rerun ではほぼ回らない（NVARC が ~104% を使う）

## 実施前レビュー（`pre-run-reviewer`・2026-10-04）

- 1 回目: 判定「修正後に投入」・🔴 1 → 直した: rerun で 27B が回ると、走っている分を待つ上限が T0 + 12.07h になり 12h を超えて**提出が丸ごと失われる**（exp007 は rerun_hours 10.9 で踏まなかった）→ 27B の生成の締切 = T0 + `hard_end_h`（11.8）− grace にした（待っても 11.8h まで・テストで assert）
- 🟡 → 直した: ①`run_generation` が渡した順を軽い順に並べ直して `nvarc_missing_first` が効かない → `keep_order` を足した（exp007 の既定は不変）②install が落ちると fallback を書く前に notebook が止まる → セルの順を「writefile → fallback → install（try・失敗なら NVARC を飛ばして 27B だけ）→ main」に ③starter.py に timeout が無い → end_time + 30 分で process group ごと止める ④rank のログが消える → `PYTHONUNBUFFERED` ⑤commit の 27B は 1 周だけ（~1.2h・クォータ ~1.7h 節約）⑥commit の指標を LOG に（nvarc_submit の出力・デコード結果のファイル数と最終更新・tokenizer の確認・vLLM 起動前の GPU メモリ）⑦壊れた bz2 が 1 個でもあると NVARC の結果が全部捨てられる → 読めないファイルを脇へ退けてから nvarc_submit
- 🟢 → 直した: vLLM は process group ごと止める・install の returncode も見る・4B が無いときは NVARC だけ飛ばす。push は code_file の名前でコピーした一時ディレクトリから
- テスト: exp009 29/29・exp007 116/116。差分が大きいので 2 回目のレビューに通す

- 2 回目（同日）: 判定「修正後に投入」・🔴 1 → 直した: 壊れたデコード結果を退けた後に、そのファイルの mtime を読んで `FileNotFoundError` → NVARC の結果が全部捨てられていた（再現済み）→ mtime は退ける前に読み、記録は try で包む。テストに「書きかけの bz2 1 個 + 正常 3 個 → 正常は残り NVARC の結果も残る」を足した。🟡 → 直した: rerun の starter の止めは T0 + 11.92h（以前は end_time + 30 分 = 12.33h で 12h を守っていなかった）・tokenizer の確認を別の try に（落ちても NVARC は回る）。🟢 → 直した: 壊れたファイルの判定は bz2 の完全性と pickle の STOP だけ（unpickle は環境に左右される）・commit の Reload score を eval の正解から自前で計算・vLLM の起動ログと統計を LOG に。🟢（直さない）: `uv pip` に `--python` を付けない（公開 v42 と同じ書き方を保つ）・v0 の rerun では 27B の venv の build（~3 分）が NVARC の起動と並行する（CPU とディスクの取り合い・LB の読みへの影響は小さいと見る）。テスト exp009 31/31

## 実行（runs）

| run_id | 環境 | 何をしたか | 指標 | 成果物 |
|---|---|---|---|---|
| hybrid v0（2026-10-04 準備） | Kaggle L4×4 | 上の preset v0 | push 10-04 21:45 → commit 完了（wall 0.82h）。下の「commit の確認」で全項目 OK → **Submit 10-04 22:57 UTC（submission 56835218・baseline 55069213 = 本番 29.72）**・LB 待ち | `runs/hybrid_v0/` |

## commit の確認（2026-10-05・Submit の前）

本番 NVARC の commit（`hiranorm/learned-from-aimo` の最新版の出力）と同じ 4 タスクで比べた。

| 項目 | hybrid v0 | 本番 NVARC（py3.11） | 判定 |
|---|---|---|---|
| NVARC の依存の install | 35s・`NVARC_OK=True` | — | OK |
| TTT の train_runtime（36a08778 / aa4ec2a5 / 0934a4d8 / 981571dc） | 201 / 301 / 391 / 846 s | 206 / 300 / 390 / 838 s | 差は ±1%。py3.12 の stack で遅くなっていない |
| NVARC の段の時間（rank の行の最初〜最後） | 1310 s（starter 全体 0.38h） | 1346 s | OK |
| Reload score（kgmon・2 attempts） | 2.5 / 4 | 2.5 / 4 | 一致（答えの中身は 5 つ中 2 つが同じ・TTT と sampling の揺れ） |
| 壊れたデコード結果 | 79 ファイル・壊れ 0 | — | OK |
| tokenizer の確認 | 語彙 16 | — | OK |
| vLLM の起動前の GPU メモリ | 0 / 0 / 0 / 0 MiB | — | NVARC が GPU を解放している |
| 27B | server up 300s・4 タスク × 1 本・20.6 分・エラー 0・同時 4 本で 82.7 tok/s。train 全一致 0 | — | 動作 OK（4 タスクは難しい側で、通らないのは想定内） |
| 統合 | nvarc_only 5・fallback 0・`[[0]]` の残り 0 | — | OK |

- 981571dc の attempt_2 だけ NVARC の出力と違う: NVARC の attempt_2 が `[[0]]`（候補が 1 つしか無い）なので、設計どおり test input で埋めた
- commit の submission.json は 4 タスクだけ（commit は eval の 4 タスクで回すため）。rerun では test の全タスクで統合する

## 結果: 提出 v0 の LB（2026-10-05）

- submission 56835218（10-04 22:57 UTC Submit）: **LB 30.56**（起点 NVARC 55069213 の 29.72 に +0.84 ＝ 720 分母で 220 対 214・1 タスク相当・台帳 `submissions.csv`）
- 事前登録の読み方で **≥ 26 → OK**。ただし **LB が実証するのは ①py3.12 の stack（unsloth 2025.9.7 / torch 2.8）の NVARC が hidden の 240 タスクで点を出した ②fallback → NVARC の統合の書き出しが通った ③12h 以内に終わった、まで**。27B 側（venv の build・vLLM の起動・27B の段）は失敗しても try で NVARC の統合に落ちる作りなので、**LB に失敗が写らない**（即時監査）→ **「vLLM との同居・統合が hidden で通った」は根拠不足**。裏の venv の build が NVARC を壊さなかったことまでは言える
- **+0.84 の読み**: 同じ設定の py3.11 は 29.72 を 5 回同値で出している（AN001 (0-2)・seed 固定）。「std 1.6pt」は同系統 22 本の変種をまたいだ散らばりで、同じ設定の揺れではない → **+1 タスクはノイズではなく実際の差である見込みが高い**。原因は (a) py3.12 の stack で NVARC の出力が変わった（commit で答えの 5 つ中 3 つが変わった）(b) rerun で 27B が回った (c) 時間内に終わるタスクが変わった、で**交絡して帰属できない**。27B の転移は、この提出では測れていない
- 30.56 を出した過去の 2 本（55002175 = 上限 1800s・52255457 = fp32 LoRA）はどちらも変種で、本番設定の揺れの例ではない
- 27B が rerun で回ったかは不明（回る条件は NVARC が T0 + 10.8h までに終わること。AN002 の ~104% は SOFT で、hidden が軽ければ回りうる）
- **次への含意**: ①27B（プログラム合成）の hidden への転移は exp012（ゲームハーネスの単体提出・1 回書き単体 6.11 と直接比べる）で測る ②**v0 の OK を v1 の安全性の根拠にしない**: 27B が確実に回る配分の v1 で、実施前レビューの 🔴 で直した「12h を超えて提出が丸ごと失われる」経路が hidden で初めて試される ③hybrid の比較の起点は 55069213（py3.11）ではなく py3.12 の NVARC 単独（未測定）か v0（30.56）にする

### 即時監査（agent・2026-10-05・v0 の LB 節）

| 指摘 | 処置 |
|---|---|
| 27B 側の失敗は try で NVARC に落ちるので LB に写らない →「vLLM との同居・統合が hidden で通った」は根拠不足 | 受け入れ → LB が実証する範囲を 3 点に限定。台帳の verdict も直した |
| 「±4.5pt の分解能の内」は誤り。同じ設定は 29.72 を 5/5 → +1 タスクは実際の差の見込み。帰属できない理由は交絡 | 受け入れ → 読みを「ノイズ」から「交絡」に |
| 30.56 の過去 2 本は変種で、本番の揺れの例ではない | 受け入れ → 本文を直した |
| v0 の OK を v1 の安全性の根拠にしない（12h 超過の経路は v1 で初めて試される） | 受け入れ → 次への含意に。v1 の事前登録に書く |
| hybrid の起点は py3.12 の NVARC 単独か v0 に | 受け入れ → 次への含意に（py3.12 の NVARC 単独を出すかは枠と相談・ideas） |
| results.md の exp009 行が LB 待ちのまま | 受け入れ → 更新 |
| 本番 NVARC の commit の値（206/300/390/838 s ほか）が一次データに無い | 保留 → 記録の出どころを探す（commit の比較表は 10-05 に書いたもの） |

## 事前登録: v0 の出し直し（2026-10-06・結果を見る前に固定）

> 既存記録の grep（`grep -rln -E "出し直し|再提出|56862787" wiki/ experiments/exp009/`）: handoff・ideas（py3.12 の NVARC 単独の提出の案）だけ。同じ hybrid を 2 回出した記録は無い。

- 提出 56862787（10-05 22:26 UTC・ユーザー提出・v0 と同じ kernel の版）。09:00 JST で消える枠を使った。規則「実質同じなら出さない」の例外 —— 目的はばらつきの測定
- 問い: v0 の 30.56（NVARC 単独 29.72 × 5 回同値に +1 タスク）の +1 は毎回出るか
- 読み: **29.72 → +1 は 27B 側の確率的な寄与**（NVARC は 5 回同値なので決定的）／**30.56 → +1 は毎回出る**（py3.12 の stack の差か、27B の安定した寄与か —— この提出では分けられない）／**それ以外 → 27B 側（または時間の配分）がタスク単位で揺れる**。差の符号と大きさをそのまま記録する（±1 タスクは 0.83pt）
- この計器に負けうる経路は写るか: 写る（27B が NVARC の答えを押し出して落とした分も LB に出る）。ただし hidden の再実行のログは無いので、どのタスクが動いたかは見えない

## 結果: v0 の出し直し（2026-10-07）

- 提出 56862787: **LB 28.06**（前回 30.56・NVARC 単独 29.72 × 5 回同値）。台帳 `wiki/experiments/submissions.csv`
- 事前登録の読み: 29.72 でも 30.56 でもない → **「27B 側（または時間の配分）がタスク単位で揺れる」**。NVARC 単独から −2 タスク（−1.66pt）・前回から −3 タスク
- 含意（SOFT・2 点だけ）: hybrid v0 の 27B 統合の net は +1〜−2 タスクの間で揺れ、**正とは言えない**。NVARC は決定的なので、揺れは 27B の答えが NVARC の答えを top-2 から押し出す回か、27B が時間を食って NVARC の側が縮む回（v0 の時間配分）による。どちらかは hidden のログが無いので分けられない。前回の +0.84 を「実際の差の見込み」とした読みは格下げ（2 回の平均は 29.31 で NVARC 単独より −0.41）
- hybrid v1 への含意: 27B 側の答えを NVARC の top-2 に混ぜる規則（押し出し）と時間配分を、ローカルで net を測ってから決める（v0 の crosscheck の net +3.92 / ゲームの hybrid net +6.67 はローカルの値で、hidden の 2 回はそれを支持しない）
