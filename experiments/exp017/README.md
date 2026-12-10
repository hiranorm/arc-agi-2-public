# exp017 — ゲーム単体（exp012 v2）を serving だけ SGLang に替えて L4×4 で（commit = L4 で動くか・速度／Submit = 検算）【commit 完走・関門通過 → Submit・LB 15.00 / 17.50（平均 16.25・vLLM 16.11 と差なし）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。関連: [exp012](../exp012/README.md)（ゲーム単体・vLLM TP4・LB 16.11）・[exp016](../exp016/README.md)（G4 で SGLang の精度は揃えれば損なし・速度と全外れの利得は G4 では見えない）

## 背景と目的

- ユーザーの方針（2026-10-08）: hybrid に NVARC を混ぜると高さは狙えるが効果が分かりにくい → **ゲーム単体の提出を物差しにして serving の土台を決める**。候補は SGLang（この実験）と vLLM の TP2 × 2（次）
- exp016: tools の描画を揃えた SGLang は G4 で精度の損なし（D +0.28・分解能 ~2 タスク）。ただし G4 では速度（run 全体 ~1 倍）も実質の全外れ（19.0% 対 17.2%）も利得が見えず、KV は vLLM の約半分。**L4（sm_89・KV が小さい・TP4 が PCIe）で動くか・速いかは G4 では分からない** → L4 の commit 1 本で決着させる
- クォータ: 残り **1h54m**（10-08 にユーザーが確認・土曜にリセット）・L4×4 は 2 倍で消費 → 実時間は 57 分まで → commit は見捨て 0.7h（実時間 ~45 分 ≈ クォータ ~90 分・余裕 ~24 分）。commit = 測定、同じ版を Submit で検算（提出はクォータを使わない）

## 設計（[build_sgl_l4.py](build_sgl_l4.py) → `notebooks/exp017_sgl_l4.ipynb`・`hiranorm/arc-agi2-exp017-sgl-l4`）

- 本体 [sgl_l4_main.py](sgl_l4_main.py): exp012 の `game_submit_main`（締切 4 段・commit の計測・提出の書き出し）をそのまま使い、`install` と `start_server` だけを差し替える
- **exp012 v2 との違い = serving だけ**: vLLM 0.30（TP4）→ SGLang 0.5.20（`--tp-size 4`）。ハーネスの設定・同時 24・窓 110,592・FP8 KV・rerun の締切（10.2 / 10.8 / 11.15h・周 0〜3・軽い順）・commit のタスクの並び（rep32 以外の eval 88・interleave）は同じ（CPU テストで一致を確認）
- SGLang の腕の付属物（exp016 v21 と同じ文字列・CPU テストで一致を確認）: 思考の予算のクラス（出力の長さで数える・overlap の遅れに強い）・tools を vLLM の形に揃える chat template（`--chat-template`）・game.py の `engine: "sglang"`（`reasoning_content`・usage の読み方）・`--enable-cache-report`・`--mamba-radix-cache-strategy extra_buffer`
- install: dataset `huikang/arc3-sglang-v0520` を入力に attach。venv は `--without-pip` で作り image の pip に `--python` で入れる（arc2 の規則）。ファイル名の `+` を戻した symlink の dir を find-links に。docker は `57e612b4…`（py3.12）
- サーバ: variant 0 = `--mem-fraction-static 0.85`、variant 1 = 0.85 ＋ `--attention-backend triton`、variant 2 = 既定のメモリ（OOM のとき）。起動待ちは variant ごとに 1,200 s まで。FlashInfer の JIT の `-lcuda` は exp012 v2 と同じ直し。起動後に preflight ①〜⑤（exp016 と同じ）—— **commit では落ちたら次の variant で取り直し、全部落ちたら止める・rerun では記録だけして続ける**。速度の窓の起点（`up_at`）は preflight の後（health の時刻は `up_at_health`）
- commit の日程: 新規停止 0.5h・ターン停止 0.6h・見捨て 0.7h・1 周（初稿は 0.7 / 0.85 / 1.1h。クォータの残りが 1h54m と分かり結果の前に縮めた）・起動待ちの余裕 300 s（exp012 の既定 1800 s のままだと install の後に一度も起動しない —— CPU テストで発見して直した）
- 記録（`game_l4_log.json`）: exp012 と同じ項目 ＋ `sgl`（install・wheel の名前の直し・nvcc の有無・予算の id・template の sha・preflight・起動の行・Prefill / Decode の系列）
- CPU テスト [test_exp017.py](test_exp017.py)（31）: notebook の一致・未定義名・metadata・CFG の exp012 との一致・install の分岐（スタブ）・**偽の SGLang（別プロセス・SGLang の usage の形）を相手に main() を commit と rerun で最後まで**（preflight ①〜⑤ 通過・① が落ちたら commit は止まり rerun は続ける・rerun の submission に検証済みの答え）

## 事前登録（2026-10-08・結果の前に固定）

> 既存記録の grep（`grep -rln -E "exp017|sgl-l4|sgl_l4" wiki/ experiments/*/README.md <memory>/`）: 該当なし

### commit（L4 で動くか・速度）

- **関門（Submit するか）**: サーバが起動する（variant 0 か 1）・preflight ①〜⑤ が通る・エピソードが 1 本以上完了・エラー 0・`tool_invalid` が全ターンの 10% 以下。1 つでも落ちたら Submit しない（その経路の失敗を記録して直す）
- **速度の指標 R** = サーバが上がってから W 時間の生成トークン数の比（SGLang ÷ exp012 v2）。W = 取れる最長（install と起動で ~0.25〜0.35h を使うので **10〜15 分の見込み**）。**窓が短いので R は参考値（記録だけ）に格下げ**し、下の 3 つの読み（土台の候補／同等／vLLM のまま）は土曜以降の本 commit（exp012 v2 と同じ 2.6h・TP2 × 2 と並べる）で行う（10-08・結果の前に変更）。exp012 v2 は vLLM の 10 秒系列の積分（W = 0.4h で 365,389）、SGLang は Decode の行の gen tok/s を行の間隔で積分（同じサーバの報告値どうし）。最初の窓はどちらも同じ 24 タスクが同時に turn 0 から始まる（並びが同じ）
  - **R ≥ 1.10 → SGLang をゲームの土台の候補に**（土曜以降、TP2 × 2 の commit と並べて決める）／0.90〜1.10 → 同等（SGLang に替える理由は全外れ・KV で見る）／R < 0.90 → vLLM のまま
  - **同時本数の確認**: SGLang は mamba の状態の枠で `max_running_requests` を黙って下げる（G4 で 32 → 30）。起動の行の `capped` / `max_running_requests` が **24 未満なら、R は「serving ＋ 同時本数の差」の比として記録し、土台の判定には使わない**（メモリの設定を直して取り直す）
  - 注: 最初の 0.4h は turn 0 の prefill と前半のターンが中心で、追い出しによる全外れ（exp012 の詰まりの主因・後半に効く）はほとんど写らない
- 記述: KV の容量（`max_total_num_tokens`）・同時本数の上限（mamba の枠で削られるか）・attention backend・起動時間・**turn ≥ 1 の実質の全外れ（cached < 0.5 × 前の prompt・exp016 の即時監査の定義）**を exp012 v2 の同じ定義と並べる・完了したエピソードの当たり（タスク数が少なく判定には使わない）
- この計器に負けうる経路は写るか: 写る（起動しない・preflight・遅い）。写らないもの: 長い run の後半の詰まり・rerun の 12h の安定性（Submit で見る）・精度（G4 の exp016 で見た）

### Submit（同じ版・検算）

- 基準 = exp012 v2 の LB **16.11**（vLLM・ゲーム単体）。提出 1 本の分解能 ~4.5pt
- **≥ 12.11 → 破局なし**（hidden の 12h でも SGLang が回る）／< 12.11 → hidden だけで落ちる経路の疑い（ログが無いので commit の記録と候補を突き合わせる）。12.11〜20.11 の差は読まない（R と commit の記録で読む）
- ERROR（Notebook Threw Exception）なら、rerun だけで通る経路（240 タスク・周 1 以降・再起動）を疑う

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| submit v1 | 同じ版（Version 1）を Submit（56952049・2026-10-08 11:42 UTC）・基準 = exp012 v2 の 16.11（56884234） | **LB 15.00**（10-10 判明・−1.11 ≈ 1 タスク）→ 事前登録の ≥ 12.11 で**破局なし**（hidden の 12h でも SGLang は回る）。16.11 との差は分解能（~4.5pt）の内で読まない |
| submit v2 | 同じ版をもう一度 Submit（57015059・2026-10-09 16:36 UTC・説明欄「2nd」）。台帳には当初 exp012 の出し直しと誤記 → 10-10 訂正 | **LB 17.50**（10-11 判明）→ 事前登録どおり **2 本の平均 16.25 対 vLLM 16.11（+0.14）＝ 差なし**。同じ版の 2 本の差 2.50pt（~3 タスク）を SGLang のゲーム単体の提出ごとの揺れの 1 点として記録（vLLM 側の揺れの点は無いので、1 本どうしの差は ±2.5pt 程度まで動きうる、の目安）。読み（LB を見る前・10-10）: 2 本とも返れば、2 本の平均を 16.11 と比べ、2 本の差は SGLang のゲーム単体の提出ごとの揺れの 1 点として記録（vLLM 側の揺れの点は無い）。片方だけ ERROR なら、その 1 本で読む |
| commit v1 | 上の設計・eval 88 の先頭から 0.7h | 10-08 実装（CPU テスト 28 → 31）・事前登録 → 実施前レビュー（修正後に投入・🔴 1 を直した）→ ユーザー承認（クォータ 1h54m・他の GPU の kernel なし）→ **10-08 push（version 1）→ 0.70h で完走**（`runs/v1/`）|

## 結果（commit v1・2026-10-08・`runs/v1/game_l4_log.json`・`sglang_0_1.log`）

### 関門（事前登録）→ **全部通過 → 同じ版を Submit**

| 関門 | 結果 |
|---|---|
| 起動 | **variant 0**（`--mem-fraction-static 0.85`・attention backend flashinfer）で 341 s。install 247 s（206 wheel・`+` を戻した 5 本）。**同時 24 は削られなかった**（`max_running_requests 24`）・KV **752,964** トークン（exp012 v2 の vLLM は 1,436,259） |
| preflight ①〜⑤ | 全部通過（① 66・② cached 1,792 / 1,904・③ python・④ Δ 555 ＝ 思考 556・⑤ 1,183 = 1,183） |
| エピソード | 投入 26 本のうち 20 本完了（ターン停止で 17・finish 2・max_turns 1）・6 本は見捨て（最初の投入群で一番長く走った分・raw は transport の行だけ）・**エラー 0**・`tool_invalid` 1 / 125 ターン（0.8%）・REPL の作り直し 0・carry 0.974・`turns_extras_not_first` 0 |

- 注: image の sitecustomize が `wrapt` を import しようとして SGLang の venv で `ModuleNotFoundError` を出す（7 回・警告だけで import と起動は通った）。sm_89 の nvcc は image の CUDA 12.8（`/usr/local/cuda`）

### 記述（判定に使わない）

- **速度 R（参考値・即時監査で限定）**: サーバが上がって preflight を終えてからの生成トークン（Decode の行の gen tok/s × 行の間隔）対 exp012 v2（vLLM の 10 秒系列）: W = 0.2h 198,937 / 195,017 = **1.02**・0.3h 300,936 / 273,762 = **1.10**・0.4h 398,136 / 365,389 = **1.09**。点の取り方が違う（SGLang は decode ステップごと・vLLM は 10 秒ごと）・窓が短い・同時 24 で同じ → 1.0〜1.1 の幅で読む（土台の判定は土曜以降の本 commit）。**即時監査: 3 分ごとに分けると、24 本が走っている定常の区間（0.05〜0.20h・0.25〜0.40h）は SGLang 312,161 対 vLLM 311,959 で 1.00**。1 を超えた分は開始直後の 3 分（SGLang だけ preflight で温まった後から測る非対称の疑い）と vLLM の 0.20〜0.25h の prefill の集中（1 回の出来事）の 2 か所だけ → **decode の速さは同等**（SGLang が遅い証拠も無い）
- KV: SGLang は窓の中で `full token usage` 最大 0.76・`mamba usage` 0.68（vLLM v2 は最初の 0.4h で KV 44.8%・全体で 75%）—— SGLang の KV は約半分なので、長い run では先に詰まりうる（rerun の 12h で見る）
- 実質の全外れ（turn ≥ 1・cached < 0.5 × 前の prompt）: 初稿は SGLang 0 / 105 対 vLLM v2 118 / 478 と並べ「切り揃えられない」と書いたが、**即時監査で訂正**: ターンの `wall` の累積でターンの時刻は復元でき、**ターンの終了時刻で 0.41h までに切ると SGLang 0 / 87・vLLM 0 / 80（0.5h までで vLLM 0 / 100）＝ 同じ窓では両方 0 で差は測れていない**。vLLM の全外れの最初の 1 件は up + 0.61h（vLLM の KV の需要が SGLang の容量 753k を初めて超えるのが 0.58h）→ SGLang の 0 件は、全外れが起き始める局面に届いていない結果
- **部分的な prefix の再利用（同じ 0.41h の窓・即時監査）**: turn ≥ 1 の cached / prompt は **SGLang 0.955 対 vLLM 0.723**、1 ターンの新しく計算した prompt は **702 対 4,164 トークン**。全外れ（< 0.5）には当たらないが再利用の深さに大きな差がある（exp016 の「前のターンの生成まで当たる」と同じ機構）。SGLang は 20 本・1 run どうしの比較
- **KV の容量が効く局面は未検証**: vLLM v2 の KV の需要のピークは ~1.08M トークンで SGLang の 753k を超え、0.58h 以降の 10 秒サンプルの 57% で 753k を超えていた。この commit はターン停止が up + 0.41h で、その手前で終わった（retract の行は 0）→ **「L4 で動く」は同時 24・KV usage ≤ 0.76・up から ~0.5h の範囲に限る**。12h の rerun は大半が容量が効く局面で、retract による遅れは Submit の LB では見えない（本 commit で up から ≥ 0.8h 回し、retract / queue を記録する）
- 当たり: eval の 20 タスクで top-2 0（ほとんどターン停止で終わった・exp012 v2 の 55 本では 11.5）。窓が短く判定には使わない

## 実施前レビュー（`pre-run-reviewer`・2026-10-08）

- 判定: **修正後に投入・🔴 1・🟡 3・🟢 4** → 🔴 1・🟡 3・🟢 2 を直した（CPU テスト 28 → 31）
  - 🔴 L4 の 24GB では SGLang の既定の `mem_fraction_static`（予約 ~7.9GB・VLM の補正 ×0.92 で ~0.60。この式で G4 の 0.793・mamba 151 枠・同時 30 を再現）だと、mamba の枠で同時が ~15・KV ~0.4M（vLLM v2 は 1.436M）に削られる見込み → R が serving ではなくメモリの設定の差を測る → variant 0・1 に `--mem-fraction-static 0.85`（同時 ~31・KV ~0.8M の見込み）・既定は最後の variant に・起動の行の `capped` を記録し、24 未満なら R を土台の判定に使わない（事前登録に追記）
  - 🟡 速度の窓の起点が preflight の前だった（L4 で 3〜6 分・窓の 12〜25%）→ preflight の後に `up_at` を取り直す／🟡 variant 0 が起動待ちを全部使いうる → variant ごとに 1,200 s／🟡 commit で preflight が落ちると次の variant を見ずに止まる → 次の variant で取り直す
  - 🟢 起動の行の backend を拾えない → `Use … backend by default`・`'attention_backend': …`・`capped` も拾う／🟢 wheel の件数を assert（≥ 200）。直さなかった: preflight の要求ごとの締切（遅いだけのサーバ・まれ）・予算のクラスの「自分で `</think>` を出した step と遅れが重なる」場合（1 step の窓・まれ・content の `</think>` は事後に数えられる）
- レビューが確かめた一致: pip（`--without-pip` の venv ＋ image の pip）で lock と `+cu130` の jit の wheel が解決する（メタデータだけの wheel で dry-run）・`__req__` の注入・custom logit processor は全 TP rank で適用・sm_89 の既定の backend は flashinfer・FP8 の block GEMM は sm_89 で triton
- 未検証のまま（commit で見る）: L4 の実際の mem_fraction / 同時本数 / KV・sm_89 の flashinfer の FP8 KV（head_dim 256）の AOT・JIT の nvcc・TP4 の起動時間と NCCL・internet なしの初回起動・pip の実物での依存の整合・hidden の 12h

## 即時監査（agent・2026-10-08・commit v1）

| 指摘 | 処置 |
|---|---|
| 関門の通過（起動・preflight・同時 24・エラー 0）は一次データどおり | — |
| 投入 26・見捨て 6 が書かれていない（集計の分母は完了 20） | 受け入れ → 本文に追記 |
| R の 1 を超えた分は開始直後と vLLM の停滞の 2 か所だけ・定常は 1.00・窓の起点が非対称（SGLang だけ preflight の後） | 受け入れ → 本文を「decode は同等」に。本 commit では vLLM 側にも同じ起点（最初のエピソードの要求）を使う |
| **全外れ 0/105 対 118/478 は窓の取り違え**: ターンの時刻は wall の累積で復元でき、揃えると両方 0。「切り揃えられない」は誤り | 受け入れ → 訂正・SGLang に替える理由（全外れ）の材料にしない |
| commit は SGLang の KV が足りなくなる局面（0.58h〜）の手前で終わった → 「L4 で動く」は範囲つき | 受け入れ → 範囲を明記・本 commit は ≥ 0.8h と retract / queue の記録 |
| 同じ窓で部分的な prefix の再利用は SGLang 0.955 対 vLLM 0.723（新しい prefill 702 対 4,164 / ターン） | 受け入れ → 記述に追加（機構の裏付け・1 run どうし） |
| results の行の「0.3h 1.10」が閾値と同じで土台の候補に読まれうる・「動く」に範囲が無い | 受け入れ → results を直した |
| 未確認: vLLM の KV usage と SGLang の full token usage が同じ量を数えるか・R の vLLM 側の再計算との 2% のずれ・`preempt_lines 2` の中身 | 保留 → 本 commit の設計で計器を揃える |
