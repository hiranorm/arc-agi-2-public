# handoff — 現在地と次の 1〜3 手（**上書き運用**）

> 🔴 **会話の開始時にまずここを読む。** ここは「今の現在地」だけを持ち、セッション終了時に**書き直す**（追記で伸ばさない・目標 10 KB）。
> 書き直しで消える前の版は [history/](history/) に `handoff-YYYY-MM-DD.md` で退避する（消さない）。**退避の前に同名のファイルが無いか確かめる**。
> 地図は [index.md](index.md)。方針の正本は [strategy/](strategy/index.md)。提出と LB の台帳は [experiments/submissions.csv](experiments/submissions.csv)（`python3 scripts/sync_submissions_csv.py --show 8`・このマシンは `python3`）。
> 実験の記録は [experiments/results.md](experiments/results.md)・試行済みは [experiments/guardrails.md](experiments/guardrails.md)・見送った案と候補は [experiments/ideas.md](experiments/ideas.md)。
>
> **書き方**（この 4 節だけ・数値は台帳/results へのリンクで済ませ、ここに複製しない）: ① 1 行の状況 ② 次の 1〜3 手 ③ 走っているもの ④ 直近で分かったこと


## 現在地（2026-10-30 夜 JST）

**public 44.86（exp127 = 0.30 ＋ sft126・自己最高）・金線 69.72・差 −24.9**（10-28 の定点）。LB: exp130 44.44・exp134 39.72（0.30 ＋ sft132）・**exp140 42.50（0.32 ＋ sft132 = exp134 に +2.78・読まない・0.32 の害の証拠なし）**・exp144（0.32 ＋ sft138）採点待ち。締切 11-02 23:59 UTC。**final に選べるのは締切の前に採点が返った提出だけ**（host が 10-29 に「締切後に返っても選べる」を取り消した・採点に 18〜26h → 最後の Submit は 11-01 中・[discussion §12](research/competition/discussion.md)）

- 現行 ST: [ST002](strategy/ST002-2026-10-27.md)（本線は 27B の adapter で final・金線への差は 12h の被覆）
- 前の版: [history/handoff-2026-10-30.md](history/handoff-2026-10-30.md)（10-29〜30 の経緯の全部）・[28b](history/handoff-2026-10-28b.md)
- 10-29〜30 に閉じたもの（SOFT）: NCCL の env 単独（段 1 の 2 本・15 設定で gate に届かない）・TP2 × 2 は KV の算数で害の見込み（それでも土曜に測る）・[exp151](../experiments/exp151/README.md) RadixArk の NVFP4 の重み（2 本で D̄ −3.25 = NO・ユーザー「SOFT 閉じで問題ない」・今の adapter を載せても戻らない見込み）

## ▶️ 次の 1〜3 手

1. **10-31 00:06 UTC に exp148 と exp155 を push 済み**。**exp155 は commit COMPLETE・関門 1〜9 通過 → 10-31 の枠で Submit（人手）→ 台帳に書く**。読み（即時監査の後）: 行が返り点が通常の帯なら **exp155 そのものは final に安全**（同じ run で採点済み）。11.80h を入れた**新しい** 11-01 の版は n = 1 の通過と余白 ~685 s に頼る（割当 → PID 1 を数えるかは未検定）。exp148 は走っている。返ったら（ユーザーが伝える）: exp148 は analyze.py → EN → en-auditor、exp155 は関門 1〜9 → 通れば 10-31 の枠で Submit（Timeout の検定）。旧: 土曜 10-31 09:00 JST 以降に 2 本を並べて push（GPU の 2 枠・**ユーザーの確認を取る**・push の前に週のクォータの残りを確かめる）
   - **[exp148](../experiments/exp148/README.md)**（`experiments/exp148/notebooks/exp148_comm_bench_l4.ipynb`・kernel `arc-agi2-exp148-comm-bench-l4`・~4.7h・クォータ ~9.4h・CPU テスト 61 passed・実施前レビュー済み）: 段 1 = NCCL 24 設定（締切 25 分）→ 腕 P → N → C → A → **K**（CUDA graph のメモリの見積もりを KV から引かない = 本番のログで見積もり 1.65 対 実際 0.10 GiB・KV ~+15% の候補）→ **L7 / L7B**（同時 7 × BUFFSIZE 1 MiB）→ P2 → **T2**（TP2 × 2・害なら「KV が足りない」と読む）→ **F**（AllReduce ＋ RMSNorm の融合を sm89 で強制）。返ったら `python3 -I experiments/exp148/analyze.py <speed_bench.json> <out> --prof-root <dir>` → EN → en-auditor
   - **[exp155](../experiments/exp155/README.md)**（exp152 ＋ 見捨て PID 1 の起動 + 11.80h・`experiments/exp155/notebooks/exp155_final2_l4.ipynb`・kernel `arc-agi2-exp155-final2-l4`）: **exp152 の代わりに push する案**（commit は exp152 と印字 1 行だけ違う → 関門 1〜7 をそのまま読む ＋ 8〜9）。10-31 の Submit が Timeout しないこと = 11.80h の本番での検定。pre-run-reviewer 投入可（🔴 0・🟡 2 は直した）
   - **[exp152](../experiments/exp152/README.md)**（0.32 ＋ sft126・kernel `arc-agi2-exp152-v032-sft126-l4`・commit ~1.5h）: exp127 と版だけ・exp140 と adapter だけ違う → 関門 1〜7 → **10-31 の枠で Submit**（LB は exp127 に ±4 の中なら読まない）
   - **[exp153](../experiments/exp153/README.md)**: **10-31 完了 → PID 1 の年齢 11.996〜12.005h で止められた**（起点は PID 1 の前後 ~15 s。**PID 1 より前を数えるかは未検定** = 危険側）→ **11-01 の 2 本目の見捨ての候補 = PID 1 の年齢 11.80h**（式: 12h − 起点の差 ≤ 13.8 s − 見捨ての後 ~12 s − ポーリング ≤ 30 s − 余白 10 分 = 11.818h を丸め・AN037 の模擬 +1.76）。余白は相談（11.7h = 余白 ~17 分・模擬 +1.47）。rig の `rerun.abandon_h` を PID 1 から測る形に変える（10-31 の build・CPU テスト）。exp148 の commit の clock_probe で GPU の S と終わりの時間を測り直す
   - **[exp154](../experiments/exp154/README.md)**: **10-31 完了 → gridso NO-GO（解析 0.963 < 0.98・当たりの差 0）・答え枠 6,144 差 0・ext8k +0.006（記録だけ）→ 11-01 の提出に入れるものは無い**（答えの段の当たりは動かない・SOFT・27 タスク。席の成分〔rescue → 投げ直し〕は未測定）
   - push は scratchpad の `push<NNN>/` に `*.kernel-metadata.json` を `kernel-metadata.json` として写して `kaggle kernels push -p`（`cd ~` から）
2. **11-01 の枠（final に入る最後の 1 本）**: **exp156（exp155 ＋ A ＋ BUFFSIZE・10-31 生成）を 10-31 中に commit → exp155 のスコアを見て 11-01 に Submit**（exp148 は GO 0 だったが即時監査で A を読み直した）。 **exp155 を 10-31 02:38 UTC に Submit 済み（57824214・PENDING・返りは ~10-31 20:30〜11-01 04:30 UTC）**。ユーザー（10-31）「最後の submit まで攻める。スコア出たら、そのままの時間設定で exp148 の結果と組み合わせる」→ exp148 が返ったら exp155 ＋ GO の設定（見捨て 11.80h のまま）を build・CPU テスト・**10-31 のうちに commit** → exp155 のスコアを見て 11-01 に Submit（Timeout なら 11.15h に戻して出す）。旧: exp148 で GO の設定（K・A など・0.32 の上で作った）を exp152 の上に入れ、**10-31 のうちに commit** → 11-01 に Submit。11-02 の枠は採点が締切に間に合わない公算が高い（host が猶予を足したら見直す）。final の 2 本は相談（Claude の勧め: 1 本目 exp127・2 本目は exp152 系か exp130）
3. **LB が返ったら** `python3 scripts/sync_submissions_csv.py` → verdict: exp144（57790993・基準 = exp140）

## 走っているもの

- **Kaggle**: exp144 が採点待ち。**監視は貼らない**（ユーザー 10-27）。週のクォータは土曜 09:00 JST に戻る（今週の残り ~12 分）。Submit の採点はクォータを使わない
- **Colab**: 空き（exp154 は完了）
- **Qwen4 の噂（10 月末）**: ユーザーがギリギリまでウォッチ
- **OpenRouter**: [exp136](../experiments/exp136/README.md)（返ったら exp131 の count_pool と同じ規則で数える）
- dataset `hiranorm/qwen38-27b-nvfp4-radixark`: 上げる notebook は回したが `datasets list --mine` に出ない（未確認・使わない）
- 番号: exp157 以降（exp153 = 時計の probe・exp154 = 答えの縛りと延長・exp155 = final の 2 本目の候補・exp156 = exp155 ＋ A ＋ BUFFSIZE）

## 直近で分かったこと（10-29〜30）

- **10-30 午後**: Discussion §12 = host が「締切後に返った提出も final に選べる」を取り消した → 最後の Submit は 11-01 中。AN037 = 見捨て 11.15h は 12h に 0.85h 余る（11.4h で模擬 +0.66・11.65h 相当で ~+1.3）。思考の上限 61k を上げる案は AN033 で閉じたまま（事実ありで 61k を越えた材料は exp154 の ext8k が初）。Qwenputer・EAGLE-3 は見送り（research に記録・Qwen3.8-27B 用の EAGLE-3 の drafter は公開なし）

- **NCCL（exp148 の段 1 を 2 本先行）**: 既定は 215 / 645 KB とも RING / SIMPLE・SHM・2 channel。LL 1.58 倍・LL128 1.56 倍・tree 1.84 倍（all-gather も落ちる）・channel は 2 が谷・custom AR を TP4 に強制 4.4 倍遅い・BUFFSIZE 小は 21 行だけ −5.5%（同時が減る局面だけ効きうる → L7B）・CUMEM_HOST / CPU affinity / CTA_POLICY は変化なし。規則の `choose_comm` の ca4 欠けの KeyError を直した
- **All-Reduce Fusion** は vLLM 0.32 で sm90 / sm100 系だけ（L4 は既定で無効）→ 腕 F で強制して測る。TensorRT-LLM の custom all-reduce は土曜以降（ユーザー）
- **Reddit の 4× L4 の報告**（[research](research/external/vllm-031-032-speed-knobs-2026-10.md) の 10-30 追記）: `--disable-custom-all-reduce`・`NCCL_P2P_DISABLE=1` は本番と同じ状態・TP4 > TP2・DFlash2 k7 は同時が低いときの得
- **exp151（NVFP4）**: Marlin の W4A16 で動く（ログで確認）・重み 19.1 対 27.6 GiB・思考は伸びない（初回のトークン比 1.005）が当たりが落ちる（17.0 / 19.5 対 21.5 / 21.5）・損益分岐は AN031 の飽和で D̄ ~−0.85（即時監査 2 回）
- 罠: kaggle CLI は `cd ~` から・token は `export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"` の形だけ・ダウンロードは新しい空の dir に置き `python3 -I` で読む・Colab の生成器のテストは `~/ws/kaggle_workspace/.venv/bin/python`（jinja2）
