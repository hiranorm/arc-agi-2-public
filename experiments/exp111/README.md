# exp111 — exp068 の思考の上限を 61,440 → 53,248 に（本番の kernel・L4×4・commit → Submit）【10-22 生成・CPU テスト 11 passed・事前登録 → 10-24 v2（exp117 の 2 つの直し・13 passed）→ push → **commit: 関門すべて通過 = 提出の候補**（即時監査済み）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [AN033](../../wiki/analysis/AN033-2026-10-22-ctx-speed-think-cap.md)（KV ＋ 文脈の長さつきの 12h の模擬で 52k − 61k = +1.14 ± 0.26・タスクを引き直すと p05 −3.7 〜 p95 +6.8）・[AN021](../../wiki/analysis/AN021-2026-10-17-think-cap-correct-tokens.md)・[exp068](../exp068/README.md)（土台・LB 41.39 / 41.67）
> 方向: ユーザー（10-22）「rescue とかも含めて正確に予測できているかはわからないから、優先度中くらいで本番で確認すればいいんじゃないか？ 多分、残りの日数毎日新しいこと試すほどアイデアないでしょ」
> 既存記録の grep（`grep -rln "exp111\|think52k\|cap52k" wiki/ experiments/*/README.md <memory>/`）: なし

## 仮説

本番の並び（プロンプトの短い順）では、上限を 52k に下げると 1 本の当たり（0.375 → 0.337）を落とす代わりに、周 0 の被覆（0.72 → 0.82）と KV 律速の時間（9.8% → 2.5%）が良くなり、12h の点は 61k と同じか少し上（模擬 +1.1・0 と区別できない）。**模擬に無いもの**: rescue（上限に当たって解析できなかった本の答えの書き直し）は、強制の本が増える分だけ多く発火する・fill の上限の計算・12h の後半の安定性

## 設計（[build_cap.py](build_cap.py) → `notebooks/exp111_cap52k_l4.ipynb`・kernel `hiranorm/arc-agi2-exp111-cap52k-l4`）

- **提出した exp068 の notebook（ディスクの版）**の CFG の direct の値だけを替える（exp103 と同じ作り）: `think_budget` と extras_chain の 2 段の `thinking_token_budget` を 53,248・`max_tokens` を 57,344（答えの枠 4,096 は同じ）。3 段目（予算なし）はそのまま
- rescue・fill・強制の判定（0.99 × think_budget）・窓（プロンプト ＋ max_tokens）は CFG から決まる → コードは触らない。窓は同じプロンプトで 8,192 小さくなる（commit の窓 106,496 → 98,304）
- サーバ（greedy の MTP 2・同時 21）・プロンプト・締切・並び・metadata は exp068 と同じ。**exp103（MTP の prob）は重ねない**（土台の exp068 と 1 因子だけ違う形）
- CPU テスト [test_exp111.py](test_exp111.py)（11 passed）: 上限 3 か所 ＋ max_tokens・direct のほかのキーと CFG の direct 以外は同じ・窓の式・notebook の差は markdown と CFG の 1 行だけ・コードに残る 61,440 は CFG が読めないときの既定値の 3 行だけ・compile・0.25 MB・metadata は id / title / code_file だけ違う
- 実施前レビュー: 対象外（設定の値だけの変更・学習コードではない）
- 費用: commit は exp068 と同じ締切（新規停止 0.8h・見捨て 1.5h）→ 壁時計 ~1.5h = **クォータ ~3.0h**

## 事前登録（2026-10-22・push の前）

**commit の関門**（全部通ったら提出の候補）
1. 起動: `server up (variant 0, kv fp8, seqs 21)`（exp068 と同じ variant）
2. 上限が効いている: 解析の行の思考トークンの最大 ≤ 53,248・上限に当たった本（≥ 0.99 × 53,248）が 1 本以上ある・その本の答えが解析できるか rescue が発火している（強制の経路が新しい上限で閉じる）
3. 完走: 要求の例外 0・fill が発火して終わる・rescue の smoke が ok（exp068 と同じ形）

**記述（関門にしない）**: commit の中で終わった本の数（exp068 25）・上限に当たった率・rescue の発火数・1 本の速さと平均の文脈（AN033 の当てはめ s = 2.366 ÷ (0.0981 ＋ 0.0442e-6 × 21 × c) と ±5% で合うか）。commit の正解は小さい数なので判定に使わない

**LB の読み**（基準 exp068 の 2 本の平均 41.53）: 期待の大きさ（+1 前後）は提出 1 本の std 2.3〜2.8 より小さく、**効果は測れない**。読むのは壊れていないかだけ: **≥ 37 → 壊れていない**（final の候補に残す）・**< 34.5 → 害を疑う**（rescue の多発・12h の後半の事故を commit の記述で見る）・その間 → どちらとも言わない
- 交絡の注意: exp068 から新しく push した派生は 2 本続けて ~33（exp088 32.36・exp082 34.03）で、水準のずれか派生の害かが分かれていない → **exp111 の LB は exp103 の LB と exp068 の 3 本目（出したなら）と並べて読む**。exp103 も < 37 なら、exp111 の低い値は上限のせいとは言わない

**この計器に負けうる経路は写るか**: commit は「上限が効かない・強制の本が解析できない・rescue が落ちる・完走しない」を写す。**写らない**: 12h の後半（長い文脈・KV の詰まりは 52k で軽くなる側）・hidden の分布での強制の当たり（模擬は 0.09）・効果の大きさ（LB の分解能の外）

## 提出の順（10-22 時点）

優先度 **中**: exp110（Spark・分かれ目）の後、exp089 / exp094（優先度 低）の前。commit はクォータが戻る 10-24 09:00 JST 以降（GPU の同時 2 本 = exp110 と並べて push できる・push はユーザーの確認の後）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp111-cap52k-l4` commit → `runs/commit_v1/` | exp068 ＋ 上限 53,248（v2） | 10-24 push・version 1・COMPLETE（1.40h）→ 下の「commit v1 の結果」 |

## v2（10-24・push の前）: exp117 の 2 つの直しを足す

- 差: server_variants の 4 本すべての extra に `--safetensors-load-strategy prefetch`・cfg 版の start_server の起動の待ち `min(2400, …)` → `min(5400, …)`（文字列は `experiments/exp117/build_prefetch.py` から読む・commit の締切は exp068 のまま）。CPU テスト 11 → **13 passed**
- 理由: exp117 の事前登録「以後の kernel に入れる」どおり（NFS では同じ経路・遅いストレージで MTP 2 の variant 0 を捨てない）。ホストが 10-23 に cache を直したと回答した後も、害の経路が無いので入れる
- 読みへの影響: exp068 との差が思考の上限だけでなくなる（読み込みの経路も違う）。NFS で速く読めれば挙動は同じ。LB の基準は exp117 の 2 本目（10-24 の提出）で決める
- **push（10-24・ユーザー「push して良い」）**: kernel `hiranorm/arc-agi2-exp111-cap52k-l4` version 1（v2 の中身）・QUEUED

## commit v1（v2 の中身）の結果（10-24・`runs/commit_v1/`）

一次データ: `runs/commit_v1/direct_l4_log.json`・`metrics_series.json`・`vllm_0_1.log`・`raw/`。kernel `hiranorm/arc-agi2-exp111-cap52k-l4` version 1（10-24 push・COMPLETE・1.40h）

| 関門（事前登録） | 値 | 判定 |
|---|---|---|
| 1 起動 | `server up (variant 0, kv fp8, seqs 21) in 450s`（exp068 と同じ variant・同じ起動の秒数）・フラグは vLLM の non-default args の `'safetensors_load_strategy': 'prefetch'` で受け付けを確認（`Prefetching …` の行は NFS の自動の先読みで exp068 にも出る = フラグの証拠にならない・即時監査） | 通過 |
| 2 上限が効く | 思考トークンの最大 **53,247**（≤ 53,248）・上限に当たった本 **16 / 22**（53,248 の予算で走った主の本の中・31 本のうち 9 本は fill で予算 12.9〜16.2k = 構造的に届かない）・その 16 本は全部 stop で content に盤があり解析できた（backscan・rescue なし） | 通過 |
| 3 完走 | 要求の例外 0・restarts 0・preempt 0・fill が発火（first_traces 31・t_stop_new の後 0.848h）・rescue の smoke / smoke_long とも ok | 通過 |

- **判定: 全部通った → 提出の候補**（事前登録どおり）
- 記述（関門にしない・exp068 の commit と並べる・**即時監査で分母を揃えて書き直した**）: 終わった本 31 = **主 22 ＋ fill 9**（exp068: 主 23 ＋ abandon 1 ＋ fill 2）= 上限の予算の本の数は同程度で、増えたのは fill（主の本の wall の中央 3,225 対 3,947 s で早く終わり締切の前の空きが増えた・commit の 0.8h / 1.5h の締切に固有で 12h の本数を示さない）。**上限に当たった率は主の本で 16 / 22 = 0.727 対 15 / 23 = 0.652 = 52k のほうが高い**（仮説の「強制の本が増える」と同じ向き・`eval.think_cut_rate` の 0.516 対 0.60 は fill を分母に含めた値で向きが逆に見える）。rescue の発火は 1 対 1 だが経路が違う（exp068 は主の本・exp111 は fill の 2d0172a1 = 答えの枠 4,096 を content が使い切って length・主の本は 0 回 = 「強制が増えた分だけ rescue が多く発火」は確かめられていない）。解析率は rescue の前 0.968（30 / 31）対 0.92・後 1.0 対 0.96。生成 tok/s の 298.8 対 274.9 は exp068 に abandon までの 1 本の尾が入った分母で比べられない → running ≥ 16 の S 369.3 対 359.3（+2.8%）は MTP の受理 0.678 対 0.668 と平均 running 20.58 対 20.10 でほぼ説明がつき、文脈の短縮の効果とは言えない。正解のキー 7 / 31（7 / 25・fill 9 本は全部外れ・共通の主の 22 キーで 7 対 6・単発で読まない）。AN033 の当てはめとの照合は未計算
- 読み込み: FS は **NFS**・28.75 GiB の prefetch 36.3 s・Loading weights 44.5 s（exp068 の 10-17 も同程度）。10-22 の exp117 の commit は 34 / 66 shard を 5 分 27 秒で読んだところで待ちが切れた（~20 分は外挿）→ このセッションではストレージは戻っている。hidden の rerun の FS は写らない
- 写らないもの（即時監査）: 答えを書き出す経路（commit の submission は exp068 と同じ fallback の 0 答え）・12h の本数・hidden の FS
- **LB の読みの線**: 事前登録の絶対値（≥ 37 壊れていない・< 34.5 害を疑う）のまま当てる。exp117 の 2 本目（10-24）は環境の水準として並べて読む（線は動かさない）

## 即時監査（agent・2026-10-24）

| 指摘 | 処置 |
|---|---|
| 関門の判定（1〜3）は一次データで通過・「提出の候補」は残る | 維持 |
| 終わった本 31 対 25・上限に当たった率 0.516 対 0.60 は fill の本数（9 対 2）と tail の長さで汚れている。主の本で揃えると当たる率は 0.727 対 0.652（52k が高い）・本数は 22 対 23 ＋ 1 | **受け入れ** → 記述を書き直した・handoff の「31 本」も直した |
| prefetch の「行がある」は NFS の自動の先読みで exp068 にも出る | **受け入れ** → 根拠を non-default args に差し替えた |
| rescue の 1 回は fill の行（答えの枠を content が使い切った length）・主の本は 0 | **受け入れ** → 記述に書いた |
| tok/s 298.8 対 274.9 は分母の形が違う・S の +2.8% は受理と running で説明がつく | **受け入れ** |
| exp117 の ~20 分は外挿 | **受け入れ** → 「34 / 66 shard を 5:27」に |
| タイトルと runs の表が「push 待ち」のまま・LB の線の基準が v2 節と食い違う | **受け入れ** → 直した・線は事前登録の絶対値のまま |
| AN033 の当てはめの照合（CPU）が未計算 | **保留**（関門ではない記述・提出の前に必要ではない） |
