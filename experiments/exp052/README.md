# exp052 — 直答の当たった試行を集めた目録（学習用の正解データの池・CPU）【10-14 作成（`correct_manifest_v1.jsonl`・sha f5c05784903a → **訂正 9d532b22f0d3**: exp019 の埋め直しの run の写しの行 116 を二重に数えていた）・ユーザー決定: h1 だけ残して eval の残りも学習に・池は難しい側から増やす（生成器 v45・trainB の再開 ＋ trainC60a / b）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp032](../exp032/README.md) / [exp035](../exp035/README.md)（training で直答 61k を生成した池）· [exp034](../exp034/README.md)（短い正解 73 本だけの RFT は 40k で −7.5 → SOFT で止めた・再開条件 ① 長い本を入れる）· ideas「RFT の再開条件」「RFT のデータの選び方」

## 背景と目的

- ユーザー（2026-10-14）:「直答がそこそこいいスコア出てるから、これの出力をかき集めて正解データ作っておいたほうがいい気がしてきた。上位は確実に学習しているだろうし。もちろん、ベースで高い方式を学習させたほうがいいだろうから、それは並行するとして」
- これまでの直答の run（Colab ＋ Kaggle の commit）には、当たった試行の思考と答えが raw に残っている。本文は写さず、raw への参照の目録にする（Drive に大きいファイルを増やさない）

## 作り方（[collect_correct.py](collect_correct.py)）

- **訂正（10-14・exp053 の照合で発覚）**: exp019 の埋め直し（fill）の run は、前の run の試行を写しただけの行（base_tries ≥ 1・新しい試行なし・raw に本文なし）を持つ。同じ試行は元の run 側にあるので数えない（写し 116 行・eval の本 506 → 390）。下の表の eval の数は訂正後

- 対象: Colab の run で config の mode が direct・arm q27b のもの（LoRA・effort low・画像 / サイズ表記の変種も入れて印を付ける）＋ Kaggle の commit（exp021 / 037 / 042 / 046 v2 / 047）
- 1 行 = 当たった 1 試行: run・データ（training / evaluation）・task・j・k・raw の場所・答えを出した try の思考の長さ・強制か（上限の 99% 以上）・effort・images・lora・parse
- 外れも含めた試行数・当たり数を test input ごとに数えた（eval の難しさの目安）→ `correct_summary_v1.json`

## 結果（2026-10-14）

| | 本（当たった試行） | うち xhigh・素のプロンプト・LoRA なし | 当たりのある test input / 試した | タスク | 強制で当たった本 | 思考の長さ p10 / p50 / p90 | 長さの帯 ≤24k / ≤32k / ≤40k / ≤61k |
|---|---|---|---|---|---|---|---|
| training | 292 | 292 | 168 / 207 | 157 / 188 | 19 | 10.1k / 26.1k / 53.4k | 138 / 58 / 36 / 60 |
| evaluation | ~~506~~ **390**（訂正） | ~~384~~ **284** | 100 / 172 | 79 / 120 | ~~95~~ 94 | — | 89 / 101 / 94 / 106 |

- training は exp032 / 035 の 2 run 分（1 test input に 1〜2 本）。**長い側（> 32k）の当たりが 96 本ある**（exp034 は ≤ 32k の 73 本だけで学習した）
- evaluation は本数が多いが偏る: rep32 で同じタスクを 6 run 引いているので 1 test input に最大 13 本。当たりのある test input は 100 / 172（72 は一度も当たっていない）。試行ごとの当たり率の帯: 0 = 72・< 0.25 = 29・< 0.5 = 25・< 0.75 = 28・≥ 0.75 = 18
- **eval を学習に使うと、ものさしが汚れる**: h1（strat65h1・33 タスク）には当たりのある test input 37（タスク 28）・rep32 に 36・rest88 に 64。h1 を残して eval の残りを使うなら 63 test input（51 タスク）・248 本（※10-23 の訂正・exp115 の即時監査: 訂正後の `correct_manifest_v1.jsonl` では 200 本 / 63 キー（強制 56）・exp053 の規則に通すと 58 本 / 37 test input）

## 決定（2026-10-14・ユーザー）

- **holdout**: h1（strat65h1・33 タスク）を学習に入れない（採否の物差し）。eval の残り（63 test input・248 本）と training を学習の池にする。rest88 の予算の模擬は、学習した版には使えなくなる（rest88 の 49 タスクが学習に入る）→ 学習した版の比較は h1 と Kaggle の提出で
- **池を増やす生成**: 難しい側から（見送った案は ideas）。生成器 v45 の 3 本（G4・各 ~15〜20 units / セッション・再開できる）:
  - `exp007_colab_v45_trainB.ipynb`: exp035 の trainB120（68 / 120 で止まっていた）の再開 → `experiments/exp035/runs/colab/trainB120_q27b_direct_xhigh_t61k_n2_v1/`
  - `exp007_colab_v45_trainC60a.ipynb` / `_trainC60b.ipynb`: train120・trainB120 を除いた training からプロンプトの長い順に 120 → 偶数 / 奇数番目の 60 ずつ × 2 本（[make_train_set_c.py](make_train_set_c.py)）・MAX_HOURS 2.0 で区切る → `experiments/exp052/runs/colab/trainC60{a,b}_q27b_direct_xhigh_t61k_n2_v1/`
  - 注意: trainC のプロンプトは 4.6〜6.3k 字（trainB 6.5〜19.9k）で eval の中央値より短い —— 長さは難しさの弱い代理。収率（当たり / 時）が 30 を超えるなら、当たり率で選ぶ形に切り替える
- 学習の形（未決）: 正解だけの SFT（exp034 の再開条件 ① 長い本を入れる）と、同じ test input の正解と外れの対のオフライン DPO（[one-shot-rlvr](../../wiki/research/external/one-shot-rlvr-2504.20571.md) から・ideas）

## 未決（当初）

- eval の正解を学習に入れるか・入れるなら何を holdout に残すか（h1 は採否の物差し・rest88 は予算の模擬に使っている）
- 池を増やす生成: training は 1,000 タスク中 188 しか試していない（exp032 / 035 の収率は易しい側 ~30 本 / 時・重い側 ~13 本 / 時・G4）
- 学習の形: exp034 の再開条件（長い本を入れる・本を増やす・評価は 40k / 61k で各腕 2 本）と、ideas の選び方（タスク内で最短〜1.5 倍・1 タスクの本数に上限・解き方の違う 2 本）
