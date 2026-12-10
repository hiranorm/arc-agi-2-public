# exp134 — exp127 の adapter を sft132（exp132・キーごとに最短の本 831 本）に差し替えて提出する（L4×4・commit → Submit）【10-27 生成（`build_lora.py` = exp130 と同じ作り）・CPU テスト all ok・事前登録 → dataset `hiranorm/arc2-exp132-sft132-adapter`（private）を 10-27 02:37 UTC に作成・**push（version 1・10-27 ~02:45 UTC・ユーザー「進めてよい」）→ commit v1: 関門 1〜5 すべて通過（fill 4 / 4）・同じ 22 キーで上限ちょうどに当たる本 7（sft126 8・sft128 15・素 15）= 事前登録の線では「sft126 並みに縮む候補」（SOFT・閾値依存: ≥ 59k なら 11 で「間」・うち 2 本は上限の直前の投げ出し）** → **10-28 02:05 UTC（11:05 JST）Submit（57720261・ユーザー）** → **LB 39.72 = B 40.56 に −0.84 → 読まない（事前登録・SOFT）。登録外: exp127 に −5.14・exp130 に −4.72（単発どうし・~2 sd）= sft132 の得の証拠なし（台帳の verdict）**。開始を 09:00 JST の枠の戻りから 2h ずらした = 「時間をずらすと採点の混雑を避けられる」説の測定点（効果は 1 本では検証できない・提出時刻は台帳の date_utc に残る）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp132](../exp132/README.md)（sft132・sha 99c0e59b1e1a・h1 19.50 = sft128 に −2.50・閾値では sft128 のままだが境界上）・[exp130](../exp130/README.md)（同じ経路で sft128・commit で上限に当たる本 15 / 22・LB 採点待ち）・[exp127](../exp127/README.md)（sft126・LB 44.86・上限 8 / 22）
> 方向: ユーザー（10-27）「一応出して見てもいい気がする。もう残り回数が少ないから、あまり無駄うちする余裕はなさそう。LB は一応見ておきたい」（exp132 の分岐は閾値では「sft128 のまま」・「縮む側に読む」なら「提出は sft132」= 境界上 → 提出で測る）
> 既存記録の grep（`grep -rln "exp134\|sft132 の提出\|sft132 を載せ" wiki/ experiments/*/README.md <memory>/`）: handoff と exp132 の README の「sft132 の提出 kernel はいまは作らない」の行だけ = 新しい kernel

## 目的と仮説

- exp127 / exp130 と 1 因子（adapter）だけ違う提出。sft132 と sft128 の違いは**事実ありの写しだけ**（268 → 556 キー・キーの中で最短・事実を見て書いた本 317）= 差が写るのは提出の経路（事実あり）で、h1（事実なし）には写らない（exp132 の即時監査）
- 仮説: 提出のプロンプトで書いた本を 2 倍学んだので、本番の経路で思考の上限に当たる本が sft128（15 / 22）より減る。負けうる経路: 事実ありで書いた本（学習中 loss 0.65 で下がらない）が崩れた思考を教える・h1 の −2.5 が本物

## 設計

- 生成器 [build_lora.py](build_lora.py): exp130 の `build_lora.py` を写し、NAME / SLUG（`arc-agi2-exp134-lora-sft132-l4`）・dataset（`hiranorm/arc2-exp132-sft132-adapter`）・LORA_SHA（99c0e59b1e1a）・INTRO・LoRA の節のコメント 1 行だけを替える
- adapter: `experiments/exp132/runs/colab/sft132_short_v1/adapter_vllm/`（`adapter_config.json`・`adapter_model.safetensors`・`rft_meta.json`・complete・208 歩）
- CPU テスト [test_exp134.py](test_exp134.py)（exp130 のテストを写して adapter と slug だけ替えた）: **all ok**（提出した exp068 との差は 4 セル・exp127 の notebook との差は INTRO と main の LoRA の節だけ・偽の /kaggle/input で sha の照合・4 variant すべてに LoRA・adapter が無い / 2 つ / sha 違いで止まる・偽の vLLM で preflight・metadata は exp068 と同じで dataset だけ足す）。**exp130 の notebook との差は cell 0（INTRO）と cell 13 の LORA_SHA とコメントだけ**（0.28 MB）
- 実施前レビュー: 対象外（レビュー済みの exp127 の生成器の設定値 = adapter の sha と名前だけの変更・exp130 と同じ扱い）

## 事前登録（2026-10-27・push の前）

### commit の関門（exp127 / exp130 の 1〜5 と同じ・sha だけ 99c0e59b1e1a）

1. variant 0（MTP 2・同時 21）で LoRA 付きで上がる・`lora.sha` = 99c0e59b1e1a・`cfg.served_model_name` = q27b_base・`cfg.direct.images` = labels_objects_v1
2. LoRA が効いている: |lp_diff| ≥ max(10, 5 × |lp_floor|)、または生成が素と adapter で違い素と素で同じ
3. smoke・rescue・本番の要求で error 0・`short_room` 0
4. running ≥ 16 の生成 tok/s の中央値 ≥ 290・adapter が学習していないタスクの試行の解析率 ≥ 0.70
5. fill（exp068 と同じ）
- 1〜4 を通れば Submit（5 が発火しないときは exp130 と同じく未検証のまま出す = 逸脱として記録）

### 事実ありの計器（commit・記録だけで判定にしない・exp132 の「再検討の条件」）

- **exp068 / exp127 / exp130 の commit と同じキー（seed も同じ）で、思考の上限に当たった本の数**を並べる（exp130 の 22 キーとの共通部分で数える・共通が 22 より少なければ分母を書く）
  - sft126（exp127）8 / 22・sft128（exp130）15 / 22・素（exp068）15 / 22
  - **≤ 10 / 22 相当** → sft132 は本番の経路で sft126 並みに縮む（h1 に写らない利得の候補・SOFT）／ **≥ 14 / 22 相当** → sft128 と同じく縮まない／間は読まない
  - 限定: 1 キー 1 本・22 本程度の数え上げで、帰無の sd を持たない（exp130 の食い違いの検定と同じ形で 8 対 1 のような偏りがあるかだけ添える）

### LB の読み（基準 B = exp068 の 3 本の平均 40.56・exp127 / exp130 と同じ）

- **LB − B ≥ +4（≥ 44.56）** → adapter の経路の 2 本目の採用の点（final の候補を sft126 と sft132 で比べる材料）
- **−4 < LB − B < +4** → 読まない（単発の分解能の下・SOFT）。exp127（44.86）・exp130 との差も ±4 の中なら読まない
- **LB − B ≤ −4（≤ 36.56）** → 害。h1 の −2.5 と同じ向き = 事実ありの写しの増量・最短の選び方・事実を見て書いた本のどれか（分けられない）
- この計器に負けうる経路は写るか: 写る（事実を読まない・崩れた思考・遅さ・起動の失敗は LB の下向きに出る）。写らないもの: 単発で ±4 未満の効き・(a) キーの数 (b) 最短の選択 (c) 事実を見て書いた本 の分離

## commit の結果（2026-10-27・`runs/commit_v1/`・L4×4・variant 0 = MTP 2 ＋ LoRA・同時 21・[analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json`）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. variant 0 で LoRA 付き | variant 0・起動 540 s（exp130 530 s）・launches 1・restarts 0・`lora.sha` 99c0e59b1e1a（`/kaggle/input/datasets/hiranorm/arc2-exp132-sft132-adapter`）・`served_model_name` q27b_base・`images` labels_objects_v1 | 通過 |
| 2. LoRA が効いている | `lora_preflight.json`: **lp_diff +118.7・床 0.0**・生成は素 ≠ adapter・素 = 素 | 通過 |
| 3. smoke・rescue・error | smoke 短い 62593bfd#1・長い d59b0160#0（prefix 43,885）とも ok・本番の rescue 1 本（解析 ✓）・rescue の error 0・short_room 0・`stats.errors` 0 | 通過 |
| 4. 速度・解析率 | running ≥ 16 の生成 tok/s の中央値 **367.5**（server_log の式・同じ式で exp130 354.0・exp127 366.1／metrics の式では 368.3・353.1・364.6・線 290）・MTP の受理率 0.701（exp130 0.675・exp127 0.683）・**未学習のタスクの試行の解析率 14 / 15 = 0.933**（読めない 1 本 3a25b0d8#1 は fill の本で rescue が救った・main だけなら 11 / 11） | 通過 |
| 5. fill | **started 4・done 4・errors 0**（exp130 は発火せず未検証だった） | 通過 |

**事実ありの計器（事前登録・記録だけ）**: exp130 の main の 22 キー（4 本の commit に共通・seed も同じ・1 キー 1 本）で思考の上限に当たった本

| | exp068（素） | exp127（sft126） | exp130（sft128） | **exp134（sft132）** |
|---|---|---|---|---|
| 上限に当たった本 / 22 | 15 | 8 | 15 | **7** |
| 当たり / 22 | 6 | 5 | 4 | **8** |
| 1 試行のトークン（平均） | 57.2k | 49.5k | 55.6k | 52.2k |

- 事前登録の線: **7 ≤ 10 → 「sft126 並みに縮む」の候補**（SOFT）。ただし**上限ちょうど（61,438）で切る二値の数え方に依存する**（即時監査）:

| 閾値 | 素 | sft126 | sft128 | sft132 |
|---|---|---|---|---|
| ≥ 61,438（事前登録） | 15 | 8 | 15 | **7** |
| ≥ 60,000 | 15 | 8 | 15 | 10 |
| ≥ 59,000 | 16 | 8 | 15 | **11**（「間」） |
| 思考トークンの平均 / 中央値 | 56.0k / 61.4k | 48.4k / 51.5k | 54.4k / 61.4k | 51.2k / 57.8k |

  - sft132 には上限から 2.3k 以内で止まった本が 4 本（142ca369 60,191・4c7dc4dd#0 60,568・f560132c 60,530・a47bf94d 59,148）。**うち 2 本は上限の直前で自分から投げ出している**（a47bf94d: "I apologize, but I cannot complete the task due to time. I will output … a reasonable guess."・f560132c: "I will stop here and provide a best-effort answer."・どちらも外れ）。同じ言い回しは exp068 / 127 / 130 の raw に 0 本 = **上限ちょうどの数には「縮んだ」と写るが、機能は上限に当たった本と同じ**。連続量では sft132 は sft126 と sft128 のほぼ中間
  - 食い違い: 二値では sft128 だけが上限 8 対 sft132 だけ 0（両側 p 0.008）だが、**連続の思考トークンの対の符号では sft132 が短い 11 対 長い 4（p 0.12）**・sft126 とは 9 対 8（p 1.0）・素とは 13 対 3（p 0.021）。比較は 3 本で補正なし
- **h1 との関係は言わない**: h1 の sft128 との差（−2.5・p 0.29・上限 23 対 18）も、commit の差（adapter ごとに 1 本・同じ adapter の揺れは未測定）も揺れの範囲。事実ありの写しの量に対しても単調でない（事実ありの本を学んでいない sft126 が 8・学んだ sft128 が 15・さらに学んだ sft132 が 7）。学習の歩数・最短の選び方・事実を見て書いた本も同時に動く → **原因は分からない**（exp130 の即時監査と同じ格下げ）
- **学習したタスクで分けると**（22 キーのうち 10 キーのタスクは 3 つの adapter とも学習・`analysis.json` の split）: **学習していない 12 キー**で上限 / 当たり = 素 10 / 1・sft126 5 / 2・sft128 10 / 1・**sft132 5 / 2**（sft126 と同じ）／学習した 10 キー = 素 5 / 5・sft126 3 / 3・sft128 5 / 3・sft132 2 / 6。当たり 8 の上積みは学習した側（in-sample）。未学習の 12 キーの当たりは 2 対 1 で分解能はほぼ 0
- 限定: 1 キー 1 本・22 本の数え上げ。共通の 22 キーは exp130 が完走した本に限られる（exp130 は長いキー 2 本を見捨てた・exp134 は見捨て 0。その外の 2d0172a1#0・d35bdbdc#2 は exp134 で上限に当たらず当たり = 選択の非対称・向きは同じ）。LB の読みは事前登録のまま（B 40.56 ± 4 の両端だけ）
- → **事前登録どおり Submit**（関門 1〜5 通過）。10-28 09:00 JST（00:00 UTC）の枠の戻りの後・人手

## 即時監査（agent・2026-10-27）

判定: 関門 1〜5 の通過と事前登録どおりの Submit は残る・数字はすべて再計算で一致。「sft126 並みに縮む」は二値の数え方に依存・「h1 と逆向き」は根拠不足 → 格下げ

| 指摘 | 処置 |
|---|---|
| 上限の直前で投げ出す本（2 本・"due to time" / "best-effort"）を二値の計器は「縮んだ」と数える・≥ 59k なら 11 で「間」 | 受け入れ → 閾値の感度と連続量の表・投げ出しの具体例を本文に。タイトル・handoff・results を「候補（SOFT・閾値依存）」に |
| 「h1 と逆向き」「h1 の死角が逆の向きで」は帰属が証拠を超える（両方の差が揺れの範囲・量に単調でない） | 受け入れ → 削って「原因は分からない」（exp130 の監査と同じ） |
| 符号検定 p 0.008 は二値化に依存（連続では 11 対 4・p 0.12） | 受け入れ → 併記 |
| tok/s の比較で式が混ざる（364.6 は metrics の式） | 受け入れ → 2 つの式で並べた |
| 学習 / 未学習の分割が analysis.json に無い | 受け入れ → analyze_commit.py に足した（思考トークン・閾値の感度・連続の符号も） |
| analyze_commit.py の fill の除外が効いていない（rows キーが無い） | 保留 → 基準の run に fill がある比較に使う前に直す（今回は exp130 の fill 0 本で影響なし） |
| 「commit の序盤（長いキーは途中）」は誤り（exp134 は見捨て 0・見捨てたのは exp130） | 受け入れ → 選択の非対称として書き直した |
