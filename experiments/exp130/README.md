# exp130 — exp127 の adapter を sft128（exp128・事実なし ＋ 事実ありの 543 本）に差し替えて提出する（L4×4・commit → Submit）【10-26 生成（`build_lora.py` = exp127 の生成器を読む）・CPU テスト all ok・事前登録 → dataset `hiranorm/arc2-exp128-sft128-adapter`（private）を 10-26 に作成（ユーザー「作って良い」）→ exp127 の LB 44.86（> 36.56 = 出す条件）→ **10-26 23:2x UTC push（version 1・ユーザー「push してよい」）** → **commit v1: 関門 1〜4 通過・関門 5（fill）は発火せず未検証**（main の本が長く、席が空いたのが見捨ての直前）・**sft128 は本番の経路で思考の上限に当たる数が素と同じ 15 / 22（sft126 の exp127 は 8 / 22）** → 関門 5 未検証のまま Submit（事前登録からの逸脱・ユーザーの判断「exp130 を Submit」）→ **10-27 01:13 UTC Submit（57684535）→ 10-28 LB 44.44（B 40.56 に +3.88 = 事前登録の「読まない」・exp127 44.86 と −0.42）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp128](../exp128/README.md)（sft128・sha 74b8d4d38b31・h1 で 22.00 = 素 +3.75・sft126 +1.42 = 事前登録の分岐で「adapter の経路で出すなら sft128」）・[exp127](../exp127/README.md)（同じ経路で sft126 を載せた提出・commit の関門 1〜5 通過・LB は採点待ち）・[exp068](../exp068/README.md)（土台・3 本の平均 40.56）
> 方向: exp128 の事前登録の分岐（sft126 に ±2 の中 → 提出は sft128）。出すかどうかは exp127 の LB を見て決める（下の事前登録）
> 既存記録の grep（`grep -rln "exp130\|sft128 を載せ\|sft128 の提出" wiki/ experiments/*/README.md <memory>/`）: handoff と exp128 の README の予定の行だけ = 新しい kernel

## 目的と仮説

- exp127 と 1 因子（adapter）だけ違う提出。sft128 は提出のプロンプト（事実あり・labels_objects_v1）の写しを学んでいる → exp127 の「事実を見ずに書いた本で、事実ありのプロンプトに載せる」ずれが小さくなる見込み
- 負けうる経路: 事実を見ずに書いた本を事実ありのプロンプトに付けて学んだ = 「事実のブロックを読まずに解く」を教えた（exp058 の事実の効きを消す）→ h1（事実なし）には写らず、この LB にだけ写る

## 設計

- 生成器 [build_lora.py](build_lora.py): exp127 の `build_lora.py` を読み、NAME / SLUG（`arc-agi2-exp130-lora-sft128-l4`）・dataset（`hiranorm/arc2-exp128-sft128-adapter`）・LORA_SHA（74b8d4d38b31）・INTRO・LoRA の節のコメント 1 行だけを替える。rank 16・`--max-loras 1`・素は `q27b_base`・adapter を `q27b`・commit だけ `_lora_preflight` は exp127 と同じ
- adapter: `experiments/exp128/runs/colab/sft128_mix_v1/adapter_vllm/`（`adapter_config.json`・`adapter_model.safetensors`・`rft_meta.json`・complete・136 歩）
- CPU テスト [test_exp130.py](test_exp130.py)（exp127 のテストを写して adapter と slug だけ替え、2 つ足した）: **all ok**（提出した exp068 との差は 4 セル・**exp127 の notebook との差は INTRO と main の LoRA の節（sha とコメント）だけ**・偽の /kaggle/input で sha の照合・4 variant すべてに LoRA の引数・adapter が無い / 2 つ / sha 違いで止まる・偽の vLLM で preflight・rerun では preflight を起こさない・metadata は exp068 と同じで dataset だけ足す）
- 実施前レビュー: 対象外（レビュー済みの exp127 の生成器の設定値 = adapter の sha と名前だけの変更・`.claude/rules/review-and-audit.md`）

## 事前登録（2026-10-26・push の前）

### 出すかどうか（exp127 の LB を見て）

- exp127 の LB が **> 36.56**（B − 4 より上 = 害と読まない）→ exp130 を push → commit → 関門を通れば Submit（次の空いた枠・早くて 10-27）
- exp127 の LB が **≤ 36.56**（害）→ 原因を exp127 の commit の記録で分ける（**規則は exp127 が返る前に決める**・即時監査）:
  - 経路の側（tok/s < 0.9 × exp068 の commit の 358.6・MTP の受理率 < 0.62・解析率が exp068 の commit より 0.1 以上下・LoRA の起動の失敗や再起動）のどれかに当たる → exp130 も同じ経路なので**出さない**
  - どれにも当たらない（経路は exp068 並み）→ 害は adapter の中身の側（事実を見ないプロンプトだけで学んだ・蒸留で崩れた）。sft128 は事実ありのプロンプトを学んだ版 = その原因を 1 因子で切る 1 本 → **exp130 を出す**（読み: B − 4 より上なら「事実のプロンプトのずれ」が候補・下なら蒸留そのものが本番の経路で害の公算）
- exp127 の LB が返る前に枠が空いても、出すのは exp127 を見てから（同じ経路の 2 本目を、1 本目を読まずに積まない）

### commit の関門（exp127 の 1〜5 と同じ・sha だけ 74b8d4d38b31）

1. variant 0（MTP 2・同時 21）で LoRA 付きで上がる・`lora.sha` = 74b8d4d38b31・`cfg.served_model_name` = q27b_base・`cfg.direct.images` = labels_objects_v1
2. LoRA が効いている: |lp_diff| ≥ max(10, 5 × |lp_floor|)、または生成が素と adapter で違い素と素で同じ
3. smoke・rescue・本番の要求で error 0・`short_room` 0
4. running ≥ 16 の生成 tok/s の中央値 ≥ 290・adapter が学習していないタスクの試行の解析率 ≥ 0.70
5. fill（exp068 と同じ）

記録（関門にしない）: exp127 の commit と同じキーで並べる（1 試行のトークン・思考の上限に当たった率・MTP の受理率・tok/s・in-sample 36 / 未学習 52 のタスクに分けた当たり）

### LB の読み（基準 B = exp068 の 3 本の平均 40.56）

- **LB − B ≥ +4（≥ 44.56）** → adapter の経路を final の候補に（sft128 か、次の学習の adapter で伸ばす）
- **−4 < LB − B < +4** → 読まない（単発の分解能の下・SOFT）。exp127 との差も ±4 の中なら読まない
- **LB − B ≤ −4（≤ 36.56）** → 害。exp127 が害でなかったなら、差は adapter（事実ありの写し・量 2 倍）の側 → 「事実のブロックを読まない」害の候補
- この計器に負けうる経路は写るか: 写る（事実を読まない・遅さ・起動の失敗は LB の下向きに出る）。写らないもの: 単発で ±4 未満の効き・(a) 量 2 倍と (b) 事実ありの写しの分離

## commit の結果（2026-10-27・`runs/commit_v1/`・L4×4・variant 0 = MTP 2 ＋ LoRA・同時 21・壁時計 ~1.5h）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1. variant 0 で LoRA 付き・再起動 0・log | variant 0・起動 530 s（exp127 550 s）・launches 1・restarts 0・`lora.sha` 74b8d4d38b31（`/kaggle/input/datasets/hiranorm/arc2-exp128-sft128-adapter`）・`cfg.served_model_name` q27b_base・`--lora-modules q27b=…` | 通過 |
| 2. LoRA が効いている | `lora_preflight.json`（00576224・先頭 256 / 1,342）: lp の和 素 −976.06 → adapter −892.29 → 素 −976.06 = **lp_diff +83.8・床 0.0**・metrics の `lora_info` に `running_lora_adapters="q27b"`。温度 0 の生成は素 ≠ adapter（" formatting" 対 " nested"）まで取れ、2 回目の素だけ TimeoutError（1,800 s・main の要求で詰まっていた）。main の思考は exp068 と 8〜22 文字目で分かれ、exp127 とは 29〜102 文字まで同じ学習した書き出し（"We need solve ARC-like. …"）= adapter は main に効いている | 通過 |
| 3. smoke・rescue・error | smoke 短い 88e364bc#0・長い f931b4a8#0 とも ok・本番の rescue 1 本（13e47133#0・stop・解析 ✓）・rescue の error 0・short_room 0・`stats.errors` 0・vLLM のログのエラー行は既知の wrapt の sitecustomize ×7 だけ・400 / context length なし | 通過 |
| 4. 速度・解析率 | running ≥ 16 の生成 tok/s の中央値 **354.0**（`server_log` の式・exp127 の EN と同じ式〈区間の開始で running ≥ 16〉では 353.1 対 exp127 364.6・線 290）・**試行の解析率 untrained 11 / 12 = 0.917**（13e47133#0 は 1 回目で解析できず rescue で救われた・rescue 後は 12 / 12） | 通過 |
| 5. fill | **発火せず**（started 0・skipped 0）: 新規停止の通過 0.953h の後に席は空いた（5 本が kernel 時刻 ~1.15〜1.31h に終わる）が、cap =（見捨て − 300 s − 今）× 1 本の速さ（下側 25%）が最小の cap 16,384 に届かず、仕様どおり何も数えずに返った（main の本が長く、終わるのが遅い）。fill のコードは exp127（8 / 8 本が終わった）と同じ（notebook の差は cell 0・13 だけ） | **未検証** |

記録（関門にしない・1 本の commit・1 キー 1 本）:

| | exp068 commit v1 | exp127 commit v1（sft126） | exp130 commit v1（sft128） |
|---|---|---|---|
| main のキー | 23 | 24 | 22 |
| 思考の上限に当たった（main） | 15 / 23 | 8 / 24 | **15 / 22** |
| 1 試行のトークン（main） | 55,883 | 50,010 | **55,765** |
| 当たり（main） | 7 | 6 | 4 |
| 同じ 22 キー: 上限 / トークン / 当たり | 15 / 1,259,945 / 6 | 8 / 1,090,051 / 5 | **15 / 1,226,837 / 4** |
| fill | 2 / 2 | 8 / 8 | 0（発火せず） |
| MTP の受理率 | 0.668 | 0.683 | 0.675 |
| preempt・KV の容量 | 68・1,194,372 | 1・1,097,313 | 59・1,097,313 |

- **sft128 は本番の経路（事実あり・FP8 TP4・MTP 2・commit のキー）で、素と同じだけ思考の上限に当たった**: 同じ 22 キー（seed も同じ）で上限に当たる本は exp068 15・exp130 15・exp127 8。exp127 と exp130 の食い違いは「exp127 だけ上限に当たらない」8（28a6681f#0・4c416de3#0・4c7dc4dd#0・62593bfd#1・88bcf3b4#0・88bcf3b4#1・d59b0160#0・faa9f03d#0・うち 6 は未学習のタスク）対「exp130 だけ当たらない」1（a47bf94d#0）= 両側の正確二項 p 0.039。exp068 と exp130 の食い違いは 1 対 1 = 上限に当たるかはキーでほぼ決まり、run の揺れは小さい（SOFT: 各側 1 本の commit・exp127 の run が外れ値かは同じ adapter の再現で切っていない）
- **原因は分からない**（即時監査で格下げ）: h1（事実なし）での sft128 と sft126 の縮みの順位は 2 本の揺れの中（上限 sft126 0.239 / 0.196・sft128 0.217 / 0.174）で、「プロンプトで逆転」は言えない。sft126 と sft128 の差は (a) 量 2 倍 (b) 事実ありの写し (c) 136 歩対 69 歩の和で、h1 と commit の違いもプロンプトだけでない（タスク・TP・FP8・MTP・同時実行）。(b) は「DeepSeek の短い本を事実ありで学んだ」ので素直には「もっと縮む」を予測し、観測と向きが逆
- **含意**: これが本物なら、**h1（事実なし）は事実ありの本番での振る舞いを予測できなかった**。exp132 の選び方（h1 で sft128 と比べる）は同じ死角を持つ → exp132 は h1 と並べて事実ありの計器（commit の同じキー・または h1 を事実ありで）を見る
- 当たりは 4 / 22（exp127 5・exp068 6）= 1 キー 1 本の揺れの範囲で読まない
- 予想（LB の前に書く・即時監査で直した）: exp127 の +4.30 が縮み由来とは示されていない（exp127 の commit で縮みは当たりに移らず 7 → 5・exp126 で「12h の本数の経路」は取り下げ済み）。**B ± 4 の中に入っても「縮みの仮説を支持した」とは読まない**（事前登録の「読まない」帯）・exp127 との差は単発同士の SD ~3.8 で読めない。読めるのは事前登録の両端（≥ 44.56・≤ 36.56）だけ
- 事前登録からの逸脱: 「関門を通れば Submit」に対し、関門 5 を未検証のまま Submit（根拠: fill のコードは exp127 と同一で、exp127 で 8 / 8 通った）
- 事前登録の記録（in-sample / 未学習に分けた当たり）: 共通 22 キーで trained 10 キー = exp068 5・exp127 3・exp130 3／untrained 12 キー = 1・2・1（揺れの範囲）

## 即時監査（agent・2026-10-27・commit v1）

判定: 関門 1〜4・表の数字・「同じ 22 キーで上限 15 対 8（食い違い 8 対 1・p 0.039）」は再現。格下げ 3 点

| 指摘 | 処置 |
|---|---|
| 「縮みがプロンプトで逆転」は h1 側の順位が 2 本の揺れの中・機序（事実ありの写し）は観測と向きが逆 | 受け入れ → 「原因は分からない」に直した・見出しと results の主語を sft128 に限った |
| LB の予想が事前登録の「読まない」帯を確かめの材料に使う形 | 受け入れ → 「B ± 4 に入っても支持とは読まない」と書いた |
| 関門 5 を未検証のまま Submit = 事前登録からの逸脱 | 受け入れ → 本文に明記 |
| 関門 4 の解析率は試行の段で 11 / 12（12 / 12 は rescue 後）・tok/s は式が混ざる（同じ式で 353.1 対 364.6） | 受け入れ → 直した（線は越える） |
| fill が発火しなかった理由は「席が空かない」ではなく「cap が 16,384 に届かない」 | 受け入れ → 直した |
| preflight の生成は素 ≠ adapter まで取れていた・main の思考は exp127 と同じ書き出し | 受け入れ → 関門 2 に書いた |
| in-sample / 未学習に分けた当たりが未報告 | 受け入れ → 追記 |
| 含意: h1 は事実ありの本番の振る舞いを予測できなかった公算 → exp132 も同じ死角 | 受け入れ → exp132 の README に書く・追試（同じ commit のキーで sft126 / sft128 を事実ありで並べる・h1 を事実ありで）は ideas の 10-26 の項に足す |

## LB（10-28）

- 57684535: **44.44**（基準 B = exp068 の 3 本の平均 40.56 に +3.88）→ 事前登録の −4 < LB − B < +4 = **読まない（SOFT・単発）**。exp127（sft126・44.86）との差 −0.42 も ±4 の中
- [解釈] adapter の経路の 2 本（sft126 / sft128）は揃って B の +4 付近 = 経路の水準 ~44.6。2 本の adapter は別物なので、同じ経路の再現（揺れの測定）ではない。sft128 の「上限に当たる数が素と同じ（15 / 22）」は LB では見えない
