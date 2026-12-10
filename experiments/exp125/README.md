# exp125 — dots3-note-prev（OpenRouter の無料枠・AtlasCloud の fp8）の教師の関門: h1 の 33 タスク × 2 本【10-24 設計・疎通・事前登録 → 投入 → 10-25 完了: **raw 平均 26.75（27B 18.25・DeepSeek の 31 タスクで 25.25 対 24.67）= raw では GO**・ただし**学習に載る長さ（≤ 60k）に絞ると 16.75 で 27B 18.25 を下回り、DeepSeek（23.67）に −7.4（CI の上限 −3.2）= 「池は dots で作る」は格下げ（即時監査）**・費用 0・6.2h】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp124](../exp124/README.md)（DeepSeek-V4.1-Flash-1017 = GO・h1 の 31 タスクで raw 24.67）・[exp123](../exp123/README.md)（MiMo = NO・同じ harness）・調べ: [deepseek-v41-flash-1017-2026-10](../../wiki/research/external/deepseek-v41-flash-1017-2026-10.md) の dots の節
> 方向: ユーザー（10-24）「dots 3 note preview の 76.8% とかも記録としてはある」→「不安定でも無料ならコスト的にはありがたい。あと 5 ドルぐらいしかもうなくなっちゃった」→「dots の h1 の事前登録と投入に進んでよい。生徒を 27B にしよう」
> 既存記録の grep（`grep -rln -i "dots3\|dots-3\|dots 3" wiki/ experiments/*/README.md <memory>/`）: 調べのページと exp124 の EN だけ = 初めて

## 目的

DeepSeek（有料・$0.045 / 要求）の代わりに、**無料の dots3-note-prev で 27B の蒸留の池を作れるか**。leaderboard の ARC-AGI-2 は 76.8%（ユーザー・effort は不明）・重みは Apache-2.0（LICENSE あり・280B / 16B active）

## 設計

- harness: exp123 の `run_mimo.py`（`--model dots-studio/dots-3-note-preview:free --provider AtlasCloud --quant fp8 --runs_dir experiments/exp125/runs/api`）。失敗の要求も requests.jsonl に残す版（exp124 の即時監査）
- 要求: max_tokens 262,144・temperature 1.0・top_p 0.95・`reasoning.effort` high（leaderboard の effort は不明）・seed と top_k は provider が受けない（OpenRouter が落とす）・やり直し 2・**同時 4**（無料枠の回数の制限）・429 は待って投げ直す（4 回）→ 続けば止まる（再開できる）
- 疎通（10-24・training の 2 タスク）: 833966f4 = 586 トークン・aa62e3f4 = 50.6k トークン・498 秒（~100 tok/s）・どちらも当たり・費用 0・思考は reasoning に全文
- run: `strat65h1_dots3np_direct_k12_v1`（h1 の 33 タスク・46 test input × k1 / k2）・費用 0（cost.json で確かめる）・時間の見込み ~2.5〜4h（同時 4 × ~100 tok/s）

## 事前登録（2026-10-24・回す前）

- **主（教師）**: 2 本の raw の平均を 27B の 18.25 と比べる（exp123 / exp124 と同じ線: ≥ 21.5 で GO・≤ 18.25 で NO・間は相談）
- **主（DeepSeek の代わりになるか）**: 同じタスクの上で DeepSeek の raw 平均（31 タスクで 24.67）と比べる
  - **dots ≥ 21.5 かつ DeepSeek − 3 以上**（31 タスクで ≥ 21.67）→ 池は dots の無料枠で作る（DeepSeek は dots が外すタスクの補いに・残高の範囲で）
  - それ以外 → 池は DeepSeek（残高の追加が要る・eval − h1 × 1 本 ~$6）
- **副（dump）**: 27B / Spark が外して dots が当てるタスク・天井の層（h1miss7）・当たった本の長さ（≤ 60k の数）・finish = length の率・429 と失敗の要求の数・壁時計
- **写らない**: 生徒が学べるか・hidden・dots の学習データへの public eval の混入・無料枠の provider の量子化（fp8 と表示）

## 結果（h1・`runs/api/strat65h1_dots3np_direct_k12_v1/`・10-25）

- **33 / 33 タスク完了**・102 要求（全部 AtlasCloud・model は全部 `dots-studio/dots-3-note-preview:free`）・**費用 $0.0**・失敗の要求 2（どちらも ConnectionReset・投げ直して通った）・429 は 0・壁時計 373 分（同時 4）

| | dots（k1 / k2） | DeepSeek（exp124） | 27B | Spark（4 本） |
|---|---|---|---|---|
| raw（33 タスク） | **26.5 / 27.0 → 平均 26.75** | （31 タスクだけ） | 17.0 / 19.5 → 18.25 | 14.25 |
| raw（DeepSeek の 31 タスク） | 25.0 / 25.5 → **25.25** | 25.67 / 23.67 → 24.67 | 18.25 | 14.0 |
| top-2（test input 単位）・oracle（当たりのあるタスクの数）（33） | 28.5・29 | — | — | — |
| 解析の率・finish = length | 0.957・0.033（3 / 92） | 1.0・0.0 | — | — |

- タスクの 2×2: **27B 対 dots = 両方 22・27B だけ 2・dots だけ 7**（2c181942・332f06d7・3a25b0d8・62593bfd・97d7923e・a32d8b75・e376de54）・両方外れ 2／DeepSeek 対 dots（31）= 両方 26・DeepSeek だけ 2・dots だけ 1（53fb4810）・両方外れ 2
- **天井の層（h1miss7）: 5 / 7**（2c181942・332f06d7・3a25b0d8・97d7923e・a32d8b75・外れ 13e47133・800d221b）
- **当たった本の長さ**（73 試行・最後の試行の completion・dots の tokenizer）: **中央値 51.1k**・**≤ 60k は 45（62%）**・最大 222k。1 試行のトークン p50 61k・p90 198k・最大 524k（やり直し込み）。やり直し 10 試行。DeepSeek（中央値 26k・≤ 60k が 62 / 65）より**長い**

## 判定（事前登録どおり）

- **主（教師）: 26.75 ≥ 21.5 → GO**
- **主（DeepSeek の代わり）: 31 タスクで 25.25 ≥ 21.67（DeepSeek − 3）→ 事前登録の文面では「池は dots の無料枠で作る」**（raw の差 +0.58・CI [−2.25, +3.75]）
- **即時監査で格下げ: 池を作る運用点（当たりの本の長さ ≤ 60k）で読むと逆**。当たりの試行の最後の completion ≤ L だけを数えた raw の平均（33 タスク）: L = 60k → **16.75**・61,440 → 17.25・75k → 21.5・100k → 24.75・無制限 → 26.75。31 タスクの上で DeepSeek は 61,440 で 23.67（exp124 が GO の下限にした値）・dots60 − DS60 = **−7.42（CI [−11.8, −3.2]・P(差 < −3) ≈ 98%）**・dots60 − 27B = −1.5（CI [−6.0, +3.0]）。≤ 60k の当たりの本を持つタスク: **dots 21 対 DeepSeek 28（31 タスク中）**。天井の層を ≤ 60k の本で割るのは **dots 2 / 7 対 DeepSeek 4**・27B が外して当てるタスクは ≤ 60k で dots 4 対 DS 5
- 予算の交絡: dots / DS は max_tokens 262k・予算なし・27B は 65k・思考 61,440 で切る。exp124 は即時監査で予算を揃えた下限（≤ 61,440）を GO の根拠にした = exp125 も同じ物差しで読むべきだった（読まずに「同じ線」と書いた）
- **読み（SOFT）: 学習に載る本の教師としては DeepSeek が上**。dots は無料なので、本数を増やして ≤ 60k の当たりを拾う道は残る（未測定）。適用範囲「dots3-note-prev・無料枠 AtlasCloud fp8・effort high・262k・h1 × 2 本・長さは dots の tokenizer」
- 注意: 本が長い（≤ 60k が 62%・中央値 51k）。27B 自身の当たりの本の中央値は ~31k = dots の本は 27B より長く、学ぶと 27B の思考を伸ばす向きに働きうる（DeepSeek の本は 26k で 27B より短い）
- 次: eval − h1（87 タスク・126 test input）× 1 本を dots で走らせ中（`evalnoh1_dots3np_direct_k1_v1`・同時 8・費用 0・**同時 8 の 429 と 1 日の上限は未測定**）= 無料なので続けて、≤ 60k の本だけを池に足す。**主の教師は DeepSeek に戻す**（残高の追加が要る: eval − h1 × 1 本 ~$6）

## 即時監査（agent・2026-10-25）

判定: 数字は全部再現（再採点の不一致 0）・raw の GO は頑健（対 27B +8.5・CI [+4.0, +13.25]）・**重大 3 = 物差しが exp124 と揃っていない・判定が長さの上限で反転する・天井の層 5 / 7 は予算 4 倍の産物を含む**

| 指摘 | 処置 |
|---|---|
| exp124 が GO の下限にした「予算を揃えた ≤ 61,440」を dots に当てていない（当てると 17.25 = NO 側） | 受け入れ → 判定に併記・「池は dots で作る」を格下げ・主の教師は DeepSeek に戻す |
| 判定が長さの上限で反転（60k 16.75・75k 21.5・無制限 26.75）・長さは dots の tokenizer | 受け入れ → 本文に表・池を作るときに 27B の tokenizer で数え直す |
| 天井の層 5 / 7・dots だけ 7 は > 60k の本を含む（≤ 60k では 2 / 7・4） | 受け入れ → 本文に |
| やり直し 10 試行のうち 4 はやり直し側で当たり（DS は 0）= dots の raw に追加サンプルが少し入る | 記録（31 タスクで最大 ~2〜3 試行分・結論は変わらない） |
| top-2 と oracle の単位が混ざる | 受け入れ → 表記を直した |
| 同時 8 の 429・1 日の上限は未測定 | 受け入れ → 本文に（走行中の run で見る） |
| 保留（ideas へ）: h1 に k3〜k4 を足すか effort medium で、≤ 60k の当たりを持つタスクが 28 に届くか（無料・~6h） | 保留 |
| 確かめられなかった: 27B の tokenizer での長さ・fp8 / effort の効き・混入・27B の対照の direct.py の版 | 未検証のまま |

## eval − h1 の池（`runs/api/evalnoh1_dots3np_direct_k1_v1/`・10-25・同時 8・無料）

- 87 / 87 タスク完了・141 要求・失敗 2（IncompleteRead・choice error・投げ直して通った）・429 は 0（同時 8 でも）・$0・405 分
- **raw 61.0 / 87**（1 本・Spark の k0 は 19.33）・oracle 70・解析 0.944・length 0.056
- 当たった本（stop・やり直しなし）84 本: **completion の中央値 86.3k**・**≤ 52k（27B で描き直して ≤ 61,440 に収まる目安）は 19 本** = 学習に載る本は当たりの ~2 割（h1 の ≤ 60k 62% よりさらに少ない = eval − h1 の重いタスクほど長い）
- 読み: h1 の即時監査（学習に載る本の教師としては DeepSeek が上）と同じ向き。19 本は 27B の tokenizer で数え直してから池の補いに使う（DeepSeek が外す / 長すぎるキーだけ）
