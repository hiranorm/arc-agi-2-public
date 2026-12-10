# exp124 — DeepSeek-V4.1-Flash-1017（OpenRouter・Parasail の fp8）の教師の関門: h1 の 33 タスク × 2 本（effort max）【10-24 設計・疎通・事前登録 → 投入 → **31 / 33 タスク（残高の保護で STOP）: raw 平均 24.67（27B 18.25・同じ 31 タスクでも 18.25）= GO**・天井の層 6 タスク中 4 を当てる・当たった本の中央値 26k トークン（65 本中 62 が ≤ 60k）・$4.09】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp123](../exp123/README.md)（MiMo の同じ形の関門 = NO・同じ harness `experiments/exp123/run_mimo.py`）・[exp053](../exp053/README.md)（27B の h1 の k1 / k2）・[exp106](../exp106/README.md)（Spark の h1）・調べ: [deepseek-v41-flash-1017-2026-10](../../wiki/research/external/deepseek-v41-flash-1017-2026-10.md)
> 方向: ユーザー（10-24）「それか DeepSeek V4.1 Flash 1017 を試すかやな」→「MAX effort で 78.1% と ARC-AGI-2 公式ホームページのリーダーボードにあった。dots 3 note preview の 76.8% とかも記録としてはある」
> 既存記録の grep（`grep -rln -i "deepseek" wiki/ experiments/*/README.md <memory>/`）: landscape（V4 Flash 0731 61.4%・V4 Flash の program synthesis 0/12）・調べのページ = V4.1 Flash を ARC で測るのは初めて

## 目的

exp123（MiMo）と同じ: 蒸留の教師として、**27B / Spark が外す h1 のタスクを、学習に載る長さ（≤ ~75k）の正解の本で解けるか**。公式の leaderboard は V4.1 Flash 1017 の effort max で ARC-AGI-2 78.1%（ユーザー確認・semi-private・彼らの harness）

## 設計

- harness: exp123 の `run_mimo.py`（runner / direct をそのまま・OpenRouter）に `--model / --provider / --quant / --arm` を足しただけ（既定は MiMo と同じ）。要求: `deepseek/deepseek-v4.1-flash-1017`・provider **Parasail の fp8 に固定**（fallback なし・第三者の host = 重みの MIT の範囲・自社 API の規約は読んでいない）・**max_tokens 262,144**（model card の推奨 ≥ 256K）・temperature 1.0・top_p 0.95（card の推奨は 1.0・対照と揃える）・**`reasoning.effort` max**（OpenRouter が受けた・疎通で確認）・seed あり・やり直し 2
- 疎通（10-24・training の 2 タスク・h1 / eval は見ていない）: 833966f4 = 232〜281 トークン・aa62e3f4（MiMo は 4.4 万）= high 7.8k / xhigh 10.1k / **max 12.3k**・全部当たり・~320〜350 tok/s・思考は reasoning に全文・本文は答えだけ
- run: `strat65h1_dsv41f_direct_max_k12_v1`（h1 の 33 タスク・46 test input × 2 本 k1 / k2）・上限 $15・同時 12
- 対照（既存）: 27B 18.25（k1 17.0 / k2 19.5）・Flash-Next 19.5・Spark 14.25（4 本）・MiMo 10.33（exp123）

## 事前登録（2026-10-24・回す前）

**主（h1）**: 2 本の raw の平均を 27B の 18.25 と比べる（差 3 タスク未満は読まない・線は exp118 / exp123 と同じ）
- **≥ 21.5** → GO: 27B を超える教師 → eval − h1 と training の帯で正解の本の池を作る（生徒は 27B と Spark の両方を候補に・どちらを先にするかは池の数と長さで相談）
- **≤ 18.25** → 27B より強くはない → 費用で 27B と比べる（相談）
- 間 → 2×2 で読む（相談）

**副（判定にしない・全部 dump）**:
- **天井の層**: 27B ∪ Spark が外す 7 タスク（h1miss7_v1）で何タスク当てるか・その本の長さ
- 「27B が外して DeepSeek が当てる」「Spark が外して DeepSeek が当てる」タスク / test input の数
- **当たった本の長さ**（completion）: ≤ ~60k（プロンプト込みで Spark の器 81,920 に載る）の数・中央値
- finish = length の率・解析の率・費用・provider が全部 Parasail か・応答の model 名

**この計器に負けうる経路は写るか**: 写る（当たりが低い・長すぎる・答えない・provider の差し替え）。**写らない**: 生徒が学べるか・hidden・**DeepSeek の学習データへの public eval の混入**（強さが上振れしうる。教師の池は採点で選ぶので作れる）・effort max が OpenRouter で本当に max に渡っているか（疎通で長さは high < xhigh < max と並んだ）

## 結果（h1・`runs/api/strat65h1_dsv41f_direct_max_k12_v1/`・10-24）

- **31 / 33 タスク**（62593bfd・a32d8b75 は未保存）: ユーザーの OpenRouter の残高が ~$5 になったので、$3.6 で STOP を置いた（見張りのスクリプト）。走っていた要求の分を足して **$4.09**（requests.jsonl の課金の和・投げ直した失敗の要求が課金されたかはログに無い）・90 要求（全部 Parasail・model は全部 `deepseek/deepseek-v4.1-flash-1017`・うち 6 は未保存の 2 タスクで完了していた要求 = 課金されて出力は捨てた）・投げ直し 11（失敗の要求は記録していない）・壁時計 37.2 分（最後の保存は 27.7 分・STOP の後に走っていた要求を ~10 分待った）
- 未保存の 2 タスクは **27B の 2 本も 0 点**（27B の raw は 31 タスクでも 33 タスクでも 17.0 / 19.5）→ 比較は 31 タスクの上で同じ数・DeepSeek の 33 タスクの raw はこれ以上（足すだけ）

| 31 タスク | DeepSeek（k1 / k2） | 27B（k1 / k2） | Spark（4 本の平均） | MiMo（k1 / k2） |
|---|---|---|---|---|
| raw（1 本） | **25.67 / 23.67 → 平均 24.67** | 17.0 / 19.5 → 18.25 | 14.0 | 11.0 / 9.67 |
| top-2（2 本）・oracle | 27.17・28 | — | — | 13.5・15 |
| 解析の率・finish = length | **1.0・0.0**（84 試行が全部 stop・やり直し 0） | — | — | 0.457・0.543 |

- タスクの 2×2（どれか 1 本で当たり）: **27B 対 DeepSeek = 両方 23・27B だけ 1（53fb4810）・DeepSeek だけ 5**（2c181942・332f06d7・3a25b0d8・97d7923e・e376de54）・両方外れ 2（13e47133・800d221b）。27B ∪ Spark に対して DeepSeek だけ 4。test input 単位: 27B が外して DeepSeek が当てる 8・**Spark が外して DeepSeek が当てる 7 タスク / 8 test input**（2c181942・332f06d7・3a25b0d8・97d7923e・a6f40cea・db0c5428・dbff022c）
- **天井の層（27B ∪ Spark が外す 7 タスク）**: 測った 6 タスクのうち **4 を当てる**（2c181942・332f06d7・3a25b0d8・97d7923e）・外れ 13e47133・800d221b・未保存 a32d8b75（4 / 7 は下限）。ただし 3a25b0d8#0 の当たりの本は 61.7k・88.7k で、**≤ 60k の本だけで数えると 3.5 / 6**。MiMo は 131k でも 1（その本は 130k）
- **当たった本の長さ**（65 試行・最後の試行の completion・**DeepSeek の tokenizer で数えた値**）: 6.3k〜88.7k・**中央値 26.1k**・**≤ 60k が 62 本**（> 60k は 61.7k・63.0k・88.7k）・プロンプト込みで 81,920 以下は 64 / 65。生徒（Qwen 系）の tokenizer と chat template での長さは未測定（池を作るときに描き直して数える）。**楽観側に偏りうる**: 未保存の 2 タスク（遅い・長い公算）と、投げ直した 11 回の失敗の要求（長い生成ほど落ちやすいなら）が統計から抜けている
- 1 試行（test input × 本）のトークンの中央値 27.3k・p90 63.0k・最大 129k。費用は 1 要求 ~$0.045

## 判定（事前登録どおり）

- **主: 平均 24.67 ≥ 21.5 → GO（27B を超える教師）**。差 +6.4 タスク（タスク単位の対の bootstrap で 95% CI [+1.9, +11.3]・差 < 3 の確率 ~7%・勝ち 13 / 負け 4 タスク）・未保存の 2 タスクは足すだけなので raw の判定は変わらない
- **予算の交絡（即時監査）**: 27B は max_tokens 65,536・思考 61,440 で切る（think_cut 30%）・DeepSeek は 262,144・予算なし = 同じ予算の比較ではない。DeepSeek の当たりを completion ≤ 61,440 に限って数えても **k1 25.17 / k2 22.17 → 平均 23.67 ≥ 21.5**（予算を揃えた下限の近似）→ GO は残る。「予算が 4 倍の 27B を超える」までは言えない。MiMo との比較（65k・high 対 262k・max）も別の運用点
- 傍証（弱い）: 1 本の正解率 24.67 / 31 = 79.6% は公式の semi-private 78.1% と近い（public eval の混入で大きく上振れていれば離れる見込み・h1 と semi-private の難度は比べていない）
- 天井: 27B が外して DeepSeek が当てるタスクが h1 で 5（15%）・Spark の天井の層で 4 / 6 → 教師の本で生徒の外すタスクに届く。本は短い（中央値 26k）= MiMo の弱点（長すぎる）が無い
- **注意（写らないもの）**: DeepSeek の学習データへの public eval の混入（強さの上振れ・池は採点で選ぶので作れる）・hidden で生徒が伸びるか・effort max が本当に max に渡ったか（長さは high < xhigh < max）
- 次: **生徒は 27B（ユーザー 10-24「生徒を 27B にしよう。今の最高スコア出してるし」・見送った案は ideas）**・池は eval − h1 の 87 タスク（126 test input）と training の帯・費用の見込みは eval − h1 × 1 本 ~$6（training は h1 の単価からの外挿・池づくりの最初の 10〜20 タスクで単価を測ってから上限を決める）・dots3-note-prev の無料枠で代わりになるかを exp125 で

## 即時監査（agent・2026-10-24）

判定: GO は再現（再採点の不一致 0・予算を揃えた反実仮想でも 23.67）・致命的 0・重大 4（予算の交絡・長さと費用の統計の偏り・「載る」は DeepSeek の tokenizer・「分解能の 2 倍」は精度の過大表示）

| 指摘 | 処置 |
|---|---|
| 予算が 4 倍・強制なし = 同じ予算の比較ではない | 受け入れ → ≤ 61,440 に限った 23.67 を併記・言える範囲を限定 |
| 「差 +6.4 は分解能の 2 倍」は過大（CI [+1.9, +11.3]） | 受け入れ → CI に書き換えた |
| 長さ・費用の統計は未保存の 2 タスクと失敗の要求を落とす = 楽観側 | 受け入れ → 本文に・harness に失敗の要求の記録を足す（exp125 から） |
| 「載る」は DeepSeek の tokenizer で数えた値・天井の層で ≤ 60k の本は 3.5 / 6 | 受け入れ → 本文に・池を作るときに生徒の tokenizer で数える |
| Spark が外して DeepSeek が当てる数が未報告 | 受け入れ → 7 タスク / 8 test input を追記 |
| 壁時計 27 分 → 37.2 分・6 要求は課金されて捨てた | 受け入れ → 直した |
| 費用の外挿（training は難度が違う） | 受け入れ → 池づくりの最初で単価を測る |
| 確かめられなかった: 失敗の要求の中身と課金・a32d8b75・effort max の効き・混入・生徒の tokenizer での長さ・OpenRouter の請求額 | 未検証のまま（請求額はユーザーの activity 画面で照合できる） |

## provider の検算: DeepInfra（fp8）を h1 の 10 タスクで（10-25・事前登録・回す前）

- 方向: 池づくりの費用（ユーザー 10-25「15 ドル追加したのでその節約プランで進めて」）。DeepInfra の fp8（`deepinfra/fp8`・$0.294 / M）は Parasail（$1.2 / M）の ~1/4。ただし max_completion 131,072（h1 の試行の最大 129,482 = すれすれ）
- run: `h1first10_dsv41f_deepinfra_k1_v1`・task set `experiments/exp007/task_sets/h1first10_v1.json`（strat65h1 の並びの先頭から exp124 で保存済みの 10 タスク）・k1・max_tokens 131,072・他は exp124 と同じ（effort max・temperature 1.0・top_p 0.95・seed は同じ式 = provider が違うので同じ本にはならない）
- **読み**: 10 タスクの raw を exp124 の k1（Parasail）の同じ 10 タスクと比べる。**差 ≤ 2 タスク かつ 当たった本の completion の中央値が ±30% 以内 かつ length（131k の上限に当たる）≤ 1 試行** → 池は DeepInfra で作る・それ以外 → Parasail（残高 ~$16 の範囲で eval − h1 を優先）
- **結果（10-25）**: 10 / 10 タスク・16 要求（全部 DeepInfra）・失敗 0・**$0.18（1 要求 $0.0115 = Parasail の ~1/4）**。raw **8.0 対 Parasail k1 7.17**（+0.83・タスクごとの違いは 1818057f 1.0 対 0・1ae2feb7 1.0 対 0.67・3a25b0d8 0.5 対 1.0）・当たった本の completion の中央値 **21.9k 対 24.1k（−9%）**・length 0・やり直し 0 → **3 条件とも満たす → 池は DeepInfra で作る**

## 池づくり（10-25・DeepInfra fp8・effort max・131k・1 本ずつ）

| run | タスク | test input | 上限 |
|---|---|---|---|
| `evalnoh1_dsv41f_deepinfra_k1_v1` | eval − h1（evalnoh1_v1・87） | 126 | $3 |
| `train120_dsv41f_deepinfra_k1_v1` | train120_v1（120） | 129 | $3 |
| `trainB120_dsv41f_deepinfra_k1_v1` | trainB120_v1（120） | 130 | $3 |

- h1 は池に入れない（評価の hold-out）。学習に使う本は 27B の tokenizer と chat template で描き直し、プロンプト込みで ≤ 61,440（exp053 の G4 の上限）に絞る
