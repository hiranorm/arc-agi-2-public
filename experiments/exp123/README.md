# exp123 — MiMo-V2.6-Pro（OpenRouter・GMICloud の bf16）の教師の関門: eval の直答が解けるか（h1 の 33 タスク × 2 本 → eval − h1 の 87 タスク × 1 本）【10-24 設計・疎通・事前登録 → 実施前レビュー「投入可」（🔴 0・🟡 5 を直した・模擬の応答で確かめた）→ h1 を投入（10-24）→ **h1 の 2 本: raw 平均 10.33（27B 18.25）・試行の 54% が 65,536 を思考だけで使い切って答えなし・事前登録の「≤ 15」→ eval − h1 は回さない・この運用点では池を作れない（SOFT）・**27B / Spark が外すタスクでは MiMo は答えを 1 度も出していない = 教師の天井は未観測**（即時監査）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp118](../exp118/README.md)（Flash-Next の同じ形の関門・直答 raw 19.5 = 27B と区別できず）・[exp053](../exp053/README.md)（27B の h1 の直答 k1 / k2）・[exp106](../exp106/README.md)（Spark の h1 の 4 本）・[exp115](../exp115/README.md)（Spark の eval − h1 の k0 = 学習の池）・[exp122](../exp122/README.md)（Spark の学習の器）・license: [mimo-v26-pro-license-2026-10](../../wiki/research/external/mimo-v26-pro-license-2026-10.md)
> 方向: ユーザー（10-24）「OpenRouter で MiMo-V2.6-Pro が使える・正解データを作って蒸留・懸念は語彙」→「キーは環境変数に置いたので関門から進めて」→「流す前にライセンスチェック」→「provider の件は OK・最初に eval 中心で叩ける？ eval 直答が解けるかが肝」
> 既存記録の grep（`grep -rln -i "mimo\|openrouter" wiki/ experiments/*/README.md <memory>/`）: ideas の 10-24 の項と license の調べだけ = MiMo を ARC で測るのは初めて

## 目的

蒸留の教師として、MiMo-V2.6-Pro が **生徒（Spark）と 27B が外す eval のタスクを直答で解けるか**を、学習の前に API だけで測る。教師の天井 =「生徒が外して教師だけが当てるタスクの数」。27B と同じ強さなら、教師は 27B（Colab の units）か MiMo（API の $）かの費用の比較になる

## 設計（`run_mimo.py`）

- 経路: exp007 の runner（保存・再開・STOP）と exp019 の direct（公式の arc-agi-benchmarking のプロンプト・解析 = boxed → 末尾の JSON・解析できなければ seed を変えて最大 2 回）を**そのまま**使い、runner.ask だけを OpenRouter に差し替える
- 要求: `xiaomi/mimo-v2.6-pro`・provider = GMICloud の bf16 に固定（fallback なし・応答の provider が違えば transport で保存しない）・max_tokens 65,536・temperature 1.0・top_p 0.95（model card の推奨）・`reasoning.effort` high（27B の対照は xhigh・Spark は high）・seed は送る（runner の seed の式）・top_k は送らない（GMICloud が受けない）
- **対照との違い（1 因子ではない・教師の関門として読む）**: モデル・provider（API）・top_k なし・**思考の予算なし**（対照の 27B / Spark は思考 61,440 で切って答えを書かせる。MiMo は 65,536 の中で自分で終える = 長く考えると length で答えが無い → 不利の向き。length の率を記録）
- 疎通（10-24・training の 2 タスク・h1 / eval は見ていない）: 応答の provider GMICloud・思考は `reasoning`（`reasoning_details` の type は reasoning.text = 要約でなく全文・107k 文字 / 43.9k トークン）・~80 tok/s・finish stop・答えは解析できた
- 費用の見込み: h1 は 46 test input × 2 本 × ~50k ≈ 460 万トークン ≈ **$4〜5**（やり直しで ~$6）・eval − h1 は ~120 test input × ~55k ≈ 660 万 ≈ **$6〜7**。`--max_usd` で止める（h1 8・eval − h1 10）。時間は同時 12 本で h1 ~1.5〜2.5h
- 結果: `experiments/exp123/runs/api/<RUN_ID>/`（tasks・raw・summary.json・**cost.json が費用の正**・requests.jsonl = 1 要求ごとの時刻・応答の model と id・provider・tokens・finish・費用・run.log）
- 読み方の注意: summary の `think_cut_rate` は MiMo では「思考 ≥ 60,826 の率」（予算は効いていない・cfg の think_budget_enforced False）→ finish_length_rate と reasoning_tokens の分布で読む

| RUN_ID | タスク | 本数 | 対照（既存・回し直さない） |
|---|---|---|---|
| `strat65h1_mimo_direct_k12_v1` | h1（strat65h1_v1・33 タスク・46 test input） | 2（k1 / k2） | 27B の直答 xhigh 61k の k1 17.0 / k2 19.5（平均 **18.25**・exp053）・Flash-Next k0 19.5（exp118）・Spark の 4 本（1 本 14.25・4 本の oracle 23・exp106 v2） |
| `evalnoh1_mimo_direct_k1_v1` | eval − h1（evalnoh1_v1・87 タスク） | 1（k1） | Spark の k0（19.33・oracle 24・思考の上限 82.5%・exp115） |

## 事前登録（2026-10-24・回す前）

**主（h1）**: MiMo の 2 本の raw の平均を 27B の 18.25 と比べる（1 本の SD ~2.5〜3 タスク → 2 本の平均の SD ~2・**差 3 タスク未満は読まない**）。線は exp118 と同じ
- **平均 ≥ 21.5** → GO: 27B より強い教師 → eval − h1（下）と training の打ち切りの帯で正解の本の池を作り、exp122 の段 2 の腕に足す
- **平均 ≤ 18.25** → 27B より強くはない: 教師の天井は 27B の本と同じ帯 → 教師の選択は費用（MiMo の $ 対 27B の Colab の units）で決める（相談）
- 間 → タスクごとの 2×2（27B の 2 本が両方外し MiMo が当てるタスクの数）で読む（相談）
- **eval − h1 の 1 本は h1 の結果によらず回す**（ユーザーの「eval 中心」・池の数を直接数える）。ただし h1 の平均が **≤ 15**（明らかに弱い）なら回さない

**副（判定にしない・全部 dump）**:
- 「Spark が外して MiMo が当てる」タスク / test input の数: h1 は Spark の 4 本のどれも当てていないもの・eval − h1 は Spark の k0 が外したもの（= exp122 の池に足せる本の数。exp115 の k1 の帯の結果とも突き合わせる）
- 当たった本の長さ（completion）: exp122 の器で載る ≤ ~75k の系列か（プロンプト込みで max_len 81,920）
- finish = length の率（予算なしの不利の大きさ）・解析の率・やり直しの数・1 試行の費用・provider が全部 GMICloud か
- 27B / Flash-Next / Spark とのタスクごとの 2×2

**この計器に負けうる経路は写るか**: 写る —— 当たりが低い・長く考えて答えない（length）・解析できない・provider の差し替え（記録して transport）。**写らない**: 生徒が MiMo の本を学べるか（文体の差・段 2）・hidden・**MiMo の学習データへの public eval の混入**（高く出る向き。教師の用途では「正解の本」は採点で選ぶので混入しても池は作れるが、強さの推定は上振れしうる）・API の版の入れ替わり（日付と応答の model 名を残す）

## 実施前レビュー（`pre-run-reviewer`・10-24）

判定「投入可」・🔴 0・🟡 5 → 全部直した（run の前なので config のハッシュに響かない）。レビューの模擬の応答（urlopen の差し替え・ネットワークなし）を直した後にもう一度回して、各経路を確かめた

| 指摘 | 処置 |
|---|---|
| 🟡 応答の model / id が残らない（EN の約束） | 直した → requests.jsonl に 1 要求ごと・cost.json に model ごとの数 |
| 🟡 200 で finish_reason error の応答が「解析の失敗」として保存される | 直した → 投げ直しの経路へ（模擬: 保存されず 6 連続で止まる） |
| 🟡 OpenRouter の 400（全件共通のパラメータ不正もありうる）が完了扱いで保存され、同じ run_id が使えなくなる | 直した → 400 も transport（模擬: 保存されず止まる） |
| 🟡 STOP の後も走っている job が残りの test input とやり直しを投げる（模擬で $0.3 に対して 1.32） | 直した → STOP があれば要求を投げない（模擬で 0.96 = 既に飛んでいた要求の分だけ） |
| 🟡 usage.cost が無いと 0 で足され STOP が効かない | 直した → 単価で見積もって cost_estimated を数える |
| 🟢 `-u` と run.log なし | 直した → `python3 -u ... \| tee run.log` |
| 🟢 think_budget が MiMo では効かない値のまま think_cut_rate の閾値に | 直した → cfg に think_budget_enforced False・読み方の注意を本文に |
| 🟢 「seed を GMICloud が受けない」は事実と違う（supported_parameters にある） | 直した → seed を送る |
| 🟢 task_list_sha が無い | 直した → 対照と同じ計算（h1 d36d953c9387 = 対照と一致・レビューが確認） |
| 🟢 見捨てたスレッドの費用は summary に入らない・max_usd の STOP は再開時に手で消す | 運用（cost.json を正とする） |
| 確かめられなかった: 実際の API の 65k の非 streaming・12 同時の 429・`effort: high` が思考の予算に変換されるか（reasoning_tokens が ~52k で積み上がれば効いている）・27B の対照の direct.py（2b9d22b6d72e）と今の版の既定の経路の一致（Spark の対照 9240637ae0ad とは一致） | 結果の requests.jsonl で見る |

## 結果（h1・`runs/api/strat65h1_mimo_direct_k12_v1/`・10-24）

33 / 33 タスク完了・151 要求（全部 GMICloud・応答の model は全部 `xiaomi/mimo-v2.6-pro`）・投げ直し 10・transport の未保存 0・**費用 $7.77**（cost.json・上限 $8 の手前で STOP は置かれていない）・壁時計 140 分

| | MiMo（k1 / k2） | 27B（exp053 k1 / k2） | Flash-Next（k0） | Spark（4 本） |
|---|---|---|---|---|
| raw（1 本） | **11.0 / 9.67 → 平均 10.33** | 17.0 / 19.5 → 18.25 | 19.5 | 14.25 |
| top-2（2 本） | 13.5 | — | — | — |
| oracle（タスク） | 15 | — | — | 23（4 本） |
| 解析の率 | **0.457**（1 回目 0.359） | — | — | — |
| finish = length（最後の試行） | **0.543**（50 / 92） | 0.022 / 0.0 | 0.022 | 0.022 |

- **外れの 64 試行の 78%（50）は「長く考えて答えない」・22%（14）は答えを出して外れ**（dbff022c は 2 本とも誤答で 27B に負けた）: length の 50 試行は**本文が空**で、思考は中央値 154k 文字（completion 65,536 を全部思考に使った・49 試行は 2 回とも 65,536 = 1 試行 131k トークン・run のトークンの 81% が答えの無い要求）。length の試行の当たり 0・思考からの救出 0。**自然に終えた 42 試行は 28 が当たり（67%）**・当たった本の長さ 5,584〜62,323 トークン（中央値 38,353）
- **選択の偏り（即時監査）**: 同じ入力での 27B の正答率は、MiMo が stop で当てた入力 0.82・stop で外した 0.68・length の入力 0.33（Spark 0.72 / 0.46 / 0.27）= length は難しい入力に偏る。自然に終えた 42 入力の上で比べると MiMo 0.67・27B ≈ 0.77・Spark ≈ 0.63。length の入力を 27B 並みの正答率で答えたと置いても raw ≈ 16.8（Spark 並みで 15.2）= 18.25 に届かない
- **usage の `reasoning_tokens` は思考を少なく数える**（GMICloud・stop の本で 1 トークン 3.85 文字 対 completion 全体で 2.1 文字）→ length の本の usage では思考 ~40k・本文 ~20〜33k に見えるが、実際の本文は 0 文字。**summary の think_cut_rate 0.098 はこの数え方の値で、意味がない**（読むのは finish_length と raw の文字数）
- タスクの 2×2（どれか 1 本で当たり）: **27B（2 本）対 MiMo（2 本）= 両方 15・27B だけ 9・MiMo だけ 0・両方外れ 9**／Spark（4 本）対 MiMo = 両方 14・Spark だけ 9・**MiMo だけ 1**（db0c5428）・両方外れ 9／Flash-Next 対 MiMo = 12 / 9 / 3 / 9／27B ∪ Spark ∪ Flash-Next 対 MiMo = 15 / 11 / 0 / 7
- **ただし天井を決める層で計器が見えていない**: 27B ∪ Spark が外す 7 タスクで MiMo の 20 試行は**全部 length（答え 0）**・27B が外す 9 タスクでも stop は 26 試行中 2。「MiMo だけ 0」は「答えを出していない」で、「解けない」は未観測
- 費用: 1 要求 ~$0.051・1 試行（test input × 本・やり直し込み）~$0.084

## 判定（事前登録どおり）

- **主: 平均 10.33 ≤ 18.25 → 27B より強くはない**・さらに **≤ 15 → eval − h1 は回さない**
- 教師の天井（生徒が外して教師だけが当てる）: h1 で 27B に対して 0 タスク・Spark に対して 1 タスク → **この運用点の MiMo では池を作れない（SOFT）**。適用範囲「MiMo-V2.6-Pro（OpenRouter・GMICloud bf16）・公式の直答のプロンプト・max_tokens 65,536・effort high・思考の予算なし・h1」。**27B / Spark が外す 7 タスクでは答えの出力が 0 = 天井は未観測**（「解けない」は示していない）
- 交絡（対照との違い）: 対照は思考を 61,440 で切って答えを書かせる（MiMo には切って答えさせる経路が無い）・effort は high 対 27B の xhigh・effort high が思考の長さに効いたかは reasoning_tokens が信頼できず判定できない
- **未立証の問い / 再開条件**: 外れの 78% は「65k の中で考え終えない」（自然に終えた本は 67% 当たりだが易しい側に偏る）。**最小の追試 = 27B ∪ Spark が外す 7 タスク × 1 本を effort medium か max_tokens 131k で（~$1〜2）** —— 答えが出るか・当たるかで「天井は未観測」を閉じる。①**effort を下げる**（medium / low）と 65k の中で終えて当たりが残るか（短い正解の本はそのまま生徒の材料・~$4〜5）②**max_tokens を 131k に上げた**本当の強さ（~$15・ただし 65k を超える本は Spark の器 81,920 に載らず、教師の本としては使いにくい）。どちらも未着手（ideas）

## 即時監査（agent・2026-10-24・h1）

判定: 数字は全部再現（solutions で採点し直して不一致 0 / 92）・事前登録の当てはめは正しい・重大 3（天井の層で計器が見えない・「負けは length だけ」の誤り・67% の外挿）。

| 指摘 | 処置 |
|---|---|
| 27B ∪ Spark が外す 7 タスクで MiMo は 20 / 20 が length = 「MiMo だけ 0」は未観測で、教師の能力の否定ではない | 受け入れ → 見出し・判定・results・handoff・ideas に「天井は未観測」を併記・SOFT の適用範囲に足した・最小の追試（7 タスク × 1 本・~$1〜2）を再開条件に |
| 「負けは length だけ」は誤り（外れの 22% は誤答・dbff022c は誤答だけで負け） | 受け入れ → 78% / 22% に直した |
| 自然に終えた 67% は易しい側に偏る（27B の正答率 0.82 / 0.68 対 length の入力 0.33）・length を 27B 並みで置いても raw ≈ 16.8 | 受け入れ → 本文に足した。再開案①の期待値は「27B を超える教師」ではなく「27B と同じ帯の正解の本が安く出るか」 |
| 交絡: 対照は 61,440 で切って答えさせる・effort high 対 xhigh・effort が効いたか判定不能 | 受け入れ → 判定に足した |
| 費用の単位（要求 $0.051 対 試行 $0.084）・当たった本の長さの単位 | 受け入れ → 直した |
| 確かめられなかった: effort の効き・length の本文が空なのはモデルか provider か・27B の対照の direct.py の版・混入 | 未検証のまま |

## 追試: 天井の層の 7 タスクを max_tokens 131,072 で（10-24・事前登録・回す前）

- 方向: 即時監査「27B ∪ Spark が外す 7 タスクで MiMo は 20 / 20 が length = 天井は未観測」→ ユーザー「131k を先にやろう」
- run: `h1miss7_mimo_direct_t131k_k3_v1`・task set `experiments/exp007/task_sets/h1miss7_v1.json` = **13e47133・2c181942・332f06d7・3a25b0d8・800d221b・97d7923e・a32d8b75**（7 タスク・10 test input・Flash-Next の当たりも 0）・1 本（k3 = h1 の 2 本と別の seed）・**max_tokens 131,072**・他は h1 の 2 本と同じ（effort high・GMICloud bf16・やり直し 2）・上限 $4（1 試行 最大 131k × 2 回 ≈ $0.23）
- コードの差: `--max_tokens` を引数にしただけ（cfg の max_tokens に入る）。設定値の変更なので実施前レビューは対象外
- **読み（事前登録）**: 単位は 7 タスク（どれかの test input の当たり）
  - **当たり ≥ 2 タスク** → 天井は 0 でない → 131k の MiMo で eval − h1 を回して池を数えるか相談（費用 ~$20〜30・当たった本の長さが Spark の器 81,920 に載るかも並べる）
  - **当たり 1** → 雑音と区別できない → 相談（k4 を足すか）
  - **当たり 0 で答えは出た（stop が半分以上）** → この層は MiMo でも解けない → MiMo の教師の線を閉じる（SOFT）
  - **131k でもまだ length が半分以上** → 実用の長さで答えない → 閉じる（SOFT・本が長すぎて生徒に載らない）
- 副: finish の内訳・思考の文字数・当たった本の completion の長さ（≤ ~75k なら Spark の器に載る）・費用
- **続き（ユーザー 10-24「131k で解けるなら、medium でも見とこうか」・条件付きの事前登録）**: 131k の追試で当たりが **≥ 1 タスク**なら、同じ 7 タスク × 1 本（k3・同じ seed）を **effort medium・max_tokens 65,536** で回す（run `h1miss7_mimo_direct_medium_k3_v1`・上限 $2）。見るのは、131k で当たったタスクが medium の 65k の中で終えて当たるか（= 生徒の器に載る短い正解の本が出るか）。medium で 131k の当たりの半分以上が残る → eval − h1 は medium 65k で回すのを第一案に（費用が 131k の ~半分）・残らない → 131k の案だけで相談

### 追試の結果（131k・`runs/api/h1miss7_mimo_direct_t131k_k3_v1/`・10-24）

7 / 7 タスク完了・17 要求（全部 GMICloud）・投げ直し 5・**$1.86**・92.7 分

| タスク#j | 当たり | finish（最後の試行） | 試行ごとの completion | 思考 / 本文の文字数 |
|---|---|---|---|---|
| 13e47133#0 | 外れ | stop | 131,072 → 120,024 | 220k / 3.8k |
| 13e47133#1 | 外れ | length | 131,072 × 2 | 311k / 0 |
| 2c181942#0 | 外れ | stop | 131,072 → 108,872 | 239k / 3.5k |
| 332f06d7#0 | 外れ | stop | 102,097 | 209k / 2.4k |
| 3a25b0d8#0 | 外れ | length | 131,072 × 2 | 254k / 0 |
| **3a25b0d8#1** | **当たり** | stop | **130,391** | 260k / 2.0k |
| 800d221b#0 | 外れ | length | 131,072 × 2 | 307k / 0 |
| 97d7923e#0 | 外れ | stop | 59,594 | 136k / 1.7k |
| a32d8b75#0 / #1 | 外れ | length | 131,072 × 2 | 282k・264k / 0 |

- raw 0.5（3a25b0d8 の 2 つの test input の片方）・oracle 1 タスク・解析 0.5・**length 0.5**（5 / 10・131k でも答えなし）・答えを出した 5 本のうち当たり 1（4 本は誤答）
- **事前登録の読み**: 「当たり 1 → 雑音と区別できない → 相談」と「131k でもまだ length が半分以上 → 閉じる（SOFT）」の両方に当たる。当たった唯一の本は 130,391 トークン = Spark の器（81,920）にも 27B の学習の系列にも載らない → **教師の本としては使えない**。読み: **天井の層の 7 タスクで、MiMo は実用の長さ（≤ ~75k）で 1 つも解かない**（131k で 1 / 7・10 試行の半分は 131k を思考で使い切る）
- 条件付きの medium（131k の当たり ≥ 1 タスク → 同じ 7 タスクを medium 65k）は条件を満たしたので回す（ユーザーの指示どおり・上限 $2）。見るのは 3a25b0d8#1 が 65k の中で当たるか・他の 6 タスクで答えが出るか

### 追試の続き: effort medium・65k（`runs/api/h1miss7_mimo_direct_medium_k3_v1/`・10-24・**途中で止めた**）

- 保存 5 / 7 タスク・15 要求のうち **14 が length**（65,536 を思考で使い切る）・当たり 0・$0.88
- ユーザーの OpenRouter の残高が ~$5 になった（10-24）ので、medium でも 65k の中で終えない（15 中 14）と分かった時点で止め、残高を exp124（DeepSeek）に回した
- **読み: MiMo の教師の線は閉じる（SOFT）**。適用範囲「MiMo-V2.6-Pro・OpenRouter GMICloud bf16・公式の直答のプロンプト・effort high / medium・max_tokens 65k / 131k・h1」。根拠: h1 の 2 本で 27B に届かない（10.33 対 18.25）・天井の層の 7 タスクで 131k でも当たり 1（その本は 130k で学習に載らない）・medium でも 65k で終えない。再開条件: MiMo の新しい版で思考が短くなる / 思考の予算を API で切れる provider が出る
