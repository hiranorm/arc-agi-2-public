# exp024 — 1 回書き（プログラム合成）を xhigh で Kaggle の L4×4 に（LB 6.11 の kernel と effort だけが違う単体提出）【**LB 14.86**（57030854）→ 事前登録: xhigh の効きは hidden に移る（≥ 10.11）・単体の土台にはしない（< 20.11）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp023](../exp023/README.md)（Colab・h1 の 33 タスク: 1 回書き xhigh 24k は medium 24k より明確に多く当てる・120 推定 35.6 対 11.9・1 本どうし 25.8 対 8.3）・[exp007](../exp007/README.md)（medium の 1 回書きの単体提出 = LB 6.11・submission 56802670）

## 背景と目的

- exp023 の Q1 で、同じ 27B・同じプロンプト・思考 24k のまま effort を medium → xhigh にすると 1 回書きの当たりが大きく増えた（大きさは +12〜+24 タスク / 120 程度）。1 本のトークンは ~2.6 万で medium（~2.5 万）とほぼ同じ → **L4 の被覆はほぼ変わらずに精度だけ上がる見込み**
- ユーザー（2026-10-10）「進めて良い。GPU 復活しているし」: 1 回書き xhigh の Kaggle kernel を作り、exp023 の直答の補完と並べてから exp021（直答 61k）とどちらを先に出すかを決める
- 問い: **effort xhigh の効きは hidden に移るか**（基準 = 同じ kernel の medium 6.11）・**ゲーム単体 16.11 / 直答を上回るか**

## 設計（[build_oneshot_xhigh_submit.py](build_oneshot_xhigh_submit.py)・CPU テスト 12）

- 土台は **LB 6.11 を出した kernel を Kaggle から pull した版そのもの**（`base/exp007_submit_v2_pulled.ipynb`・synth 091fb263071a / runner ad408e8484d3 / submit_main 431b45064820）。現行の exp007 のファイルはその後に変わっているので使わない
- 変えるのは 3 か所だけ（テストで差分を固定）:
  1. CFG の `reasoning_effort` "medium" → **"xhigh"**（思考 24,000・1 要求 28,672・同時 16・窓 49,152・rerun 10.9h・最大 16 周・commit 1.25h × 16 タスク × 1 本は同じ）
  2. commit の記録（`exp007_submit_log.json` の rows）に `prompt_tokens`・`extras`・`has_code`・`code_src` を足す（`if not rerun` の中だけ・Kaggle で xhigh が 400 で外れていないかを読む）
  3. 冒頭の markdown
- slug `hiranorm/arc-agi2-exp024-oneshot-xhigh-l4`・`notebooks/exp024_oneshot_xhigh_l4.ipynb`。metadata（L4・docker image の pin・wheelhouse・27B FP8）は土台と同じ
- クォータ: commit ~1.25h ＋ 起動 ~0.2h → L4×4 で ~3h 分

## 事前登録（2026-10-10・結果の前に固定）

> 既存記録の grep（`grep -rln -E "exp024|oneshot-xhigh|oneshot_xhigh_l4" wiki/experiments experiments/*/README.md <memory>/`）: 該当なし

### commit

- **関門（Submit の条件）**: サーバが起動・16 / 16 がエラーなし・**16 本とも extras が xhigh の先頭**（400 で外れていない）・コードが取れた本 ≥ 12 / 16。満たさなくても空いている枠は使う（submit-as-verification）が、extras が外れていたら Submit しない（medium の 6.11 の出し直しになるだけ）
- 関門の注記: コードが取れた率は Colab の B で 0.82 → 正常でも 16 本中 11 本以下になる確率が ~17%（落ちても Submit は止めない）
- 記録: install の出力（wheelhouse の requirements.lock が 6.11 の版と同じか）・各リクエストの tok/s の和・vLLM の生成スループットの中央値・1 本のトークン（Colab の B は 25.8k・commit のタスクは training のコピーで軽い）・思考の上限に当たった率・KV と preemption
- 周の見込み: exp007 の見積もり（16 本 × 18k のコンテキストで ~214 tok/s → 240 タスク × 1.2〜1.8 本・中央 ~1.4 本）と同じ。1 本のトークンがほぼ同じなので変わらない見込み。commit の tok/s を exp007 の speed-eval の 24k・16 本の区間（223.5）と比べ、20% 以上低ければ周の見込みを下げて記録する（exp007 の commit の 276.7 は 1 本 ~14k の軽い本の値で、xhigh の ~24k の本とはコンテキストが違う・実施前レビュー 🟢）

### LB の読み（rerun）

- 基準: **6.11**（同じ kernel の medium・1 因子）。単発の分解能 ±4.5pt・4pt 未満は判定しない（arc2 の規則）
- **≥ 10.11 → effort xhigh の効きは hidden に移る**。さらに **≥ 20.11（ゲーム単体 16.11 + 4）→ 1 回書き xhigh を単体の土台にする**（次: 本数・思考の上限・hybrid）
- **2.11〜10.11 → 判定不能**（6.11 と区別できない）
- ≤ 2.11 → xhigh は hidden では損か、rerun の経路が壊れた
- 見込み（SOFT・LB を見る前に書く）: Colab h1 で 1 本どうし 25.8 対 8.3（/120・3.1 倍）。exp007 の medium は完全転移の期待値 9.5〜11.9 に対して 6.11（~0.57 倍）だった。同じ比を当てると **~14**、完全転移なら **~20〜24**（1.4 本・h1 の推定）。exp023 の見込みのモデルは 120 全数で実提出より ~3pt 高く出る
- この計器に負けうる経路は写るか: 写る（xhigh の損・被覆の不足・rerun の故障は LB を下げる）。注（即時監査・LB を見る前）: xhigh は上限まで考えるので hidden で回る本数は medium と同じか少なく、本数が処理と連動して動く → ≥ 10.11 の読みは弱めないが、2.11〜10.11・≤ 2.11 には「本数の減少」の説明が混ざりうる。写らないもの: どの段が効いたか（hidden はログが出ない）→ commit の記録で補う

## 実施前レビュー

判定「投入可」（2026-10-10・🔴 なし）。

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🟡 | push の一時ディレクトリに `exp024_oneshot_xhigh_l4.ipynb` の名前で置くと、metadata の code_file（`arc-agi2-exp024-oneshot-xhigh-l4.ipynb`）が見つからず push が止まる | push は `<slug>.ipynb` の名前でコピーして行う（下の手順） |
| 🟢 | extras の照合だけでは「400 を返さず effort を無視する」を見抜けない | commit の prompt_tokens を手元の template の medium / xhigh の数と突き合わせる（Colab の B では差 38 で一定） |
| 🟢 | 速度の比べる相手が軽い本の値（276.7） | speed-eval の 24k・16 本（223.5）と比べるに直した |
| 🟢 | コードが取れた本 ≥ 12 / 16 は正常でも ~17% 落ちる | 注記した |
| 🟢 | wheelhouse の dataset が 10-03 以降に更新されていれば、vLLM 以外の依存が 6.11 と違う | commit の install の出力で確かめる |

- レビューの確認: 生成物は再生成とバイト一致・土台との差はセル 0・4・5 だけ・旧 synth と現行 synth の `build_messages` が eval 120 で全件一致・max_tokens が 28,672 を割るタスク 0・commit は 1.25h に収まる見込み
- 未確認: pull した版が提出に使った v2 そのものか（pull は最新版を返す・hash は記録と一致）

### push の手順

```
D=$(mktemp -d)
cp experiments/exp024/notebooks/exp024_oneshot_xhigh_l4.ipynb $D/arc-agi2-exp024-oneshot-xhigh-l4.ipynb
cp experiments/exp024/notebooks/exp024_oneshot_xhigh_l4.kernel-metadata.json $D/kernel-metadata.json
kaggle kernels push -p $D     # "successfully pushed" を確かめる
kaggle kernels status hiranorm/arc-agi2-exp024-oneshot-xhigh-l4
```

## 結果（commit v1・2026-10-10・`runs/commit_v1/`）

一次データ: `exp007_submit_log.json`（events・stats・rows）・`vllm_0.log`・kernel log。commit のタスクは公開の test（= training のコピー）なので、当たりは精度の指標にならない。

| 関門（事前登録） | 結果 |
|---|---|
| サーバの起動 | variant 0（cudagraph あり）で 300 s・install 172 s |
| 16 / 16 がエラーなし | 16 / 16・エラー 0・再起動 0 |
| **16 本とも extras が xhigh の先頭** | **16 / 16**（400 で外れていない） |
| コードが取れた本 ≥ 12 / 16 | 14 / 16（train 全一致 12） |

→ **関門をすべて通過 → この版のまま Submit**

- 速度（即時監査で物差しを揃えた）: 16 本が走る区間・prefill を除き、KV の帯ごとに exp024 284.7 / 262.2 / 243.9（KV 10 / 20 / 30% 台）対 speed-eval（medium）277.5 / 262.0 / 241.1 → **同じ KV なら速度は同じ（±3%）**。KV 40% 以上はこの commit に無く未測定（KV の最大 45.3%）。全区間の中央値は 222.0 対 222.4（当初の「222 対 223.5」は別の統計量どうしの比較だった）。effort は 1 トークンの計算を変えないので、速度が同じなのはほぼ自明
- 周の見込み: 1 本のトークンは xhigh が medium より重い（下の対比較・Colab でも B 25.8k 対 C 24.5k）→ exp007 の 1.2〜1.8 本（中央 ~1.4）より少なめ。**xhigh は medium なら早く終わるタスクでも上限まで考えるので、hidden に易しいタスクが多いほど本数は medium より下がる**（運用点が処理と同じ向きに動く連動・xhigh に不利）
- 1 本のトークン 23.1k（Colab の B 25.8k・commit のタスクは軽い）・思考の上限に当たった本 12 / 16・finish=length 2・KV 722,320（窓 49,152 での最大同時数は 14.7 本分 = 容量。使用の最大は 45.3%）・preemption 0（commit の負荷での事実・max_num_seqs 16 > 14.7 なので rerun で全本が窓いっぱいなら起こりうる）
- **effort が Kaggle で実際に効いた証拠（即時監査で訂正・補強）**: exp007 の commit（medium）と**同じ 16 タスク・同じ seed の式・同じサーバ設定**で対に比べられる。1 本の平均 13,962 → 23,107 トークン・思考の上限に当たった本 4 / 16 → 12 / 16・トークンが増えたタスク 12 / 16（減った本は無い・上限にいた 4 本は ±300 の内側）。2de01db2・2dc579da・1f642eb9・06df4c85 は medium が 3.6k〜7.0k で終えたのに xhigh は上限まで考えた → extras の照合（クライアント側のラベル）より強い。prompt_tokens の直接の突き合わせは medium 側に無く未実施
- 同じ対比較の当たり（記録・読まない）: training のコピー・各 1 本で train 全一致 14 / 16（medium）→ 12 / 16（xhigh）・finish=length 1 → 2。xhigh が落としたのは 230f2e48・4093f84a・1a6449f1、拾ったのは 358ba94e。精度の指標ではなく差 2 で規則上は読まないが、Kaggle で xhigh と medium を同じ条件で比べた唯一のデータで向きは逆。上限で切られた後の回答部（4,672）で length 落ちする経路は Colab の B（11 / 66）と同じ向き
- wheelhouse: install の出力は requirements.lock から入れた（vLLM 0.30.0 を assert）。6.11 の時点と同じ lock かは hash を記録していない

## LB（2026-10-12・submission 57030854）

- **14.86**（基準 medium 6.11 から +8.75 ≈ 10 タスク）→ 事前登録の **≥ 10.11: effort xhigh の効きは hidden に移る**。**< 20.11 → 1 回書き xhigh を単体の土台にはしない**（ゲーム単体 16.11 と −1.25 で区別できない・4pt 未満）
- 見込みとの差: 予算のモデル（AN010）の中央 23.1 から **−8.2**（比 0.64）—— 既知の 2 本（−2.8〜−3.3）より大きく外れた。LB の前に書いた見込みのうち「medium と同じ転移比 0.57 を当てて ~14」が最も近い。外れの中身は分からない（hidden はログが出ない）。候補: h1 の 33 タスクの抽出の偏り・hidden での被覆（1 周目がぎりぎり）・転移比そのもの（1 回書きは eval → hidden で一貫して ~0.6 倍）
- 段階式（exp028・exp039）の前提「前段の 1 回書き xhigh 24k は hidden に移る」は、この LB で支えられた（ただし移る比は ~0.6 倍）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| commit | L4×4・16 タスク × 1 本・1.25h | 10-10 12:22 push → 完了（0.63h）・関門すべて通過 |
| Submit | 同じ版の rerun | ユーザーが Submit（待ち） |

## 即時監査（agent・2026-10-10・commit v1）

| 指摘 | 処置 |
|---|---|
| 速度の比較が別の統計量どうし（全区間の中央値 222 対 KV 40% 台の 16 本区間 223.5） | 受け入れ → KV の帯ごとに揃え直した（10〜30% 台で ±3%・40% 以上は未測定） |
| 「同じタスクでの突き合わせはできなかった」は誤り（同じ 16 タスク・seed・サーバで対比較できる） | 受け入れ → 対比較を書いた（上限到達 4 → 12 / 16・トークン 14.0k → 23.1k = effort が効いた証拠） |
| 同じ対比較で train 全一致 14 → 12 / 16・length 1 → 2（向きは逆・読まない） | 受け入れ → 記録 |
| 「同時 14.7 本分の使用」は容量の誤記 | 受け入れ → 直した |
| xhigh は本数を減らす向きに連動 → LB の中・下の帯の読みに混ざる | 受け入れ → LB の読みに注記（LB を見る前） |
| pull した版が v2 そのものか・lock の同一性・tokenizer での prompt の突き合わせ | 未確認として記録（Submit の判断は変えない） |

- **追記（2026-10-10・LB が返る前に記録）: 予算のモデルの見込み（[AN010](../../wiki/analysis/AN010-2026-10-10-projection-vs-lb.md)・この kernel の構成で h1 の 33 タスク）23.1（s = commit の総トークン / 経過 207.6・区間 15.0〜32.9・帯 21.5〜26.4 —— 上乗せは 2 本目で当たる 2 タスク）。既知の 2 本（ゲーム・1 回書き medium）では同じ数え方の見込みが実 LB より 2.8〜3.3pt 高く、比で当てると ~16〜19・引き算で ~20。事前登録の線（≥ 10.11 / ≥ 20.11）は変えない**
