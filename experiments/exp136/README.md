# exp136 — DeepSeek-V4.1-Flash-1017 の本を effort high で引き直す: キーの中のより短い当たり・61,440 に収まらなかったキーの回収（OpenRouter・DeepInfra fp8・事実ありのプロンプト）【10-27 事前登録 → 13:3x JST 投入（3 本・effort high・k3）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp131](../exp131/README.md)（池 645 本・560 キー・全部 effort max）・[exp132](../exp132/README.md)（キーごとに最短 × 2 プロンプトの SFT）・[exp134](../exp134/README.md)（その adapter の commit で上限ちょうどの本 7 / 22・閾値依存）
> 方向: ユーザー（10-27）「蒸留が効いてるなら…より短く正解できる正解データができるとか」→（Claude: 27B の正解はすでに DeepSeek の短い本に置き換わっている・残る手は教師の effort を下げて引き直す・集める段は LB を待たずに今日・学習は exp134 の LB を見て決める）→「その形で集めるの始めて良い」
> 既存記録の grep（`grep -rln "effort high\|exp136\|trainlong61" wiki/ experiments/*/README.md <memory>/`）: ideas の 10-26「教師が当てたが 61,440 に収まらない本」（手 ② effort high / xhigh で引き直す）・exp123 の MiMo の再開の候補（effort medium）だけ = DeepSeek の effort を下げて本を集めるのは初めて

## 目的と根拠

- 27B 自身の正解の本は、186 / 187 キーで DeepSeek の本が既にあり、DeepSeek の方が短い（155 / 186・比 0.75・[self_vs_ds.py](../../scripts/an034/self_vs_ds.py)）= 置き換えは済んでいる
- 残る「より短い当たりの本」の出どころ = 教師の思考量を下げる。effort max の本は eval − h1 で completion の中央値 ~44k（exp131）。high で同じキーを当てる本が短ければ、キーの中の最短が更新される
- 61,440 に収まらず落ちた 41 キー（教師は当てた）は、high なら収まる当たりが出うる

## 設計

| run | task set | タスク | k_offset | 上限 |
|---|---|---|---|---|
| `evalnoh1_dsv41f_deepinfra_facts_high_k3_v1` | evalnoh1_v1（eval − h1） | 87 | 3 | $2.0 |
| `trainmiss38_dsv41f_deepinfra_facts_high_k3_v1` | trainmiss38_v1（exp129 / 131 と同じ） | 38 | 3 | $0.6 |
| `trainlong61_dsv41f_deepinfra_facts_high_k3_v1` | **trainlong61_v1**（新規: pool_v1 で training のキーの最短が 30,000 超のタスク 66 から trainmiss38 と重なる 5 を除く） | 61 | 3 | $0.8 |

- 呼び方は exp131 と同じ（`experiments/exp123/run_mimo.py`・`deepseek/deepseek-v4.1-flash-1017`・DeepInfra fp8 に固定・max_tokens 131,072・temperature 1.0・top_p 0.95・n 1・workers 10・`--images labels_objects_v1`）で、**effort だけ max → high**・k_offset 3（既存の k1 / k2 と別の seed）
- h1 は入らない（evalnoh1 と trainlong61 は h1 と重ならない）・上限の和 $3.4（残高 ~$5.8）

## 事前登録（2026-10-27・投入の前）

数えるもの（学習に載る本 = 当たり・stop・やり直しなし・27B の tokenizer で事実ありのプロンプト込み ≤ 61,440・exp131 の count_pool と同じ規則）:
1. **キーの中の短縮**: pool_v1 にあるキーで high の当たりが取れたとき、high の本が既存の最短より短い率と、キーの最短の completion の中央値の変化（eval − h1・training に分けて）
2. **回収**: pool_v1 に本が無い 71 キー（うち教師が当てたが長すぎた 41）のうち、high で学習に載る本が取れた数
3. **当たりの率**: high の 1 本の raw と、同じタスクの max の 1 本の raw（seed は違う）の並び = high で当たりが落ちるか（落ちると、短い本は易しいキーにだけ集まる = exp034 の guardrail の向き）
- 次の学習（exp137 の候補）に入れる規則は、この数と exp134 の LB を見てから決める。**ここでは採否の線を置かない**（数えるだけ・費用は小さい）
- 写らないもの: 生徒が high の本から短く解くことを学ぶか・high の本の思考の質（短いが雑な本を学ぶ害）・hidden での効き
