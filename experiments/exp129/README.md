# exp129 — 事実ありのプロンプト（提出 exp068 の labels_objects_v1）で DeepSeek-V4.1-Flash-1017 の本を足す: exp126 で学習に載る当たりの本が無いキーを持つ 90 タスク（OpenRouter・DeepInfra fp8）【10-25 投入 → 完了（計 $1.98）→ **学習に載る当たり 34 本（eval 17・training 17）≥ 20 = 次の学習に足す**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp124](../exp124/README.md)（同じ教師・同じ host・effort max・事実なしの池）・[exp126](../exp126/README.md)（学習に載る本 275 本 = 事実なし・≤ 61,440）・[exp128](../exp128/README.md)（同じ本を事実なし ＋ 事実ありで学習・この池は入らない）
> 方向: ユーザー（10-25）「事実ありで正解できてないやつまたは 61k に収まってないやつの正解データが増えるなら、早めに流しとく手もないか？」

## 目的

- exp126 の本の集合で、学習に載る当たりの本が無い test input は 110（外れ 65・61,440 超え ／ やり直し 45）・90 タスク（eval − h1 52・training 38）
- そのタスクを**事実ありのプロンプト**で DeepSeek に解かせ直す: ①当たりの本が増えるか（次の学習 = exp128 の次の池）②本とプロンプトが揃った（事実を見て書いた）本が手に入る ③副: 同じタスクで事実なし（exp124 の k1）と事実ありの当たり・長さを比べる（教師に対する事実の効き・同じ seed ではない）

## 設計

- task set: `experiments/exp007/task_sets/evalnoh1miss52_v1.json`（52）・`trainmiss38_v1.json`（38 = train120 の 13 ＋ trainB120 の 25）。h1 は入らない（assert 済み）
- harness: `experiments/exp123/run_mimo.py` に `--images` を足した（cfg に `images` を入れ、`direct.attempt` → `build_messages(..., images)` に渡る・無ければ cfg は前と同じ）
- 呼び方は exp124 の池と同じ（DeepInfra fp8・effort max・max_tokens 131,072・k_offset 1・n 1・workers 10）＋ `--images labels_objects_v1`。上限 $3.5（eval）・$1.5（training）
- runs: `runs/api/evalnoh1miss52_dsv41f_deepinfra_facts_k1_v1`・`runs/api/trainmiss38_dsv41f_deepinfra_facts_k1_v1`。起動は scratchpad の launch_pool_facts.sh（`zsh -ic` で）

## 事前登録（2026-10-25・投入の前に書いた内容を投入の直後に記録）

- 主（数えるだけ）: 110 キーのうち、事実ありで**当たり・stop・やり直しなし・27B の tokenizer で事実ありのプロンプト込み ≤ 61,440** になった数 = 次の学習に足せる本。**≥ 20 で次の学習（exp128 の次）に足す価値あり**・< 20 なら事実ありの本は exp128 の写しで足りる
- 副: 同じ 90 タスクの全キーで、事実なし（exp124）対 事実あり（exp129）の当たりの数・思考の長さの中央値（seed が違う・k1 どうしの 1 点・効果は読まない）

## 結果（10-26）

- 2 本とも完了: eval 52 タスク（$1.40・82 要求）・training 38 タスク（$0.58・46 要求）
- **主**: exp126 で学習に載る本が無かった 110 キーのうち、事実ありで当たり 66・そのうち stop・やり直しなし・27B の tokenizer で事実ありのプロンプト込み ≤ 61,440 = **34 本（eval 17・training 17）**・長すぎ 32 → 事前登録の **≥ 20 を満たす = 次の学習に足す**
- 副（読まない）: 90 タスクの全 128 キーで事実ありの当たり 81。事実なしの exp124 は eval の 52 タスク 82 キーで 41（事実ありの eval 側の内訳は未集計）
