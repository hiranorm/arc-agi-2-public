# DeepSeek-V4.1-Flash-1017 を教師に使うときの事実（調べ 2026-10-24）

> きっかけ: ユーザー（10-24）「（MiMo が駄目なら）DeepSeek V4.1 Flash 1017 を試すかやな。公式だと 78.1% 解けるらしい」。前の候補: [mimo-v26-pro-license-2026-10](mimo-v26-pro-license-2026-10.md)・exp123（MiMo は h1 で 27B に届かず）

## 事実

- **ARC-AGI-2 の点**: ARC Prize の公式（arcprize.org/results と ARC Prize の X）は **V4.1 Flash = 72.9%・$0.13 / タスク**（V4 Flash から +11.5）。**ユーザーの確認（10-24）: ARC-AGI-2 の公式ホームページの leaderboard に 1017 の effort max で 78.1%**（こちらの検索では二次の投稿にしか見つけられなかった）。同じ leaderboard に dots 3 note preview 76.8% もある（ユーザー）。比較: 同じ landscape の表で V4 Flash 0731（Max）61.4%・Qwen3.8-27B は公式 LB で xhigh 42.4（exp019）
- **重み**: HF `deepseek-ai/DeepSeek-V4.1-Flash-1017`（2026-10-17・sha 1bae0e1）・**MIT（LICENSE のファイルあり・README に「repository and the model weights are licensed under the MIT License」）**・gated でない。V4 Flash 系は 284B / 13B active（[landscape](landscape-2026-10.md)）= Kaggle の L4×4 には載らない → **教師の用途だけ**
- model card: 1017 は V4.1-Flash の minor update（HLE・Terminal-Bench・SWE などが上がる・ARC の行は無い）・**推奨 temperature 1.0・top_p 1.0・max_tokens ≥ 256K**・Jinja の chat template は無い（encoding.py）
- OpenRouter: `deepseek/deepseek-v4.1-flash-1017`・provider 30 余り（DeepSeek の自社 = 量子化不明・$0.6 / M・UTC の時間帯で倍）・fp8 の第三者: **Parasail（fp8・max_completion 943k・seed / top_k あり・$1.2 / M・uptime 100）**・Crusoe・Nebius・Novita（393k）・DeepInfra（131k が上限）など・fp4 の provider も多い
- 前例: landscape §「DeepSeek-V4-Flash の program synthesis は 0/12」（discussion 733501・08-07・V4 の 1 回書き）

## 解釈（SOFT）

- **教師の強さは MiMo より期待できる**: 公式の ARC-AGI-2 で 72.9%（27B の公式 42.4 の 1.7 倍）。ただし公式は semi-private・彼らの harness・予算は大きい（推奨 ≥ 256K）。h1 で 27B を超えるかは測らないと分からない
- **本が長い公算**: 推奨 max_tokens ≥ 256K。Spark の器（81,920）・27B の学習の系列に載る ≤ ~75k の正解の本がどれだけ出るかが、教師の価値を決める（MiMo は唯一の天井の層の当たりが 130k で使えなかった）
- **license**: 重みは MIT で LICENSE のファイルもある（MiMo より確か）。DeepSeek の自社 API の規約は読んでいない → 第三者の host（fp8・Parasail）に固定すれば、重みの MIT の範囲で済む

## dots3-note-prev（ユーザー 10-24・2 番手）

- leaderboard に ARC-AGI-2 76.8%（ユーザー）・HF `dots-studio/dots3-note-prev`（2026-08-09・**Apache-2.0**・LICENSE あり・280B / 16B active の multimodal MoE）
- OpenRouter は `dots-studio/dots-3-note-preview:free` だけ（AtlasCloud fp8・max_completion 460,800・無料 = 回数の制限があり、安定性は読めない）→ DeepSeek の結果を見てから
