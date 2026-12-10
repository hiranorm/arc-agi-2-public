# writeup: public 15 位（mp・75.69）— Flash-Next の REPL agent を 4×L4 で >1,100 tok/s

> 出典: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3 （forum topic 755321・2026-11-03 08:18 UTC 投稿・取得 2026-11-03・ユーザー共有）
> 原文: `data/inputs/kaggle/2026-11-03/arc-prize-2026-arc-agi-2/writeups/755321-scaling-flash-next-dots3-4xl4.md`・付録 PDF（6 頁・A 圧縮 / B RL / C drafter / D harness / E 配分 / F engine）= 同じ dir の `755321-appendix.pdf`（コード / 重みは「近く公開」）
> 取得の罠: LB に writeup の link が載る前は `fetch_writeup.py` が見つけられない → kagglesdk の `search_api_client.list_entities`（filters.query ＋ discussion_filters.write_up_inclusion_type=INCLUDE）で topic id を引き、`GetForumTopicById` で本文を取った

## 要点（事実・著者の申告）

- **成績**: public 75.69（RC8・3,626 チーム中 15 位）。系統の推移 = TTT ＋ LLM ~37 → **Dots3-Note の直答 63.47** → **Flash-Next の REPL agent 75.69**。local（public eval 120 × 2 = 240）と LB: v3 79.6% / 72.64・v7 84.7% / 70.42・RC8 86.6% / 75.69（local は選抜に使ったので楽観）
- **主張: 被覆はトークンの関数**。検証済みのセッションは 75% 正解・平均 40k で止まる。未検証で終わると 28%・プログラム無しは 0%・どちらも上限 98k まで使う → 失敗 29% がトークンの 47% を食う。同じトークンで並べると各版はほぼ 1 本の凹曲線に乗る（局所で +14.5 に見えた版はトークン +51% で、同じトークンでは +4.8）
- **モデル選択（10-27・public eval 40 タスク・同じトークン 100k / input）**: Flash-Next の REPL agent **70.9** / Dots3-Note の直答 57.1 / **Flash-Next の直答 45.9**。**Qwen3.8-27B の REPL agent 33.75**（4×L4 で文脈が伸びると decode が 725 → 129 tok/s）。Dots3-Note の道具 agent は直答に −5.76 / 240。剪定した DeepSeek-V4.1-Flash は載る版が全部 −7〜19
- **Agent**: 数字の盤 ＋ 補助 library `ak`（物体・対称・周期・大きさの規則・diff・不変量）の API 表 ＋ 道具 `python` 1 本。毎回新しい sandbox の process・`transform` を定義すると全 train に流して masked diff を返す。最初の検証済みプログラム / 24 回 / 98,304 トークンで終了。**検証 = train 全部を再現 ∧ test の盤が妥当 ∧ train の全組で成り立つ 11 の不変量（色の部分集合・出力 ≠ 入力・色数が増えない / 減らない 等）を破らない**。~3 セッション / タスクの検証済みプログラムで投票（同時 48 本）。`ak` の A/B +2.6 [+0.2, +5.2]
- **小さく効いた環境の直し**: 失敗した `import ak` が後のセルに付け直される bug（+2.25）・traceback の行ずれ（+0.88）。オフラインの池では通らない経路だった
- **効かなかった**: 見直しの turn・別解の要求・一般化の促し（どれも負）・遅いセッションの早期打ち切り（−3〜18）・FP8 への KL 蒸留（KL は減るが REPL で −3.9〜4.5）
- **時間の配り方**: まず全タスクに 1 本 → 本数の少ないタスクへ。上位の票が ≥ 2 で差があるタスクは後回し（+0.8）。何も検証されないタスクの次のセッションには前の最良の未検証プログラムと例ごとの結果を渡す（+0.21 / セッション・トークン −17%）。KV で入場制御（同時 < 48 かつ予測文脈が KV に収まる）。同点は「train の対称を test でも保つ」「test 入力だけで走るコードがない」プログラムを優先（+0.54）。完璧な選択でも +0.8 = **選択は飽和・残りは正しいプログラムを作る側**
- **載せ方（125B MoE）**: 512 → 320 experts / 層（REAP 型の saliency ＋ **道具呼び出しの routing 量**を足す。使用量だけで刈ると `<parameter=code>` の header が 1/5 で落ち、検証率 0.78 → 0.34）・GPTQ で上位 160 experts を 4 bit・残りを 3 bit（8.7 GB / GPU）。圧縮の損は**直答では FP8 と区別できず、REPL では −5〜12** → 圧縮は agent の loop の中で測る
- **修復 = 量子化 scale と router だけの on-policy RL**（629M / 125B・REINFORCE leave-one-out・H200 1 枚）: +7.0 pass@2 [+3.8, +10.6]・セッション −12%。報酬の穴（未検証の誤答を安くした）で「諦める」を学んだ → 誤答は一律 −0.6。2 回目以降の round は引き分け
  - **計算量（付録 B）**: 「H200 1 枚」は**学習器のメモリ**の話（1 モデルが 1 枚に載る・32k トークンで peak ~118 GB）。RL 全体は **10-28〜30 の 3 日・H200 最大 24 枚**（rollout の server は BF16 に戻した同じ codes の vLLM・評価の池も含む）。学習の歩数は 64 本 / 歩 × 21・32・30 歩（3 round）・on-policy で 1 round 1 pass・32,768 トークンで切る・rollout ~8 本 / タスク（round 1 は 1,346 本）。学習器の壁時計は書かれていない（[解釈] 6B active × ~1.6M トークン / 歩の順逆伝播で 1 歩 ~5〜13 分 → 3 round で ~7〜18 h と見積もる。上限は 24 × 72 ≈ 1,700 H200 時間で、大半は rollout と ×8 / ×79 の評価の生成と読む）
  - データ: training 948 のうち報酬が割れたのは 124 だけ（検証率 99.0%）→ 1 組を test にする leave-one-pair-out・後の round で ARC-AGI-1 と RE-ARC。却下: augmentation −3.7・PPO clip −0.4・norm も学習 +0.1・64k まで credit −1.9
- **engine（vLLM 0.32 の plugin）**: DP 2 × TP 2・experts は 4 枚に分散。**P2P を使わず pinned host memory 経由の collective を CUDA graph に入れる**（NCCL 比 +8.6%）・expert の dispatch と reduce-scatter を int8・**47.7 GiB の n-gram embedding（= PLE）を共有ホストメモリに 1 つ・zero-copy の gather**・FP8 KV・GDN の巻き戻しを受理トークンを畳んだ BF16 checkpoint 1 つにして同時 +49%・server 側に session の cache を持ち道具の出力だけ足す（prefill 6.1 → 0.2 / 生成トークン）・MTP 3 を受理長の期待値で fine-tune（2.75 → 3.01・+6.1%）＋ 上位 32,768 トークンに絞った int8 の drafter（+19%）。**1,087〜1,120 tok/s（素の vLLM 140〜310）**
- **機械**: Kaggle の L4 は VM の PCIe Gen3・2 枚ずつが x16 1 本を共有・P2P はホスト経由で 0.8〜4.6 GB/s。+100 tok/s ≒ 1 input あたり 12k トークン
- **評価の作法**（私たちと同じ結論が多い）: 同時に採った対照・集合の両半分で符号一致・閾値は事前に固定・同じトークンで比べる・出す版の上で実環境で検証。12h の複製どうしで ~2.8 点の揺れ

## [解釈] 私たちの記録との突き合わせ

- **私たちが測っていなかったセル = Flash-Next × 多ターンの REPL agent（検証 ＋ 投票）**。測ったのは ① 27B × 道具（exp011 / 012 のゲーム・exp083 / 084 = 負け）② Flash-Next × 直答と 1 回書き（[exp118](../../../experiments/exp118/README.md) = 27B と区別できない）。writeup の表はちょうど「27B の agent 33.75 は直答に負け・Flash-Next は直答 45.9 → agent 70.9」= **モデル × 様式の交互作用**で、私たちの 2 つの主効果の測り方（27B で道具を閉じ、Flash-Next を直答 / 1 回書きで閉じる）では写らない形だった
- exp118 の再開条件 ②（Flash-Next が 27B の 1.3 倍以上の tok/s）と ③（hidden で Flash-Next 系の LB が 27B 系より高い）は、この writeup で**両方とも満たされた**（1,100 tok/s 対 私たちの 27B の commit ~391 tok/s・LB 75.69 対 50.56）。ただし ② は素の vLLM では 140〜310 = 私たちの exp070（PLE を CPU・1 本 6 tok/s）の読みと矛盾しない。差は engine を作り直した側にある
- exp118 の「1 回書き」が弱かったのに agent が強いのは、writeup の分解（検証済みは 75% 正解・未検証 28%）と整合する: 価値は 1 回で書く力ではなく**検証で止まる loop と、train で確かめられた候補だけの投票**にある
- 圧縮の損が直答で見えず agent で見える（−5〜12）・使用量で刈ると道具の書式が落ちる → 私たちが直答の当たりで量子化を判定してきた（exp015 など）こと自体は直答の本線では妥当だが、agent に移すなら計器を変える必要があった
- 彼らの local 84.7% → LB 70.42 / 86.6% → 75.69 は、私たちの「ローカルが LB を予測するか未確認」（CLAUDE.md 心構え 4）と同じ問題を抱えたまま 2 時間の Kaggle の check を計器にした例
