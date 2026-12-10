# writeup: public 2 位（Yi-Chia Chen @ Fields Model・87.22）— Flash-Next を 1,240 tok/s で回す 2 solver ＋ refiner

> 出典: Discussion「[ARC-AGI-2] Public 2nd Place Solution: Quick Overview」（forum topic 755801・threerabbits・2026-11-04 17:24 UTC・取得 2026-11-05・ユーザー依頼）
> 原文: `data/inputs/kaggle/2026-11-05/arc-prize-2026-arc-agi-2/writeups/755801-public2nd-chen-agi2.md`（ARC3 版 = 同じ dir の `755795-public1st-chen-agi3.md`）
> **概要版**。実装と実験の詳細は Paper Track の技術報告で出す予定（著者）。LLM と共同で書いたので細部の正確さは保証しない、と著者が明記。横断の読みは [synthesis](writeups-synthesis-2026-11-05.md)

## 要点（事実・著者の申告）

- **構成の 4 本柱**: 圧縮 ＋ 自作の serving ＋ Codex を土台の agent ＋ 効率化の RL。「速さで 12h に使えるトークンを最大化する」設計
- **圧縮（131B・active 6B・89 GB）**
  - **gEAN320**: 512 → 320 experts。重要度 = router の重み × expert の出力ノルムを累積（校正は ARC2 / ARC3 の agent の軌跡）。元のモデルが生成したトークンの logprob のずれが、同じ 320 で REAP より −58%
  - **INT3 W3A8**: experts は GPTQ の int3（group 128）＋ FP8 活性・Humming の kernel。attention と GDN は block-FP8。NLL +0.026（対 FP8）
  - **QPAD（量子化 / 剪定を考慮した蒸留）**: 512 experts の FP8 を教師に、top-32 logits で。最終は**学生が生成した agent の軌跡**に reverse-KL・~1.15B トークン。local の pass@1 **81.6 → 85.0**
  - **PLE**: ~51B を host メモリに NVFP4（~29 GB）
  - **DFlash drafter を自作**: MTP の重みで初期化すると 1,000 歩で受理長 3.06（乱数初期化 2.17）。8 層 FP8・K=4・Kaggle で ~3.1
- **serving（SGLang の fork・TP4 ＋ Attention-DP2 ＋ EP4・80 experts / GPU）**
  - 実測: NCCL の P2P 0.31〜0.82 GB/s に対し host 共有メモリ ~4.8 GB/s → **host 共有メモリ経由の FP8 通信**（E4M3・group 128・FP32 集計）で通信時間 −33〜42%（microbench）
  - **QSA HiSparse ＋ NVFP4 KV**: KV 履歴の大半を host に・GPU には 13,568 トークン / req の hot 領域だけ。**KV pool 10.3M トークン**（文脈 153,600 / req・同時 128）
  - Humming INT3 ＋ DFlash K=4 で 96 同時 ~800〜850 → 1,750 tok/s
  - QSA index を層で分割（2.10 → 1.05 GiB / GPU）・検証 batch を GEMM の tile に揃える・prefill の scheduling・session の KV prefix cache
  - **peak ~1,950 tok/s・end-to-end ~1,240 tok/s**（実 12h の Save & Run で 617 分に 46.06M トークン = 検算 1,244）。満員時 ~11 tok/s / req
- **agent（Codex の Rust 実装を土台・ARC-Code に着想）**: テキストの盤に加えて**画像も入力**。compaction 前に要点を保存・compaction でも prefix cache を再利用・道具の出力を実トークン数で切る・予算切れで「仕上げ」の message
- **2 solver ＋ refiner**: 独立 2 本のあと、refiner が候補の train 通過を確認して改良 / 結合 → 投票で 2 答
  - **2 本目の独立 solver: +6〜7 点**。**2 本目に 1 本目の結果を見せても良くならない**
  - **refiner: +4.6 点**（95% CI [+1.7, +8.3]）
  - 予算: solver 200k 思考 ＋ 32k 仕上げ（必要なら 268k / 300k まで）・refiner ~100k。進捗と残り時間で動的に割り当て
- **RL（GRPO・LoRA・厳格な正解報酬）**: 目的は当たりではなく**トークンの節約**。データ = public eval 60 ＋ 自作の合成 30（解けると確認）。文脈 64k・生成 40k。6×B200（rollout 3・学習 3）・step 30 ＝ ~14.5h（これが全 run・コメントで確認）
  - held-out 60: トークン **−25%**・Partial −1.7 ± 2.2・Strict −2.5 ± 2.6
  - held-out 513（single solver）: トークン **−13%**・pass@2 −0.9 ± 1.3・pass@1 −3.8 ± 1.1
  - **final はベース 1 本 ＋ RL 1 本**（コメント）。著者は RL 側に楽観的。**どちらが 87.22 かは本文に無い**
- **モデルの選び方**（コメント）: 早い時期に Flash-Next を試して性能を見て決めた。「Qwen のファン」。AIMO3 でも DFlash を使った経験
- **計算資源**: Fields Model Initiative・Lambda の支援（額の記載なし）。L4×4 の実機を借りて定常 2,140〜2,180 tok/s を測っている

## ARC3 版（public 1 位）から ARC2 に関わる点

- 同じ fork で L4×4 / RTX PRO 6000 / B200 を opt-in の flag で切り替えて開発
- 開発の型: Run → trace を集める → LLM が分析・提案 → 人が review → **対応のある A/B** → 採用 / 撤回
- RL の checkpoint は 516 テンソルの差し替えで実行中に切り替え（0.33 秒）。ARC3 の final は 6h ベース → 3h RL

## 未確認（本文に無い・確かめていない）

- 87.22 が base / RL のどちらか、local と LB の対応、同じ版の再提出の揺れ
- 中身の第三者検証なし。数値はすべて著者の申告
