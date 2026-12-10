# exp156 — final の 2 本目の候補: exp155 ＋ 速さの手（A = use_local_argmax_reduction ＋ NCCL_BUFFSIZE 1 MiB）（L4×4・commit → Submit）【10-31 生成（`build_speed.py`・CPU テスト all ok）・事前登録 → 実施前レビュー 投入可（🔴 0・🟡 2 を直した = A だけの候補・env_probe）→ **10-31 03:44 UTC push（v1）→ commit 関門 1〜10 通過（候補 ① で起動・tok/s は床 322 を通過・効果は読めない）→ 11-01 の Submit の候補**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp155](../exp155/README.md): 0.32 ＋ sft126 ＋ 見捨て PID 1 + 11.80h・commit で関門 1〜9 通過・10-31 02:38 UTC Submit（採点待ち）
> - [exp148](../exp148/README.md)（即時監査の後）: A は歩 +2.6%（対照 3 本の幅 0.14% の外）・空でない共通の 16 本で生成 +2.5%（SE ~1.35%）・受理 −0.088 は空の本の汚れ（A だけ 0 本）。BUFFSIZE 1 MiB は段 1 で 21 トークンの all-reduce −6%・63 トークン ±0・同時 7 の server で歩 +0.8%
>
> 方向: ユーザー（10-31）「やろう。速度については最後なこともあるので、関門はゆるめにしたい。組み合わせられるものなら組み合わせて速度改善の最善を目指す」
>
> 既存記録の grep（`grep -rln -iE "use_local_argmax|NCCL_BUFFSIZE|exp156" wiki/ experiments/*/README.md <memory>/`）: exp148 と results・ideas（BUFFSIZE の保留）だけ。**A も BUFFSIZE も本番の commit・提出に入れた記録は無い**（exp148 の A の腕は LoRA〔sft132・rank 16〕入りで起動した = `server_A_0.log:9`。最初「LoRA なし」と書いたのは grep を `enable-lora` で打った誤り・実施前レビューで訂正）

## 設計（[build_speed.py](build_speed.py) → `notebooks/exp156_speed_l4.ipynb`・kernel `hiranorm/arc-agi2-exp156-speed-l4`）

- exp155 の notebook との差（[test_exp156.py](test_exp156.py)）: INTRO・main の直前（見捨ての差し込みの後）に SPEED_BLOCK を足すだけ（消えた行 0）・metadata は slug だけ
- SPEED_BLOCK: 起動の候補の先頭に ①「今の候補 0（MTP 2 ＋ LoRA の引数）の写し ＋ `use_local_argmax_reduction: true` ＋ env `NCCL_BUFFSIZE=1048576`」②「写し ＋ A だけ」を足す。元の候補（MTP → MTP なし → TRITON → BF16 KV）は 2 つずれて残る
  - 起動できなければ次へ（① → ② → 今の MTP = exp155 と同じ・起動の失敗 1 回 ~3〜10 分の損）。途中で落ちたら再起動は次の候補から
  - commit だけ: サーバが上がった後に `/proc/*/environ` から vLLM のプロセスの NCCL_BUFFSIZE を読み `env_probe.json` に書く（観測だけ）
  - **BUFFSIZE は exp148 で GO に届いていない**（L7B 1.008 < 1.015）・満員の batch での効きは ~0 の読み。ユーザーの「組み合わせて最善」で入れる。A と同じ候補なので、commit の tok/s は 2 因子の和（交絡）
- A の機序（vLLM 0.32 のソース `config/speculative.py:457`・実際に通る経路は model runner v2 の `v1/worker/gpu/spec_decode/speculator.py:424`〔exp148 の起動ログ〕・draft の model の `get_top_tokens()`〔Qwen3_5MTP は `LocalArgmaxMixin`〕）: MTP の draft の greedy の argmax を、全語彙の logits の all-gather の代わりに各 rank の局所 argmax ＋ 小さい all-gather で取る。draft のトークンは同じ（同着を除く）・出力の分布は rejection sampling が保証 → **答えの分布を変えない**
- 入れなかったもの:
  - NCCL nthr512（63 トークン −2.1%・21 トークン +2.7% と符号が割れる）
  - F（AllReduce ＋ RMSNorm の融合）: FlashInfer の mnnvl 経路は NVSwitch のマルチキャストが要る・trtllm 経路は sm90 / 100 / 120 向けしか無い（server_F のログ）→ L4（sm89）では動かない。trtllm 経路の all-reduce は P2P の IPC の one-shot で、同じ仕組みの custom AR は L4 の PCIe で NCCL の 4.4 倍遅かった（exp148 段 1）→ 移植しても負ける公算（SOFT）
  - K 系（KV を増やす）: +15% は起動で OOM。nvidia-smi の空きは 1 枚 ~0.66 GiB（P 21,879 MiB / 22,559 MiB）→ 取れても KV +3〜4%・12h の後半の山の OOM は commit で見えない → 入れない
- 費用: commit ~1.5h → L4×4 のクォータ ~3h

## 事前登録（2026-10-31・push の前）

### commit の関門（exp155 の 1〜9 ＋ 10・速さはゆるめ = ユーザーの方針）

- 1: **variant 0（= 新しい候補）で起動**・sha 59b22adf0ecc・rank 16・served q27b_base・起動 1 回
- 2・3・5・6・7・8・9: exp155 と同じ
- 4（ゆるめ）: running ≥ 16 の生成 tok/s の中央値 ≥ **0.90 × exp155（357.8）= 322**・未学習の解析 ≥ 0.70
- 10: vLLM のログに `Using local argmax reduction` が 4 行（4 rank）・`env_probe.json` で vLLM の worker に `NCCL_BUFFSIZE=1048576` が届いた（候補 ① で上がったとき）
- 記録（判定にしない）: tok/s ÷ exp155・受理率・KV・起動の秒数・共通のキーの上限 / 当たり。commit 1 本の tok/s では +2.5% を読めない（exp137 の揺れの幅）

### Submit（11-01 の枠）の読み

- exp155 のスコアが通常の帯（44.86 ± 4）で返ったら Submit。Timeout なら見捨てを 11.15h に戻した版で出す（`ABANDON_PID1_H` を変えずに base に落とす = 差し込みを外す）
- 点: exp127 / exp155 との差が ±4 の中なら読まない（速さの得の見込みは ~+0.6 点 = 分解能の下）

### 写らないもの

- 12h の後半（同時が減る・長い文脈）での A と BUFFSIZE の効き・後半の山のメモリ
- A が LoRA ＋ MTP で draft のトークンを変えないこと（ソースの読みと、exp148 の greedy probe = target の出力が P と同じ・LoRA なし）

## 実施前レビュー

- pre-run-reviewer（10-31）: **投入可・🔴 0**。他のコードは「候補 0 = MTP」を前提にしていない（同時数は実際に上がった候補の値）・起動時に例外を出す検査（probabilistic の draft・get_top_tokens の有無・adaptive verification）はどれも当たらない・LoRA は target の logits_processor だけを包み、draft は素の ParallelLMHead を共有 → A の draft の意味は変わらない・同着は rank の小さい方 = full gather の argmax と同じ。CPU スモーク（偽の Popen）で ①起動 → ① ／①が落ちる → 次 ／再起動 → 次から、を確かめた
- 🟡 2 件を直した: ①BUFFSIZE が worker に届いたかを測る計器が無い → commit だけの `env_probe` を足し、関門 10 をそれで読む ②2 因子が 1 つの候補 → 「A だけ」の候補を間に挟んだ（① が落ちても A は残る）。🟢 解析は `vllm_0_1.log` の決め打ちでなく `SERVER["log"]` を読む（解析を書くときに直す）
- 訂正: exp148 の A は LoRA 入りで起動していた（上の grep の行）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| commit v1 | kernel `hiranorm/arc-agi2-exp156-speed-l4` version 1 | **10-31 03:44:31 UTC（epoch 1793418271）push**（ユーザー「push して良い」）→ **COMPLETE（ログの終わり 5,334 s）・関門 1〜10 通過**・出力は `runs/commit_v1/` |

## commit の結果（2026-10-31・`runs/commit_v1/`・[analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json`）

| 関門 | 結果 | 判定 |
|---|---|---|
| 1 variant・LoRA | **variant 0 = 候補 ①（MTP 2 ＋ A ＋ env NCCL_BUFFSIZE）で起動 1 回**・LoRA の引数あり・sha 59b22adf0ecc・rank 16・served q27b_base | ✅ |
| 2 LoRA が効く | lp_diff +89.7（同じ run の床 0.00・生成 32 トークンは base ≠ adapter・base = base2） | ✅ |
| 3 errors | 要求 0・rescue 0（発火 2・解析 2）・short_room 0・tail 0 | ✅ |
| 4 速さ・解析（ゆるめ） | running ≥ 16 の tok/s 中央値 **376.2**（≥ 322）・未学習の解析 18 / 19 | ✅ |
| 5 fill | 発火 7・完了 7・errors 0 | ✅ |
| 6 版 | 起動ログの v0.32.0 | ✅ |
| 7 プロンプト | n_tokens_full 1,342・ids が exp140 と同じ | ✅ |
| 8 見捨ての差し込み | ok・PID 1 の年齢 20.6 s・abandon_h **11.7915** = 11.80 − (20.6 + 10) / 3600 | ✅ |
| 9 ログの起点 | `abandon_pid1` の行の time 20.60 s 対 PID 1 の年齢 20.6 s | ✅ |
| 10 A と BUFFSIZE | `Using local argmax reduction` が 4 行（TP0〜3・`speculator.py:424`）・env_probe（probe の thread の起動から health が通るまで 780 s）で Worker_TP0〜3 の全部に `NCCL_BUFFSIZE=1048576`（/proc の environ に在ることまで。NCCL が 1 MiB を採用したかは NCCL_DEBUG を切っていて写らない） | ✅ |

**記録（判定にしない）**
- tok/s 376.2 は関門 4 の床 322 を通過（**効果は読めない**）。並べると exp127 366.1・exp140 374.2・exp155 357.8・exp156 376.2（exp155 の 1.051 倍）・Running = 21 の層だけで 368.7 / 377.3 / 367.2 / 384.0。**この 4 本には同じ構成の反復が無い**（exp140 は sft132・exp155 / 156 は sft126・見捨ての差し込みの有無も違う）→ commit の tok/s の run 間の揺れは測れておらず、A ＋ BUFFSIZE の +2.5% 級は読まない（事前登録どおり）。言えるのは「大きな速度の低下は無い」まで（SOFT・Running = 21 の中央値が先行 3 本を下回らない）〔即時監査で訂正: 最初「exp140 と exp155 は同じ構成で 0.956」と書いたのは誤り〕
- 受理率 0.689（exp155 0.678・exp140 0.708）・KV 1,108,097（同じ）・起動 530 s（同じ）・preempt 0
- lp_diff 89.7 は 4 本で最小（exp127 104.5・exp140 120.6・exp155 107.6）。同じ run の中の床は 4 本とも 0.00。同じ sft126 の 3 本で adapter の和は −877.8〜−880.5（幅 2.7）と揃い、**下がったのは全部 base の側**（exp155 比 base +16.1・adapter −1.7）。起動間の雑音の見積もり（トークンごとの差の sd ≈0.40 → 和で ≈6.5）に対し z ≈ +2.5・先行の幅の外。処理の無い exp140 → 155 でも base が −12.75 動いた先例はある → **原因は未分離（起動間の数値の揺れか、BUFFSIZE が唯一の all-reduce の経路 PYNCCL のチャンクと加算の順を変えたか）**。関門 2 は余裕で通過し、点の主張ではないので採否は変わらない〔即時監査で訂正: 最初「揺れの中」「A は target に触れない」で片づけたのは、2 因子のうち BUFFSIZE を落としていた〕
- 共通の 26 キー: 上限 10（exp155 10・exp140 9・exp127 8）・当たり **8**（exp155 5・exp140 7・exp127 5）。全 31 キー: 当たり 8。思考の長さは exp155 と比べて短い 9・長い 10（符号の偏りなし）。**これで出す / 出さないを決めない**
- 上限の本の答えの length: 0 / 11
- 全キーを見捨ての前に終えた（stopped なし・見捨て 0・fill の最後の cap 18,389）→ この commit では見捨ての後の時間は測れていない（exp155 で +31 s）
- push → PID 1 = 1,693 s（exp155 1,756 s）

**判定: 関門 1〜10 を通過 → 11-01 の枠で Submit の候補**（exp155 が Timeout なら、事前登録どおり見捨てを 11.15h に戻した版を出す）

## 即時監査（agent・2026-10-31）

en-auditor が analyze_commit.py を再実行（analysis.json とバイト一致）・running ≥ 16 の tok/s の中央値を vLLM のログから独立に再計算して一致。関門 1〜10 と判定「11-01 の Submit の候補」は一次データで再現された

| 指摘 | 処置 |
|---|---|
| 「exp140 と exp155 は同じ構成で 0.956」は誤り（adapter が sft132 と sft126・見捨ての有無も違う）。4 本に同じ構成の反復は無く、run 間の揺れは測れていない | **受け入れ** → 記録の行を直した。「+2.5% は読めない」は残る（根拠が「揺れの幅の中」→「揺れが測れていない」） |
| 見出しと handoff に「1.051 倍」だけが載っている | **受け入れ** → 見出し・handoff・results を「床 322 を通過・効果は読めない」に |
| lp_diff 89.7 を「揺れの中」とし、A だけに触れて BUFFSIZE を落とした（BUFFSIZE は唯一の all-reduce の経路 PYNCCL に効く・base の和は z ≈ +2.5 で先行の幅の外） | **受け入れ** → 「原因は未分離（起動間の揺れか BUFFSIZE か）」に直した。採否は変わらない（関門 2 は余裕で通過・点の主張ではない）。帰属の追試（BUFFSIZE だけ外して preflight の base の和を比べる）は最終日の枠に見合わず保留 |
| env_probe の 780 s の起点は probe の thread の起動（main より前）・測ったのは environ に在ることまで | **受け入れ** → 関門 10 の行の表現を直した。次に BUFFSIZE を測るときは NCCL_DEBUG=INFO の採用値で |
| 確かめられなかった: rerun で候補 ① が同じように起動するか・12h の後半の速度とメモリ・exp148 の前提そのもの | 未検証として扱う（写らないものは事前登録にも明記済み） |

