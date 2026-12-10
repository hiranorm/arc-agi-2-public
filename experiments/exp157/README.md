# exp157 — exp156 の LoRA を FP8 の重みに焼き込む（`--enable-lora` を外して LoRA の kernel ~4.7% / 歩を消す）（CPU で焼き込み → L4×4 commit → Submit）【10-31 焼き込み（400 tensor・retention 0.994〜1.009）・生成・CPU テスト all ok・事前登録 → 実施前レビュー 投入可（🔴 0・🟡 3 を直した）→ dataset ready → 06:58 UTC commit push（v1）→ commit 関門 1〜10 全部通過・ただし起動 +580 s（dataset = GCSFUSE）と lp −12 → v2（Kaggle Models）: 起動 410 s に直った・関門 2 の lp −899.1 は窓の外だが関門に分解能が無かった（即時監査）→ **11-01 は exp157 v2（ユーザー・事前登録から外れる）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp156](../exp156/README.md): exp155 ＋ A（use_local_argmax_reduction）＋ NCCL_BUFFSIZE・commit で関門 1〜10 通過・11-01 の Submit の候補
> - [exp148](../exp148/README.md) の profiler（`~/exp148_prof_tmp/prof_*/rank*.profiler_out.txt`）: LoRA の kernel（`_lora_shrink` ＋ `_lora_expand` ＋ `vllm::lora_*`）は同時 20 の 1 歩 105〜108 ms のうち 4.9〜5.1 ms = **4.6〜4.8%**（腕 4 つ × rank 4 つで揃う）・同時 6 で 5.7〜6.0%
> - [exp126](../exp126/README.md) の sft126（sha 59b22adf0ecc・r 16・α 32・bf16 の `Qwen/Qwen3.8-27B` の上で学習）
>
> 方向: ユーザー（10-31）「今のアーキテクチャを伸ばす方向はやる」「LoRA マージは得がそもそもないのであればやらないで」→ 上の profiler の計算で得あり →「それで進めよう」
>
> 既存記録の grep（`grep -rniE "マージ|merge|merged" wiki/experiments/ideas.md wiki/experiments/results.md`）: exp033（マージ → FP8 は未測定）・ideas の 27B の LoRA の罠（merge で mtp.* が消える・Unsloth の FP8 は linear_attn を除外）・exp122 / exp133（Spark の bf16 の merge）。**27B の FP8 に焼き込んで本番に入れた記録は無い**。MTP の学習し直しは exp105 で検証済み（受理長 +0.0022）なので、この実験には入れない（10-31 の判断・ideas）

## 焼き込み（[merge_lora_fp8.py](merge_lora_fp8.py)・このマシンの CPU・[test_merge.py](test_merge.py) all ok）

- 公式 FP8 = HF `Qwen/Qwen3.8-27B-FP8`（rev 017b9c7・層ごとの 66 ファイル = Kaggle の `mikedan7/qwen3-8-27b-fp8-official` と同じ並び）。adapter の対象（全注意の q / k / v / o・GDN の in_proj_qkv / in_proj_z / out_proj・MLP の gate / up / down・64 層で 400 tensor）は全部 FP8 E4M3 の 128 × 128 ブロック・scale は BF16
- **公式の量子化の式を突き止めた**（層 3 の k_proj）: bf16 の W を BF16 の scale で割ると公式と 98.4% 一致・**float32 の amax / 448 で割ると 99.9%**（保存の scale = BF16(amax / 448) は 100% 一致）。残りの ~0.1% は式を変えても動かない（公式の元が bf16 より細かい公算）
- 焼き込み: q = fp8(clamp((W_bf16 + ΔW) / (amax_block(W_bf16) / 448), ±448))・**scale は公式のまま**・ΔW = 2.0 · B·A（float32）。FP8 の重みに直接足す経路は、公式の値が既に格子の上にあるので ΔW の大半が丸めで消える（ideas 10-31）→ 使わない
- bf16 の W は shard の header から位置を出して、必要な tensor だけ HTTP の range で取る（~43 MB/s・1 層 ~20 s）。出力は公式の層ファイルの全 tensor を、対象の weight だけ差し替えて書く
- tensor ごとの検算（`~/exp157_merge_tmp/out/report.json` → `runs/merge_v1/report.json`）: g1_exact（同じ式で W_bf16 だけを量子化 = 公式との一致）・scale_eq・retention = ⟨dq(焼き込み) − dq(公式), ΔW⟩ / ‖ΔW‖²・flip（公式から値が変わった要素）・rel_noise
- 試しの 2 層（層 3 = 全注意・層 0 = GDN）: g1 0.9986〜0.9994・scale_eq 1.0・**retention 0.994〜1.006**・flip 7〜12%・rel_noise 3.5〜4.8（要素ごとの量子化の雑音は ΔW の ~4 倍 = FP8 の刻み ~6% × |w| ≫ |ΔW|。公式の FP8 が bf16 の base を近似するのと同じ精度で、adapter 入りの重みを近似する形）

## 設計（[build_merged.py](build_merged.py) → `notebooks/exp157_merged_l4.ipynb`・kernel `hiranorm/arc-agi2-exp157-merged-l4`）

- exp156 の notebook との差（[test_exp157.py](test_exp157.py) all ok）: INTRO・cell 13 の main の直前（SPEED_BLOCK の後）に MERGE_BLOCK（追加だけ）・metadata は slug と dataset（`hiranorm/arc2-exp157-q27b-sft126-merged-fp8`）を 1 つ足す
- MERGE_BLOCK:
  - `/tmp/q27b_merged` に公式の dir の全ファイルを symlink・`layers-N.safetensors` の 64 本だけ焼き込み版へ（manifest の adapter の sha・本数・大きさ・safetensors の header のキー / dtype / 形が公式と同じことを assert）
  - 起動の候補 = **焼き込み版 × exp156 の 6 候補**（LoRA の 7 引数だけ外す・served-model-name q27b）＋ **予備 = 今の LoRA の経路 × 6 候補**（env の印 Q27B_MDIR / Q27B_SERVED で、Popen の手前で vllm serve の dir と served-model-name を差し替える）
  - 準備のどこかで例外 → 何も変えない（exp156 と同じ）。テストで sha 違い・header 違いの両方を確かめた
  - commit だけ: 上がったら LoRA の preflight と同じ 255 トークンの prompt_logprobs（q27b・2 回）と温度 0 の 32 トークン → `merge_preflight.json`。LoRA の preflight の thread は q27b_base が無いので失敗して記録だけ残る（害なし）
- 費用: dataset ~25 GB の upload ・commit ~1.5h → L4×4 のクォータ ~3h

## 事前登録（2026-10-31・push の前）

### commit の関門（exp156 の 1〜10 を焼き込み版に読み替え ＋ 11）

- 1: **variant 0（焼き込み版 ＋ A ＋ BUFFSIZE）で起動 1 回**・`LOG["merged"].ok`・起動ログの non-default args に lora が無い
- 2（焼き込みが効いている）: `merge_preflight` の lp_sum（merged）が **[−895, −865]**（sft126 の LoRA の経路の 3 本 = −877.8 / −879.5 / −880.5・素は 4 本で −969〜−985）・merged2 − merged の床 ≈ 0・ids が exp156 の lora_preflight と同じ（n_tokens_full 1,342）
- 3・5・6・8・9・10: exp156 と同じ（errors 0・fill errors 0・v0.32.0・見捨ての差し込み・ログの起点・A の 4 行と BUFFSIZE）
- 4（ゆるめ）: running ≥ 16 の生成 tok/s の中央値 ≥ 322・未学習の解析 ≥ 0.70
- 記録（判定にしない）: tok/s ÷ exp156（見込み ×1.05 だが、同じ構成の反復が無く commit 1 本では読めない = exp156 の即時監査）・KV の容量（LoRA の確保が消えた分）・受理率・共通のキーの上限 / 当たり

### Submit（11-01 の枠）の読み

- 関門を全部通れば **exp156 の代わりに exp157 を出す**（exp156 ＋ 焼き込み = 同じ答えの分布の近似 ＋ 速い）
- 関門 2 が外れたら（焼き込みが LoRA の経路と違う振る舞い）exp156 を出す。関門 1 で予備に落ちたら、それは exp156 と同じなので exp156 を出す
- exp155 が Timeout で返ったら、事前登録どおり見捨てを 11.15h に戻す（exp157 の差し込みを外す版を作る）
- 点: exp127 / exp155 / exp156 との差が ±4 の中なら読まない（速さの見込み ~+1 点 = 分解能の下）

### 写らないもの

- 長い思考（数万トークン）での焼き込み版と LoRA の経路の違い（関門 2 は 255 トークン・commit の 31 キーの当たりは揺れが大きい）
- 12h の後半の速さとメモリ・rerun での起動

## 実施前レビュー

- pre-run-reviewer（10-31）: **投入可・🔴 0**。独立に層 3 の k_proj を再計算して出力と byte 一致・触っていない tensor は HF rev 017b9c7 と byte 一致・dequant の向き（w8 × scale）を確認。(W + ΔW) に対する相対誤差は焼き込み 0.026492 対 LoRA の経路 0.026493（同じ精度）
- 🟡 3 件を直した: ①manifest を作る工程が無い → [make_manifest.py](make_manifest.py)（report の基準を assert・adapter のファイルを dataset に入れない）②Kaggle の公式と HF rev 017b9c7 が同じかを見ていない → notebook で、焼き込みで触っていない tensor（norm・scale など 464 本）を公式と byte で照合し、違えば LoRA の経路へ ③予備の LoRA で起動するとログの launch の行が差し替え前の cmd → shim が実際に渡した cmd を `LOG["merged"]["popen"]` に。🟢 preflight の variant を最後にも読む（関門 2 は merged_server を条件に入れてある）。テストに「触っていない tensor が違う → 何も変えない」を足した（all ok）
- 確かめられなかった（未検証のまま）: vLLM 0.32 が /tmp の symlink の dir を読めるか（commit で見る）・LoRA を外した経路の 12h の後半のメモリ・vLLM の LoRA が GDN の in_proj_qkv / z に PEFT と同じ意味で当てていたか（関門 2 で差として出る）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| merge_v1 | 64 層の焼き込み（このマシン・~22 分）→ [make_manifest.py](make_manifest.py) の検算を通過 | **完了**: 400 tensor で g1 0.9985〜0.9995・scale_eq 1.0・**retention 0.994〜1.009**・flip ≤ 0.146・64 本 24.4 GB → `runs/merge_v1/`（report.json・exp157_manifest.json） |
| dataset | `hiranorm/arc2-exp157-q27b-sft126-merged-fp8`（private） | 10-31 06:44〜06:57 UTC upload（~42 MB/s）→ **ready**・66 ファイル（64 層 ＋ manifest ＋ report） |
| commit v1 | kernel `hiranorm/arc-agi2-exp157-merged-l4` version 1 | **10-31 06:58:10 UTC（epoch 1793429890）push**（ユーザー「push して良い」）→ COMPLETE（log_end 5,438 s）→ 出力を `runs/commit_v1/`・解析 `runs/commit_v1/analysis.json` |
| models | Kaggle Models `hiranorm/arc2-exp157-q27b-sft126-merged-fp8`（private）・instance `merged-a`（層 0〜31 ＋ manifest ＋ report・34 本）・`merged-b`（層 32〜63 ＋ 目印・33 本）・どちらも版 1 | 10-31 09:2x〜09:37 UTC upload（1 回目の 1 instance 66 本は 50 本の上限で作られず） |
| commit v2 | 置き場を Models に（v2 の節）・kernel version 2 | 10-31 09:38 UTC（epoch 1793439480）push（ユーザー「返ったら push して良い」）→ COMPLETE（log_end 5,253 s）→ `runs/commit_v2/`・`analyze_commit.py v2` → `runs/commit_v2/analysis.json` |

## 結果（commit v1・2026-10-31・[analyze_commit.py](analyze_commit.py) → `runs/commit_v1/analysis.json`）

### 事前登録の関門: 1〜10 全部通過

| 関門 | 結果 |
|---|---|
| 1 | variant 0 = 焼き込み版（`/tmp/q27b_merged`・served q27b・LoRA の引数なし）＋ A ＋ BUFFSIZE で起動 1 回・`LOG["merged"].ok`（manifest の sha・64 本・header・焼き込みで触っていない 848 tensor〔層ファイルの scale・norm など対象の 400 本以外の全部〕の byte 照合を通過） |
| 2 | merge_preflight の lp_sum **−891.5**（merged2 も −891.5・床 0）∈ [−895, −865]・merged_server・variant_end 0 |
| 3・5 | errors 0・rescue 2 本は全部 parse・short_room 0・fill 4 / 4 で errors 0 |
| 4 | running ≥ 16 の生成 tok/s 中央値 **385.7**（床 322）・未学習の解析 14 / 16 |
| 6・8・9・10 | v0.32.0・見捨て abandon_h 11.7936（pid1_age 12.8 s）・ログの起点 = PID 1・A のログ 4 行・BUFFSIZE は TP0〜3 |
| 7 | n_tokens_full 1,342・ids は exp127 / exp155 / exp156 の lora_preflight と同じ |

### 関門の外で見つかったこと（事前登録に無い・採否に効く）

- **起動 1,110 s（exp156 は 530 s・+580 s）**。内訳: 重みの読み込みが **727 s**（exp156 は 44 s・exp155 は 35 s）。66 本を一様に ~11 s / 本（~34 MB/s）。**機序はログに出ている**: 焼き込み版の置き場（dataset）は `Filesystem type for checkpoints: FUSE.GCSFUSE` で、vLLM は `Auto-prefetch is disabled`（NFS / Lustre のときだけ自動で page cache に先読みする）。公式のモデル（Kaggle Models）は NFS で先読みあり。既知の罠（[discussion 751344](../../wiki/research/competition/discussion.md)・ホストは重みを Kaggle Models に置くよう勧めている・[exp117](../exp117/README.md) は NFS で prefetch を強制して ~100 倍遅かった）を設計の時に引いていなかった。graph の capture（53 s 対 77 s）と compile（58 s 対 109 s）は LoRA が無い分だけ短い。rerun で読みの速さが同じかは分からない（未検証）。**悪い側のリスク**: dataset の cache は region によって不安定だった報告がある（875〜1,300 s・1 shard 2h の例）。launch の timeout 2,099 s に対して commit は 1,110 s で、rerun で 2 倍遅いと焼き込み版の 6 候補を順に読み直してから LoRA の予備に落ちる経路があり、損失は時間単位になりうる
- **lp は LoRA の経路より −11〜−14 nats（255 トークン）**。焼き込み版と exp127 / exp155 / exp156 の adapter の差は −11.0 / −13.7 / −12.0・トークンごとの |差| > 1 が 12〜16 個・Σ|差| 56〜63。**adapter どうしの起動間の揺れ**は和 ±3（−2.7〜+1.7）・|差| > 1 が 3〜4 個・Σ|差| 26〜30 → 焼き込み版は揺れの外で少し遠い。同じ sft132 の 2 起動（exp134 / exp140）も和 −3.2・|差| > 1 が 5 個・Σ 28.7 で、LoRA の経路の揺れは ≤ 3.2 nats。一方、base どうし（7 起動・21 対）は和 −16.1〜+12.8・|差| > 1 が 3〜10 個・Σ 35〜53 で、**和だけなら −12 は base の揺れの中**（|差| > 1 の個数 12〜16 は base の最大 10 より多い）。焼き込み版は 1 起動だけで、LoRA を外したサーバ自身の揺れは測っていない。**1 プロンプトで LoRA の経路から −12 nats ずれた（adapter の利得 90〜107 の 11〜13% に当たる量）。良し悪しの向きは未定**: 重みの上では焼き込み（0.026492）も LoRA の経路（0.026493）も W + ΔW から等距離で、sft126 は bf16 の上で学習したので、どちらが学習時のモデルに近いかは 1 プロンプトの lp からは決まらない
- 速さ: tok/s ÷ exp156 = **1.025**（見込み ×1.05 の半分・同じ構成の反復が無く読めない）・KV **1,205,157 トークン（exp156 の 1,108,097 の +8.8%）**・受理率 0.685（exp156 0.689）
- 共通 26 キー: 当たり 6（exp156 8・exp155 5・exp127 5）・上限 10（exp156 10）・思考の中央値 54,467（exp156 50,183）・exp156 より短い 10 / 長い 8 → 判定にしない

### 読み

- 正味の時間（**dataset に置いた今の形に限る**）: 速さ +2.5%（読めない）・KV +8.8%（preempt が減る向き）の得に対し、起動 +580 s = 見捨て 11.80h までの生成時間の ~1.4% を失う。期待値はほぼ 0 で、分解能（±4）の遥か下。+580 s は焼き込みそのものではなく置き場（GCSFUSE）の性質
- 焼き込みは LoRA の経路の「同じ答えの分布の近似」と事前登録したが、lp で LoRA の経路の揺れの外の差（利得の 11〜13% 分・向きは未定）が出た。点への向きは分からない（lp は点の代理にならない: exp140 の adapter は lp −852 で最良だったが LB は悪かった）
- **→ 11-01 は事前登録の読み（exp157）から外れ、exp156 を勧める**（SOFT・関門に入れていなかった起動時間と lp の距離が、得の見込み ~+1 点を消した）。外れる理由は、関門を「起動できるか」「効いているか」で組み、起動の所要時間と「LoRA の経路との距離が揺れの中か」を入れていなかったため
- 再開の条件: ①焼き込み版を **Kaggle Models** に置く（NFS ＋ vLLM の自動先読み = 公式の重みと同じ読み方・upload ~10 分 ＋ commit ~1.5h で確かめられる）②lp のずれの帰属を 1 因子ずつ切る: (a) ΔW = 0 で自前に量子化し直した base の lp を公式の base と比べる（丸めの実現の差 = flip 7〜15% の効果）(b) GDN の in_proj_qkv / in_proj_z だけ焼き込みから外す（vLLM の LoRA が PEFT と同じ意味で当てているかの未検証点）(c) 焼き込み版をもう 1 回起動して自身の揺れを測る。①だけでは lp のずれ（向き未定）が残る

## 即時監査（en-auditor・2026-10-31）

| 指摘 | 処置 |
|---|---|
| 関門 1 の「464 tensor」は一次データでは n_untouched_same = **848**（層ファイルの対象 400 本以外の全部） | 受け入れ → 本文を 848 に（実施前レビュー節の 464 は当時の記録として残す） |
| 起動が遅い機序は「冷えた mount」ではなく、**置き場が FUSE.GCSFUSE で vLLM の自動先読みが無効**（ログに直接ある）。既知の罠（discussion 751344・Kaggle Models の勧め・exp117）を引いていない | 受け入れ → 機序を書き換え・再開条件 ① を「Kaggle Models に置く」に差し替え |
| rerun で悪い側に振れるリスク（timeout 2,099 s 対 1,110 s・region の IO 不安定）が抜けている | 受け入れ → 1 行足した（exp156 を勧める側が強くなる） |
| base どうしの揺れの範囲が一部の対だけ（7 起動・21 対では和 −16.1〜+12.8）。和だけなら −12 は base の揺れの中 | 受け入れ → 範囲を直し、LoRA の経路の揺れ（2 adapter・≤ 3.2）と分けて書いた |
| 「利得の ~11% を失った」は LoRA の経路を正解と置いた言い方・数字は 11〜13%・向きは未定 | 受け入れ → 「ずれた・向きは未定」に書き直し |
| 再開条件 ②「0.1% の不一致」は帰属の飛び（flip 7〜15% の丸めの実現と、GDN の LoRA の当て方が先の候補） | 受け入れ → 1 因子ずつ切る 3 つの追試に差し替え |
| 「正味 0」の適用範囲を dataset に置いた今の形に限る | 受け入れ → 本文に明記 |

## v2: 置き場を Kaggle Models に替える（2026-10-31・ユーザー「進める」）

- 差: 焼き込み版の 64 本 ＋ manifest ＋ report を Kaggle Models `hiranorm/arc2-exp157-q27b-sft126-merged-fp8/PyTorch/merged/1`（private）に置き、kernel の metadata は dataset の代わりに model_sources に足す。notebook の中身（MERGE_BLOCK・起動の候補・予備・preflight）は v1 と同じ（manifest は `/kaggle/input/**` で探す）。vLLM は自然順で最初のファイル（`layers-0`）の realpath で FS を判定するので、Models（NFS）なら全体を自動で先読みする
- [test_exp157.py](test_exp157.py) all ok（偽の /kaggle/input で焼き込み版を Models の階層に置いて通す・metadata の差は model_sources だけ）
- 既存記録の grep（`grep -rlnE "Kaggle Models|GCSFUSE|safetensors-load-strategy" wiki/ <memory>/`）: discussion 751344（ホストが Models を勧める・Models に上げ直すと NFS で mount された報告）・exp117（NFS で prefetch を強制して ~100 倍遅い）・ideas（Spark の重みを Models に移した前例）

### 事前登録（v2 の commit・push の前）

- 関門 1〜10: v1 と同じ
- **関門 11（置き場）**: vLLM のログに `Filesystem type for checkpoints: NFS` と `Prefetching checkpoint files into page cache started`・`Loading weights took` ≤ 120 s・server up ≤ 600 s（exp156 530 s）
- 記録（判定にしない）: merge_preflight の lp を v1（−891.54）と並べる = **LoRA を外したサーバ自身の起動間の揺れ**（即時監査の追試 (c)）。|v2 − v1| が 3 以下なら焼き込み版の −12 は LoRA の経路の揺れ（≤ 3.2）と同じ物差しで「外」、5 を超えるなら −12 の一部は起動の揺れ
- Submit（11-01）の読み: 関門 1〜11 を全部通れば exp157 v2 を出す（ユーザーの選択。lp のずれの向きは未定のまま）。関門 11 が外れる（GCSFUSE か読み込み > 120 s）か、予備の LoRA で起動したら exp156
- 実施前レビュー（pre-run-reviewer・10-31）: **🔴 0**（コード）。前提の 🔴 = Models の instance が upload の途中で 404 → upload の `exit 0` と `instances get` の版 1 を確かめてから push。🟡 1 を直した: commit だけ、焼き込み版の準備に失敗したら止める（LoRA の経路で 1.5h 走らせない・rerun の挙動は v1 と同じ・テストに足して all ok）。🟢 LOG のキー名 `dataset_dir` は analyze が読んでいないのでそのまま。確かめられなかった: 自前の private な Models が NFS で mount されるか（関門 11 で測る）
- **1 instance は 50 ファイルまで**（`instances create` は 66 本を上げた後に "The file count exceeds the maximum of 50" で作らず、CLI は exit 0）→ 2 instance に分けた: `merged-a`（層 0〜31 ＋ manifest ＋ report）・`merged-b`（層 32〜63 ＋ 目印 exp157_part.json）。層ファイルは 2 つの dir のちょうど 1 か所から探す。再レビュー（pre-run-reviewer）: **投入可・🔴 🟡 0**（条件 = 2 instance の版 1 を確かめてから push）。テストに b が欠けた場合の fallback を足した（all ok）
- 写らないもの: rerun で Models がどう mount されるか（公式の重みは Models で rerun も通っている = exp127 以降）・長い思考での焼き込みと LoRA の経路の差

## 結果 v2（commit v2・2026-10-31・`analyze_commit.py v2` → `runs/commit_v2/analysis.json`）

| 関門 | 結果 |
|---|---|
| **11（置き場）** | **通過**: `Filesystem type for checkpoints: NFS`・自動先読み（21.6〜36.5 s で完了）・**重みの読み込み 28.9 s**（v1 726.7 s）・**起動 410 s**（v1 1,110 s・exp156 530 s） |
| **2** | **外れ**: merge_preflight の lp_sum **−899.05**（merged2 も同じ・床 0）・窓 [−895, −865] の外。ただし焼き込み版の 2 起動の平均は **−895.3** で窓の下端に重なり、v1 の通過と v2 の外れは起動の揺れ（7.5）の中の差 = 関門 2 には焼き込み経路を判別する分解能が無かった（窓を LoRA の経路の揺れ ≤ 3.2 で作ったため）。名目の「焼き込みが効いている」は成立（base の 7 起動の平均 −977.2 より 78 上 = adapter の利得の ~84%） |
| 1・3〜10 | 通過（variant 0 = 焼き込み版・errors 0・rescue 5 / 5・fill 12 / 12・tok/s 385.7・未学習の解析 19 / 23・見捨て・A ＋ BUFFSIZE） |

- **焼き込み版の起動間の揺れ**（即時監査の追試 (c)）: v2 − v1 は和 **−7.5**・|差| > 1 が 6 個・Σ|差| 28.7。Σ|差| と個数は LoRA の経路の揺れ（Σ 25〜30・3〜5 個）と同じ桁だが、和の振れは LoRA の経路（≤ 3.2）より大きく、base どうし（−16.1〜+12.8）の範囲に入る
- **事前登録の読み（|v2 − v1| > 5）を当てると: v1 の −12 の一部は起動の揺れ**。焼き込み経路の揺れは LoRA の経路（≤ 3.2）より大きく、v1 の 1 起動から「揺れの外」と読んだのは言い過ぎだった
- その上で: 焼き込み版 v2 と LoRA の経路（exp127 / exp155 / exp156）の差は和 −18.6 / −21.3 / −19.5・Σ 50〜56。2 起動の平均の差は **−16.0**。焼き込み経路の揺れを base の経路（7 起動・sd 6.1）と同じと仮定すると SE ≈ 4.4 で ~3.6 倍（焼き込み経路の揺れ自体は n = 2 で推定できていない）。距離で見ると同じ経路どうし Σ 25〜30・経路をまたぐと 50〜63 で、別の経路であることと整合する（base どうしの Σ 35〜53 の上端とは重なる）。符号が 2 / 2 で揃ったこと自体は弱い（p = 0.5）。**言えるのは「1 プロンプトの lp で系統的に低い公算」まで**で、点への向きは未定
- 計器の交絡（未分離）: lp を測った時の負荷が run ごとに違う（exp155 は生成の開始前の空の状態・他は同時 21 の生成の最中）。「起動間の揺れ」に batch の構成の違いが混ざりうる。merged と merged2 の一致（床 0）は連続した 2 リクエストどうしの話
- 記録（判定にしない）: tok/s 385.7（v1 と偶然同じ値・区間数 464 対 410・running 0 の中央値 379.6 対 378.9）・KV 1,205,157・受理率 0.683・キー 37（v1 27・exp156 31 = 起動が 700 s 速い分）・共通 26 キーの当たり 7（exp156 8）・上限 12（exp156 10）

### 読み（事前登録どおり）

- **関門 2 が外れた → 11-01 は exp156**（事前登録の Submit の読みに従う）。置き場の問題（関門 11）は Kaggle Models で解けた（起動は exp156 より 120 s 速い・1 起動）。関門 2 の合否はコイン投げに近いので、採否を支えるのは「LoRA の経路から 1 プロンプトの lp で系統的に低い公算（−16 ± 4.4 の仮定つき）」と、**向き未定のずれを LB で検証済みの経路より選ばないというリスク選好**で、ずれが点に害を出す証拠ではない
- 閉じる範囲（SOFT）: 「bf16 ＋ ΔW を公式の scale で FP8 に量子化し直して焼き込む」形は、締切までの提出に入れない。速さの得（tok/s は焼き込み版の 2 起動で 385.7 に揃ったが exp156 側が 1 起動で読めない・KV +8.8%・起動 −120 s）は、LoRA の経路とのずれ（向き未定）を選ぶ根拠にならない
- 再開の条件: lp のずれの帰属を 1 因子ずつ切る（v1 の再開条件 ② の (a)(b) ＋ (d) ブロック FP8 の経路では活性化も 1 × 128 で FP8 に量子化されるので、焼き込みでは ΔW の項も FP8 の活性化を通る〔LoRA の経路は bf16 の x〕）。lp の測定は負荷を揃える（生成の開始前に測る）。**ただし lp は点の代理にならないので、帰属が分かっても採否は決まらない** —— 採否には同じ枠での点の比較（提出 2 本・分解能 ±4 で読めない公算が高い）が要る。締切までに GPU の枠で測る価値は低い

## 即時監査 v2（en-auditor・2026-10-31）

| 指摘 | 処置 |
|---|---|
| **事前登録の読みを結果の後に差し替えた**: |v2 − v1| = 7.5 > 5 は「−12 の一部は起動の揺れ」と読むと決めていたのに、「向き 2 / 2」「近似とは言えない」に置き換えた | 受け入れ → 事前登録の読みを明記し、その上で 2 起動の合算（−16.0・SE 4.4 の仮定つき）を書き分けた。results・handoff の「2 起動とも低い側」も直した |
| 関門 2 には焼き込み経路を判別する分解能が無い（2 起動の平均 −895.3 が窓の下端に重なる・通過 / 外れはコイン投げ）。名目の「焼き込みが効いている」は成立（base より 78 上） | 受け入れ → 表に明記。採否は事前登録に従い exp156 のまま、根拠を「系統的に低い公算 ＋ リスク選好」と書いた（害の証拠ではない） |
| 計器の交絡: lp を測った負荷が run ごとに違う（exp155 は空・他は生成の最中） | 受け入れ → 本文に未分離として明記・再開条件に「負荷を揃える」 |
| 再開条件は lp の帰属しか測らず、点を測る手が無い | 受け入れ → 「帰属が分かっても採否は決まらない・点の比較が要る」を明記 |
| 帰属の候補の漏れ: ブロック FP8 の活性化の量子化を ΔW の項も通る | 受け入れ → 再開条件 (d) に足した |
| 先読みの完了は 21.6〜36.5 s（TP1 36.5 s） | 受け入れ → 直した |
| v1 と v2 の層ファイルが byte で同じかは kernel では照合していない（大きさと header だけ） | 保留 → 同じローカルの出力（hardlink・同じ inode）から上げたので同じ公算が高い。kernel の中での sha の照合は未検証として残す |

## 11-01 の Submit の決定（2026-10-31・事前登録から外れる）

- **exp157 v2 を出す**（kernel `hiranorm/arc-agi2-exp157-merged-l4` version 2 = commit で検証した状態そのもの）。事前登録は「関門 2 が外れたら exp156」だった
- 外れる理由: 即時監査で関門 2 に焼き込み経路を判別する分解能が無いと分かった（2 起動の平均 −895.3 が窓の端）。exp156 を選ぶ理由として残ったのは「向き未定のずれを避ける」リスク選好で、却下の 4 理由（負ける / 天井 0 / 検証不能 / 期限）のどれでもない。焼き込みの得（起動 −120 s・KV +8.8%）は小さいが確か。exp156 の LB は exp155 と答えの分布が同じで新しい情報が少なく、exp157 v2 は焼き込みの経路を本番で検算できる
- ユーザー（10-31）「最後なので、速度有利がちょっとでもあるならそれでいい。マージして精度が下がる理由のほうがなさそう」「見捨ての時間は見てから決めよ」
- LB の読み: exp127 / exp155 との差が ±4 の中なら読まない（焼き込みの害は見えない = final の候補に残す）。exp155 より 4 以上下なら焼き込みの害の公算 → 11-02 の版は exp156 の上に作る（ideas の見送った選択肢）

## LB（exp157 v2・submission 57861092・2026-11-02 に返った）

- **public 50.56**（自己最高）。exp127（0.30 ＋ sft126・LoRA の経路）44.86 に **+5.70**（相対 +12.7%）・exp155（0.32 ＋ sft126・LoRA の経路・同じ見捨て 11.80h）39.31 に **+11.25**（相対 +28.6%）。Timeout なし（台帳には kernel の version が無く、v2 を出したことは台帳からは確かめられない）
- **基準との差は焼き込みだけではない**: exp157 v2 は exp156（= exp155 ＋ A use_local_argmax_reduction ＋ NCCL_BUFFSIZE）の上に作っており、exp156 は LB で測っていない。exp155 との差 = A ＋ BUFFSIZE ＋ 焼き込み（＋ 置き場）、exp127 との差にはさらに vLLM 0.30→0.32 と見捨ての差し込みが加わる
- 事前登録の読み（±4 の中なら読まない・exp155 より 4 以上下なら害）の**上に外れた**。登録した読みで言えるのは「**exp156 ＋ 焼き込みの束**に、LB で害は出ていない」まで（焼き込み単独の害の有無ではない）
- final の 1 本目にするのは**登録外の決定**。根拠は「害の証拠なし ＋ 速い」で、「50.56 だから」ではない。単発の public の最大値には平均への回帰がかかり、private（別の 120 タスク）の期待値は 50.56 より下と見る（exp127 を「5 本の最大 = 勝者の呪い」と書いたのと同じ扱い）
- 登録外の参考（判定にしない）: LoRA の経路の 0.30 / 0.32 の 5 本（exp127・130・134・140・155・adapter と vLLM の混合で 1 つの構成ではない）の平均 42.17・SD 2.58 から +3.25 SD（n = 5 の予測区間では t ≈ 2.97・片側 p ≈ 0.02・exp144 を入れた 6 本なら z 2.70）。同じ設定の再提出の SD は 1.69（exp068 ×3・n = 3）だが、同じ構成の 2 本で 8.89 の差が出た前例がある（[AN017](../../wiki/analysis/AN017-2026-10-15-lb-sampling-variance.md)・事故型の揺れ = 裾が正規より重い）
- 原因は**未分離**（SOFT・単発）:
  - ① 揺れ: 焼き込みの経路自体の揺れは n = 1 で未知・事故型の前例あり・基準の exp155 自身が「server dead」の低い引きの疑いを持つ（+11.25 には基準側の下振れも入りうる）→ 公算は低いとは言えない
  - ② 速さ: commit の tok/s 中央値は exp155 357.8・exp127 366.1 → exp157 385.7 で **×1.078 / ×1.054**。起動 −120 s / −140 s・KV +8.8% / +9.8%。このうち exp156 の分（exp156 は exp155 の 1.051 倍・1 起動で読めない）は A ＋ BUFFSIZE の分で、焼き込みには帰属できない。12h で解き終わるキーが何本増えたかは rerun のログが出ないので測れない。相対 +28.6%（vs exp155）を速さだけで説明するのは難しい。逆向きの小さな兆候として、commit の共通 26 キーでは思考は exp156 より長い本 12 / 短い本 6・上限に当たった本 12 対 10（26 キーでは読めない）
  - ③ 焼き込みで答えの分布が動いた（commit の lp −16・向き未定・lp は点の代理にならない）
  - ④ **exp156 の A ＋ BUFFSIZE**（LB で未測定）: BUFFSIZE は all-reduce（PYNCCL）の加算の順を変えうるとされ、exp156 の base の lp は exp155 から +16.1（z ≈ 2.5）動いた（exp156 の即時監査・原因は未分離）
- 切り分けの材料: exp161 ab1190（57888294）は exp157 v2 と A ＋ BUFFSIZE ＋ 焼き込みを全部共有する（差は見捨て +0.1h の 1 行）→ **①（この経路の水準が再現するか）の確認にだけ使える**。②〜④ は切れない。n = 2 では揺れの SD は推定できない

## 即時監査 LB（en-auditor・2026-11-02）

| 指摘 | 処置 |
|---|---|
| exp156 の A ＋ BUFFSIZE（LB 未測定）が焼き込みと交絡しているのに原因の候補に無い | 受け入れ → ④ として足し、「害なし」を「exp156 ＋ 焼き込みの束」に限定した（handoff・results・台帳も） |
| 速さの比（×1.025・KV +8.8%）が提出していない exp156 基準で、LB の基準（exp155 / exp127）と混在 | 受け入れ → ×1.078 / ×1.054 などに直し、A ＋ BUFFSIZE の分と分けた。相対 +28.6%（vs exp155）を併記 |
| 「揺れの公算は低い」は AN017 の 8.89 の前例と exp155 の低い引きの疑いを無視している | 受け入れ → 撤回し、予測区間（t ≈ 2.97・p ≈ 0.02）と前例を並べた |
| 「final の 1 本目」は登録外・public 最大値の回帰がかかる | 受け入れ → 登録外の決定と書き、根拠を「害の証拠なし ＋ 速い」にした。決定そのものは変えない（exp127 も同じ回帰を受け、44.86 < 50.56 で害の証拠はどちらにも無い） |
| exp161 は ② 〜 ④ を切れない（① の再現だけ） | 受け入れ → 本文を直した |
| 提出した kernel version が台帳から確かめられない | 解消 → ユーザーが提出画面で version 2 と確認（11-02） |
| handoff の「判断が当たった側に出た」は強すぎる | 受け入れ → handoff から削除 |
