# exp105 — MTP の頭を 27B 自身の思考で自己蒸留する（training のタスクの思考 425 本 → exp099 の思考で評価・Colab H100 ~5.2h）【10-21 実装・CPU テスト 21 passed・事前登録 → 実施前レビュー「修正後に投入」（🔴 2）→ 再レビュー「修正後に投入」（🟡 4）→ 3 回目「投入可」（🟡 2 を直した）→ 10-21 G4 でも回せるように段 1 の attention を自前の chunk に（23 passed）→ 10-21 G4 で 2 回目に自己検査を通過 → 学習 412 歩（248 分）→ 評価 → **10-22 回収: exp099 の受理長 +0.0022（線 +0.05 の 1/23・タスク単位の CI は 0 を含む = 0 と区別できない）→ この形では入れない（SOFT）・KL の減りに比べ Σmin の伸びが小さい（原因は未分離）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp101](../exp101/README.md)（計器・greedy の段 1 の残り 0.050（HARD）・段 1 の probabilistic の残り ~0.13）・[exp104](../exp104/README.md)（probabilistic のラウンドの期待値の計器・stock の基準）・[exp102](../exp102/README.md) / [exp103](../exp103/README.md)（本番を probabilistic に）・ideas の「drafter を自分の思考で学習する軸」（10-14・10-21 の (a) で vLLM が別の dir の MTP を読めると確認）
> 既存記録の grep（`grep -rln "自己蒸留\|mtp_train" wiki/ experiments/*/README.md`）: ideas の 10-14 の項（未着手の案）だけ

## 仮説

- stock の MTP は Qwen の汎用のデータで学習されている。ARC の直答の思考（盤の数字の列・規則の言い換え）は分布が偏っていて、MTP の draft q が target の p' から離れている区間がある → **自分の思考で q を p' に寄せれば、受理長が伸びる**（投機は出力の分布を変えない → 正解率の害は無く、効くのは速さだけ）
- 天井: 段 1 の一様平均で、probabilistic は 0.868 → 1.0（残り 0.13）・greedy は 0.811 → 0.861（残り 0.05・HARD）。転移率は未測定

## 設計（[mtp_train.py](mtp_train.py)・[build_nb.py](build_nb.py) → `notebooks/exp105_mtp_train.ipynb`）

- target（HF の FP8・凍結・exp101 の読み込み = MoE の gate の罠を外した形）に記録の列を teacher forcing → 最終の正規化の後の h（exp101 で vLLM と argmax が一致した形）
- 学習するのは MTP の 1 層の 15 個の重み（fc・q / k / v / o・MLP・norm 6 個・423M）。**embed / lm_head は target と共有で凍結**（vLLM も共有）。主の重みは float32・計算は bf16・AdamW（β 0.9 / 0.95・wd 0）・lr 5e-5・warmup 20 歩・cosine で 0.1 倍まで・勾配の clip 1.0・1 歩 = 1 系列（平均 ~4.6 万トークン）
- **段 1 ＋ 段 2 を vLLM の形で**: 段 1 = (x_{i+1}, h_i) の causal・段 2 = (x_{i+2}, o1_i)・attention は段 1 の KV（≤ i）＋ 自分の KV（exp101 の exact_pass2 と同じ式を、問いの 512 ごとに checkpoint して微分できるように = pass2_attn）。位置ごとの計算（inp・qkv・finish）は位置の 4,096 ごとに checkpoint（stage_chunked・checkpoint の外の保存は実寸で 160 KiB / トークン = 88,720 で ~13.5 GiB）。勾配は段 2 から o1 と段 1 の KV にも流す
- **損失 = p' への交差エントロピー**（p' = target の lm_head → 温度 1 → top_k 20 → top_p 0.95 = 本番の sampling の後・= forward KL(p' ‖ q) ＋ 定数）を段 1 と段 2 で足す。生成された位置だけで平均。目的を Σ min に直接しないのは、CE は argmax（greedy）と Σ min（probabilistic）の両方を上げる向きで、exp103 が LB で落ちて greedy に戻っても効くため（exp101 の即時監査）
- データ: training のタスクの直答の思考 3 run（exp032 train120・exp035 train120 k1・trainB120 n2）= **425 系列・1,944 万トークン（生成 1,567 万）・最長 88,720**。プロンプトの長さは記録と 425 / 425 一致。eval のタスクは入らない。**プロンプトは本番と違う**（画像 = labels / objects なし・事実のブロックなし）—— 損失は生成の位置だけなので影響は小さい見込み（未測定）
- 検証: タスクで分けた training の 13 本（5 タスク）の h を CPU に持ち、学習の前（= stock の初期の測定値）と 50 歩ごとに KL・Σ min・greedy（段 1 / 段 2・一様平均）。**書き出す FP8 と同じ値**での `fq_al_proxy_t` = 1 + prob1_t + prob1_t × prob2_t が上がったら mtp_best（FP8）と mtp_best_bf16 に書き出す（量子化しない bf16 の検証も同じ行に）
- 時間の予算: 15 歩の実測の速さから、4.0h − 検証の時間（init の実測 × 回数）に収まる歩数に cosine の長さを縮める（途中で切れて lr が下がりきらないのを避ける）
- メモリの守り: AdamW の状態を先に確保してから、最長の学習の系列 1 本で forward ＋ backward（ピークを記録・OOM なら 90% より長い系列を外して再試行・外した本数を summary に）・`expandable_segments`・10 歩ごとにピーク・OOM の率 > 5% で止める
- 再実行: summary が無いのに前の試行の残りがあれば `attempt_<時刻>/` へ退避・config.json（args・学習 / 検証の系列のキー）・train.log に試行の区切り
- 書き出し: stock と同じ形の mtp.safetensors（FP8 E4M3 の 128 × 128 ブロック・scale は BF16・fc と norm は BF16・22 テンソル・キー / dtype / 形は HF のヘッダと一致を CPU で確認）。FP8 の往復の相対誤差は ~2.7%（乱数の重みで・stock も同じ量子化を経ている）
- 評価（同じ notebook の続き）: 書き出した FP8 と bf16 の重みを exp104 の計器（mtp_tf2.py）で **exp099 の 50 本（eval・学習に入らない）** に → `runs/tf2_trained_on_exp099/` と `_bf16/`。stock の基準は exp104 の `runs/tf2_stock_on_exp099/`（**読む前に `code_sha1` / `mtp_tf_sha1` が一致するかを確かめる**）
- CPU テスト [test_mtp_train.py](test_mtp_train.py)（21 passed）: stage_chunked の段 1 = pass1・段 2 = exact_pass2・checkpoint あり / なしで loss と勾配が同じ・実寸の外の保存 160 KiB / トークン・fp8_equiv = 書き出した FP8 を読んだ値・bf16 の書き出し・ほか: pass2_ckpt = exact_pass2・checkpoint あり / なしで勾配が同じ・CE のチャンクに依らない・KL ≥ 0・偽の target で 40 歩学習すると検証の KL が下がる（11.4 → 1.0）・embed / lm_head に勾配なし・FP8 の往復と stock のヘッダとの一致・load_mtp で読み戻せる・lr の形・split_val がタスクで分ける・実データの 425 本のプロンプトの長さ
- GPU の最初の自己検査: pass2_ckpt と exact_pass2 の相対差 < 2e-2・最初の 3 本が全部 OOM なら止める
- 費用: H100 で読み込み ~10 分 ＋ 学習 ~4h ＋ 評価 ~30 分 × 2 ＝ **~5.2h**（exp104 と並行の別セッションでよい）

## 事前登録（2026-10-21・回す前）

1. **学習の健全性**: init の検証が stock（学習していない）の値・検証の KL（段 1 / 段 2）が init から下がる。下がらなければ評価を読まない（lr か配線）
2. **主（out-of-sample の受理長）**: exp099 の 50 本で、学習した FP8 の重みの **prob_round_acceptance_length_t − stock（exp104 の同じ量）**
   - **≥ +0.05 → 次へ**（G4 の生成 1 本で vLLM が読めて受理が出るか = exp099 の preset に MTP_DRAFT → L4 のベンチか exp103 ＋ 重みの commit）
   - 0 < Δ < +0.05 → 間（データ・lr・epoch を変える価値を天井と比べて決める）
   - ≤ 0 → この形では入れない（検証の KL が下がっていれば、training と eval の思考の分布の差か、FP8 の量子化の損を疑う）
   - 大きさの目安: exp102 の受理長 ×1.062 が L4 の R 1.036・12h の模擬 +1.04。+0.05 は ×1.02 ≈ 模擬 +0.3〜0.4
3. 副: greedy の受理長（exp103 が落ちて greedy に戻る場合の値）・FP8 と bf16 の差（量子化の損 = 検証の fq_ 対 素・Δ ≤ 0 のときは `mtp_best_bf16` も exp099 に流す）・段 1 / 段 2 の内訳・検証（training）と exp099（eval）の伸びの比（分布の差）
- **この計器に負けうる経路は写るか**: 写る —— 受理が下がる（exp099 で stock より低い）・FP8 の量子化で消える（書き出した FP8 を評価する）。写らない: vLLM の FP8 の W8A8 の数値の経路（stock では argmax が一致したが、学習した重みでは未確認 → G4 の生成で確かめる）・1 歩の重さ（同じ形なので変わらない見込み）・本番のプロンプト（画像・事実）の下での受理（exp099 の思考は本番のプロンプト = 評価はそれで見ている）

## 実施前レビュー

`pre-run-reviewer`（10-21・1 回目）: 判定「修正後に投入」・🔴 2 / 🟡 3 / 🟢 3。添字・マスク・GQA・p' の取り方・凍結・lr・検証の分け方は問題なし。
- 🔴1 メモリ: inp / qkv が checkpoint の外 → backward の保存が実次元で 470 KiB / トークン（88,720 で ~40 GiB）→ 学習の系列の 60k 超 128 本（トークンの 49%）が OOM で黙って飛ばされる見込み → **段ごとに inp ＋ qkv ＋ attention ＋ finish を丸ごと checkpoint**（玩具で保存が 1/13）・最長の学習の系列 1 本で事前に forward ＋ backward（ピークを記録・OOM なら止まる）・`expandable_segments`・10 歩ごとにピーク・OOM の率 > 5% で止める
- 🔴2 量子化の損を切り分けられない（FP8 でしか保存せず、検証は bf16 だけ・小さな更新は FP8 のブロックで消えうる: std 1e-4 の更新で残る向きの cos 0.25）→ **検証に書き出す FP8 と同じ値（fq_）を足し、best はそれで選ぶ**・全部 BF16 の `*_bf16.safetensors` も保存
- 🟡 再実行で前の試行が混ざる → 退避と config.json・stock の基準が別のセッション → mtp_tf2 の出力にコードの sha を記録（exp104 と照合）・予算の根拠をログに。🟢 最後の評価の重複・stock の FP8 の往復の対照・評価の rc を目立たせる → 全部直した
- CPU テスト 19 passed（足した: checkpoint あり / なしで loss と勾配が同じ・保存の減り・fp8_equiv = 書き出しを読んだ値・bf16 の書き出し）

`pre-run-reviewer`（10-21・2 回目）: 判定「修正後に投入」・🔴 0 / 🟡 4 / 🟢 4。🟡1 段を丸ごと checkpoint すると backward の再計算で段の保存 455 KiB / トークン（88k で ~38 GiB）が一度に載り、最長の系列は 80 GB の境界（±3 GiB）→ **位置のチャンクごとの checkpoint（stage_chunked）に**（実寸の外の保存 160 KiB / トークン）・🟡2 事前の 1 本が optimizer の状態（3.2 GiB）の前 → 先に確保・OOM なら長い系列を外して再試行・🟡3 テスト 7 は外側の保存しか見ない → 実寸のテスト 7b を足した・🟡4 EN が古い → 設計の節を直した。🟢 final も best と比べる・試行の区切り・予算から検証の時間を引く・bf16 も exp099 で評価（+30 分）→ 全部直した。21 passed → 構造を変えたので 3 回目（範囲を絞って）

`pre-run-reviewer`（10-21・3 回目）: 判定「投入可」・🟡 2 / 🟢 2。AdamW の事前確保は新規の状態とビット一致（foreach 3 通り・4 歩）・cat は checkpoint の出力を余分に持たない。🟡 `loss` の束縛が残ると checkpoint の入力（~8〜10 GiB at 88k）が次の歩の forward まで生きる → backward の直後に `del loss, h`・except でも捨てる。🟡 backward の一時のピーク 2 か所 ~18 GiB（CE の 4,096 チャンク・段 2 の最後の問いのチャンク）→ CE 2,048・問い 256 に（~9 GiB・計算量は同じ）・`max_memory_reserved` もログに。見積もりのピーク ~66〜68 GiB → 半分の分だけ下がる。🟢 cuBLAS の ALLOC_FAILED（RuntimeError）も OOM として扱う・GPU は H100 を assert（G4 の hd 256 の SDPA の backward の経路は未確認）→ 全部直した・21 passed

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab `exp105_mtp_train.ipynb` → `runs/train_v1/`・`runs/tf2_trained_on_exp099/`・`_bf16/` | 学習（412 本・4h の予算）→ exp099 で FP8 / bf16 を評価 | 10-21 G4・2 回目（10:53〜）で自己検査を通過 → 学習 412 歩・248 分・OOM 0 → 評価 2 本 → 10-22 回収 |

## G4 で回すための直し（10-21・ユーザー「H100 が掴めず G4 になる」）

- 懸念: G4（RTX PRO 6000・sm_120・96 GB）では head_dim 256 の FlashAttention の **backward** が shared memory の上限で使えない可能性があり（sm_86 / 89 の消費者向けと同じ型）、SDPA が math の経路に落ちると [n, n] を全部持って長い系列が OOM する（3 回目のレビューの 🟢 で未確認とした点）
- 直し: **段 1 の attention も自前の chunk（`pass1_attn`・問いの 256 ごとに checkpoint・fp32 の einsum）**に（段 2 の pass2_attn と同じ作り）→ 学習の経路は GPU の SDPA の kernel に依らない。計算は O(n²) のままで、見積もりは平均の系列で 1 歩 ~2 s（target の forward ~20 s に比べて小さい）
- GPU の最初の自己検査を段 1 にも（学習の経路 対 exp101 の pass1（SDPA）と exact_pass2・相対差 < 2e-2）
- notebook: H100 か G4 を許す・**予算は H100 4.0h / G4 5.5h**（上限・15 歩の実測で歩数を縮める）
- CPU テスト 23 passed（足した: pass1_attn = SDPA の causal（GQA）・学習の経路の段 1 = pass1・mtp_forward_loss は SDPA を使わない）
- 直した差分は attention の 1 関数と notebook の GPU の分岐で小さい → 再レビューは通していない（値と勾配はテストで照合）
- **G4 で残る未確認**: HF の FP8 の target（`kernels` の finegrained-fp8・flash-linear-attention の GDN）が sm_120 で動くか → **exp104（推論だけ・同じ読み込み）を先に G4 で回すと確かめられる**（落ちれば読み込みの段で ~10 分で止まる）

## G4 の 1 回目: 自己検査で停止（10-21）

- `runs/train_v1/train.log`: 系列 425（プロンプトの長さ 425 / 425 一致）・学習 412 / 検証 13・target の読み込み 146 s / 30.7 GiB（FP8Linear）・stock の FP8 の往復 0 → **自己検査「学習の経路 対 pass1（SDPA）/ exact_pass2 の max の相対差」4.42e-2 で `< 2e-2` の assert に落ちた**（学習は 1 歩も進んでいない・~6 分）
- 旧版の検査は段 1 / 段 2 の大きい方の max-abs 相対差だけ → **どちらの段か・配線の誤りか、bf16 の SDPA の数値差（sm_120 で hd 256 の SDPA が math の経路 = bf16 の softmax に落ちる等）かを分けられない**。閾値 2e-2 も GPU で測ったことのない見込みの値だった
- 直し（`self_check_pass2`）: 段 1 に **fp32 の SDPA の参照**（同じ式で attention だけ fp32 = 学習の経路と同じ精度）を足し、段ごとに max / rms の相対差・**prob_t（Σmin(p', softmax q)）・argmax の一致**を `runs/train_v1/self_check.json` とログに。判定 = **配線**（学習の経路 対 同じ精度の参照の rms 相対差 < max(1e-2, 2 × 段 1 の bf16 対 fp32 の SDPA)）かつ **意味**（評価の経路との prob_t の差 < 0.003・argmax の一致 ≥ 0.99・段 1 / 段 2）
- CPU テスト 24 passed（足した 2: 正しい経路で ok・段 1 の鍵を 1 つずらすと配線で落ちる（rms 0.19））。tokenizer の dir を渡すテスト 6 は今回は回していない
- notebook は作り直さない（Drive の mtp_train.py を実行時にコピーする）→ 同じ notebook を回し直す。前の試行の config.json は `attempt_<時刻>/` に自動で退避
- `pre-run-reviewer`（10-21・4 回目・自己検査の差分だけ）: 判定「投入可」・🔴 0 / 🟡 2 / 🟢 2。🟡1 `val[0]`（a096bf4d・P 9,685）の先頭 3,000 は全部プロンプトで、意味の数字が思考の位置を含まない → **プロンプトの最も短い検証の系列（bf699163・P 2,519）で窓 = P + 1,500・prob_t と argmax は思考の位置（P − 2 以降）で**。🟡2 意味の判定を評価の経路（bf16 の SDPA）と比べると bf16 の雑音で argmax の一致が 0.99 を割りうる（CPU の bf16 で学習 対 bf16 = fp32 対 bf16 = 0.9933）→ **意味も同じ精度の参照（fp32 の SDPA / exact_pass2）と比べ、bf16 対 fp32 は記録だけ**。🟢 配線の許容が bf16 の雑音で緩む → **固定 1e-2 ＋ 位置ごとの相対差の最大 < 0.1**・🟢 notebook の unassign の前に Drive の flush → notebook は作り直さない（開いている版を取り合わない）ので見送り（前回はログを回収できた）。ほか: 試行の区切りに mtp_train.py の sha1 を出す（Drive の同期の確認）。24 passed・sha1 `6928b0f6a09b`
- **2 回目（10-21 10:53）: 自己検査を通過**（`self_check.json`）: 段 1 の学習の経路 対 fp32 の SDPA rms 8.55e-3（許容 1e-2 の 0.86 倍 = 余裕は小さい）・位置ごとの最大 4.84e-2・bf16 対 fp32 の SDPA rms 4.27e-3・段 2 対 exact_pass2 rms 8.08e-3。思考の位置の prob_t: 段 1 0.8966 / 0.8966 / 0.8964（学習 / fp32 / bf16）・段 2 0.8429 / 0.8430・argmax の一致 0.9953 / 0.9980 → 配線・意味とも True。学習の経路が fp32 の SDPA と bf16 の SDPA 同士より離れている（8.6e-3 対 4.3e-3）のは未説明（fp32 の einsum の TF32 の公算・prob_t は 2e-4 以内で一致）。事前の 1 本: 最長 88,720 で forward ＋ backward 通過・ピーク 56.1 GiB（reserved 59.5）・84 s

## 結果（2026-10-22 回収）

一次: `runs/train_v1/{summary.json,val.jsonl,train.log,self_check.json}`・`runs/tf2_trained_on_exp099{,_bf16}/tf2.json`・stock の基準 `experiments/exp104/runs/tf2_stock_on_exp099/tf2.json`

- **sha の照合**: `code_sha1` 43b09ca5eae4・`mtp_tf_sha1` e62a9af27828 が 3 本（stock / 学習した FP8 / bf16）で一致・50 本の系列（task・j・try・earlier）の並びも一致・skipped 0 → 対で読める
- **1 学習の健全性**: init の検証 = stock の値（fq_al_proxy_t 2.6707）・KL は段 1 0.187 → 0.147・段 2 0.442 → 0.288 と下がった（通過）。OOM 0・412 歩・lr は予算どおり下がりきった
- **2 主（exp099 の 50 本・out-of-sample）**:

| 量 | stock | 学習 FP8（mtp_best） | 学習 bf16 | Δ FP8（系列で対の bootstrap 95%） | Δ bf16 |
|---|---|---|---|---|---|
| **prob_round_acceptance_length_t** | 2.5185 | **2.5207** | 2.5127 | **+0.0022**（系列の bootstrap [+0.0003, +0.0041]・**タスクの cluster bootstrap [−0.0004, +0.0050]**・36 / 50 本で正） | −0.0058 [−0.0080, −0.0036]（15 / 50） |
| 段 1 prob（ラウンド） | 0.8414 | 0.8441 | 0.8420 | +0.0026 | +0.0006 |
| 段 2 の条件付き | 0.8047 | 0.8016 | 0.7965 | −0.0031 | −0.0082 |
| greedy の受理長 | 2.3640 | 2.3809 | 2.3800 | **+0.0168 [+0.0156, +0.0180]（50 / 50）** | +0.0159 |
| prob（形 p・exp104 で棄却した形） | 2.5315 | 2.5470 | 2.5423 | +0.016 | +0.011 |

- 事前登録の読み: 点推定は 0 < Δ < +0.05 の「間」だが、**50 本は 30 タスクから取っていてタスク単位の CI は 0 を含み、stock の基準は別セッション（target 側の量が全 50 行でわずかに違う・床は未測定）→ 「0 と区別できない」**（即時監査で訂正）。どの読み方でも線 +0.05 に 1 桁届かない（タスクの CI の上端 +0.005）→ **この形（p' への CE・lr 5e-5・training の思考 412 本・1 epoch）では入れない（SOFT）**。lr の害（下）を除いても +0.05 に届かない公算が高いが未測定
- **3 副**:
  - **KL と Σmin**: 検証（training の 13 本）では fq_prob1_t +0.004・fq_prob2_t +0.004・fq_al_proxy_t +0.011 と動くが、KL の減り（段 2 で −35%）に比べて小さい。**同じ定義で eval と並べると、段 1 は ~0.3 転移（+0.0040 → +0.0012）・段 2 は符号が逆（+0.0038 → −0.0027）**（初稿の「1/5」は一様平均の proxy とラウンドの DP を割っていた = 即時監査で訂正）。原因の候補は 3 つで分けられていない（SOFT）: ①目的のずれ（CE / forward KL と受理 = 1 − TV）②**lr の害**: 峰（step 20〜30）で学習系列の kl1 が 0.13 → 0.27〜0.37・検証の素の al_proxy が 2.671 → 2.614（step 50）に落ち、init を超えたのは step 350 → 412 歩の大半が回復 ③**分布の差**: eval で逆になったのは段 2 だけ・学習のプロンプトは labels / objects なし・exp099 は本番の lbl_obj
  - **greedy は全 50 本で上がる**（+0.017）: CE は q の argmax を p' の argmax に寄せる向き → 本番を greedy に戻す場合（exp103 の LB が < 37）の値。大きさは exp102 の probabilistic 化（×1.062）の ~1/9
  - **FP8 と bf16**: 同じセッションで target 側の量はビット一致 → きれいな対。**FP8 − bf16 は 50 / 50 行で正・平均 +0.0077（行の sd 0.0015）= 系統的な差**（初稿の「雑音の範囲か」は即時監査で訂正）。検証でも fq − 素 は step 50 で +0.032 と最大で最後は +0.005 に縮む → 量子化が更新の一部を stock 側へ戻し、有害な成分を消しているという読みと整合（未検証）= **学習の更新の一部が eval で有害**の独立の証拠
- **再開条件**（ideas へ）: 関門は **eval（exp099）のラウンドの量で置く**（検証の一様 proxy は eval を予測しなかった）。先に安い順: ①**更新を縮める**: 重み空間で W_stock + α·ΔW（α 0.25 / 0.5）を exp099 で測る（学習なし・G4 ~22 分 × 本数）②lr を下げる / warmup を長くして step 50 の落ち込みが消えるか ③プロンプトを本番の形（labels / objects・事実ブロック）に揃えたデータ ④受理の proxy（Σ min(p', q)）を直接の損失に。⑤本番が greedy に戻ったとき greedy の +0.017（×1.007）を持ち込む価値。stock も同じセッションで回し直して基準の床を測る
- 適用範囲: Qwen3.8-27B FP8 の同梱 MTP・training の直答 xhigh の思考 412 本・p' への CE・lr 5e-5・1 epoch・G4（sm_120）・exp099 の 50 本の生成なしの計器

## 即時監査（agent・2026-10-22）

総合: 採否（この形では入れない・SOFT）と数値は一次データと一致し維持。解釈の 5 点（Δ > 0 の符号・「主因は目的のずれ」・転移率 1/5・FP8 > bf16 は雑音か・「lr / epoch で届く材料は無い」）が証拠を超えていた

| 指摘 | 処置 |
|---|---|
| 50 本は 30 タスクから → タスクの cluster bootstrap [−0.0004, +0.0050] は 0 を含む・stock は別セッション（target 側の量が全行でわずかに違う） | 受け入れ → 「間」を「0 と区別できない」に。セッション間の床は ideas（stock を同じセッションで） |
| 転移率「1/5」は一様平均の proxy（検証）とラウンドの DP（eval）の割り算 → 同型では段 1 ~0.3・段 2 は符号が逆 | 受け入れ → 訂正・再開の関門を eval のラウンドの量に |
| 「主因は目的のずれ」は事後の帰属・lr の峰での損傷と回復（step 50 で 2.614・init 超えは step 350）と段 2 だけの分布の差が対立仮説 | 受け入れ → 候補 3 つ（未分離・SOFT）に。results の行も直した |
| FP8 > bf16 は 50 / 50 行で正・同一セッションのきれいな対 = 系統的（量子化が更新の有害な成分を消す読みと整合） | 受け入れ → 訂正・α 補間を再開の最初の安い手に |
| 「材料は無い」は言い過ぎ（lr の害がある・曲線は最後まで上がる） | 受け入れ → 「lr の害を除いても届かない公算・未測定」に |
| 再開条件に lr / warmup・本番の形のデータが無い・関門が検証の proxy | 受け入れ → 再開条件を書き直した |
| 確かめられなかった: セッション間の揺れの大きさ・stock と学習済みで challenges のファイル名が違う（長さは 50 / 50 一致）・縮小説・位置ごとの分解 | 未検証として残す |

