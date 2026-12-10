# exp060 — L4×4 の直答の生成速度: MTP 2（本番）対 DFlash2 の drafter（Kaggle commit 専用・Submit しない）【10-14 設計・実装（exp036 のリグの写し ＋ drafter の dir の置き換え・`build_bench.py`・CPU テスト 19 passed）・事前登録・実施前レビュー「投入可」→ 🟡 3 を直した → drafter の dataset 作成（ユーザー了承）→ push（ユーザー「今すぐ並行で push」）→ **commit v1: DFlash2 は L4・同時 21 で MTP 2 より遅い（D3 0.92 倍・D7 0.56 倍）・KV の容量も −29% / −55% → 採らない（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp036](../exp036/README.md)（L4 の速度ベンチ: 第 2 段で MTP 2・同時 21 が 418 tok/s = 素の 1.40 倍・MTP 3・同時 24 は 393 で遅い）· [exp037](../exp037/README.md)（MTP 2 の本番: commit で 383 tok/s）· [dflash2-2026-10](../../wiki/research/external/dflash2-2026-10.md)（10-11 の調査: L4 では効きにくい見込み・SOFT・未測定）

## 背景と目的

- ユーザー（10-14）:「今って MTP って vLLM に付属のやつ使ってる？ DFlash2 がかなり早くなるみたいだけど試したことあったっけ？」→（未測定と回答）→「私が見ていたのはこれ https://huggingface.co/incoai/Qwen3.8-27B-DFlash2 早くなったらかなり強みになるからやってみよう。ARC3 は GPU が強いからかしらないけど、FlashNext でも同様に DFlash 使ってたよ」
- 速度は被覆（12h で回れるタスクの割合）に直結し、金の線（41.81）への一番太いレバー（exp036 の背景）。10-11 の見送りは**未測定の推論**（同時 32 で利得が縮む・L4 は検証が重い）で、再開条件の「vLLM の正式版に入る」は満たされていた（下）

## 10-11 から変わった事実（2026-10-14 確認）

- **DFlash2 の vLLM 対応は本体にマージ済み**: PR #52816「[Spec Decode] DFlash2: local convolution + candidate selector」は 2026-08-21 に merge → v0.28.0（08-26）以降に入る → **Kaggle の wheelhouse の vLLM 0.30.0 で読めるはず**（モデルカードの「未マージの PR の branch から入れる」は古い記述）。v0.30.0 のソース（`vllm/config/speculative.py`・`model_executor/models/qwen3_dflash2.py`・`v1/worker/gpu/spec_decode/dflash2/speculator.py`）で確かめた
- drafter（incoai/Qwen3.8-27B-DFlash2）: `DFlash2DraftModel`・5 層・hidden 5120・**sliding window 2048 の非因果 attention**（drafter の KV は 1 要求 2,048 トークン分で、長い文脈でも増えない）・target の層 [5, 19, 33, 47, 61] の隠れ状態を読む・block 8・BF16 3.85 GB（TP4 で 1 GPU ~1 GB）
- vLLM の DFlash は `block_size = 1 + num_speculative_tokens` → **k は 7 未満も指定できる**（短い block で 1 歩の検証を軽くできる）。DFlash は非因果の attention を持つ backend が要る（`SpeculativeConfig.attention_backend` の注記）→ 起動しなければ drafter の backend を名指しする

## 設計（[build_bench.py](build_bench.py)・[speed_bench_main.py](speed_bench_main.py) = exp036 の写し ＋ ①drafter の dir の置き換え ②R の分母の腕 ③drafter の記録）

- 負荷・窓・数え方は **exp036 と同じ**（trace_pack_v1 = 直答のプロンプト（xhigh）＋ exp020 の実際の思考の頭 0〜48k（均等）の生テキスト・同時 21 は 24 本から等間隔・pack sha **b4552a2735c3 = exp036 第 2 段と同じ**・`/v1/completions` の stream・思考の予算付き・prefill の後 60 秒おいて 5 分の窓・受け取った文字列を tokenizer で数える）
- サーバは本番と同じ（vLLM 0.30・TP4・gpu 0.92・窓 90,112・FP8 KV・prefix caching・同時 21）。腕の違いは `--speculative-config` だけ:

| 腕 | speculative-config | 1 歩の検証（× 同時 21） | 意図 |
|---|---|---|---|
| **M2** | mtp・2 | 3 トークン（63） | 本番（exp037〜058）= 対照 |
| **D3** | dflash・k 3 | 4 トークン（84） | MTP 3（exp036 で MTP 2 より遅い）と同じ重さで、受理長が伸びるか（**学習時の block 8 の外** —— vLLM は block = 1 + k で作り検査しない。受理長が低くても「短い block の DFlash2」一般の値とは読まない） |
| **D7** | dflash・k 7 | 8 トークン（168） | モデルカードの既定（block 8） |
| **M2b** | mtp・2 | 3（63） | M2 の繰り返し（kernel の中の揺れ） |

- DFlash の腕の予備（起動しなければ順に）: 既定 → drafter だけ FLASH_ATTN ＋ BF16 KV → drafter だけ TRITON_ATTN ＋ BF16 KV → 全体も TRITON_ATTN
- drafter の重み: private dataset `hiranorm/qwen38-27b-dflash2`（HF の config.json ＋ model.safetensors の写し）を attach。kernel は `/kaggle/input` を rglob して `DFlash2DraftModel` の dir を探す（無ければ止まる）
- 所要: 4 腕 × ~20 分 ＋ install ≈ **1.5h（MAX 2.5h = 予備の起動の失敗の余白）→ L4×4 のクォータ ~3h（上限まで使えば 5h）**。D7 は D3 が起動できた予備から試す（D3 が全部落ちたら既定だけ）。commit 専用（誤って Submit されても形式の正しい提出を書く）
- テスト: [test_exp060.py](test_exp060.py)（腕の構成・予備の順と引き継ぎ・drafter の dir の置き換えと探し方・notebook < 1 MB・metadata・pack の sha・compile）→ 19 passed

## 事前登録（2026-10-14・回す前）

> 既存記録の grep（`grep -rln -iE "dflash|speculative|投機" wiki/ experiments/*/README.md <memory>/`）: exp015（ゲーム・G4 の MTP）・exp036（L4 の MTP 3 / 2 と SGLang）・exp037（MTP 2 の本番）・exp050 / 051（別モデルの話で DFlash の名前だけ）・research（dflash2・tensorfold・flash-next）・ideas。**DFlash を測った記録は無い**

- **主の指標**: 同じ kernel・同じ負荷での **R = 腕の tok/s ÷ M2 の tok/s**。揺れの帯 = |M2b ÷ M2 − 1|（exp036 の V0 対 V0b は ~7% を仮置きした）
- **採る腕の条件**（全部満たす腕のうち R が最大）:
  1. **R ≥ 1.10** かつ R − 1 > 2 × 揺れの帯（decode だけの R も併記し、両方で満たす）
  2. **実効の 1 要求の KV ≥ M2 の値 − 2k**（実効 = (KV の容量 − 1 要求の固定のかかり × 同時) ÷ 同時・exp036 第 2 段の読み方。M2 はいまの本番で preempt を出しながら通っている水位 —— それより狭くしない）
  3. 窓のエラーで落ちたスロット 0・最初のトークンが来ないスロット 0
  4. 起動したのが既定か drafter の backend の予備（全体 TRITON は target の経路が本番と変わる → 採るなら本番の commit で別に確かめる）
- **読み**: 採る腕があれば → その構成で提出 kernel（exp054 の lbl ＋ rescue）の commit（本番の 12h の流れでの速度・preempt・当たり・思考の予算で上限に当たった試行の解析率）→ 通れば Submit。採る腕が無ければ → DFlash2 は L4 の同時 21 では見送り（SOFT・この 2 構成）。再開条件: 同時を下げる形・k の別の値・受理長が長い文脈で落ちていない証拠
- **D7 の条件②の見込み（実施前レビュー 🟡・回す前に書く）**: exp036 の 1 要求の固定のかかりは素 1.5k・MTP 2 4.8k・MTP 3 7.4〜8.6k で、投機の段 1 つにつき ~1.6k 増えた（GDN の状態を段の数だけ持つ構造と整合・ソースは未確認）。D7 は M2 より 5 段多い → +~8k の見込みで、**同時 21 では条件②（M2 − 2k）を構造上割る可能性が高い**。drafter の重み（~1 GB/GPU）も容量を減らし、MTP 層の KV が無くなる分は増やす（どちらが勝つかは未知）。→ **D7 が ①③④を満たし②だけで落ちたら、次の段で D7（または D5）の同時 17〜19 を同じリグで回す**（exp036 第 2 段と同じ手順）。D3 は +~1.6k の見込みで線の近く
- **draft が eager / FLEX の backend で走ったとき**（起動の行の「does not support full CUDA graph」「eagerly」）は、D の腕の遅さを「DFlash2 が L4 で遅い」とは読まず、**backend の律速**として記録し、見送りにしない（SOFT にもしない・backend を変える再試行を ideas に）
- **効果量の見込み**: H200 の同時 32 で DFlash2 は MTP（block 8）の 1.30〜1.40 倍（モデルカード）。我々の MTP 2 は L4 に合わせた軽い構成で、比はこれより縮む見込み。受理長: MTP 2 は 2.43（上限 3）・MTP 3 は 2.87（上限 4）。DFlash2 のモデルカードは MTP より ~10% 長い（同じ block 8）
- **副（判定に使わない）**: 受理長（1 + accepted ÷ drafts）と位置ごとの受理率・起動の行（KV の容量・drafter の backend）・1 要求の固定のかかり・窓の prefill の量・起動した予備の番号・drafter の重みの大きさ
- **この計器に写らないこと**: 精度（rejection sampling で分布は保つ設計 —— 本番の commit の当たりで破局が無いかを見る）・思考の予算で上限に当たる経路（窓では発火しない・exp036 と同じ）・48k を超える思考の区間（drafter は 4k の文脈で学習 —— 窓は 0〜48k の均等）・12h の後半の KV の詰まり・hidden

## 実施前レビュー（agent・2026-10-14）

判定「投入可」・🔴 0 / 🟡 3 / 🟢 5 → 🟡 3・🟢 4 を直した（テスト 19 passed）。レビューの検算: exp036 との差分は 3 か所だけ・サーバの基本引数は本番（exp037）と一致・vLLM 0.30.0 のソースで `DFlash2DraftModel` は改名されず読まれ、全層 sliding の drafter は単一のグループで扱える・draft の tokenizer は target のもの（dataset に tokenizer が無くてよい）・exp036 の実測で 1 腕 ~20 分。

| 指摘 | 処置 |
|---|---|
| 🟡 予備を腕ごとに 0 番から試す → D の両腕で 3 本ずつ落ちると M2b が時間切れで飛び、揺れの帯が取れない | 直した → D7 は D3 が起動できた予備から（全部落ちたら既定だけ）・MAX 2.5h |
| 🟡 D7 は固定のかかりが +~8k の見込みで、同時 21 では条件②を構造上割りうる | 事前登録に見込みと次の段（同時 17〜19）を書いた（回す前） |
| 🟡 draft が full CUDA graph を持てず eager で走る警告と drafter の backend の行が JSON に残らない → 遅さの原因を誤読しうる | 直した → START_LINES に足した・事前登録に「backend 律速として読む」 |
| 🟢 暖機に思考の予算を付けていない（DFlash × 思考の予算が拒否されても prefill の後まで分からない） | 直した |
| 🟢 D3 は学習時の block 8 の外 | 直した → 表に注記 |
| 🟢 位置ごとの受理の counter が /metrics の系列に入らない | 直した → METRIC_KEYS に足した |
| 🟢 上限まで使えばクォータは 5h | 直した → 所要の行 |
| 🟢 kernel-metadata の code_file と生成ファイル名が違う | 直さない（push の一時 dir で名前を変える・exp036 と同じ手順） |

確かめられなかったこと（レビュー）: vLLM 0.30 の registry に DFlash2DraftModel があるか・L4（sm_89）で FP8 KV を継いだ既定の backend が非因果の sliding window で起動するか・prefix caching ＋ mamba ＋ SWA の drafter が同時に起動するか・DFlash の経路で思考の予算が通るか（暖機で分かる）・KV の見積もり

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| drafter の dataset | `hiranorm/qwen38-27b-dflash2`（private・HF の config.json ＋ model.safetensors 3,848,817,896 bytes = HF の値と一致・sha256 先頭 67fc76d68dc5a941） | 10-14 19:30 ready |
| commit v1 | M2 → D3 → D7 → M2b・MAX 2.5h | 10-14 19:35 頃 push（version 1）→ 21:50 完了 → `runs/commit_v1/`（4 腕とも予備 0 = 既定の構成で起動・判定は `judge.json`） |

## 結果（2026-10-14・`runs/commit_v1/`・L4×4・同じ kernel の 4 腕）

| 腕 | tok/s | R（÷ M2） | 窓の running（平均） | 待ち | KV の容量 | 容量 ÷ 同時 | 窓の KV 最大 | 受理長（窓） | 1 要求あたりの検証の歩 / 秒 |
|---|---|---|---|---|---|---|---|---|---|
| **M2**（MTP 2） | **420.6** | 1.00 | 21.0 | 0 | 1,157,090 | 55.1k | 0.62 | 2.44 | 8.2 |
| D3（DFlash2・k 3） | 385.1 | **0.916** | 21.0 | 0 | **817,694（−29%）** | 38.9k | 0.87 | **2.83** | 6.5 |
| D7（DFlash2・k 7） | 237.4 | **0.564**（容量律速の値） | **10.5** | **10.5** | **524,288（−55%）** | 25.0k | 0.99 | **3.61** | 6.2 |
| M2b（M2 の繰り返し） | 417.7 | 0.993 | 21.0 | 0 | 1,174,067 | 55.9k | 0.62 | 2.44 | 8.2 |

- 揺れの帯 |M2b ÷ M2 − 1| = **0.7%**（exp036 の仮置き 7% よりずっと小さい）。M2 の 420.6 は exp036 第 2 段の V2m_21（418.1）を再現
- 4 腕ともエラー 0・予備 0 で起動（drafter の backend の予備は要らなかった）・暖機の思考の予算も通った。preempt の counter（`num_preemptions_total`）は窓の中は全腕 0（D7 は prefill 中に 1）
- D7 は prefill の上限 900 s で 8 スロットに最初のトークンが来ず、窓では 21 本中 ~10 本しか走らない（KV が 0.99 で満杯・残りは待ち）。窓の中の prefill も 39.6k（M2 10.1k）→ **D7 の 0.564 は「k 7 の DFlash2 の速さ」ではなく、容量で同時が半分になった値**

### 判定（事前登録）

- **採る腕なし**: D3 は ① R 0.916 < 1.10・② 容量 ÷ 同時 38.9k（実効 34.0k）< M2 の実効 50.0k − 2k。D7 は ① 0.564・②（固定のかかりは 8 スロットが prefill を終えておらず測定不能・容量 ÷ 同時 25.0k）・③（最初のトークンが来ないスロット 8）で落ちる → **DFlash2 は L4×4 の直答（同時 21）では見送り**（SOFT・この 2 構成・vLLM 0.30）。事前登録の分岐「D7 が ② だけで落ちたら同時 17〜19」は、①③でも落ちたので発火しない（D7 の歩の時間を MTP 3 の線で延ばすと同時 17〜21 で ~260〜270 tok/s で M2 の 420 に届かない —— 粗い外挿）

### なぜ遅いか（一次データ・即時監査で書き直した）

- **D3 は「MTP 3 とほぼ同じもの」**: 受理長 2.83 は exp036 の MTP 3（2.76〜2.87）と並び、位置ごとの受理率も 0.758 / 0.595 / 0.476 対 MTP 3 の 0.74〜0.77 / 0.57〜0.61 / 0.45〜0.50。1 要求あたりの検証の歩 6.48 / 秒は、exp036 の MTP 3 の歩（同時 17 = 68 トークン 7.47・19 = 76 トークン 6.96・24 = 96 トークン 5.71）を 1 歩の検証 84 トークンに補間した ~6.40 と 1〜2% で並ぶ → **D3 が M2 に負けるのは exp036 の「MTP 3 < MTP 2」の再現**（1 歩の時間は検証のトークン数でほぼ決まる・drafter の前向きが MTP 層より重いという証拠は無い —— kernel をまたぐ比較）。同じ位置では MTP 2 の方が受理率が高い（0.794 / 0.645 対 0.758 / 0.595）
- 設計の問い「MTP 3 と同じ重さで受理長が伸びるか」の答えは**否**（この設定では DFlash2 の drafter に MTP に対する位置ごとの受理の優位が見えない）
- **KV の容量**: D3 は −29%。内訳は利用可能な KV のメモリ −15%（11.5 → 9.8 GiB・消費メモリ 7.61 → 9.0 GiB = drafter の重みなど）と、1 GiB あたりのトークン −17%（100.6k → 83.4k・KV のグループが 4 → 15・詰め物の行「at most 25%」は上限で、M2 にも「6.25%」が出ている）。D7 は利用可能な KV が D3 の −5% なのに容量は −36%（524,288 = 2^19 ちょうど・block 1,648・lcm 6,592・D7 だけ「Disabling fine-grained prefix-cache hits … SlidingWindowManager」）→ **機序は未特定**（vLLM の容量の計算を追っていない）
- 12h の水位: D3 は ready の時点で KV 0.99 に達し、M2 より早く容量に当たる（12h は測っていない）
- **長い文脈で受理長が落ちる、は根拠不足（撤回）**: スロットごとのトークン（同じ batch は歩を共有 → 受理長に比例）の D3 ÷ M2 とプロンプトの長さ（3.2k〜67k）の相関は 0.02（30k 未満 0.927・30k 以上 0.913）で長さの勾配は無い。drafter は sliding window 2,048 で、2k を超えると注意の側の差は頭打ち。モデルカード（4.1〜5.5）との差は、ドメイン（ARC の思考）・FP8 の target・SGLang 対 vLLM でも説明できる。D7 の位置ごとの受理率は窓の counter で 0.734 / 0.542 / 0.406 / 0.313 / 0.248 / 0.201 / 0.169（当初の 0.81〜0.83 / … はログの最良の 10 秒の値で訂正）
- 記録: cudagraph は 4 腕とも PIECEWISE（FlashInfer の制約）。drafter は "Capturing model for DFlash2 speculator" で graph を取っている（eager の警告は無い → backend 律速の読みは除外）

### 再開条件（SOFT の未立証・即時監査で組み直した）

- この設定では DFlash2 は MTP に対して受理の優位が見えない → **GPU や KV のグループ分けの改善だけでは逆転の根拠が薄い**（容量が戻っても D3 の R 0.916 は ① の 1.10 に届かない）
- k 2（1 歩の検証 3 トークン = MTP 2 と同じ）: D3 の 1・2 位置目から受理長 ~2.35 の見込みで M2 の 2.44 を下回る（block = 1 + k で drafter の入力が変わるので粗い推定）→ 回すなら事前登録で「受理長 2.44 を超えなければ打ち切り」
- DFlash2 の受理の優位が出る条件（ドメインが近い・短い文脈・同時が少ない）の証拠が出たとき

## 即時監査（agent・2026-10-14）

| 指摘 | 処置 |
|---|---|
| 「drafter が重い」は帰属の飛び: D3 の受理長・位置ごとの受理率・1 歩の時間は exp036 の MTP 3 を 84 トークンに補間した値と 1〜2% で並ぶ → MTP 3 < MTP 2 の再現 | 受け入れ → 「なぜ遅いか」を書き直した |
| 「長い文脈で受理長が落ちる」は根拠不足（スロットの長さとの相関 0.02・sliding window 2,048） | 受け入れ → 撤回。results・ideas・研究ノートの転記も直した |
| 数字の誤り: D7 の待ち 20.9（二重計上 → 10.5）・位置ごとの受理率（最良の 10 秒 → 窓の counter）・preempt（D7 は prefill 中に 1） | 受け入れ → 訂正 |
| D7 の 0.564 は容量で同時が半分になった値・② の固定のかかりは測定不能・③ も落ちた・事前登録の分岐が発火しない理由 | 受け入れ → 注記 |
| KV の −29% の内訳（メモリ −15%・1 GiB あたり −17%）・25% は上限・D7 の −36% の機序は未特定 | 受け入れ → 書き直した |
| 再開条件のうち 2 つは満たされても ① を通らない | 受け入れ → 組み直した |
