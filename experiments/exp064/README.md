# exp064 — L4×4 の直答の生成速度: MTP 2（本番）対 DSpark の drafter（BF16 / FP8・適応的な検証）（Kaggle commit 専用・Submit しない）【10-15 設計・実装（exp060 のリグの写し ＋ drafter の dir の探し方・`build_bench.py`・CPU テスト 21 passed）・事前登録 → 実施前レビュー「修正後に投入」→ **🔴 適応的な検証は GDN（SSM）の target では vLLM 0.30 / 0.31 とも起動しない（HARD・この 2 版）・🟡 FP8 の写しは drafter の読み込みで dtype が合わない見込み** → **ユーザー決定「見送る」→ 回さない（SOFT）**・drafter の dataset は private の容量不足で未作成（作らない）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp060](../exp060/README.md)（同じリグ・DFlash2 は D3 0.92 倍 / D7 0.56 倍・KV −29% / −55%・D3 は受理長も 1 歩の時間も MTP 3 と並んだ）· [exp036](../exp036/README.md)（MTP 2・同時 21）· [serving-versions-2026-10](../../wiki/research/external/serving-versions-2026-10.md)（DSpark の調査）

## 背景と目的

- ユーザー（10-15）:「EAGLE-3.1 が長文コンテキストに強く、Qwen3.8 27B との相性もいいらしい。ちょっと試してみたいかも」→ 調査（Qwen3.8-27B 向けの EAGLE-3.1 の drafter は無い・代わりに RedHatAI の DSpark）→「ごめんハルシネーションだったっぽい。見つけてくれたのは DSpark 最適化されてるやつかな？」→「試すのは面白いかも。FP8 も足して」
- DSpark（RedHatAI/Qwen3.8-27B-speculator.dspark・2026-09-21）は Qwen3.8-27B の自生成データで学習した DFlash の拡張: ブロック内の依存を Markov head で、位置ごとの受理の確率を confidence head で出す。受理長は長い文脈（4k〜1M）で 4.0〜4.8 と平ら
- **exp060 で DFlash2 が L4 で負けた理由は「1 歩の検証のトークン × 同時 21」の重さと KV の容量**。DSpark の `enable_adaptive_verification`（vLLM 0.30 で dspark だけ）は confidence head の確率で要求ごとに検証の幅を決める → 前者を直接削れるかが問い

## 設計（[build_bench.py](build_bench.py)・[speed_bench_main.py](speed_bench_main.py) = exp060 の写し ＋ drafter の dir の探し方）

- 負荷・窓・数え方・サーバの基本は **exp060 と同じ**（trace_pack_v1・pack sha **b4552a2735c3**・同時 21・TP4・gpu 0.92・窓 90,112・FP8 KV・prefix caching・vLLM 0.30.0 の wheelhouse・prefill の後 60 秒おいて 5 分の窓）。腕の違いは `--speculative-config` だけ:

| 腕 | speculative-config | 1 歩の検証（上限） | 意図 |
|---|---|---|---|
| **M2** | mtp・2 | 3 トークン | 本番 = 対照 |
| **S3** | dspark（BF16）・k 3 | 4 | exp060 の D3（DFlash2・k 3）と同じ重さで、DSpark の受理が MTP 3 / DFlash2 より伸びるか |
| **S7a** | dspark（BF16）・k 7・`enable_adaptive_verification` | 8（適応で削る） | モデルカードの既定 ＋ 適応的な検証 = 本命 |
| **F7a** | dspark（**block FP8 の写し**）・k 7・適応 | 8（適応で削る） | S7a と drafter の重みだけ違う（3.98 → 2.12 GB = KV の容量が戻るか・1 歩 ~5% 速いか） |
| **M2b** | mtp・2 | 3 | M2 の繰り返し（揺れの帯） |

- drafter: private dataset `hiranorm/qwen38-27b-dspark`（RedHatAI の写し）と `hiranorm/qwen38-27b-dspark-fp8`（lonelyj3w の写し = 同じ重みの 128×128 block FP8・`quantization_config` は `transformer_layer_config` の中）。kernel は `/kaggle/input` を rglob して `DSparkDraftModel` の dir を探し、`transformer_layer_config.quantization_config` の有無で BF16 / FP8 を分ける（無ければ止まる）
- vLLM 0.30.0 での読み込み（ソースで確かめた）: `method: "dspark"`（`config/speculative.py`）・speculators の形式を `transformers_utils/configs/speculators/algos.py` の `update_dspark` が読む（`without_trust_remote_code` → `--trust-remote-code` は要らない）・モデルは `qwen3_dspark.py`（`qwen3_dflash.py` の `get_draft_quant_config` を継ぐ = drafter の量子化設定を読む）・`enable_adaptive_verification` は dspark だけ。**FP8 の写しは作者が ROCm の fork でしか確かめていない**（NVIDIA の 0.30 で起動するかは未確認 → 起動しなければ F7a は start_failed として記録）
- 予備（exp060 と同じ）: 既定 → drafter だけ FLASH_ATTN ＋ BF16 KV → drafter だけ TRITON_ATTN ＋ BF16 KV → 全体も TRITON_ATTN。S7a / F7a は S3 が起動できた予備から（S3 が全部落ちたら既定だけ）
- 所要: 5 腕 × ~23 分 ＋ install ≈ **2.0h（MAX 3.0h）→ L4×4 のクォータ ~4h（上限まで使えば 6h）**。commit 専用（誤って Submit されても形式の正しい提出を書く）
- テスト: [test_exp064.py](test_exp064.py)（腕の構成・S7a と F7a が drafter の dir だけ違う・dir の探し方（BF16 / FP8 を分ける・27B / DFlash2 を拾わない）・置き換えと欠けたときの停止・予備の持ち越し・notebook < 1 MB・metadata・pack の sha・compile）→ 21 passed

## 事前登録（2026-10-15・回す前）

> 既存記録の grep（`grep -rln -iE "dspark|eagle" wiki/ experiments/*/README.md`）: 研究ノート serving-versions / dflash2・exp036（SGLang の MTP は EAGLE に解決）・exp060。**DSpark を測った記録は無い**

- **主の指標**: 同じ kernel・同じ負荷での **R = 腕の tok/s ÷ M2 の tok/s**。揺れの帯 = |M2b ÷ M2 − 1|（exp060 は 0.7%）
- **採る腕の条件**（exp060 と同じ・全部満たす腕のうち R が最大）:
  1. **R ≥ 1.10** かつ R − 1 > 2 × 揺れの帯
  2. 実効の 1 要求の KV ≥ M2 の値 − 2k（exp060 の judge と同じ数え方）
  3. 窓のエラーで落ちたスロット 0・最初のトークンが来ないスロット 0
  4. 起動したのが既定か drafter の backend の予備
- **読み**:
  - 採る腕があれば → その構成で提出 kernel の commit（本番の 12h の流れでの速度・preempt・当たり）→ 通れば Submit
  - **①③④を満たし②だけで落ちた腕**（KV の容量で同時 21 が窮屈）→ 次の段でその腕の同時 17〜19 を同じリグで（exp036 第 2 段・exp060 の事前登録と同じ手順）
  - 採る腕が無く②の分岐も無い → DSpark は L4 の同時 21 では見送り（SOFT・この 3 構成・vLLM 0.30）
- **KV の見込み（回す前に書く）**: drafter は exp060 の DFlash2 と同じ 5 層・sliding window 2,048・hidden 5120 → S3 / S7a の KV の容量は D3 と同程度（−29%・容量 ÷ 同時 ~39k）の見込みで、**条件②（M2 の実効 50k − 2k）を割る可能性が高い**。F7a は重みが ~0.5 GB / GPU 軽いぶん戻る（D3 の −29% の内訳のうち重みの分 ~−15% の約半分）が、② を満たすほどではない見込み → **② だけで落ちる腕の R が 1.10 を超えれば、同時を下げる次の段が本題**
- **適応的な検証が効いたかの読み**（副）: S7a の 1 歩あたりの検証トークン（`/metrics` の draft トークン ÷ 歩）と受理長・R を、exp060 の D7（適応なし・k 7・0.564 = 容量律速）と並べる。S3 と D3 で DSpark と DFlash2 の受理（位置ごと）を比べる（kernel をまたぐ比較）
- **副（判定に使わない）**: 受理長と位置ごとの受理率・起動の行（KV の容量・drafter の backend・量子化の行・adaptive の行）・1 要求の固定のかかり・窓の prefill の量・起動した予備の番号・drafter の重みの大きさ
- **この計器に写らないこと**: 精度（rejection sampling で分布は保つ設計 —— 採るなら本番の commit の当たりで破局が無いかを見る）・思考の予算で上限に当たる経路・48k を超える思考の区間（DSpark の学習は 8k の列）・12h の後半の KV の詰まり・hidden
- **効果量の見込み**: モデルカードの受理長は数学の推論で 5.74（位置 0〜2 = 0.896 / 0.799 / 0.701・BF16 の dense の 27B で検証）。exp060 の DFlash2 の窓の実測は D7 の位置 0〜2 = 0.734 / 0.542 / 0.406（ARC の思考・FP8 の 27B）→ ドメインと FP8 で同じ程度に下がるなら、DSpark の位置 0〜2 は ~0.75 / ~0.6 / ~0.45。MTP 2 の 0.794 / 0.645 と並ぶ程度で、**S3 は D3 と同じく R < 1 の見込み**。S7a / F7a は適応的な検証で 1 歩の重さが k 7 の 8 トークンより大きく減れば R > 1 の余地があるが、容量で同時が下がる（D7 は running 10.5）と負ける

## 実施前レビュー（agent・2026-10-15）

判定「修正後に投入」・🔴 1 / 🟡 3 / 🟢 1。レビューの検算: exp060 との差分は drafter の探し方・placeholder・正規表現だけ・生成物は最新・実物の config で BF16 / FP8 の判別が正しい・safetensors の header（BF16 62 tensor / FP8 98 tensor = q/k/v/o・mlp・fc が F8_E4M3 ＋ weight_scale_inv）・0.30 の speculators の読み込み（`update_dspark` → `Qwen3DSparkModel`・target_layer_ids は aux − 1・fc の入力 40,960 / confidence の入力 5,376 が重みの形と一致）。

| 指摘 | 処置 |
|---|---|
| 🔴 `enable_adaptive_verification` は起動時に target の全 attention backend が「device と CPU の query 長の食い違い」に対応し、cudagraph が ALWAYS であることを要求する。**GDN（SSM）の backend は `supports_device_cpu_query_lens_mismatch()` = `not is_ssm()` = False**（「SSM backends opt out: their recurrent-state planning is built from the CPU per-request boundaries」）→ `ValueError` で engine が落ちる。予備（drafter / 全体の backend）は GDN を変えないので 4 本とも同じ失敗。S7a / F7a は構造上 start_failed | 受け入れ・**自分でもソースで確かめた**（v0.30.0 の `v1/worker/gpu/spec_decode/adaptive_verification.py`・`v1/attention/backend.py`。**v0.31.0 も同じ検査・同じ opt out**）→ **適応的な検証は Qwen3.8（hybrid の GDN）では vLLM 0.30 / 0.31 で使えない（HARD・この 2 版の構造）**。本命の機序（1 歩の検証の幅を削る）は測れない → 腕の組み直し（適応なしの S7・F7）と、実施するかをユーザーに諮る |
| 🟡 FP8 の写し: `Qwen3DSparkForCausalLM.load_weights` の最後の `_build_fused_kv_buffers()` が FP8 の生の qkv の重みを連結し、`F.linear(bf16 の context, fp8 の重み)` で block scale を掛けない → dtype が合わず落ちる見込み（ソースの読み・未実行） | 受け入れ（未確認として） → 残すなら予備を 1 本に絞る |
| 🟡 起動が hang すると 1 本 1,500 s 待つ → S7a / F7a の 8 本で M2b が飛ぶ | 受け入れ → 構成の起因で落ちる腕は予備を絞る |
| 🟡 drafter の dataset が Kaggle に無いまま push すると assert で M2 の前に終わる | 受け入れ → push の直前に status が ready を確かめる（10-15 時点で private の容量不足で未作成） |
| 🟢 学習は block 8・8 位置。k 3 は学習時より短い block で受理が落ちうる | 受け入れ → 読みの注記 |

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| drafter の dataset | `hiranorm/qwen38-27b-dspark`（BF16・RedHatAI の config.json / config.py / model.safetensors 3,976,869,890 bytes = HF の値と一致 / README など）・`hiranorm/qwen38-27b-dspark-fp8`（FP8・model.safetensors 2,115,878,434 bytes・sha256 b58b893c… = 作者の SHA256SUMS と一致・`quantization_config` = fp8 e4m3・block 128×128・dynamic・markov_w2 と confidence_head.proj は BF16 のまま。**`model-kvscales.safetensors`（drafter の FP8 KV の scale・作者の fork の独自の道具で作ったもの）は外した**: 作者は「任意・入れても受理は変わらない」と書いており、未知の重みの名前で読み込みが落ちる危険を避ける） | 10-15 作成中 |
| commit v1 | M2 → S3 → S7a → F7a → M2b・MAX 3.0h | **回さない**（実施前レビューの 🔴 → ユーザー決定「見送る」） |

## 判定（2026-10-15・回す前に閉じた）

- ユーザー決定（選択肢: 見送る / BF16 の 4 腕に縮めて回す / FP8 も入れて回す）: **見送る**
- 理由: 本命の機序（confidence head で 1 歩の検証の幅を削る）は Qwen3.8 の GDN では vLLM 0.30 / 0.31 で起動できない（HARD・この 2 版の構造）。残る比較（DSpark の k 3 / k 7・適応なし）は exp060 で負けた DFlash2 とほぼ同じ形（同じ 5 層・sliding 2,048 → KV −29% の見込み・D3 0.92 倍・D7 0.56 倍）で、違いは Markov head による受理の伸びだけ。L4×4 のクォータ ~3〜4h と、private の dataset の容量（DFlash2 を消すか公開が要る）に見合わない
- **DSpark は L4×4 の直答では見送り（SOFT・未測定）**。再開条件: ① vLLM が SSM（GDN）の backend で適応的な検証に対応する（`supports_device_cpu_query_lens_mismatch` の opt out が外れる）② DSpark の受理（位置ごと）が ARC の思考で MTP 2 を大きく上回る証拠（例: 他の GPU・Colab の G4 で受理だけを測る）③ KV の容量が律速でない構成（同時を下げても被覆が落ちない運用）
