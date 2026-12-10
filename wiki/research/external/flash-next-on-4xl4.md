# Qwen3.8-Flash-Next を Kaggle 4×L4 で動かす：ARC3 の知見と移植の検討（2026-10-01）

> 関連: [research](../index.md) · [exp007](../../../experiments/exp007/README.md) · [landscape-2026-10](landscape-2026-10.md) · [small-model-candidates-2026-10](small-model-candidates-2026-10.md) · [AN002](../../analysis/AN002-2026-10-01-rerun-240-tasks.md) · [offline-pip-runbook](../competition/offline-pip-runbook.md)

> 取得 2026-10-01（subagent 調査）。ARC3 側のファイルは `~/ws/kaggle_workspace/arc3/` を読んだだけ（変更なし）。`A2` は arc2 のリポジトリ、`A3` は arc3。

対象: ARC-AGI-2（`arc-prize-2026-arc-agi-2`）で program synthesis（Python の `transform(grid)` を書かせて train ペアで検証）をする。Flash-Next は LoRA なしで使う。
環境: 4×NVIDIA L4（24GB・Ada sm_89・PCIe）、internet OFF、12h。土曜（10-03）にクォータが戻ったら配線する。
凡例: **[事実]** は出典で確認したこと。**[解釈]** は推定・計算で、未検証。ARC3 側は読むだけにした（変更・push・提出はしていない）。

略記:
- `A3=~/ws/kaggle_workspace/arc3`
- `A2=~/ws/kaggle_workspace/arc2`
- `MEM3=<Google Drive>/kaggle_experiments/arc-prize-2026-arc-agi-3/.claude/memory`（ARC3 の memory。Drive 側にある）

---

## 0. 結論（先に）

1. **[事実]** ARC3 の Kaggle 本番の重みは **RadixArk NVFP4**（`keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1`）。serving は vLLM の特注 image（Blackwell 1 枚）。この組はそのままでは L4 に移せない。
   - NVFP4 は Ada にネイティブの演算器がない。
   - ARC3 の serving_setup.py は「RTX PRO 6000 が 1 枚」と `sm_120` を fail-closed で強制している。
2. **[解釈]** 4×L4 で試す価値があるのは **Intel W4A16 AutoRound**（`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`・公開）× **vLLM 0.30.0 の PyPI 版**（cu130・Flash-Next 対応が正式リリース済み）の組み合わせ。
   - W4A16 は Marlin 系のカーネルで動くので、sm_80 以上（Ampere・Ada）で動く系統になる。
   - 同系統の W4A16 は 4×RTX 3090（96GB・Ampere）で動いた第三者報告がある。
3. **[解釈]** ただし余裕はほとんどない。
   - GPU 側の重みは 73.4 GiB ＝ 1 枚あたり約 18.4 GiB。L4 は約 22.5 GiB しかない。KV と活性化に残るのは 1 枚 2〜3 GiB。
   - PLE（BF16 で 95.4 GiB）はホスト RAM に置くので、L4x4 セッションの RAM が約 120 GiB 以上あることが前提になる。この RAM 量は未公開・未確認。
   - ∴ 土曜の最初の 5 分で RAM と driver を測り、そこで go / no-go を決める。
4. **フォールバック = Qwen3.8-27B FP8**（`mikedan7/qwen3-8-27b-fp8-official`・28.8 GiB・Apache-2.0）を TP4 で回す。
   - [解釈] これなら 1 枚あたり約 7 GiB で余裕がある。FP8 W8A8 は Ada（sm_89）がネイティブに持っている。
5. **[解釈] 一番の戦略リスクは速度。** L4 の帯域は 1 枚 300 GB/s で、RTX Pro 6000（ARC3）の 1/6。
   - 採点の rerun は 240 タスクを 12h で回す。そのうえ NVARC 本体が既に GPU を約 104% 使っている（ARC2 AN002）。
   - ∴ スモークで tok/s を測る前に「hybrid に載せる」と決めない。

---

## 1. ARC3 が使っている Flash-Next の checkpoint

### 1.1 本番（Kaggle・v5 / v12・EXP132）[事実]

| 項目 | 値 | 出典 |
|---|---|---|
| model slug | `keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1`（= HF `RadixArk/Qwen3.8-Flash-Next-NVFP4`・公開・subtitle "Pinned RadixArk ModelOpt NVFP4 checkpoint for private offline evaluation"） | `A3/scripts/upload_taaf_serving_long_ctx_notebook.sh` L49・`kaggle models list -s flash-next` |
| 量子化 | routed experts = ModelOpt **NVFP4（W4A4）**・活性化スケール max・cnn_dailymail で較正。attention と shared expert は BF16。producer 0.46.0 | `A3/wiki/experiments/exp-notes/EXP134-checkpoint-radixark-vs-nvidia-prereg.md` §0・`A3/wiki/research/flash-next-generation-shift.md` §2 |
| ディスク上のサイズ | **125.91 GiB**（起動ログ L62）／Kaggle API の実測は 421 ファイル・125.96 GiB | `A3/wiki/method/flashnext-nvfp4-memory-budget.md`・`kaggle models instances versions files`（本調査） |
| PLE（n-gram / per-layer embedding・layer 2・20M エントリ） | ディスク上は **FP8 で 47.68 GiB**（ファイル名に `ple` を含む shard の合計を本調査で実測）。RadixArk のカードの既定では、ロード時に BF16 へ戻す。keithtyser の patch（`ple_layer.py`・sha pin）と `VLLM_RADIXARK_QWEN38_NVFP4_PLE_FP8` で FP8 のまま保持する | EXP134 §0・memory-budget・`flash-next-generation-shift.md` §2 |
| ★PLE の扱い | **CPU オフロード**（`VLLM_PLE_CPU_OFFLOAD=1`）。別プロセスの `PleOffloadWorker` がホスト RAM に表を持ち、IPC で gather した行を渡す。演算は行列積ではなく gather なので PCIe 往復の負担は小さい | memory-budget「仕組み 1」（起動ログ L54/L112/L425/L431） |
| GPU に載った重み | **81.8 GiB**（v5・MTP あり）。EXP134 は RadixArk の GPU 側を ≈ 72〜78 GiB と書いている（MTP の有無と見積り元で差がある） | memory-budget L418・EXP134 §0/§1 |
| MTP | RadixArk は BF16（4B パラメータ）。v5 は MTP 3、**v12 は MTP 0**。NVIDIA 版の MTP は FP8 で `MTP_WEIGHTS_GIB=2.34` | EXP132・EXP134 |
| ホスト RAM（RTX Pro 6000 機） | setup 時 174.3 GiB → 重み読み込み時 145.07 GiB → run 中 131.80 GiB。`/dev/shm` は 92.9 GB | memory-budget §反例 3・`A3/pull_exp106_v1/vllm-setup-provenance.json` |

### 1.2 ARC3 で使っている・検討した他の checkpoint [事実]

- **NVIDIA 公式 NVFP4**: 重みスケールは MSE。PLE は FP8 のまま。MTP は FP8。GPU 側は約 76 GiB。
  - Kaggle では `xiaoz259/qwen3-8-flash-next-nvfp4`（132.7 GB）。
  - LAN の EXP134 N アームで使う予定（EXP134 §0）。
- **Intel W4A16 AutoRound**: EXP137 で使う（10-01 に kernel v13 を push 済み・SGLang）。詳細は §4.2。
  - `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1`
  - MTP の draft は `dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1`（3.87 GiB・MTP の routed experts は INT4 g32）。
  - 出典: `A3/wiki/experiments/exp-notes/EXP137-sglang-serving-on-origin-prereg.md`・`A3/scripts/build_taaf_sglang_origin_nb.py` L57-59。

---

## 2. Serving engine・版・オフライン配布・フラグ・実測

### 2.1 vLLM（ARC3 本番）[事実]

**版と配布**
- vLLM は `0.1.dev20073+g8e685d198`。docker image `vllm/vllm-openai:qwen38-flash-next` の 6 レイヤを Kaggle Dataset 化したもの（7.9 GB）。
  - dataset: `keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1`（runtime-manifest.json: "Pinned CUDA 13.0 toolchain, … FlashInfer cache, … expert-parallel kernels"）
  - bundle: `keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1`（serving_setup.py・3,100 行）
  - 出典: `A3/data/public_notebooks/keithtyser_duck-qwen3-8-flash-next-nvfp4-mtp/runtime-manifest.json`・`flash-next-generation-shift.md` §2
- 実行環境: CUDA 13.0・Python 3.12.13・glibc 2.35。driver は **580.159.04**（RTX PRO 6000 機）。
  - serving_setup は `TORCH_CUDA_ARCH_LIST=12.0` を強制する（provenance）。
- docker_image は `gcr.io/kaggle-private-byod/python@sha256:57e612b4…`、machine_shape は `NvidiaRtxPro6000`。

**serving_setup.py は L4 では落ちる（fail-closed）**
- L1829: `"rtx pro 6000" not in rows[0]` なら raise。
- L1195: `-arch=sm_120` の compile probe。
- L1571: arch list が 12.0 でなければ raise。
- L191: `MIN_HOST_AVAILABLE_BYTES = 64 GiB`。
- 展開先の空きとして 36.5 GB を要求する。
- 出典: `…/keithtyser_duck-qwen3-8-flash-next-nvfp4-mtp/serving_setup.py`

**フラグ（v5 = 公開ノートのまま）**
- `--quantization modelopt_fp4 --dtype bfloat16 --kv-cache-memory-bytes 5368709120`
- `--max-num-seqs 8 --max-num-batched-tokens 8192 --max-model-len 32768`
- `--speculative-config {"method":"mtp","num_speculative_tokens":3} --max-cudagraph-capture-size 32`
- prefix caching OFF・async scheduling・TP=1
- `--tool-call-parser qwen3_coder --reasoning-parser qwen3`
- 出典: memory-budget「実装」節

**フラグ（v12 = EXP132・自己ベスト LB 4.81）**
- MTP 0・`--gpu-memory-utilization 0.95`（KV のバイト数は固定しない）
- prefix caching ON・`--max-model-len 65536`・7 レーン
- 出典: EXP132 §1・§4.2

**実測値**

| | 値 | 出典 |
|---|---|---|
| v5 の KV | 5 GiB = 表示上 105,202 tok。実体はブロックで、1 req が 38 ブロック中 17 ブロックを固定で確保する → 同時レーンの天井は 6 | memory-budget・`MEM3/kv-per-request-is-dominated-by-fixed-state.md` |
| v5 の生成 / prefill | 生成 ≈ 249 tok/s（全体）／prefill 3,494.7 tok/s | memory-budget・guardrails L130 |
| ★v12 | **KV 12.78 GiB = 486,838 tok = 65,536 の窓 7.43 本**・preemption 0・prefix hit 48%・**生成 ≈ 276 tok/s**・LB 4.81 | EXP132 §4.2-4.3 |
| BF16 KV の密度 | ≈ 38.7k tok/GiB（1 GPU） | EXP132 §4.1 |

### 2.2 SGLang（da-fr の MS2 3 位解法・ARC3 EXP137 で採用）[事実]

**版と配布**
- Pennyroyal fork **v2.5.3**（commit `d00d88e`）と自作 patch 5 本。
  - wheel は `sglang-0.5.19+gd00d88efc8d6`・`torch-2.13.0+cu130`・`flashinfer 0.6.17`（jit-cache `+cu130` と cubin）・`sglang_kernel-0.4.6.post1+cu130`・`sgl_deep_gemm/sgl_deep_ep +cu130`。
  - dataset: `dfranzen/pennyroyal-v253`（6.6 GB・公開）。
  - 出典: `kaggle datasets files dfranzen/pennyroyal-v253`・`A3/data/reference/da-fr_2026-10-01/serving/README.md`
- この fork は RTX PRO 6000 専用。
  - 元リポジトリ名が `jpezzulli/sglang-rtxpro6000`。
  - patch 1 は SM120 用の low-M BF16 GEMM。
  - 起動 env に `TORCH_CUDA_ARCH_LIST=12.0` と `SGLANG_ENABLE_SM120_LOWM_BF16_GEMM=1`。
  - 出典: `build_bundle_pennyroyal.sh` L1227-1231・`kaggle_nb/cell12.py`

**フラグ（cell12）**
- `--quantization auto-round --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.96`
- `--context-length 139264 --max-running-requests 10 --page-size 64`
- `--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 60 --mamba-radix-cache-strategy extra_buffer`
- `--mamba-backend flashinfer --linear-attn-{decode,prefill}-backend flashinfer`
- `--ple-offload-embedding`
- `--speculative-algorithm NEXTN --speculative-num-steps 3`（draft は albucino INT4・FR-Spec の token map）
- `--schedule-policy lpm --reasoning-parser qwen3 --tool-call-parser qwen3_coder`
- `--default-chat-template-kwargs {"preserve_thinking":true}`・TP=1
- 出典: `A3/data/reference/da-fr_2026-10-01/kaggle_nb/cell12.py`

**実測**: prefix 再利用 93.4% は作者が以前の demo run で出した値で、最終構成の値ではない（`A3/wiki/research/milestone2-da-fr-2026-10-01.md` §3・§5）。

### 2.3 thinking の制御（chat template と vLLM）[事実]

出典: `A3/wiki/research/qwen38-flash-next-thinking-controls.md`

- `reasoning_effort` の受理値は **xhigh（既定）/ medium / low だけ**。それ以外の値は template が HTTP 400 を返す。
  - 渡し方は `chat_template_kwargs:{"reasoning_effort":"medium"}`（リクエストごと）か、`--default-chat-template-kwargs`（サーバ既定）。
  - top-level の `reasoning_effort` は Literal（none/low/medium/high）なので xhigh が通らない。この口は使わない。
- `thinking_token_budget: int` で thinking だけに上限を掛けられる（vLLM protocol）。
- `preserve_thinking` は既定 true。
- 公式の推奨サンプリング: T 1.0・top_p 0.95・top_k 20。ARC3 の harness は T 0.6 で回していた。
- `low` は「Keep your thinking brief…」の文を挿入する。ARC3 EXP085 では前置きの散文が死んで不採択。`medium` は指示文を入れない。

---

## 3. 記録されている教訓（serving に効くもの）[事実]

| # | 教訓 | 出典 |
|---|---|---|
| 1 | ★**MTP を外すと KV が 5 → 12.8 GiB（2.6 倍）**。「KV 5 GiB が天井」は MTP の drafter を載せた条件でしか成り立っていなかった。LAN でも MTP 3 → 0 で 207,749 → 444,348 tok | `MEM3/serving-reconfig-mtp-off-long-context.md`・EXP134 §4.0 |
| 2 | ★**vLLM（固定 image）の QSA は BF16 の主 KV しか読めない**（`NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache`）。fp8 KV は MiaAI の QSA patch（AGPL）なら動くが、patch 自身の注記に「長い推論ベンチが 6/6 → 2/6 に落ちた」とある。SGLang（da-fr）は FP8 KV で動いている。閉じたのは vLLM の上だけ | `MEM3/serving-axis-memory-side-is-closed.md`・vLLM issue #54426（未 merge の RFC） |
| 3 | `Initial free memory 94.43 GiB` は重みを載せる前の値。run 中の空きは 42 MB まで落ちる。「空いている」と読まない | memory-budget |
| 4 | Flash-Next の KV は 12/48 層（full attention）だけが長さに比例する。1 req あたりの固定部（再帰状態）が大きいので、レーン数は KV のブロック単位で決まる | `MEM3/kv-per-request-is-dominated-by-fixed-state.md` |
| 5 | ★serving の比較は同じ時間窓で行う。序盤だけのスモークは系統的に良く出る（プロンプトが短い） | guardrails「短いスモークの数字を…」・`MEM3/serving-axis-memory-side-is-closed.md` |
| 6 | 律速は KV より compute が先に来ることがある（27B 世代の EXP088）。飽和曲線を撮ってから KV 軸を動かす | `MEM3/compute-saturates-before-kv.md` |
| 7 | コミュニティ報告: CUDA graph ＋ QSA ＋ NEXTN の組で出力が壊れる事例（DGX Spark） | `flash-next-generation-shift.md` §5 |
| 8 | vLLM fork は assistant の `reasoning` を描画し、SGLang template は `reasoning_content` しか読まない。エンジンを替えると過去の推論が黙って落ちる（EXP137 は shim で対処） | `MEM3/vllm-forwards-assistant-reasoning-vn006-hard.md`・EXP137 §1 |
| 9 | Kaggle 運用: GPU バッチセッションの上限は 2。上限中に新規 slug を push すると、その slug は恒久的に死ぬ。新しい版を push しても前の版の run は止まらない | `MEM3/kaggle-new-kernel-slug-trap.md` |
| 10 | kaggle CLI の「ハング」は SSL。`SSL_CERT_FILE=/etc/ssl/cert.pem` を付ける | `MEM3/kaggle-cli-ssl-cert-trap.md` |
| 11 | 測定ランは提出の 10〜20 倍 GPU を食う。GPU ゼロで取れる情報（ソース・メタデータ）を先に全部取る | `MEM3/gpu-is-the-scarce-resource-not-slots.md` |
| 12 | ARC3 index の設計決定（2026-05-02）に「AGI-2 は L4×4 ライブラリ問題で停滞」とある。当時のオフライン wheel 手順は `A2/wiki/research/competition/offline-pip-runbook.md`（internet ON の CPU ノートで harvest → dataset 化） | `A3/wiki/index.md` 設計決定表 |

**ARC-AGI-2 の公開スレッドから（4×L4 の実地）** [事実] 出典: `A2/data/inputs/kaggle/2026-10-01/…/discussion/732723.txt`

- Dominic の構成: vLLM 0.26（wheel は `dominic789654/arc-vllm026`・**CUDA 13 一式**）で 35B-A3B fp8 を 4×L4 で回して **438 tok/s**。W4A16（experts だけ INT4）は fp8 と同点で 20% 速かった。
- ★`VLLM_USE_FLASHINFER_SAMPLER=0` が必須（image にリンク可能な libcuda.so が無い）。
- ★wheel を `/kaggle/working` に入れない。teardown で出力 commit が 7 GiB になり、ERROR 扱いになる。
- thinking が出力上限を食い切って答えが出ない問題を、二段生成（答えの強制）で回避していた。

---

## 4. 4×L4 への移植の分析

### 4.1 L4 側の前提

**[事実]**
- L4 は 24GB GDDR6・Ada（sm_89）で、FP8 tensor core を持つ（Ada 第 4 世代）。FP4 演算器は無い。
- ARC2 の公開 kernel の machine_shape は `NvidiaL4`（43 本）。うち 2 本は ARC3 と同じ docker image `sha256:57e612b4…` を使っている。
  - 例: `ayodejiibrahimlateef/arc2-v42-docker169-dynamic-l4` の kernel-metadata。出典: `A2/data/inputs/kaggle/2026-10-01/…/kernels/pulls/`
- L4 はこのコンペに attach したノートブックだけで使える。internet は OFF 必須。クォータは 2 倍速で減る。
  - 出典: `A2/data/inputs/kaggle/2026-10-01/arc-prize-2026-arc-agi-2/pages/upgraded-accelerators.md`
- rerun は 240 タスクを 12h で処理する。NVARC 本体の時間充足率は ~104%（`A2/wiki/handoff.md`・AN002）。

**[解釈・要実測]**
- nvidia-smi の L4 の memory.total は 23,034 MiB（= 22.49 GiB）のはず。土曜の最初のセルで確認する。
- ★**L4x4 セッションのホスト RAM と vCPU は Kaggle が公開していない。**
  - AIMO2 の discussion（https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/540909 ・検索要約経由・本文は JS で読めず）に「4×L4 のディスクは最大 57GB」「GCP で L4×4 は g2-standard-48 = 48 vCPU / 192GB RAM しかない」という推測がある。
  - 未確認。RTX Pro 6000 機（g4-standard-48 相当）では 174 GiB 空いていた（provenance）。
- ★**driver が CUDA 13 に対応しているか** [解釈・強めの傍証あり]: Dominic の vLLM 0.26 bundle は `nvidia_cuda_runtime-13.0.96`・`nvidia_nccl_cu13`・`nvidia_cudnn_cu13` を含み、4×L4 で動いた。∴ L4 機の driver も ≥580 系である可能性が高い。L4 はデータセンター GPU なので、足りなくても cuda-compat の逃げ道がある（未確認）。

### 4.2 checkpoint 別の載り方

| checkpoint | 全体 | PLE（ホスト） | GPU 側（非 PLE） | 1 枚あたり（÷4） | 判定 |
|---|---:|---:|---:|---:|---|
| ★Intel W4A16 AutoRound（`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1`・公開・`woochangsim/…-4c67bf6` も同サイズ 181.24 GB） | **168.79 GiB** [事実・API] | **BF16 で 95.37 GiB** [事実・`model-ple-*` 22 shard] | **73.42 GiB** [事実・差し引き] | ≈ 18.4 GiB | [解釈] 載るかどうかの境目。KV と活性化に 1 枚 2〜3 GiB |
| RadixArk NVFP4（ARC3 本番） | 125.96 GiB | FP8 で 47.68 GiB | ≈ 78 GiB | ≈ 19.5 GiB | [解釈] 重いうえに NVFP4 が非ネイティブ → 不採用 |
| VnimanieAI W4A16（compressed-tensors・attention も INT4） | 168 GB | BF16 で 102 GB | **≈ 66 GB（61.5 GiB）** | ≈ 15.4 GiB | [事実] 4×RTX 3090 で 96k 窓・ホスト RAM ≥110 GB 要（HF カード）。**Kaggle に無い**（168 GB のアップロードが要る） |
| Qwen 公式 FP8 | 172.78 GiB | FP8 ≈ 48 | ≈ 125 | ≈ 31 | ❌ 載らない |
| GGUF UD-IQ4_XS（`aaronflouro/…`） | 93.7 GB | — | — | — | llama.cpp 専用。vLLM ではない → 対象外 |
| ★フォールバック: Qwen3.8-27B FP8（`mikedan7/qwen3-8-27b-fp8-official` / `foysalemonshanto/qwen3-8-27b-fp8-repacked-v1`） | 30.89 GB = 28.8 GiB | — | 28.8 GiB | ≈ 7.2 GiB | [解釈] 余裕あり（KV に 1 枚 ~13 GiB） |

**Intel W4A16 の中身** [事実]
- 出典: https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
- INT4 にしていないもの: `lm_head, embed_tokens, visual, linear_attn, self_attn, hyper_connection, mlp.gate, shared_expert, ple, mtp, indexer`
- ライセンスは qwen-community-1.0。

**config** [事実]（https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json）
- hidden 2560・48 層・`num_key_value_heads 2`・head_dim 256
- `moe_intermediate_size 640`・experts 512・top-10
- full_attention_interval 4・PLE は layer [2]

**KV の計算** [解釈]
- full attention は 12 層 × K/V × 2 head × 256 × BF16 ≈ **24.6 KB/token**。ARC3 の実測 38.7k tok/GiB とも合う。
- ★KV head は 2 本しかない。TP4 では各ランクが 1 head を重複して持つので、1 GPU あたり ≈ 12.3 KB/token。全 GPU が全トークンを持つ。
  - VnimanieAI の TP8 実測「~14.7 KB/token per GPU」（indexer cache 込み）と整合する。
- ∴ KV に 1.5 GiB/GPU 回せれば、BF16 で ≈ 13 万 tok ＝ **32k の窓 × 4 本前後**。FP8 KV ならその倍。

**TP4 ＋ INT4 の落とし穴** [解釈]
- 640 / 4 = 160 は group_size 128 で割り切れない。∴ Marlin INT4 の MoE を素の TP4 で分割すると shape エラーになる見込み。
- VnimanieAI も `--enable-expert-parallel (mandatory)` と書いている。→ **TP4 ＋ `--enable-expert-parallel`（EP4）** で起動する。

### 4.3 L4（sm_89）で何がサポートされているか

**NVFP4** [事実]
- Ada に FP4 演算器は無い。
- ARC3 も「Hopper 以前は Marlin 系で bf16 に戻して計算＝容量は得られても速度は出ない」と書いている（memory-budget「なぜ Blackwell 1 枚なのか」）。
- vLLM 0.30 のリリースノートは NVFP4 W4A16 の Marlin 経路に言及しているが、明記されているのは SM100/103 の文脈だけ。

**FP8（W8A8・FP8 KV）** [解釈]
- 重みの FP8 W8A8 は Ada にハードウェアがあり、vLLM も sm_89 で FP8 GEMM を持つ（Dominic の 35B fp8 on 4×L4 が実例）。
- Flash-Next の FP8 KV（QSA 経路）は状況が分かれる:
  - 固定 image（dev20073）では不可 [事実]。
  - vLLM の recipe は `--kv-cache-dtype fp8` を挙げている。v0.30 の注記に "FP8 indexer cache" がある。
  - sm_89 で FP8 KV が動くか・品質がどうかは未確認。→ **まず BF16 KV**。

**QSA と GDN のカーネル** [事実寄り]
- VnimanieAI が vendor image `vllm/vllm-openai:qwen38-flash-next` を **RTX 3090（sm_86）** で動かしている（HF カード・https://www.mindstudio.ai/blog/qwen-3-8-flash-next-local-agent-setup ）。
  - 罠: torch.compile の inductor が QSA の index 選択でハングする → `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'`。
- ∴ Flash-Next の vLLM 実装に Ampere 以上で動く経路がある。sm_89 も同系統で動く見込み [解釈]。

**ARC3 の wheel・image の kernel は sm_89 を含むか**
- **vLLM image のレイヤ**（keithtyser runtime）: 上流 image なので Ampere で動いた実績はある [事実・Vnimanie]。ただし ARC3 の serving_setup.py は RTX PRO 6000 と sm_120 を強制していて使えない（§2.1）。
  - [解釈] 取り出して使うより、**vLLM 0.30.0 の PyPI 版**（Flash-Next 対応が正式リリース・既定は CUDA 13.0）を使うほうが素直。
  - 出典: https://github.com/vllm-project/vllm/releases/tag/v0.29.0 ・ https://github.com/vllm-project/vllm/releases/tag/v0.30.0
- **Pennyroyal SGLang**: SM120 専用の patch と env を前提にしている（§2.2）。
  - FlashInfer の jit-cache・cubin と sglang_kernel cu130 が sm_89 を含むかは未確認。
  - FlashInfer の GDN と mamba backend が sm_89 で動くかも未確認。
  - [解釈] L4 では第二候補。動かすなら `TORCH_CUDA_ARCH_LIST=8.9`、SM120 系 env を OFF、linear-attn・mamba の backend を triton に替える必要がある見込み。
- **既存の Kaggle 上の vLLM 0.30.0 wheelhouse** [事実・API]:
  - ★`aihelpme/kcc-vllm0300-wheelhouse`（3.9 GB・199 ファイル・vllm-0.30.0・torch-2.13.0・flashinfer 0.6.18.post1・`nvidia_*` cu13 一式と nvcc を含む）
  - `konstantinboyko/vllm-0-30-0-py12-torch-2-13-0-cu13-0`（1.5 GB・torch 2.13.0+cu130）
  - `foysalemonshanto/vllm-0-30-0-runtime`（8.0 GB・docker レイヤ形式）
  - どれも中身の完全性は未検証。

**PLE の CPU オフロード** [事実 / 解釈]
- [事実] vLLM の recipe は H100×4 の TP4 で `VLLM_PLE_CPU_OFFLOAD=1` を自動有効にしている。ホスト RAM は「at least 51 GB plus runtime headroom」（FP8 PLE 前提）。
  - 出典: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next
- [事実] VnimanieAI（BF16 PLE 102 GB）は ≥110 GB の空きを要求。mindstudio は「ロード中 ~100GB・128GB が床」。
- [解釈] Intel W4A16 は PLE が BF16 で 95.4 GiB。∴ **L4x4 機の MemAvailable が ≈ 120 GiB 以上**なら通る。g2-standard-48（192 GB）なら通るが、Kaggle の値は未確認。
  - 読み込み中のページキャッシュも要る。`--weight-loader-drop-cache` に相当する手当てや prefetch の抑制が要るかもしれない。
  - TP4 の各ランクが PLE を別々に持つと 4 倍になる。v0.30 は「UVA PLE offload」と「Engram TP（`--engram-config`）」を入れている。共有か分割かを起動ログで確かめる。

**ARC3 の Kaggle model / dataset を ARC2 ノートに attach できるか** [事実]
- 使う model / dataset はどれも **公開**（`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` は `isPrivate: False`・keithtyser・aihelpme など）。Kaggle の Models / Datasets はコンペを問わず attach できる。
  - ARC3 用の自作 bundle（hiranorm 側）は ARC2 では不要。
- ライセンス:
  - Flash-Next 系は **Qwen Community License 1.0**（MAU・商用の制限つき）。
  - ARC2 の rules §5 は、受賞時に「open source model, and open source weights … as defined in the OSI checklist」を要求している。一方で同節 3 は「互換でないライセンスの pretrained model は open source 化しなくてよい」と書いていて、両方が並ぶ。
  - ∴ [解釈] LB とメダルには影響しない。賞金を取りに行く場合だけ要確認。Qwen3.8-27B（Apache-2.0）はこの点でクリーン。
  - 出典: `A2/data/inputs/kaggle/2026-10-01/arc-prize-2026-arc-agi-2/pages/rules.md` L87-93
- 運用ルール [事実]: L4 は ARC-AGI-2 に attach したノートでだけ使える。internet OFF。12h。`submission.json`（code-requirements.md・upgraded-accelerators.md）。

### 4.4 速度の見立て [解釈]

| 基準 | 値 |
|---|---|
| ARC3 の RTX Pro 6000 1 枚（帯域 1.8 TB/s）・MTP 0・7 レーン | 276 tok/s |
| 4×RTX 3090（936 GB/s ×4）・Vnimanie | 単発 100–114 tok/s（MTP あり）・8 本合計 395 tok/s。mindstudio の agentic では ~59 tok/s |
| 4×L4（300 GB/s ×4・PCIe・NVLink なし）・35B-A3B fp8 | 438 tok/s（Dominic） |

- → Flash-Next（6B active・EP4・PCIe の all-reduce）は **合計 150〜400 tok/s** と見る。幅が大きいので実測で決める。
- 12h のうち ~10h を生成に回せたとしても 5〜15M tok ＝ 240 タスクで **1 タスク 2〜6 万 tok**。xhigh の thinking なら 1〜数回の試行で尽きる。
- ∴ `reasoning_effort=medium` と `thinking_token_budget` を使う。NVARC との時間配分を最初に決める。

---

## 5. 土曜（10-03）の最小プラン

### 5.0 前日まで（GPU ゼロ）

1. **CPU ノート**を internet OFF・ARC2 に attach して作る。attach するのは wheelhouse（`aihelpme/kcc-vllm0300-wheelhouse`）と Intel W4A16 と Qwen3.8-27B FP8。
   - `uv pip install --no-index --find-links … vllm==0.30.0` が `/tmp/venv` に通ることを確かめる（`/kaggle/working` には入れない）。
   - `python -c "import vllm, torch; print(vllm.__version__, torch.version.cuda, torch.cuda.get_arch_list())"` で **arch list に `sm_89` か `sm_86` があるか**を確かめる。
   - Intel の `config.json` と `quantization_config.json`（group_size・sym・quant_method）、`ple_reshard_manifest.json` を読む。
   - 欠けていたら、internet ON の CPU ノートで `pip download vllm==0.30.0` を harvest して自前 dataset にする（`A2/wiki/research/competition/offline-pip-runbook.md` の型）。
2. スモーク用ノートを作る。新規 slug を push するときは、先に GPU セッション 2 枠の空きを確かめる（memory `kaggle-new-kernel-slug-trap`）。

### 5.1 スモーク（L4x4・目安 60〜90 分 wall ＝ クォータ 2〜3h）

**セル 1（ゲート・2 分）**
- `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv`
- `/proc/meminfo` の MemTotal / MemAvailable、`nproc`、`df -h /tmp /kaggle/working /dev/shm` を印字。
- ★**MemAvailable < 120 GiB なら Flash-Next の段を飛ばし、5.2 のフォールバックへ。**

**セル 2: Flash-Next の起動**

```bash
VLLM_PLE_CPU_OFFLOAD=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
vllm serve /kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1 \
  --served-model-name flashnext --tensor-parallel-size 4 --enable-expert-parallel \
  --dtype bfloat16 --kv-cache-dtype auto --gpu-memory-utilization 0.93 \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 --trust-remote-code
```

- MTP なし。量子化は auto-round の自動検出に任せる（失敗したら `--quantization auto-round` か `inc` を明示）。
- 起動で落ちたら次の順に下げる: `--enforce-eager` → `--max-model-len 16384` → `--gpu-memory-utilization 0.95`。
- 起動ログから読むもの: `Model loading took X GiB`（1 枚あたり）・`GPU KV cache size`・`Maximum concurrency`・PLE offload の行（共有か分割か）・起動にかかった秒数。

**セル 3: 推論の確認**
- public eval の 4 タスクで program synthesis のプロンプトを 1 回ずつ流す。
  - `chat_template_kwargs={"reasoning_effort":"medium"}`・T 1.0 / top_p 0.95 / top_k 20・`max_tokens 16384`・`thinking_token_budget 12000`
- 4 本を同時に投げ、**合計生成 tok/s・単発 tok/s・TTFT**を測る。
- `transform` を抽出して train ペアで検証する。確かめるのは「書けたか・通ったか」まで（点は読まない・n=4）。
- 余力があれば同時数 1 / 2 / 4 / 8 の飽和曲線（合成で各 2 分）を撮る（memory `compute-saturates-before-kv`）。

**go の線（事前に書く）**
- 起動 OK
- KV で 32k の窓が 4 本以上入る
- 合計 ≥ 150 tok/s
- `transform` が 4 本中 3 本以上で抽出できる

→ 揃えば本格配線（hybrid の時間配分）へ。

### 5.2 フォールバック（同じセッション内）

- **Qwen3.8-27B FP8**（`mikedan7/qwen3-8-27b-fp8-official`）を `--tensor-parallel-size 4 --max-model-len 32768 --gpu-memory-utilization 0.92 --enable-prefix-caching`。
  - 同じ wheelhouse・同じ 4 タスクで tok/s と抽出率を測る。
  - Flash-Next の起動に失敗したら、そのまま実行する。成功した場合も、時間が残れば比較のために流す。
- それも駄目なら、vLLM 0.26 の実績がある `dominic789654/arc-vllm026` で 27B を回す。ただし Qwen3.8 の arch 対応を事前に確かめる。

### 5.3 リスク（大きい順）

1. **ホスト RAM 不足**（BF16 PLE 95 GiB）。値は未公開。
   - → セル 1 で判定する。
   - FP8 PLE の checkpoint（NVIDIA・RadixArk）は重みの部分が NVFP4 なので L4 では非推奨。
2. **VRAM 不足**（1 枚 18.4 GiB の重み ＋ EP での複製）。
   - → 窓や同時数を下げる。
   - Vnimanie 版（GPU 側 ~61.5 GiB）は軽いが、Kaggle に無いので 168 GB のアップロードが要る。土曜には間に合わない。
3. **速度**: L4 は帯域が 1/6 で PCIe の all-reduce もある。12h ＝ 240 タスク ＋ NVARC と時間を取り合う。
4. **arch 未対応**: wheel や FlashInfer に sm_89 の kernel が無い、または JIT が libcuda を見つけられない。
   - → `VLLM_USE_FLASHINFER_SAMPLER=0` を付ける。nvcc は wheel の `cuda_toolkit` を使う。
5. **出力の破綻**: CUDA graph と QSA の組み合わせ（ARC3 の既知事例）。
   - → `cudagraph_mode` を `FULL_DECODE_ONLY` か eager にする。MTP は使わない。
6. **L4x4 のキュー待ち**（09-27〜29 に最大 17h 待ちの報告あり）と、クォータの 2 倍消費。
7. **賞金を取る場合のライセンス**（Qwen Community License）。

---

## 出典 URL（Web）

- vLLM recipe: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next
- vLLM releases: https://github.com/vllm-project/vllm/releases/tag/v0.29.0 ・ https://github.com/vllm-project/vllm/releases/tag/v0.30.0
- QSA fp8 KV の RFC（未 merge）: https://github.com/vllm-project/vllm/issues/54426
- VnimanieAI W4A16（4×/8×3090）: https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16
- 4×3090 の構築記: https://www.mindstudio.ai/blog/qwen-3-8-flash-next-local-agent-setup
- Intel W4A16 AutoRound: https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
- config: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json
- ハードウェアガイド: https://kingy.ai/blog/qwen3-8-flash-next-hardware-requirements-vram-vllm/
- AIMO2 discussion（L4×4 の RAM の推測・未確認）: https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/540909

## 出典（ローカル）

- ARC3: `A3/wiki/handoff.md`・`A3/wiki/index.md`・`A3/wiki/method/flashnext-nvfp4-memory-budget.md`・`A3/wiki/research/{models-that-fit-96gb-2026-09-18,qwen38-flash-next-thinking-controls,flash-next-generation-shift,qwen38-model-generation-shift,milestone2-da-fr-2026-10-01}.md`
- ARC3 の実験ノート: `A3/wiki/experiments/exp-notes/EXP1{32,34,37}-*.md`・`A3/wiki/experiments/guardrails.md`
- ARC3 の生データ: `A3/pull_exp106_v1/vllm-setup-provenance.json`・`A3/data/public_notebooks/keithtyser_duck-qwen3-8-flash-next-nvfp4-mtp/{serving_setup.py,runtime-manifest.json}`・`A3/data/reference/da-fr_2026-10-01/{kaggle_nb/cell12.py,serving/build_bundle_pennyroyal.sh,serving/README.md}`
- ARC3 のスクリプト: `A3/scripts/upload_taaf_*_notebook.sh`・`A3/scripts/build_taaf_sglang_origin_nb.py`
- ARC3 の memory: `MEM3/{serving-axis-memory-side-is-closed,serving-reconfig-mtp-off-long-context,kv-per-request-is-dominated-by-fixed-state,compute-saturates-before-kv,kaggle-new-kernel-slug-trap,kaggle-cli-ssl-cert-trap,gpu-is-the-scarce-resource-not-slots,vllm-forwards-assistant-reasoning-vn006-hard}.md`
- ARC2: `A2/wiki/handoff.md`・`A2/wiki/research/external/landscape-2026-10.md`・`A2/wiki/research/competition/offline-pip-runbook.md`
- ARC2 の Kaggle 控え: `A2/data/inputs/kaggle/2026-10-01/arc-prize-2026-arc-agi-2/{pages/*.md,discussion/732723.txt,kernels/pulls/*/kernel-metadata.json}`
- Kaggle API（読み取りのみ・本調査）: `models instances versions files`（Intel W4A16・albucino・keithtyser NVFP4）・`models instances list`・`datasets files`（pennyroyal-v253・arc-vllm026・kcc-vllm0300・konstantinboyko vllm-0-30-0・keithtyser runtime）
