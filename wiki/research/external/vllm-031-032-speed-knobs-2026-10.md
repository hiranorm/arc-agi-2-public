# vLLM 0.31 / 0.32 で増えた速度の項目は L4×4 の本番に効くか（2026-10-28・調査）

> 発端: ユーザー（10-28）「新しい vLLM の版で追加された項目で高速化できるものがないか。Gemini の回答を載せるが、改めて調査と裏どりをして、試したものは避けて、試せるものを試したい」
> 一次資料:
> - GitHub のリリースノート [v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)・[v0.31.0](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)
> - **0.32.0 の wheel のソース**（`~/vllm032_src_tmp/src/vllm`・manylinux の wheel を展開した）
> - PR [#57355](https://github.com/vllm-project/vllm/pull/57355)
>
> 本番の構成: Qwen3.8-27B FP8（block 128）・TP4・L4（sm89）・MTP 2・同時 21・FP8 KV・prefix cache・LoRA r16・FlashInfer の attention（spec decode のため PIECEWISE）

## 結論

- **PyPI の最新は 0.32.0（10-18）のまま。** 0.33 は出ていない（10-28 に確認）。
- **Gemini が挙げた項目のうち、本番に効く経路が残るものは無い。** 個別の判定は下の表。
- **0.31 / 0.32 の速度の項目は、ほとんどが SM90 / SM100・MoE・MLA・Mamba2・ROCm 向けだった。** sm89 × GDN × MTP に届く新しいものは見つからない。
- **新しい入口が 1 つだけある。** `--linear-backend triton` で、FP8 の行列積の kernel を選べる。
  - これは ideas の未測定の項「Marlin → Triton の W8A8」と同じものを、公式のフラグで入れる経路になる。
  - 見込みは、得が小さいか負け（下記）。

## Gemini の回答の裏取り

| 主張 | ソース / 記録での判定 |
|---|---|
| `--max-num-batched-tokens` 8192〜16384 で TTFT が劇的に縮む | **試行済み**。exp137 で 8192 にしても prefill は 1.00 倍・tok/s 0.996 倍。prefill 中の decode は 1/4 に減った（損の側）。exp141 で小さい側も得なし |
| `--enable-chunked-prefill` | V1 では常に有効。触る knob ではない |
| `--kv-cache-memory`（プロファイルを省いて起動が速くなる） | 実在するフラグは `kv_cache_memory_bytes`（`config/cache.py:257`）。util の代わりに KV の量を直接指定するだけで、物理メモリは増えない（util 0.93〜0.95 の系統は exp070 / exp087 / exp088 で測り済み）。起動の短縮は 12h のうち秒の桁 |
| `--api-server-count 4` で throughput が最大 +85% | フラグは実在する（#60723 は最も空いている API の worker に振る）。ただし得は「短い要求の req/s」の話。本番は 21 本の長い生成（全体で ~400 tok/s）で、frontend は律速でない。**天井 ≈ 0** |
| `--optimization-level 3`（-O3）で all-reduce や attention が融合されて速くなる | **否定**。ソースに `O3: Currently the same as -O2` とあり、O2 と O3 の設定の辞書は同一（`config/vllm.py:124〜336`）。既定は O2。all-reduce と RMSNorm の融合（`enable_allreduce_rms_fusion`）は SM90 / SM100 の条件で、sm89 では O2 / O3 とも切れる |
| `vllm download-kernels` / `vllm preload --preload-autotune` | 実在する（#58765・#60085）。FlashInfer の事前ビルドの kernel と、autotune の表の保持。起動時間の話で、sm89 の decode の速さは変わらない。autotune の対象は SM100 の MoE / GEMM が中心 |
| LMCache / KV の外部キャッシュ | 同じプロンプトを繰り返し使う運用で TTFT が縮む話。本番の prefix hit は中央 6.1%（AN031）。代わりに組み込みの `--kv-offloading-size` を下に記録した |
| vLLM-Omni | マルチモーダル / 音声の serving。対象外 |

## 0.31 / 0.32 の項目で、本番の構成に関係しうるもの（ソースで確認）

| 項目 | 判定 |
|---|---|
| `--linear-backend triton`（`_LINEAR_BACKEND_KERNEL_MAP`） | **使える**。sm89 の block FP8 の候補の順は FlashInfer DeepGEMM → DeepGEMM → CUTLASS block → B12x → **Marlin（現行）** → Humming → **Triton block W8A8** → torch blockwise（SM90 のみ）。Triton は Ada の FP8 tensor core を使う W8A8 になる。**L4 向けに調整した config は wheel に無い**（L40S・L20 にはある）ので、既定の tile で動く。見込みは下の「Triton W8A8 の見積もり」 |
| Humming（0.32 で SM90 では Marlin より優先） | 優先は `{90}` だけ（`humming/priority.py`）。sm89 では Marlin のまま。`--linear-backend humming` は別の package の install が要る（`has_humming()`）。未確認 |
| `--performance-mode throughput` | `max_num_batched_tokens` と `max_num_seqs` の既定を 2 倍にするだけ（`arg_utils.py:3130`）。本番はどちらも明示しているので、**何も変わらない** |
| `enable_adaptive_verification`（DSpark で検証の幅を要求ごとに削る） | **0.32 でも使えない**（HARD・この版の構造）。理由は 2 つある: ①SSM（GDN）の backend は `supports_device_cpu_query_lens_mismatch` から外されたまま（`backend.py:226`）②FlashInfer も SM100 系でしか True にならない（`flashinfer.py:490`）。exp064 の再開の条件①は満たされない |
| ReplaySSM（`use_replayssm`）・Mamba の shared-prefix checkpoint | Mamba2（`mamba_mixer2`・NemotronH）向け。checkpoint は EAGLE / MTP の分岐の位置で効く。GDN の decode の速さには効かない |
| max_num_seqs が 8 の倍数でないときの崖（#57355・0.31 で修正） | spec decode を使わない FULL graph の話（capture のはしごの外れ）。本番は spec decode で PIECEWISE なので当たらない |
| `--kv-offloading-size`（CPU への KV の退避・`OffloadingConnector` は hybrid に対応 = `SupportsHMA`） | 経路はある。効くのは「preempt から戻るとき」と「rescue の 6.5〜7 万トークンの再 prefill が、KV の退去のせいで prefix に当たらないとき」だけ。rescue が当たらない原因（再トークン化のずれか、退去か）は未確定（ideas の「rescue の prefill の stall」）。PCIe の書き込みの費用と、Kaggle のホストの RAM の量も未確認 → **天井が測れていない。先に、rescue の発火ごとの cached_tokens を記録する** |
| `--max-num-active-seqs`・adaptive な `--long-prefill-token-threshold`（0.31） | スケジュールの手。同じ系統の手は AN031 で全部負けている。prefill の線形性（exp141）から、得が出る機序が無い |
| GPU の n-gram の speculator（#40704） | MTP と併用できない。思考の地の文では受理が MTP 2（2.4）を超える見込みが無い |

## Triton W8A8 の見積もり（机上・未測定）

- **decode（1 歩 ~127 ms）**:
  - 行列積は M = 63（21 本 × 3 トークン）で、帯域律速になる（L4 の bf16 の稜線 ~400 FLOP/byte に対して、FP8 の重みで ~126）
  - 重みの読み出しは 6.75 GB / GPU で ~22 ms（ピーク時）。Marlin はこの床に近いはずで、Triton（調整なし）が上回る余地は小さい
  - 活性化の量子化の kernel が 1 線形層ごとに増える → **負けの側**
- **prefill（限界費用 ~0.7 ms / トークン・exp141）**:
  - 行列積の分は ~0.17 ms（bf16 の 60〜70% の効率と仮定）→ FP8 で ~0.09 ms
  - 残りの多くは SHM の all-reduce（exp025: 8,192 トークンで 3.27 s ≈ 0.4 ms / トークン）
  - → prefill は ~10% 速くなる見込み。prefill は壁時計の ~6〜8% なので、全体で **~+0.7%**
- 合わせて期待値は **0 以下**。ただし 1 歩の内訳は測っていない（ideas の「step 時間の内訳を測る」）。行列積の割合しだいで、符号が変わりうる

## 残る問い

- 1 歩 127 ms のうち、重み（~22〜30 ms）と通信（13〜17 ms）を除いた ~80 ms が何か。attention・GDN の状態・MTP の draft・サンプラーのどれか
  - これが分かれば、`--mamba-ssm-cache-dtype bfloat16`（ideas・精度が検証できず保留中）や NCCL の env の価値が決まる

## 追記（同日）: nightly（0.32 の後の main）・EAGLE-4・SGLang・NVFP4 KV × MTP 3

**nightly**: GitHub の検索で、10-18 以降に merge された PR を、題名の語で拾った（GDN・MTP・speculative・FlashInfer・mamba・hybrid・cudagraph・Qwen3.8・L4・fp8 kv）。
- **#60532（10-22）「Decode FlashInfer spec queries with fa2 on pre-SM90 GPUs」= 本命**
  - SM90 より前の GPU で、MTP の検証を fa2 の decode（`q_len_per_req`）に回し、`UNIFORM_BATCH` を報告する → PIECEWISE から FULL へ
  - PR の実測は SM80・Qwen3.8-27B・MTP 3・batch 1 で +47%（TP2 で +36%）。exp137 の再開の条件そのもの
  - 変わるのは flashinfer.py の 1 本だけで、0.32 にそのまま当たる → [exp147](../../../experiments/exp147/README.md) で測る
- #60896（10-18）: 本番の 0.32（CUDA 13 の wheel）はすでに `GDN spec decode kernel: cuda` → 当たらない
- ほかは ROCm・XPU・SM90 / SM100・MoE・MLA・NIXL 向けか、bugfix
  - 本番の構成に関係するのは #61019（OffloadingConnector と MTP の group）・#63186（drafter の LoRA）だけで、どちらも速さの項目ではない
- FlashInfer は main で 0.7.2.post1 に上がった（#63466）。0.32 の 0.7.0.post1 で #60532 は足りる

**EAGLE-4**:
- `EAGLE-Corp/Qwen3.8-27B-EAGLE4` の main は sha f58a598（最後の更新は 10-19 の README だけ）= **exp107 で測ったのと同じ checkpoint**。新しい drafter は無い
  - EAGLE-Corp の model は、ほかに Nemotron-3.5-Super-VL の 1 本だけ。GGUF の写し（第三者）はある
- 公表の値は B300 × 4・同時 1・出力 4k まで（T 1 で 2.59 倍・MTP の 1.65 倍）。同時を上げたときと、長い文脈の値は無い
- vLLM への統合は WIP の PR #63028（外部 plugin の hook）で、未 merge
- exp107: ARC の思考で K 2 の受理長 2.402 対 MTP 2 2.519 → 打ち切り（SOFT）。再開の条件（ARC の思考で学習し直す・同時を下げる・新しい checkpoint）はどれも満たされていない

**SGLang × 長い文脈 × 投機**:
- 測ったのは exp036 の S1 だけ（SGLang 0.5.20 ＋ MTP NEXTN 3・同時 24・思考の頭 0〜48k）。272 tok/s（vLLM の MTP 3 は 393）
- ただし L4 のメモリで定常運転できず、「エンジンの速さの比較ではない」（SOFT）
- **5 万を超える長い文脈で、投機つきの速さを測った記録は無い**（vLLM でも SGLang でも）
- SGLang は L4 で KV が vLLM の約半分（mamba の extra_buffer）なので、長い文脈はいちばん不利な側。新しい版の情報も見つからなかった → 優先しない

**NVFP4 KV × MTP 3（机上・既存の実測から）**:
- exp036（vLLM 0.30・同じ負荷）: MTP 3 は同時 17 / 19 / 24 で 358 / 364 / 393 tok/s。MTP 2 の同時 21 は 418
  - KV が足りていた同時 17 / 19 でも MTP 3 は負けている → 負けの源は KV ではなく、1 歩の検証の重さ（1 本 4 トークン）
- exp095: NVFP4 の KV は容量 ×1.62・1 歩 0.969 倍
- MTP 3 の全体は同時^0.28 で伸びる → NVFP4 で同時 28 にしても ~410 × 0.97 ≈ 398 < 418 → **今の 1 歩の費用のままでは届かない見込み**
- **ただし #60532 の FULL graph で検証の費用の形が変わる**（PR の実測も MTP 3）→ exp147 が GO なら、MTP 3 を先に測り直し、その後で NVFP4 との組を見る

### EAGLE-4 を動かせるエンジン（同日・ユーザー「SGLang と TokenSpeed は EAGLE-4 がもう使えない？」「https://github.com/eagle-hq/vllm」）

一次資料: [eagle-hq/EAGLE-4 の docs](https://github.com/eagle-hq/EAGLE-4/tree/main/docs)（support-matrix・known-limits・compatibility・kernels・quickstart-vllm・LICENSE を読んだ）と、[eagle-hq/vllm](https://github.com/eagle-hq/vllm) の `eagle/v0.1.0` 対 main の比較（GitHub API）

- **使える（ただし、どれも patch を当てた build ＋ plugin の `eagle-harness`）**
  - SGLang: `0.5.23.dev252+eagle.N`（docker の `eagle-4-sglang:0.1.2` か、専用の index の cu130 の wheel）
  - vLLM: fork の `0.32.0rc1.dev283+eagle.N`（**素の 0.32.0 は対象外**と明記）。MRV2（`VLLM_USE_V2_MODEL_RUNNER=1`）と `--attention-backend CUSTOM` が要る
    - fork は main に対して 33 commit が先行し、62 ファイルが変わっている。投機の method の registry・検証の hook・GDN の verify extension・KV の group の大きさ・Blackwell の BF16 GEMM など
  - TokenSpeed: `0.1.1+eagle.N`（fork）
  - 上流への merge: vLLM は WIP の #63028、SGLang は見つからない
- **本番（L4・FP8・LoRA・同時 21・61k の思考）とぶつかる点**
  - ①**vLLM の木の検証は、量子化していない KV が要る**（known-limits）→ BF16 の KV で容量は FP8 の ~0.55 倍。12h は KV 律速の区間がある（AN031: 容量 +8% で +1.45 点）→ 大きな損の側
  - ②実測は B300 / MI355X だけ。L4（sm89）は Triton の段（sm_80 以上）でコンパイルが通るだけの扱い
  - ③数字は全部 BF16 の target。FP8 の target と LoRA の記述は無い
  - ④高い負荷では得が縮む。B300 TP4 の対 素（投機なし）で:
    - SGLang の木: 同時 8 で 2.09 倍・64 で 1.39 倍
    - vLLM TP4: 1.16〜1.21 倍
    - TokenSpeed の chain: 同時 64 で 1.02 倍
    - うちの MTP 2 は L4 の同時 21 で、対 素 1.40 倍（exp036）
    - 20 本以上が走ると、同梱の rounds は検証の幅を 16 → 4 に絞る
  - ⑤ARC の思考での drafter の受理は、chain で MTP 2 を下回った（exp107・K 2 で 2.402 対 2.519）。木で取り戻せるかは未測定
- **license**: 「Eagle 4 Source-Available License」（OSI の承認なし・商用の売上の上限つき）
  - 規則 5.1.a は、勝者に open source の system / model / weights を求めている。5.3 は、互換のない license の pretrained model を例外にしている → **賞の対象としてはグレー**（メダルには関係しない）
- **判断（SOFT）**: 今週は回さない。L4 では①（BF16 の KV）が本番の KV 律速と正面からぶつかり、⑤で受理の優位の証拠も無い
  - 安い確かめ方（再開するなら）: Colab G4（sm120 は prebuilt の SASS がある）で、harness の木の受理を ARC の思考で測る。exp107 の item で、Kaggle のクォータは使わない
  - 木の受理長が MTP 2 を大きく上回り、かつ chain か FP8 KV で使える経路が出たら、L4 で 1 腕

## 追記（10-28 夜）: `VLLM_SKIP_P2P_CHECK` と Ray（ユーザーの問い）

- `VLLM_SKIP_P2P_CHECK`: 0.32 の既定は `1`。効く場所（`_can_p2p`）は「PCIe だけの 3 枚以上」の判定の後で、L4×4 には届かない → no-op。TP4 の custom all-reduce は `fully_connected` の上書き（exp148 の腕 C）でだけ開く
- `--worker-use-ray`: 今の vLLM に無い。1 台の既定は `mp` で、本番（exp147 のログ）も `multiproc_executor` → Ray の費用は元から 0（HARD・1 台・TP4）
- 詳しくは [exp148](../../../experiments/exp148/README.md) の冒頭


## 追記（2026-10-30）: Reddit r/Vllm「P2P なしで 4× L4 に 27B 推論モデル（~104 tok/s）」（ユーザーが本文を共有・URL は reddit.com/r/Vllm/comments/1ww69fo・こちらからは取得できない）

- 構成: `RadixArk/Qwen3.8-27B-NVFP4`（Marlin で W4A16 として）・vLLM 0.29.0・TP4・`--disable-custom-all-reduce`・`NCCL_P2P_DISABLE=1`・util 0.90・窓 32,768・**同時 4**・`--max-num-batched-tokens 8192`・DFlash2（k 7）・prefix cache・qwen3 の reasoning / tool parser
- 数字: DFlash2 k 7 で非投機の ~5 倍・TP2 80.6 対 TP4 104.1 tok/s（+29%・同時 4 の 1 本の速さ）・KV の使用率 ~5%
- 私たちの記録との照合:
  - custom all-reduce を切る・P2P を切る = 本番と同じ状態（TP4 の PCIe では vLLM が CA を自分で切る・NCCL は全設定で SHM = exp148 の段 1）→ 新しい手ではない。`NCCL_P2P_DISABLE=1` は exp148 の土曜の段 1 で確かめる
  - TP4 > TP2: exp148 の腕 T2 の見込み（KV 律速で害）と同じ向き。ただし彼らは同時 4・KV 5% で、KV 律速ではない運用点
  - DFlash2 k 7: exp060（同時 21・vLLM 0.30）で D7 は MTP 2 の 0.564 倍・KV −55% = 同時が低いときの得。私たちの同時 21 では負け（SOFT）
  - `--max-num-batched-tokens 8192`: exp137 で prefill 1.00 倍・KV −2.5% = 得なし
- **新しい手がかり = 重みの checkpoint**: HF の `RadixArk/Qwen3.8-27B-NVFP4`（sha 319f741c・2026-08-22・Apache-2.0・base Qwen/Qwen3.8-27B）は **MIXED_PRECISION**（`hf_quant_config.json`: MLP の gate / up / down = NVFP4・group 16、linear attention の射影 = FP8、KV = FP8）・全体 21.9 GB（本番の FP8 は 1 枚 7.41 GiB × 4 ≈ 29.6 GiB）・`mtp.*` 15 本あり（`mtp_num_hidden_layers` 1）
  - 見込み（未測定・算数）: 重みが 1 枚 ~5.1 GiB → KV ~+2.3 GiB / 枚（~+20%）・MLP の重みの読みが半分 → Marlin の時間（1 歩の 26%）が縮む
  - 負け筋: 精度（exp015 の INT4 W4A16 は G4 のゲームで −4.33・SOFT）・本番の LoRA（FP8 の base で使っている adapter）を NVFP4 の base に載せたときのずれ・L4 の Marlin で NVFP4 × LoRA × MTP が通るか（未確認）
