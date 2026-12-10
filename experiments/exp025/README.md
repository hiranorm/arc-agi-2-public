# exp025 — L4×4 の GPU 間通信（all-reduce）と HBM 帯域のマイクロベンチ: decode の 1 歩のうち通信は何割か【v1 完了（通信は 1 歩の ~19%・間）・v2 完了（P2P/CUMEM は TP4 で 3.9〜7.6 倍遅い → TP4 は SHM のまま）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp012](../exp012/README.md)（L4×4 の vLLM は TP4 で custom all-reduce が切られ PYNCCL に落ちる・詰まりは全外れ × 遅い再 prefill）・[exp007](../exp007/README.md)（16 本・24k で 223.5 tok/s）・ideas「TP2 × 2」

## 背景と目的

- ユーザー（2026-10-10）「ゲームの遅さの主因って KV の追い出しで本当に合ってる？ TP4 の通信が律速かは exp024 でわかるの？」→ 追い出しは「詰まり（区間の ~22%）」の主因で、遅さの大部分は詰まりの無い区間の decode の速さ。その内訳は未測定。exp024（TP4 だけ）では通信が律速かは分からない → **①マイクロベンチを作る**（ユーザー「作っておいて。今日 L4×4 空いてる。今は 2 枠使っていい」）
- 問い: **decode の 1 歩（16 本 ~72 ms・24 本 ~115〜130 ms）のうち、TP4 の all-reduce が何割か**。TP2 なら vLLM の custom all-reduce が使えるか（PCIe で P2P が無ければ使えない）。重みの読み出しの下限（1 枚の重み ÷ HBM の帯域）も同じ機で測る

## 設計（[bench_allreduce.py](bench_allreduce.py)・[build_bench.py](build_bench.py)・CPU テスト 10・commit だけ）

- vLLM 0.30 の wheelhouse を exp007 と同じ手順で venv に入れ、**その torch / NCCL / vLLM** で測る（vLLM が使う NCCL と同じ版）。27B の config.json から hidden と層の数を読む（重みは読み込まない）
- torchrun で **4 枚（TP4 相当）→ 2 枚（GPU 0,1 と 2,3・TP2 相当）**。区間（どれかが落ちても残りを測る・区間ごとに JSON を書き足す・区間ごとに 180 秒の watchdog・各 run は `timeout 900`・止まりうる区間ほど後ろ）:
  1. torch の NCCL（eager）: decode の 1 歩の大きさ（本数 1〜32 × hidden・bf16）と prefill の塊（512 / 2048 / 8192 トークン・bus bandwidth）
  2. HBM の帯域（1 GiB の copy・全 GPU 同時・最小の rank）
  3. torch の NCCL を CUDA graph に 1 歩分（2 × 層の数）まとめて取り込んで再生（vLLM の decode は cudagraph）
  4. **vLLM の PyNcclCommunicator**（TP4 の vLLM が実際に通る経路・eager と graph）
  5. vLLM の CustomAllreduce: 初期化できるか（disabled か）・`can_device_access_peer`・**結果が正しいか**（rank + 1 の和）・使えれば eager と **graph**（vLLM の decode と同じ registered の経路）
- 1 層に all-reduce 2 回（attention の出力・MLP の down）→ 1 歩 = 2 × 層の数。埋め込み・lm head の集約は数えない（下限の見積もり）
- NCCL_DEBUG=INFO の経路（P2P / SHM）と `nvidia-smi topo -m`・`-p2p r` を残す
- 出力: `/kaggle/working/exp025_{w4,w2}.json`・`exp025_report.json`・ログ。クォータ: install ~4 分 ＋ ベンチ ~5〜10 分 → L4×4 で ~0.5h 分

## 事前登録（2026-10-10・結果の前に固定）

> 既存記録の grep（`grep -rln -E "exp025|allreduce|all-reduce|PYNCCL|PyNccl" wiki/ experiments/*/README.md <memory>/`）: exp012（TP4 で custom all-reduce が切られ PYNCCL）・exp014 / 017 の起動ログ・ideas（TP2 × 2）・flash-next-on-4xl4。all-reduce の時間を測った記録は無い

- **主の指標**: 通信の割合 f(b) = 1 歩の all-reduce の時間（**PyNccl の graph**・取れなければ torch の graph・それも無ければ PyNccl の eager）÷ 実測の 1 歩の時間。b = 16（exp007 の speed-eval 223.5 tok/s → 71.6 ms）と b = 24（exp012 v2 のゲーム ~182〜210 tok/s → 114〜132 ms）
- **判定**:
  - **f(16) ≥ 0.30 → TP4 の通信は律速の一因** → TP2 × 2 の commit を作る価値あり（TP2 の通信 = w2 の custom all-reduce か NCCL の 1 歩で、どれだけ減るかも並べる）
  - **f(16) < 0.15 → 通信は律速ではない（SOFT）** → TP2 × 2 は優先度を下げたまま（KV の半減の損だけが残る）
  - 間 → 記録だけ（次の手は重みの読み出しの下限と並べて決める）
- 記述: 重みの読み出しの下限（1 枚の重み = text 部分の重みのバイト ÷ 4 を HBM の帯域（GB/s = 1e9）で割る・GiB と混ぜない）と 1 歩の残り（実測 − 通信 − 重み）・prefill の塊での bus bandwidth（全外れの再 prefill の通信の重さ）・NCCL の経路（P2P / SHM）・w2 で custom all-reduce が使えるか
- この計器に負けうる経路は写るか: 写る（通信が遅ければ時間に出る）。写らないもの: 実際の vLLM の 1 歩の中での重なり（通信と計算の overlap・同期待ち）・GPU の熱や同時に動く計算との干渉 → f は「計算と重ならないとしたときの上限寄りの値」。実測の 1 歩は別の日・別の負荷の値

## 結果（2026-10-10・`runs/v1/`）

一次データ: `exp025_{w4,w2,w2b}.json`・`exp025_report.json`（topo・NCCL の経路の行）・各 `.log`。全区間が全 rank で成功（止まり 0・custom all-reduce の正しさ OK）。所要 226 秒。

### 27B と機の事実

- 27B: hidden 5,120・64 層（full_attention と linear_attention の混在）→ **1 歩 = all-reduce 128 回**。重みのディレクトリ 28.77 GiB
- L4 の HBM の copy 帯域 **231 GB/s**（4 枚とも・仕様 300）
- topo: 4 枚とも **PHB**（CPU のホストブリッジ経由の PCIe）・`nvidia-smi topo -p2p r` は全組 OK・`can_device_access_peer` True。**それでも NCCL は全経路を SHM（ホストメモリ経由）で張っている**（P2P を使っていない）。NCCL 2.29.7
- vLLM の custom all-reduce: 4 枚は「PCIe のみの 3 枚以上は非対応」で disabled（本番の警告と同じ）。**2 枚（0,1 と 2,3）では有効で、結果も正しい**（P2P は実際に通る）

### decode の 1 歩の通信（ms / 1 歩 = 128 回・bf16）

| 本数 | TP4 PyNccl graph（vLLM の本番の経路） | TP4 torch graph | TP2 PyNccl graph | **TP2 custom all-reduce graph** |
|---|---|---|---|---|
| 1 | 2.98 | 4.31 | 1.77 | 0.88 |
| 8 | 7.29 | 8.69 | 5.92 | 3.30 |
| 16 | **13.24** | 14.74 | 9.07 | **6.20** |
| 24 | 16.87 | 18.10 | 11.36 | 9.11 |
| 32 | 19.50 | 20.67 | 14.84 | 11.99 |

（w2 と w2b は decode で ±1%・prefill で ≤ 5% → GPU の組で経路は変わらない）

- **f(16) = 13.24 / 71.6 = 0.185 → 事前登録の「間」（0.15〜0.30）→ 記録だけ**。分母を exp007 の他の KV 帯（278 / 262 / 241 / 215 tok/s）や 16 本区間の平均 242.9 に替えても 0.18〜0.23 で「間」のまま（即時監査）。f(24) は exp012 の詰まりの無い区間（~234 tok/s → 102.6 ms）で ~0.16（初稿の 0.13〜0.15 は詰まり区間を含む分母で小さく出ていた・訂正）
- f の向き（訂正）: 事前登録では「計算と重ならない上限寄り」と書いたが、vLLM の TP の decode では all-reduce は次の層の前で待つクリティカルパスにあり、rank 間の到着のずれも上乗せされる → **単体の値は実際に表に出る通信の下限寄りでありうる**（プロファイルは無い）
- **1 歩の内訳の目安（16 本・71.6 ms）**: 通信 13.2（18%）・重みの読み出し 29〜33（41〜47%・31 GB はディレクトリ全体 = 上限側、27 GB の側は測った根拠が無い・copy の帯域は読み出し専用より低い可能性があり、この「下限」は高すぎる疑い。exp007 の当てはめの切片 28.3 ms もこれを下回る）・残り（KV の読み出し・attention・その他）は差し引きで 25〜29（同じ不確かさ）。重みの読み出しが最大の成分という読みは、残りとの差が数 ms で**弱い**。通信を 0 にしたときの +23% は単体の値からの算術で、上限ではない
- 通信は本数とともに増える（1→16 本で 0.68 ms / 本・16→32 本で 0.39 ms / 本）→ FP8 KV で 32 本に増やす運用点（exp010 の見込み ~400 tok/s・80 ms / 歩）では f ≈ 0.24 で 0.30 の線に近づく（外挿・48 本は未測定）

### prefill の塊の通信（TP4）

| 塊（トークン） | 1 回の all-reduce | 1 歩（128 回） | bus bandwidth |
|---|---|---|---|
| 512 | 1.64 ms | 0.21 s | 4.8 GB/s |
| 2,048 | 6.44 ms | 0.82 s | 4.9 GB/s |
| 8,192 | 25.5 ms | **3.27 s** | 4.9 GB/s |

- **prefill の通信だけで ~2.5k tok/s が上限**（8,192 / 3.27 s・busbw は塊の大きさに依らず ~4.9 GB/s → 1 トークン ~0.40 ms）
- **「ゲームの詰まりの遅さは prefill の all-reduce」は未確認（SOFT・即時監査で格下げ）**: exp012 の「詰まり中の実効 ~1.8k tok/s」は別の日の run・10 秒区間・同時の decode を含む粗い率で、2.5k と 28% 違う。言えるのは「重ならなければ、通信は詰まり中の prefill 時間の最大 ~7 割を説明しうる」まで。計算（FP8 の GEMM・長文脈の attention）の分は測っていない。exp012 の結論は「全外れの量 × 遅い prefill」の積で、通信が説明しうるのは後者だけ。反証 / 確認の手: vLLM の TP4 で長いプロンプト（~32k）を 1 本だけ prefill して壁時計を 0.40 ms / トークンと比べる、または P2P に切り替えて busbw の変化と prefill 時間の変化が比例するかを見る
- TP2 の prefill の通信は 8,192 で 2.52 s（1 組）→ 2 組で並べれば prefill の容量は ~2.6 倍（算術）。ただし w2 と w2b は順に回しており、2 組が同時に SHM / ホストブリッジを使うときの競合は測っていない・1 枚あたりの計算は 2 倍

### TP2 × 2 の見込み（記述・測った値からの外挿）

- decode: 1 枚の重みが 2 倍 → 読み出し 58〜67 ms / 歩。1 組 8 本なら ~58 ＋ 3.3（custom AR）＋ ~29（残り）≈ 91 ms → 2 組で ~176 tok/s（TP4 の 16 本 223 より下）。1 組 16 本の ~260 は KV が載らない（1 組の KV は BF16 で ~15 万トークン程度の粗い推定 → 8 本 × 3 万でも FP8 KV が前提）。前提を揃えて TP4 も FP8 × 32 にすると ~400 tok/s（exp010）→ **decode では TP2 × 2 は見込みが薄い（SOFT・外挿・揃えるとむしろ強まる）**
- prefill（ゲームの再 prefill・直答の長いプロンプト）では TP2 × 2 が効きうる

### 判定と次の手

- **判定（事前登録）: f(16) = 0.185 → 間 → 記録だけ**。TP2 × 2 は decode の見込みが薄いので優先度を下げたまま（SOFT・外挿）
- **新しい手がかり（事前登録外・記述）**: ①**NCCL が P2P を使わず SHM を選んでいる**（PHB の機・`isAllCudaP2p 1` なのに SHM）。custom all-reduce が 2 枚で正しく動く = P2P は機能として通る（帯域は示さない・VM の PHB では P2P が SHM より遅いこともあり、それが NCCL の既定の理由でありうる）→ `NCCL_P2P_LEVEL=SYS` で切り替えたときに decode の通信と prefill の busbw が縮むか → **同じベンチに環境変数 1 つ（＋ピア間の copy の帯域・本数 40 / 48・w2 と w2b を同時に）を足して回す（~0.3h）**。本番の vLLM が SHM を選んでいるかもログが無く未確認（次の commit に NCCL_DEBUG=INFO） ②decode の最大の成分は重みの読み出し → 1 歩に載せる本数を増やす（**FP8 KV で KV の容量 ×1.82 → 同時 32 本以上**・exp010 で L4 の +23〜42% を実測）が、1 回書き xhigh（exp024・BF16 KV・同時 16）の次の版の候補
- 適用範囲: 合成の all-reduce（計算と重ならない上限寄り）・1 回の commit・1 台の機（topo は日によって変わりうる）

## v2: NCCL を P2P に切り替える（2026-10-10・ユーザー「回してよい」・結果の前に固定）

- 変更（同じ slug の version 2・CPU テスト 13）: 同じ機で **SHM（既定）と P2P（`NCCL_P2P_LEVEL=SYS`）を並べる**（日や機で topo が変わるので v1 の値とは比べず、同じ run の中で比べる）。TP2 は **2 組（0,1 と 2,3）を同時に**回す（競合）。本数に 40 / 48 を足す（FP8 KV で本数を増やす運用点）。**ピア間の copy の帯域**（rank 0 のプロセスから他の GPU へ 256 MiB・P2P が帯域として速いか）を足す
- 実施前レビュー: 省いた（理由: 差分は計測の追加と起動の並べ方だけ・v1 のレビューで作った watchdog と区間の try がそのまま効く・失敗しても失うのは L4×4 ~0.3h）
- **判定（事前登録）**:
  - **P2P で decode の通信（TP4・PyNccl graph・16 本）が SHM の ≤ 0.7 倍、または prefill の busbw が ≥ 1.5 倍 → 次の vLLM の版に `NCCL_P2P_LEVEL=SYS` を足す候補**（その commit で 1 歩の実測と NCCL_DEBUG=INFO の経路を確かめる）
  - ≥ 0.9 倍かつ busbw ≤ 1.1 倍 → P2P は効かない（SHM のまま・SOFT）
  - NCCL が P2P を張らない（`via P2P` の行が無い）→ 環境変数では切り替わらない
  - 記述: 2 組同時の TP2 の通信が v2 の中で（同時でない w4 からは比べられないので）custom AR / PyNccl の値として出る・ピア間の copy の GB/s・本数 40 / 48 の f（FP8 × 32 の見込み 80 ms / 歩で f ~0.24）
- この計器に負けうる経路は写るか: 写る（P2P が遅ければ時間に出る）。写らないもの: 本番の vLLM の 1 歩の中での効き（次の commit で）

### v2 の結果（2026-10-10・`runs/v2/`・同じ機・L4 × 4・NCCL 2.29.7）

- **経路**: P2P の腕では NCCL の経路が `via P2P/CUMEM` に替わった（SHM の腕は `via SHM/direct/direct`）→ 環境変数で切り替わることは確かめた
- **TP4（主の指標・PyNccl の graph・1 歩 = 128 回）**: 16 本 **SHM 13.36 ms 対 P2P 101.77 ms（7.6 倍遅い）**・24 本 16.8 対 65.1・32 本 19.5 対 80.2・48 本 24.4 対 118.3。比は本数に対して単調でない（1 本 1.07・4 本 4.5・8 本 6.7・**16 本 7.6（山）**・24 本 3.9・32 本 4.1・40 本 4.6・48 本 4.9 倍）→ **b ≥ 4 で 3.9〜7.6 倍遅い**。16 本の山は torch の eager / graph・PyNccl の eager でも再現（~160 KiB で NCCL の algo / proto の選択が切り替わる疑い・TUNING のログは無い）。prefill の busbw **SHM 4.8〜4.9 GB/s 対 P2P 0.41〜0.51 GB/s（約 1/10）**
- **TP2（2 組同時）**: PyNccl の graph 16 本 SHM 9.1 対 P2P 7.8 ms（0.86 倍）・48 本 19.0 対 16.6（0.87 倍）・prefill の busbw は同じ（~4.0）。custom AR は SHM / P2P に関係なく 16 本 6.2 ms・48 本 17.8 ms（P2P を NCCL の外で使う）
- ピア間の copy（rank 0 → 1 / 2 / 3・256 MiB）: 9.9〜10.3 GB/s（PCIe の host bridge 越し）。HBM の copy 231 GB/s
- SHM の TP4 の値は v1 と同じ（16 本 13.36 対 13.24 ms）→ 計器は再現している
- **2 組同時の TP2 の競合は見えない**（即時監査が v1 と並べた）: v1（順番）の PyNccl graph 16 本 9.07 / 9.09 ms・prefill 8,192 2,519 / 2,570 ms 対 v2（同時・SHM）9.12 / 9.04・~2,528 ms → 差 ≤ 1%。v1 の監査で残った「TP2 × 2 の競合は未測定」を解く材料
- 本数 40 / 48 の通信（SHM・TP4）: 21.5 / 24.4 ms / 1 歩（FP8 × 32 の見込み 80 ms / 歩で f ~0.27〜0.30・1 歩の実測が無いので参考）
- **判定（事前登録）: P2P は効かない（TP4 は SHM のまま）**。TP4 では 0.7 倍どころか b ≥ 4 で 3.9〜7.6 倍遅く、busbw も 1/10。TP2 の 0.80〜0.96 倍（16 本 0.86）は「≤ 0.7」に届かず、TP2 の decode は custom AR（6.2 ms）が速いので NCCL の経路は効かない → `NCCL_P2P_LEVEL=SYS` は vLLM に足さない。**範囲**: `NCCL_P2P_LEVEL=SYS` 単独・P2P/CUMEM・既定の proto / algo・nChannels 1・TP4・NCCL 2.29.7・この機（全組 PHB）。SOFT
- 機序は**未特定**（即時監査で初版の解釈を取り下げ）: 「PHB 越しの ~10 GB/s のリンクで遅延が積み上がる」は同じ run と矛盾する —— 同じリンクで TP2 の P2P は busbw ~4.0（SHM と同じ）で decode は速い・prefill 8,192 は帯域の領域なのに busbw 0.41 はピア間 copy の 1/25・本数に対して単調でない。読めるのは「TP4 の P2P/CUMEM に固有の崩れ」まで。NCCL が既定で SHM を選ぶのは **TP4 では**正しい（TP2 では P2P のほうがわずかに速い）。ピア間の copy（rank 0 から一方向・copy engine）は NCCL の P2P（SM が書く・双方向・同時）の帯域とは別の量
- 本番の vLLM が実際に SHM を張っているか（vLLM が NCCL の環境変数を自前で設定するか）は未確認 —— 次に vLLM を L4 で回す commit で NCCL_DEBUG=INFO を 1 回
- ideas の「NCCL P2P」の行は閉じる。再開条件: ①NVLink か PIX / PXB の topo の機 ②NCCL の P2P の別設定（`NCCL_CUMEM_ENABLE=0`・`NCCL_PROTO=Simple` など・各 ~1 分）で TP4 の busbw が SHM 以上

### 即時監査（agent・2026-10-10）

| 指摘 | 処置 |
|---|---|
| 「prefill は通信律速・詰まりの遅さの大部分は all-reduce」は大きさが合うことからの帰属（別の run の粗い率・計算の分は未測定）。handoff・results に断定で転記 | 受け入れ → SOFT に格下げ・反証 / 確認の手を書いた。handoff・results も直した |
| 「f は上限寄り」は向きが逆の公算（TP の decode は通信がクリティカルパス・rank 間の待ち） | 受け入れ → 訂正。+23% は上限ではない |
| f(24) の分母に詰まり区間 → 0.13〜0.15 は小さく出る（~0.16） | 受け入れ → 訂正 |
| 重みの読み出しの「下限」は 31 GB（ディレクトリ全体）と copy の帯域で高すぎる疑い・最大成分という読みは弱い | 受け入れ → 限定 |
| TP2 の 2 組の同時の競合を測っていない・KV の前提が揃っていない | 受け入れ → 限定（結論は残る・揃えるとむしろ強まる） |
| w2 / w2b の一致は decode で ±1%・prefill で ≤ 5% | 受け入れ → 直した |
| P2P の正しさは帯域を示さない・本数とともに通信が増え FP8 × 32 では f ≈ 0.24 | 受け入れ → 次のベンチにピア間の帯域・本数 40 / 48・2 組同時を足す |

## 実施前レビュー

判定「投入可」（2026-10-10・🔴 なし）。

| 重さ | 指摘 | 処置 |
|---|---|---|
| 🟡 | 0.30 の既定 `VLLM_SKIP_P2P_CHECK=1` で、TP2 の custom all-reduce は P2P の申告だけで有効になる。実際に P2P が通らないと CUDA の同期待ちで止まり（NCCL の watchdog の外）、後ろの区間（HBM）も欠ける・壊れた値で「使える」と記録しうる | HBM を前へ・区間ごとの watchdog（止まったら保存して終える）・custom all-reduce の正しさの検査・timeout 900 |
| 🟡 | custom all-reduce を eager だけで測ると、memcpy と Python の固定費で利得を過小に読む | `ca.capture()` の中で graph に取り込み（vLLM の decode と同じ registered の経路）も測る |
| 🟡 | 一部の rank だけ例外 → 集団操作が噛み合わず止まる | 区間の終わりに gloo で成否をそろえる・watchdog |
| 🟢 | GB/s と GiB の混在・重みの総量に text 以外も入る | 解析で bytes に直し text 部分だけを数える（記述に明記） |
| 🟢 | NCCL の版の整形が区間の外 | try で包んだ |
| 🟢 | w2 は GPU 0,1 だけ（TP2 × 2 は 2,3 も使う） | w2b（2,3）を足した |

- レビューの確認: vLLM 0.30.0 のソースで PyNccl（gloo の group・out-of-place）と CustomAllreduce（world 4 の PCIe では NVLink 判定で disabled・world 2 は P2P の判定へ）の呼び方を照合・偽の torch で Python の流れを通した。生成物は再生成と一致
- 未確認: torch 2.13 で NCCL の all-reduce を CUDA graph に取り込めるか・L4 の P2P の実際

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| commit | L4×4・w4 → w2 → w2b | 10-10 12:41 push → 完了（226 秒）・`runs/v1/` |
| v2 | 同じ機で SHM 対 P2P・TP2 の 2 組同時・本数 40 / 48・ピア間の copy | 10-10 push（ユーザー承認）→ 完了（307 秒）・`runs/v2/` |

### 即時監査（agent・2026-10-10・v2）

| 指摘 | 処置 |
|---|---|
| 「7.6 倍」は本数に対して単調でない曲線の山（b ≥ 4 で 3.9〜7.6・b = 1 で 1.07） | 受け入れ → 本文・results・handoff・ideas を範囲つきに |
| 機序「~10 GB/s のリンクで遅延が積み上がる」は同じ run の TP2・prefill・非単調性と矛盾 | 受け入れ → 「未特定（TP4 の P2P/CUMEM に固有の崩れ）」に戻した |
| 「同じ topo で向きが逆になる見込みは低い」は根拠不足（TP2 の P2P は健全・試していない設定がある） | 受け入れ → 範囲を「P2P_LEVEL=SYS 単独・CUMEM・既定の proto」に絞り、再開条件に別設定を足した |
| 「SHM が正しい」は TP4 に限る | 受け入れ → 「TP4 では」を付けた（handoff も） |
| 事前登録の記述（本数 40 / 48・2 組同時の競合）を書いていない。v1 と並べると競合は ≤ 1% | 受け入れ → 本文に追記 |
| 本番の vLLM が SHM を張っているかは未確認 | 受け入れ → 次の L4 の commit で NCCL_DEBUG=INFO（記述） |
| ideas の「重みの読み出し（41〜47%）」の断定は v1 の監査の格下げと矛盾 | 受け入れ → ideas の該当行を弱めた |
