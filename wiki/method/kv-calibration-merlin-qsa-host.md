# KV の較正 — 10 位の構成（Merlin ＋ QSA の host KV）で K を変えたときの運用点

> 関連: [writeup-10th](../research/competition/writeup-10th-amn-reap448-host-kv.md) · [exp163](../../experiments/exp163/README.md)。根拠: engine の `vllm/v1/worker/gpu_worker.py`・`arc_qsa_host_kv.py`（11-05 に読んだ）・config（hidden 2560・moe 640・QSA 12 層・KV heads 2・head 256）
> **11-05 に exp163 段 A のログで改訂**（実測は [EN](../../experiments/exp163/README.md) が正）。下の「固定」と「空く量」の表は算数で、固定の 64 本はログと一致（PP0 1.214 GB）。

## 仕組み

- `--kv-cache-memory-bytes` を渡すと、**vLLM はメモリの profile を飛ばし `--gpu-memory-utilization` も見ない**（`UTIL` は実質効かない）。K を下げても KV は自動では増えず、空きは使われないまま残る = 手で動かす
- `KV_BYTES`（GPU 1 枚）の中身 = **固定の buffer** ＋ 残りを GPU blocks（QSA の index と GDN の状態）
- K / V の本体は host（`ARC_VLLM_QSA_HOST_KV_SIZE` = worker あたり 19 GB・4 worker で 76 GB）

### 固定の buffer（`buffer_layout`）

`device_kv = QSA 層数 × MAX_SEQS × H × row_bytes`（H = `ARC_VLLM_QSA_DEVICE_TOKENS`・row 512 B = FP8 の K ＋ V・TP2 で 1 head / GPU）＋ staging（`STAGING_BLOCKS` × page）＋ 小さい表。

| MAX_SEQS | H | 固定（GB / GPU） | 備考 |
|---|---|---|---|
| 64 | 5,344 | PP0 1.21・PP1 1.39（実測） | 10 位。PP1 は drafter の QSA で 7 層。残りは GPU blocks 1,324 個 = 2.51 GB |
| 80 | 5,344 | PP1 ~1.70 | 1 slot +19.2 MB（7 層） |
| 96 | 5,344 | PP1 ~2.01 | |
| 64 | 10,688 | PP1 ~2.62 | H の上限は 30,448（sm89 の shared memory） |

### K を下げて空くメモリ

expert 1 個 = 2.53 MB（4 bit ＋ FP16 の scale・group 128。15 位の表から逆算 2.59 と整合）。TP2 × PP2 ＋ EP で 1 枚に (層数) × K/2 個。**448 → 384 で PP0（25 層）2.03 GB・PP1（23 層）1.87 GB**。KV_BYTES は全枚共通なので**小さい方 ~1.87 GB が上限**。K 448 の PP1 は prefill の山で `OOM（free 31〜36 MB）` の警告が 2 事象あった（以後の 28 分は再発なし）。`free` は allocator の予約を除いた値で真の余白の下限にすぎないので、短い kernel の `nvidia-smi` と allocator の統計で測る

## 何に空きを渡すか（3 つの knob）

| knob | 効く条件 | 読む値 |
|---|---|---|
| `KV_BYTES` だけ増やす（slots は同じ） | GPU blocks が足りず eviction / preemption が出るとき | `GPU KV cache usage`・`num_preemptions` |
| `MAX_SEQS` を増やす（`SIZES` も rows = slots × 4 まで伸ばす: 96 → 384） | tok/s が同時本数で伸びるとき | 同じ traffic の tok/s |
| `H` を増やす | device buffer の hit rate が低いとき | `STATS_EVERY` のログ行 |

**GPU blocks は同時本数に比例して食う（実測・≤ 64k）**: ~10〜11 blocks / 本・切片 ~6%（同時 64 で使用率 ~54%）。≤ 64k では文脈にほぼ依らない。KV_BYTES の案は 2 通りで、**どちらが要るかは未測定**（preemption を計器に入れていない）:

| MAX_SEQS | blocks を増やさない: 増分（外挿の使用率） | 使用率を揃える: 増分 | 空き 1.87 GB の残り |
|---|---|---|---|
| 64 | 0（~55%） | 0 | 1.87 |
| 80 | +0.31 GB（~67%） | +0.93 GB | 1.56 / 0.94 |
| 96 | +0.61 GB（~79〜87%） | +1.87 GB | 1.26 / ~0 |

→ **96 も候補に残す**（SOFT・短い kernel で決める）。

**host の上限に注意**: `GPU KV cache size` の 5.30M トークン（実測）は host で決まっている（19e9 ÷ (7 × 512)）。同時 64 なら平均 ~83k / 本、80 なら ~66k、96 なら ~55k で満杯。揃えるなら `HOST_KV_SIZE` を 80 本で 23.75e9（+19 GB・4 worker）。container の RAM の余白は**未測定**。段 A は文脈 64k が最大で、**ここは短い run に写らない**

## 較正の手順

1. **基準（K 448・段 A の `run_logs`）**: `QSA host KV:` の行（fixed・GPU blocks・bytes / block）・`GPU KV cache size` ・hit rate・usage・preemption・`metrics.jsonl` の tok/s
2. **短い kernel（K 384）**: 同じ seed の traffic を ~15 分。`nvidia-smi --query-gpu=memory.used` を 30 秒ごとに保存（段 A には入っていない）。KV と graph は起動時に確保するので、warmup の後の余白 ≒ 本番の余白のはず（**未確認**: 12h の断片化・長い文脈の prefill）
3. **KV_BYTES の式**: 候補の KV_BYTES + `余白 − 安全分（~0.3 GiB）`。空振りの代償は hidden で 0 点なので、fallback の段（48 / 36 / 20）は変えずに残す
4. **採否**: 同じ tasks の序盤の tok/s（段 A と対）と起動の成否で決め、LB は検算だけ

## 前提が崩れる条件

- ~~drafter の QSA 1 層~~ → 確認済み（PP1 は 7 層）
- 448 と 384 の差が小さく見えるのは K の害と速さが打ち消すから。**K 384 ＋ 同じ運用点**も対照として持つと分離できる（ただし LB 1 本の揺れの中）
