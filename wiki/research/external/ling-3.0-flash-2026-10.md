# Ling-3.0-flash（inclusionAI・124B / 5.1B 有効）を L4×4 の器として見る（2026-10-23・机上）

> きっかけ: ユーザー（10-23）「Ling の新モデルなども登場したりしている。モデル出すぎだ。しかしいい塩梅のパラメータ数」 https://huggingface.co/inclusionAI/Ling-3.0-flash-Sante
> 既存記録の grep（`grep -rln -i "Ling-3\|ling3\|inclusionAI\|bailing" wiki/ experiments/*/README.md <memory>/`）: 該当なし = 初めて調べる
> 前提: [exp118](../../../experiments/exp118/README.md)（Flash-Next の当たりは 27B と区別できない・L4×4 では KV が同時本数を縛る机上の見積もり）・[exp070](../../../experiments/exp070/README.md)（L4 1 枚の重み ＋ KV の枠 ~18.9 GiB）

## 何か

- **Ling-3.0-flash**（https://huggingface.co/inclusionAI/Ling-3.0-flash ・2026-08-02・revision `fcc60a5`）: 124B（safetensors 127.5B）・**有効 5.1B**・**MIT**（OSI = ルールの 2.5.1.a に合う）。Sante（10-19）はこれを医療に寄せた版で、ARC の器には素の版を見る
- 構造（config）: 42 層 = **KDA（Kimi Delta Attention・線形）35 ＋ gated MLA 7（5:1）**・最初の 2 層は dense・routed expert 512（top-8・intermediate 768）＋ shared 1・hidden 2560・MLA は kv_lora_rank 512 ＋ rope 64・MTP 1 層（推奨 3 トークンの投機）・vocab 157,184（**Qwen とは別の tokenizer**）・思考は template の既定で on（`enable_thinking`・effort の knob は無い）・推奨の sampling は T 0.6 / top_p 0.95 / top_k 20
- 公表値（自己申告・model card の .eval_results）: AIME 2026 **93.2**・HMMT Feb 2026 **87.0**・HLE **22.7**。**ARC-AGI の公開値は無い**
- 公式の量子化: `inclusionAI/Ling-3.0-flash-int4`（compressed-tensors の W4A16・group 32・attention / shared / dense は BF16 のまま・**71.72 GiB**）・`-fp8`・`-fp4`（65.53 GiB・NVFP4 = Ada では使えない）。REAP 版は bloomer010 の REAP-320（81B・safetensors）と REAP-176 / 288 / 384（GGUF だけ）
- **vLLM 0.30.0 が載せる**（registry に `BailingMoeV3ForCausalLM` → `bailing_moe_v3.py`・reasoning parser `ling3` もある）= 27B と同じ wheelhouse の venv で起動できる見込み（未確認）。KDA は vLLM の mamba 系の状態（GDN の backend）・MLA は vLLM の MLA の層

## L4×4 に載るか（机上）

| | 公式の int4（71.72 GiB） | REAP-320 を自前で W4A16（~47 GiB の見込み） |
|---|---|---|
| 重み / 枚（TP4） | ~17.9 ＋ 複製 ~1 ≈ **~18.9 GiB** = 枠 ~18.9 を使い切る → **KV がほぼ残らない**（exp070 の Flash-Next 18.62 / KV 1.27 GiB と同じ角） | expert 64.9 × 320 / 512 ＋ 非 expert 6.8 ≈ 47 GiB → ~11.9 ＋ ~1 ≈ **~12.9 GiB** → KV ~6 GiB |
| KV / トークン / 枚 | MLA 7 層 × 576 × 2 B ≈ **7.9 KiB**（TP で分かれず複製）＋ KDA の状態 1 本 ~18 MB / 枚（35 層 × 32 head × 128² × fp32 ÷ 4） | 同じ |
| KV のトークン → 同時本数 | ~0〜15 万 → 0〜2 本（起動しない公算） | ~75 万 → 27B の 1 本 ~5.9 万の枠で **~12〜13 本**（Ling の 1 試行のトークン数は未知） |
| 総量の見込み | — | 1 本 ~35〜40 tok/s（Flash-Next の G4 → L4×4 の換算を流用・有効 5.1B は Flash-Next と同じ桁）→ ~420〜520 tok/s ≈ **27B の 409 の ~1.0〜1.3 倍**（両方 MTP あり） |

- **読み（推測）**: Flash-Next より KV が軽い（1 トークン 7.9 KiB 対 14.2 KiB・PLE が無い = ホストの RAM と CPU の gather の問題が無い）ので、REAP で重みを削れば L4×4 で 27B 並みの本数が積める**かもしれない**。ただし上限でも ~1.3 倍で、REAP の目減り・自前の量子化・遅いストレージの読み込み（47 GiB）・tokenizer の違い（盤面のトークン数）を引く前の値
- 公式の int4 をそのまま L4×4 には載せられない（KV の枠が残らない）→ **L4 の道は REAP-320 の W4A16 を自分で作るしかない**

## 次の関門（案・未着手）

- exp118 と同じ形の **当たりの関門**: Colab G4 で公式の int4（71.72 GiB・1 枚に載る）× 直答 × h1 × k0（~15 units）。27B の 18.25 と比べ、**≥ 21.5 で L4 の道（REAP-320 の W4A16）を机上から測定へ**・≤ 18.25 で見送り（Flash-Next と同じ線）
- 写らないもの: REAP の目減り・L4×4 の速さ・hidden・public eval の混入（学習データは TDS の要約だけ）
- 注意: effort の knob が無い（27B の xhigh と同じ「最大」に揃えられない）・推奨の温度 0.6（27B の対照は 1.0）→ 1 因子にならない。当たりの関門なのでモデルの推奨の設定で測る（Spark と同じ扱い）
