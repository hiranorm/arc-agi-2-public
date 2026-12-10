# exp152 — exp127（exp068 ＋ sft126 の LoRA・LB 44.86）の vLLM を 0.30.0 → 0.32.0 に（= exp140 の adapter を sft126 に）した提出 kernel（L4×4・commit → Submit）【10-30 生成（`build_sft126.py`）・CPU テスト all ok・事前登録 → 土曜 10-31 09:00 JST 以降に push（ユーザーの確認）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提:
> - [exp127](../exp127/README.md): 0.30 ＋ sft126 = **LB 44.86**（自己最高）・[exp130](../exp130/README.md) 0.30 ＋ sft128 = 44.44・[exp134](../exp134/README.md) 0.30 ＋ sft132 = 39.72
> - [exp140](../exp140/README.md): 0.32 ＋ sft132 = **LB 42.50**（exp134 に +2.78 = ±4 の中 = 読まない・害の線には遠い）
> - [exp144](../exp144/README.md): 0.32 ＋ sft138 = 10-30 Submit・採点待ち
>
> 方向: ユーザー（10-30）「うん、0.32＋sft126 作っておいて」（final の 2 本目の候補 = LB でいちばん良い adapter × 害の見えない新しい版）
>
> 既存記録の grep（`grep -rln "0.32 ＋ sft126\|v032-sft126\|exp152" wiki/ experiments/*/README.md <memory>/`）: handoff（10-30 の「2 本目の案」）だけ。**0.32 ＋ sft126 の commit も LB も無い**

## 目的

- final の 2 本目の候補を作る: exp127 と**版だけ**違う（1 因子）・exp140 と**adapter だけ**違う（1 因子）
- 土曜の exp148 と並べて commit（GPU の 2 枠）→ 関門を通れば 10-31 の枠で Submit → LB を 1 本取る

## 設計（[build_sft126.py](build_sft126.py) → `notebooks/exp152_v032_sft126_l4.ipynb`・kernel `hiranorm/arc-agi2-exp152-v032-sft126-l4`）

- exp144 の生成器（exp140 の生成器を読む）の写しで、adapter を exp126 の sft126（dataset `hiranorm/arc2-exp126-sft126-adapter`・sha 59b22adf0ecc・r16 = exp127 と同じ）に
- **exp127 の notebook との差**（テストで照合）: INTRO・install の 3 行（`vllm-0.32.0` の wheel・`vllm==0.32.0`・import の確かめ）・LoRA の節のコメント 1 行。metadata は wheelhouse の dataset（0.30 → `hiranorm/vllm032-cp312-wheelhouse`）と slug だけ
- **exp140 の notebook との差**: INTRO・`LORA_SHA`・LoRA の節のコメント 1 行・metadata の adapter の dataset と slug（[test_exp152.py](test_exp152.py) all ok）
- 費用: commit ~1.5h → L4×4 のクォータ ~3h

## 事前登録（2026-10-30・push の前）

### commit の関門（exp140 の 1〜7 と同じ・adapter の値だけ替える）

1. variant 0（MTP 2・同時 21）で LoRA 付きで上がる・`lora.sha` = 59b22adf0ecc・`lora.rank` = 16・`served_model_name` = q27b_base
2. LoRA が効いている: |lp_diff| ≥ max(10, 5 × |lp_floor|)、または生成が素と adapter で違い素と素で同じ
3. smoke・rescue・本番の要求で error 0・`short_room` 0
4. running ≥ 16 の生成 tok/s の中央値 ≥ 290・adapter が学習していないタスクの試行の解析率 ≥ 0.70
5. fill が発火して errors 0
6. 起動ログの `v0.32.0`
7. lora_preflight の `n_tokens_full` = 1,342（exp134 / exp140 / exp144 と同じ）

### 記録（判定にしない）

- lp_diff・tok/s（exp140 374.2 の 0.93 未満なら原因を見る）・KV の容量・受理率・起動の秒数・同じ 22 キーの上限 / 当たり（**これで出す / 出さないを決めない** = exp144 の事前登録と同じ理由）

### LB の読み

- 基準 = exp127（44.86）: 差は版だけ → **±4 の中なら読まない**（単発・SOFT）。LB − exp127 ≤ −4 → 0.32 × sft126 の組に害の候補（exp140 の +2.78 と逆向き = 版の効きは adapter に依る？を疑う）
- final の選び方への使い方: exp127 と ±4 の中なら、2 本目を「exp152（0.32）」にするか「exp130（0.30 ＋ sft128）」にするかは、LB の差ではなく **exp148 の速さの設定を入れられるか**（0.32 の上で作った腕 = A・C・K）で決める（相談）
- この計器に負けうる経路は写るか: 写る（版 × adapter の組の害・遅さ・起動の失敗は LB の下向き）。写らないもの: ±4 未満の差

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `arc-agi2-exp152-v032-sft126-l4` v1 commit | 0.32 ＋ sft126・exp140 の関門 1〜7 | 生成済み・土曜 10-31 09:00 JST 以降に push（exp148 と並べる・ユーザーの確認） |
