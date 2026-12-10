# exp094 — exp088 ＋ 事実 v3（道・棒・出力どうしの回転 / 反転・チェック柄の背景）（L4×4・commit → Submit）【10-20 生成・CPU テスト 13 passed・事前登録 → **優先度 低**（exp091 は「間」・即時監査で検出器が in-sample と判明・training で同じ型 0 / 43 = hidden の得 ~0）→ 提出の候補が尽きたら（ユーザーと決める）】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp091](../exp091/README.md)（Colab・事前登録の「間」: Δp +0.105 [−0.079, +0.289]・害の群 −0.071・7b5033c1 は道の並びで 2 / 2 = 思考 2.5k / 7.4k）・[exp088](../exp088/README.md)（土台・LB 採点中）

## 設計（[build_v3.py](build_v3.py) → `notebooks/exp094_v3facts_kv_mtp2_l4.ipynb`・kernel `hiranorm/arc-agi2-exp094-v3facts-kv-mtp2-l4`）

- exp088 の notebook（exp068 ＋ `build_kv.apply`）に次だけを当てる（1 因子 = プロンプトの事実 v3）:
  1. direct.py のセルを現行の `experiments/exp019/direct.py`（v56）に。`facts_v3_text` の呼び出しを try/except で包む（hidden の見たことのない盤で例外なら v3 のブロックだけ落とす = v1 と同じプロンプト・[kaggle-submission](../../.claude/rules/kaggle-submission.md) の「無くても困らない段は base 相当に落とす」）
  2. CFG: `direct.images` = `"labels_objects_v3"`（rescue も同じ images = テキストだけなので token ID の経路で運べる）
- 並び（軽い順）・窓は v3 込みの長さ（本番の設計どおり・窓は 106,496 のまま）
- CPU テスト [test_exp094.py](test_exp094.py)（13 passed）: 変わるセルは説明・direct・CFG だけ・direct.py は v56 ＋ try/except の 1 か所・**eval 172 キーのうち v3 が付かない 128 キーは exp088 と同じ文字列・付く 44 キーは v1 の末尾に v3 のブロック**・既定の経路（v1）は exp068 の direct.py と同じ・解析も同じ・v3 が例外を出しても v1 と同じプロンプト・rescue の /tokenize に渡る messages は v3 のテキスト（画像 0）・窓は上限の内・組み立ての速さ（training 1,076 キーで 1.0 s）・compile・metadata
- 例外の検査: eval ＋ training ＋ test（placeholder）の 1,507 キーで `facts_v3_text` の例外 0

## 事前登録（2026-10-20・push の前・入れると決めたら有効）

**commit の関門**（exp088 の commit と比べる・集計は exp088 / exp090 の analyze_commit.py の式）:
1. 起動した variant が 0（0.94）か 1（0.93）・OOM 0
2. KV ≥ 12.0 GiB / 枚（プロンプトの差だけなのでサーバは exp088 と同じ見込み）
3. 生成 tok/s（running = 21）≥ 371.6 × 0.95
4. error 0・試行の単位の解析率 ≥ 0.85（見捨てたキーも分母に）
5. （副）commit で回ったキーのうち v3 が付いた数（eval の 44 / 172 キーが付く = rest88 の先頭側でいくつか）・その本の思考の長さ

**LB**: 基準 = exp088 の LB（57415100・採点中）。≥ 基準 − 4.5 で「壊していない」・< 基準 − 7 で害を疑う。効き（Colab の Δp +0.1 × 付く 25% ≈ 全体 +2.5% の 1 本の正解率 ≈ +1 点前後の見込み）は単発の分解能の下 → 読まない

**この計器に負けうる経路は写るか**: 配線（起動・v3 の例外・rescue）・速さは写る。**写らないもの**: ①hidden で道が鍵でないタスクでの誤導（exp091 の道だけのタスクは 0 対 0）②commit の ~25 キーでの精度（fill の予算の交絡・exp088 の即時監査）

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| kaggle `exp094-v3facts-kv-mtp2-l4` v1 commit | 上の設計 | 未（入れるかをユーザーと決める・exp092 の commit の後） |

## 結果

（未）
