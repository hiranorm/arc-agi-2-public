# AN032 — L4×4 の KV プールの内訳: 詰め物の 6.25% は何か・GDN の状態はどれだけ場所を取るか（2026-10-20・CPU）

> 発端: ユーザー（10-20）「1 進めて」= 速度軸の B（起動ログの「Add 3 padding layers, may waste at most 6.25% KV cache memory」を潰せるか）
> 一次: vLLM **0.30.0** のソース（`vllm/v1/core/kv_cache_utils.py`・`vllm/v1/kv_cache_interface.py`・`vllm/config/cache.py`・`vllm/model_executor/models/config.py`・`vllm/model_executor/layers/mamba/abstract.py`・タグ v0.30.0 の raw を取得）・[exp092](../../experiments/exp092/README.md) の起動ログ（`runs/commit_v1/server_*_0.log`）・HF の `Qwen/Qwen3.8-27B-FP8` の config.json
> 関連: [AN031](AN031-2026-10-20-kv-bound-12h.md)（KV 律速の模擬・容量 +8% で +1.45）・[exp087](../../experiments/exp087/README.md) / [exp088](../../experiments/exp088/README.md)（util 0.94・prefix cache なし・graph 64）

## 1. モデルの層と KV のグループ

- Qwen3.8-27B: 64 層のうち full attention が 16（`full_attention_interval 4`）・GDN（gated delta net = mamba 系）が 48。MTP の層 1（attention）が足されて、**attention 17・GDN 48**
- vLLM は層を種類ごとにまとめ、**1 グループの層の数をそろえる**（`_get_kv_cache_groups_uniform_page_size`・1,527〜1,575 行）。最小の 17 を 1 グループの大きさにし（48 < 17 × 1.5 ではないので最大の方には寄せない）、GDN の 48 層を 17 × 3 = 51 の枠に入れる → **詰め物 3 層**。警告の 6.25% は 3 / 48
- 起動ログ: `kv cache group sizes [90112, 90112, 90112, 1600]` = GDN の 3 グループ（各 16 層 ＋ 詰め物 1）と attention の 1 グループ（17 層・ブロック 1,600 トークン）
- すべてのグループが**同じバイト数のブロック**を 1 つのプールから取る。ブロック = 17 層 × attention の 1 層のページ

## 2. ページの大きさ（TP 4 の 1 枚あたり）

| | 計算 | バイト |
|---|---|---|
| attention の 1 層・1,600 トークン | 1,600 × KV head 1（4 ÷ TP 4）× 256 × 2（K・V）× 1（FP8） | 819,200 |
| GDN の 1 層の状態（SSM） | value head 12（48 ÷ 4）× 128 × 128 × **4（fp32）** | 786,432 |
| GDN の 1 層の conv の状態 | (2 × 16 × 128 ＋ 48 × 128) ÷ 4 × 3（kernel − 1）× 2（bf16） | 15,360 |
| GDN の 1 層の合計 | | 801,792 |

- attention のブロックが 1,600 トークンなのは、**GDN の状態のページ（801,792）に attention のページを合わせるため**（起動ログ「Setting attention block size to 1600 tokens to ensure that attention page size is >= mamba page size」）
- ブロック 1 つ = 17 × 819,200 = 13,926,400 バイト → KV 12.32 GiB ÷ 13.93 MB = **950 ブロック / 枚**
- SSM の状態が fp32 なのは、モデルの config の `mamba_ssm_dtype: "float32"` を vLLM が引き継ぐため（`Qwen3_5ForConditionalGenerationConfig.verify_and_update_config`・`--mamba-ssm-cache-dtype` で上書きできる）

## 3. 1 要求が取るブロック

- attention: ceil(L ÷ 1,600)
- GDN: グループごとに **1 ＋ 投機の段数**（prefix cache なし = `mamba_cache_mode "none"`・`MambaSpec.max_memory_usage_bytes`）× 3 グループ → **MTP 2 で 9・MTP 1 で 6**（段数ぶんは投機の各位置の状態の置き場）
- 表示の「KV cache size」は 950 ÷ (57 ＋ 9) × 90,112 = **1,297,066 トークン**（exp092 の M2_21 と一致）。MTP 1 は ÷ (57 ＋ 6) で 1.048 倍（実測 1.058 倍 = 起動ごとの揺れ ~1% 込み）
- 測った固定分との照合: ソースの式から出す「usage × 容量 − 既知のトークン」は MTP 2 で ~8.1k・MTP 1 で ~5.7k、測定は 6.5k / 4.2k。**差（MTP 2 − MTP 1）は式 2.4k・測定 2.3k で一致**、絶対値は両方 ~1.5k 多く出る（未解決・usage を取る時刻の差の公算）

## 4. 同時 21 のときのプールの内訳（MTP 2・950 ブロック）

| 用途 | ブロック | プールの割合 |
|---|---|---|
| GDN の状態（今の位置） | 21 × 3 = 63 | 6.6% |
| GDN の状態（投機の 2 位置） | 21 × 6 = 126 | **13.3%** |
| うち詰め物（GDN のブロックの 1 / 17） | ~11 | 1.2% |
| attention の端数（1 要求に平均 0.5 ブロック） | ~10 | 1.1% |
| attention の KV（残り） | ~750 | ~79% |

- **GDN の状態がプールの ~20% を占める**（AN031 で「1 本あたり 9.4k の固定分 = 容量の 16%」と当てた量の正体。AN031 の「GDN の状態は ~1.3k トークン分」の見積もりは、fp32 と投機の位置の分を落としていた）

## 5. 手ごとの天井

| 手 | 取り戻すもの | 天井 | 判定 |
|---|---|---|---|
| **詰め物 3 層を消す**（B） | GDN のブロックの 1 / 17 | プールの **~1.2%**（模擬で ~+0.15 点） | **天井 ~0 で閉じる（SOFT）**。消すには vLLM のグループ分けのコードを書き換える（設定の knob は無い）。attention 17 と GDN 48 の組み合わせ（MTP の 1 層が原因）では、どのグループの大きさでも詰め物が出る（16 なら attention が 17 → 詰め物 15） |
| 投機の位置の状態を持たない | 13.3% | 大 | **設定では不可**。`num_speculative_blocks = 0` にする経路は Kimi の KDA の RecoverSSM だけ（`use_kda_recoverssm`・init=False）。MTP 1 は半分戻すが 1 歩で負け（exp092） |
| **SSM の状態を bf16 で持つ**（`--mamba-ssm-cache-dtype bfloat16`） | GDN のページが半分 → attention のブロックも ~800 トークンに → GDN の 20% が ~10% に・端数も半分 | **attention に使える量 +12% 前後**（同時 21・(950 − 189) × 1,600 = 1.22M → (1,900 − 189) × 800 = 1.37M）。AN031 の容量の表なら現行（×1.071）から ~+0.5 点、ほかに状態の読み書きが減る分の 1 歩の速さ（未測定） | **未試行・精度の負け筋が強い**（下） |

### SSM の状態を bf16 にする負け筋

- **外部の証拠（[Nemotron 3 Super, arXiv:2604.12374](https://arxiv.org/html/2604.12374v1) の 4.3 節）**: Mamba-2 の hybrid（Nemotron 3 Super）で、SSM の状態（既定 FP32）を **FP16 に丸め（最近接）て持つと、LiveCodeBench の出力が +37%（W16A16）/ +40%（W8A8）長くなった**（21,769 → 29,812 トークン）。正解率はほぼ同じ（72.9 → 73.2）。SciCode（~3.7k トークン）では +2〜3%。原因は最近接の丸めの偏りが再帰で積み重なること、と著者は書く。**確率的丸め（Philox）で解消**（−1.7%）→ 本番は FP16 ＋ 確率的丸め
  - 条件: 別のモデル（Mamba-2・GDN ではない）・FP16（仮数 10 bit。bf16 は 7 bit で粗い）・生成 ~2.2 万トークンで効きが大きい
- vLLM 0.30 の GDN の状態の保存に**確率的丸めは無い**（cache.py・mamba_utils.py に該当の設定なし）
- 私たちの 1 本は ~5 万トークン（上限 61k に 47% が当たる）。思考が 1 割伸びるだけで、KV の +12% の得は消える（上限に当たる本が増え、1 キーの費用が増える）
- 公開のモデルカードに「bf16 で出力が同じ」の報告はある（n = 18 のプロンプト・自己申告）が、長い生成での長さの比較ではない
- Qwen は config で `mamba_ssm_dtype: float32` を明示している（学習・評価の条件）

## 読み

1. **B（詰め物）は天井 ~1.2% で閉じる（SOFT・vLLM 0.30・Qwen3.8-27B ＋ MTP 2 の範囲）**。再開条件: vLLM がグループの大きさを層の数の比で決めるようになったとき（コードの FIXME に「20 full + 30 sw なら 10」の記述）
2. KV のプールの本当の大口は **GDN の状態（~20%）、うち 2 / 3 が投機の位置の分**。投機の分は設定では消せない
3. 設定 1 つで動く手は `--mamba-ssm-cache-dtype bfloat16` だけ。得は「attention の量 +12% 前後（模擬で ~+0.5 点 ≈ 点の ~2%）＋ 状態の読み書きの減り（未測定）」、負け筋は「思考が伸びる（Nemotron で +37%）」
4. （10-20 追記・[exp096](../../experiments/exp096/README.md) の即時監査）**思考の長さの比は上限 61k の打ち切りで圧縮される**（真の +10% が比 1.04 にしか写らない）→ 下の分解能の見積もりは楽観側。長さを測るなら上限到達率・打ち切りを考慮した比を主に
4. **計器の分解能**: exp069 の rand30 で「1 本 対 同じキーの残り 3 本の平均」の思考トークンの比の揺れ（90%）は、**15 タスクで 0.90〜1.11・30 タスクで 0.93〜1.05**。Nemotron 級の伸び（+37%）は 15 タスクで確実に見えるが、**得を打ち消す伸び（~+2〜5%）は 30 タスクでも見えない** → Colab で決められるのは「大きく負ける」側だけ。得の側は検証できない（KV の得 ~+0.5 点は LB の単発の分解能 ±4.5 の下）
5. → **bf16 の状態は保留（検証不能・SOFT）**。動かす条件: ①L4 のベンチ（exp092 のリグに `--mamba-ssm-cache-dtype bfloat16` の腕 1 本・~45 分）で 1 歩の速さが +5% 以上（状態の読み書きの減りが大きい）なら、得が「伸び」の検出の線（+10%）に近づき、15 タスクの Colab の切り捨ての検査（~10 units）と組む価値が出る ②vLLM に GDN の状態の確率的丸めが入ったとき
