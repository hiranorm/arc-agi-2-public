# Public Notebook 調査

> 関連: [research](../index.md) · [leaderboard](leaderboard.md) · [discussion](discussion.md) · [AN001](../../analysis/AN001-2026-07-29-public-nb-improvement.md) · [ideas](../../experiments/ideas.md)

取得日: 2026-10-01
ソース:
- `kaggle kernels list --competition arc-prize-2026-arc-agi-2`（sort: scoreDescending / voteCount / dateRun、各 100 件）。kaggle CLI 2.2.4 の SDK から全 attribute を `kernels_full.json` に保存した。
- `kaggle kernels pull -m` で 47 本のソースとメタデータを `pulls/` に取得した。コード部分は `src/*.py`、markdown は `src/*.md` に抽出してある（`data/inputs/kaggle/2026-10-01/arc-prize-2026-arc-agi-2/kernels/` に保存）。`madarshbb/reproduce-nvarc-2025-results` は 403（非公開化）で取得できなかった。
- discussion（discussion.md 参照）。

**重要な制約: Kaggle API（CLI と SDK のどちらも）は notebook の LB スコアを返さない。** 取れるのは `scoreDescending` の**並び順**だけ。下の「LB」は次の 3 つのどれかで、表ごとに区別して書いている。
- (a) タイトルや本文での自己申告
- (b) discussion や他の notebook に書かれた実測値
- (c) 並び順からの区間推定（後述）


## 0. 結論（解釈を含む）

- **LB で ~30.5 を安定して上回ると確認できる public notebook は見つからなかった。**
  - 表示スコアの最大は `koushikrudra/failed-in-aimo` V1 の **33.89**。これは単発の当たりで、同系統の再実行は 26.9〜32.2 に散る（実測は下の §3）。
  - 平均で 31 を超えることを複数回の提出で示した public notebook はない。
- **スコアが付いた上位 public notebook は、ほぼすべて NVARC/sorokin 系列。**
  - pull してメタデータを確認した並び順上位 32 本のうち、`sorokin/qwen3_4b_grids15_sft139` を使っていないのは 26 位の 1 本だけ（`konstantinboyko/qwen3-4b-bfloat16-v02-01-01`。`failed-in-aimo` のコピーで、モデルは再アップロードとみられる）。追加で取得した 15 本のうち sorokin 4B を使っていないのは dalezhong gpu-v3（sorokin 2B）と aloysjehwin03（Qwen2.5-3B）で、どちらもスコア順位の圏外。
  - LoRA の設定は r=256、alpha=32、lr 5e-5、1 epoch、max_seq 8192。DFS 閾値 −log(0.2)、DFS 窓 540s、タスク上限 1200s、`score_kgmon`。これらは全系統で同一。
- **NVARC 以外の系列は public にあるが、どれも NVARC を下回るか、LB 未確認。**
  - TRM 併用（`cpmpml/arc-prize-trm-031`）
  - Qwen2.5-Coder-7B の program synthesis 前段
  - Qwen3.5-4B への差し替え
  - Qwen3.8-27B fp8 の添付
  - DSL / 対称性 solver
  - TOPAS
  - LLM-agent（Qwen3.8、LB 13.75）

## 1. scoreDescending 上位 25 本

並び順からの区間推定 (c) の手がかり:
- 1 位 = 33.89（`failed-in-aimo` V1 の固定表示、prvsiyan の notebook に記載）。
- 3〜4 位 = 32.22（mikelou1 と RS。/742271、/743880、prvsiyan の記載）。
- 18 位 = タイトルで「31.11」。
- 92 位 = 19.17、96 位 = 11.25（いずれもタイトル）。

したがって 5〜17 位はおおむね 31.11〜32.22、19 位以降は 31.11 以下と推定できる。ただし並び順の基準（最良版か最新版か）は API から確認できない。

| # | ref | votes / 最終実行 | LB | 系列 | 変更点 |
|---:|---|---|---|---|---|
| 1 | koushikrudra/failed-in-aimo | 587 / 08-03 | (b) V1 は 33.89 表示。**こちらの同一コード 5 回はすべて 29.72** | NVARC 原本 | V1 は NVARC そのもの。現行版には「Leg C」が追加されている: Qwen2.5-Coder-7B が DSL プログラムを生成し、train で検証してから attempt_1 に先取りで入れる。ただしメタデータに Coder-7B が添付されていないので no-op |
| 2 | chiakazirim/learned-from-aimo | 152 / 07-11 | (c) 32.22〜33.89。こちらの fork は 30.56 と 29.72 | NVARC | `arc_aif.py`（連結成分などの物体特徴で候補を分析・枝刈り）を追加 |
| 3 | mikelou1/arc-agi2-lb33-89-minimal-perfpatch | 123 / 07-14 | (a) タイトル 33.89 / (b) 表示 32.22。コピーは 29.72、29.31、29.86、30.14、31.81 | NVARC | logits の正規化を GPU 上で行い、12 token だけを CPU に戻す。KV cache を閉じる。速度パッチのみで探索結果は同一の意図。**多くの fork の母体** |
| 4 | rokaiyasomapti/reproduce-nvarc-2025-results | 57 / 07-31 | (b) 32.22 | NVARC 原本 | 2025 年版をほぼそのまま（argparse を 1 行変更） |
| 5 | **luxluxshan/arc2-nvarc-v1**（NVARC+ v2） | 84 / 09-08 | (c) 31.11〜32.22 | NVARC | **半分のコストで 2 パス回し、候補をプールする**（§4-1） |
| 6 | **yusuketogashi/arc-baseline-rebuild**（Program 079） | 84 / 09-05 | (c) 同上 | NVARC | Primary の後、空 / 候補 1 個の出力だけを再試行する（§4-2） |
| 7 | ayodejiibrahimlateef/arc2-v54-verified-geometry-hybrid-l4 | 10 / 07-23 | (c) | NVARC + symbolic | `arc2_symbolic.py`（border rays、masked reflection など）で train 検証済みの幾何解を前段に入れる |
| 8 | sankalpsthakur/arc-agi2-nvarc-perfpatch-baseline-v1 | 14 / 08-01 | (c) | NVARC | mikelou1 と**コードの md5 が一致**（完全コピー） |
| 9 | lucifer19/arc-agi-2-blackcat-raw-signal-challenger | 22 / 08-11 | (c) | NVARC + DSL | 先に DSL を通す（color map、gravity、crop、tile、scale、dihedral）。largest-first |
| 10 | **ghazarosbarseghyan91/fork-of-nvarc-plus-adaptive** | 5 / 09-07 | (c)。本文の記載: 「mikelou1 = 31.81、追加 7B = 27.64、MCTS = 28.06」 | NVARC + 余り時間 | Phase 2 で未到達タスクと候補 1 個の出力を再試行（新 seed、24 views、DFS p=0.1）。CPU で JEPA / GRPO の program search。Qwen3.8-27B fp8 を添付 |
| 11 | manderson240/arc-agi-2-fork-lb33-89-20260903 | 7 / 09-28 | (c) | NVARC | mikelou1 の verbatim fork |
| 12 | qiuqiuh/arc-highscore-lb3389-replica | 54 / 09-23 | (c) | NVARC | mikelou1 と空行の差のみ |
| 13 | dajaistewart/twin-lb33-verbatim | 6 / 08-08 | (c) | NVARC | mikelou1 と md5 一致 |
| 14 | ayodejiibrahimlateef/arc2-v45-stable-perf-l4 | 15 / 07-22 | (c) | NVARC | 安定化版 |
| 15 | fayche/arc-prize-2026-solver | 59 / 08-27 | (a)「LB 33.89」 | NVARC | perfpatch を書き直したもの |
| 16 | defiaudit/arc-agi2-lb33-89-minimal-perfpatch | 3 / 09-24 | (c) | NVARC | mikelou1 と md5 一致 |
| 17 | finalsunflower/arc-agi-2-nvarc-plus | 29 / 09-29 | (c) | NVARC | attempt_1 = kgmon の top-1、attempt_2 = `score_full_probmul_3` の重複しない top。atlas corpus との完全一致 retrieval を attempt_2 に上書き |
| 18 | junaid512/arc-agi-31-11 | **139** / 09-30 | (a) 31.11 | NVARC | コメントを付けてリファクタしただけ。パラメータは同一 |
| 19 | christopherdaleman/arc-2026-nvarc-trm-aggressive-cost-order | 16 / 07-23 | (c) ≤31.11。本文の「独立性投影」は 40.04%（LB ではない） | **NVARC + TRM** | §4-3 |
| 20 | christopherdaleman/arc-2026-nvarc-trm-evidence-cost-v1 | 45 / 07-24 | (c) ≤31.11 | NVARC + TRM | 19 に「solver 間の一致 / train で exact な規則を優先する選抜」を追加 |
| 21 | salvapiol/fork-of-arc-2026 | 7 / 08-25 | (c) | NVARC + TRM | 20 のコピー |
| 22 | yiheng/reproduce-nvarc-2025-results | 183 / 04-08 | (c) | NVARC 原本 | 4 月の再現（評価タスク 4 本に限定した commit モード） |
| 23 | yaroslavkholmirzayev/nvarc-2026-results | 33 / 04-12 | (c) | NVARC 原本 | yiheng と md5 一致 |
| 24 | ayodejiibrahimlateef/arc2-v24-v8-consistency-blend-l4 | 3 / 07-15 | (c) | NVARC + prepass | 4 種の Python prepass。attempt_2 に probmul の多様性 |
| 25 | ravi123a321at/arc-agi-2 | 16 / 07-02 | (c) | NVARC | ほぼ原本 |

参考: 42 位以降に「33.89」を名乗る fork が多数ある（例: 58 位 `beraterolelk/33-89-sota-...`、43 位 `androidss/...-baseline-33-89`）。並び順から見て、**表示スコアは 31 未満**。

## 2. votes 上位と、最近実行されたもの

**votes 上位**（括弧内は scoreDescending の順位）:
- failed-in-aimo 587（1）
- nihilisticneuralnet の T4×2 版 211（95）
- yiheng 183（22）
- learned-from-aimo 152（2）
- **junaid512 31.11 = 139（18、09-30 実行）**
- mikelou1 123（3）
- **koushikrudra/arc-agi2-original-kg 107（29、09-02）**
- luxluxshan 84（5）
- yusuketogashi 84（6）
- fayche 59（15）

`koushikrudra/arc-agi2-original-kg` の中身:
- perfpatch 前の原本に戻している。
- `PYTHONHASHSEED=260618` と `stable_seed_for_key()` で、採点用 augmentation の seed を固定している。
- gpt-oss-120b が添付されているが、コード中では使っていない。
- `"ÄŠ": 10` という文字化けがあるが、`ARC_VOCAB` は値しか使わないので実害はない。

**dateRun 上位（9/13〜10/01）**:
- 大半は mikelou1 / qiuqiuh の fork、または ARC-AGI-3 に似た DSL 系の実験。
  - 例: `mehboobelahi/b5〜b7`、`yangkuangou` の program search atlas、`segamega` の verified transform ladder、`backyardtools` の exhaustive composition、`ymtezo` の hybrid DSL / object graph。
- 実行されているだけで、スコアの付いた NVARC 以外の notebook は上位に出てこない。
- 目立つもの:
  - `nitish5236goel/arc2-ttt-v2`（10-01）: qiuqiuh 版に以下を追加。
    1. DFS 内での per-task deadline と、学習時間の上限
    2. `score_aug` の長さ正規化と選抜関数の切り替え
    3. CPU DSL の候補
    4. TRM の dataset を添付
  - `medvax/...-symbolic-fallback`（09-30）: v1 は **LB 28.89**。全 eval で kgmon 28.33、probmul 29.17。rule search は eval で 0 解。
  - `dalezhong/arc-agi2-nvarc-plus-ckpt`（09-21）: NVARC+ v2 に、submission の逐次 checkpoint と never-empty fallback を加えたもの。
  - `boristown/agi-arc-route-2-qwen3-5-4b-lora-compat`: Qwen3.5-4B（素のモデル）を NVARC の TTT に差し込む互換実験。スコアは付いていない。
  - `dalezhong/arc-agi2-llm-solver-gpu-v3`: `sorokin/qwen3_2b_grids15_sft141`（2B 版。08-25 に tunable 化）を T4 で動かす。

## 3. 同一 NVARC の再現性に関する実測（事実）

| 出典 | 内容 | 値 |
|---|---|---|
| luxluxshan の notebook 本文 | 同一 NVARC を自分で 5 回再実行 | 29.7 / 31.8 / 26.9 / 32.2 / 31.4（平均 30.4） |
| /742027（09-19） | byte 単位で同一のコード 2 回 | 29.86 / 30.14。履歴 LB では同 notebook のチームが 28.06〜33.47 |
| /742271（09-21） | perfpatch V2 と RS V2 のコピー | 29.72 / 29.31（作者の表示は 32.22） |
| ghazaros の notebook 本文 | mikelou1 | 31.81 |
| /733930（08-09） | 33.89 と同設定 | 28〜29 で安定 |
| 自チーム（AN001） | failed-in-aimo の系統 5 回 | すべて 29.72。自分の最高は 30.56 |
| /685142（04-12） | 同じ fork 3 回 | すべて 28.47 |

**解釈**:
- 同一コードの期待値は約 29.5〜30.5、std は 1.5〜2pt。
- 「public で 32〜33.89」という表示は、その分布の上側の 1 回の値。
- こちらの 30.56 は、すでに分布の中央より上にある。

## 4. 新しめで重要な notebook の詳細（NVARC/sorokin パイプラインとの差分）

比較の基準: NVARC の流れは次のとおり。
1. 各タスクで LoRA の TTT を行う（16 aug × 8 geometry = 128 seq、1 epoch）。
2. 16 views で turbo DFS（p≥0.2、540s）を行う。タスク上限は 1200s。
3. augmentation の NLL で採点し、`score_kgmon` で top-2 を選ぶ。
4. 4×L4 でキューを流し、12h − 10 分で打ち切る。

### 4-1. luxluxshan/arc2-nvarc-v1（NVARC+ v2、09-08、84 votes）
- **変更点**
  - TTT を 64 seq（8 aug × 8 geometry）、eval を 8 views に半減した。タスク上限は 800s で、安いタスクから処理する。これが Pass A。
  - Pass A で未到達のタスクを catch-up する。
  - **Pass B** を別 seed で全タスクに回す（LoRA seed 137、aug seed 17/29、score seed +7、上限 700s）。
  - 2 パスの候補を合算して `score_kgmon` で選ぶ（vote が合算される）。Pass A の top-1 は必ず attempt に残す。
  - `PYTHONHASHSEED=0` を固定している。
- **根拠として本文が挙げているもの**
  - 「240 タスクの再実行では、標準設定が 12h を使い切る」。
  - 「LB 実行時間ボード（huikang）では、半コストの run が同じ帯に入っている（Nguyen 35.97 / 5h44、Mithil 33.89 / 3h50）」。
  - ただしこの 2 チームが半コストの NVARC かどうかは推測。実行時間は ±10 分の範囲で難読化もされている。
- **差分の評価（解釈）**: run-to-run の分散そのものを利用して、「2 回分の和集合」を 2 attempt に詰める設計。こちらの「oracle は 35〜39% で、壁は候補生成」という診断と方向が一致する。ただし TTT と views を半分にした分、1 パスあたりの oracle は下がる。正味の効果は LB の区間推定（31.11〜32.22）以上には分からない。

### 4-2. yusuketogashi/arc-baseline-rebuild（Program 079、09-05、84 votes）
- **変更点**: Primary（NVARC の solver そのまま）を 9h04 で打ち切る。その後、出力ごとに「正しい形式の候補が何個あるか」を数える。
  - **候補 0 個（未到達・空）と、候補 1 個（singleton）の出力だけ**を、同じ neural solver で最大 24 タスク / 75 分、再試行する。
  - singleton の場合、Primary の top-1 は固定し、再試行で得た最良の別解を attempt_2 にだけ入れる。
  - 全体は 10h 未満で終わるように設計されている。
- **本文の記載**: Program 078 の観測では空が 10、singleton が 17 あり、exact な symbolic 規則はどれもカバーできなかった。
- **評価（解釈）**: attempt_2 が空いている出力に、追加の計算を集中する設計。こちらの「top-2 ≈ oracle で、選抜は詰まっている」という状況では、効くのは attempt_2 が空のケースに限られる。それでも安く入れられる改善。

### 4-3. christopherdaleman/arc-2026-nvarc-trm-*（07-23〜24、45 votes）と fork 群
- **変更点**
  - GPU 0〜2 で NVARC を 3 worker 走らせる。
  - GPU 3 で TRM（Samsung SAIL の TinyRecursiveModels と `cpmpml/arc-prize-trm-031` の CC0 checkpoint）を、test タスクで 4000 epoch 学習する（aug 128、batch 112、lr 8.75e-5）。終わったら GPU 3 を NVARC に返す。
  - **attempt_1 = NVARC の rank 1、attempt_2 = TRM の rank 1。**
  - evidence 版は、solver 間の一致や train で exact な規則を優先する。
- **評価（解釈）**
  - TRM 単体は LB で約 10（CPMP /697859、Adarsh /729743）。NVARC の rank 2 を TRM で置き換えるのは期待値でマイナスになりうる。
  - 本文の「40.04% 投影」は LB ではない。並び順は 19〜21 位で、31.11 以下と推定される。
  - **NVARC 以外のモデルを public で併用した系列としては最も整っている**が、LB 上の優位は示されていない。

### 4-4. koushikrudra/failed-in-aimo の現行版（Leg C）と ghazaros の「追加 7B」
- **変更点**: Qwen2.5-Coder-7B-Instruct を各 L4 に載せる。AST ホワイトリストで制約した 35 primitive の DSL でプログラムを生成し、train ですべて検証できたものを attempt_1 に入れる（NVARC の解は attempt_2 に下がる）。予算は 1h。
- **結果（事実）**: ghazaros の本文によると「追加 7B」は **27.64**。現行の failed-in-aimo ではモデルが添付されておらず、実際には動いていない。
- **評価（解釈）**: 小型の coder LLM による program synthesis は、ARC-AGI-2 の eval ではほとんど当たらない。/733501 の大型モデルの実験とも整合する。TTT から時間を奪うので、正味でマイナスになる。

### 4-5. finalsunflower/arc-agi-2-nvarc-plus と qwen3-specialist-v3 / koushikrudra/aegis-triad
- **nvarc-plus**: 選抜は attempt_1 = kgmon、attempt_2 = probmul（重複しないもの）。atlas program corpus との完全一致 retrieval を加えている。
- **specialist-v3 / aegis-triad**（約 120KB）: 以下を謳っている。
  - D4 変換と色の付け替えに対する正準形での retrieval
  - shape 推論と token grammar
  - 自由形状の DFS
  - neuro-symbolic な候補
- 本文には「提供 test ファイル（placeholder）は training の部分集合なので retrieval で解ける」とある。hidden タスクに training との重複はないはずなので、**commit 時のスコアは見かけだけ**（解釈）。

## 5. NVARC 以外の系列（public の有無）

| 系列 | public の例 | LB の実績 | 備考 |
|---|---|---|---|
| TRM / HRM 系 | christopherdaleman 系、nitish ttt-v2（添付のみ）、uninhibitedscholar の TRM small test、madarshbb の TOPAS（TPU / GPU 学習、WIP） | TRM 単体は約 10、TOPAS は 11.67〜16.5 | 単体では NVARC に遠く及ばない。ensemble の効果も確認されていない |
| program synthesis（LLM） | failed-in-aimo の Leg C（Coder-7B）、denizeryilmaz の coder7b induction、dominic789654 の harness（GPT-5.6 で事前生成した関数ライブラリ） | 27.64（7B を追加した版） | dominic の方式はオフラインの eval で関数を作っており、hidden では効かない |
| 別の基盤モデル | boristown の Qwen3.5-4B、ghazaros の Qwen3.8-27B fp8、original-kg の gpt-oss-120b（未使用）、dominic の Nex-N2-mini 35B | スコアなし、または 0/64 | ARC 用 SFT のない素のモデルは TTT をしても NVARC に届かない（推測） |
| NVARC の 2B 版 | dalezhong gpu-v3（`sorokin/qwen3_2b_grids15_sft141`） | 不明 | 08-25 に tunable 化。速度を活かした多パス用途の可能性 |
| 大きな TTT / 別のデコード | NVARC+ v2（2 パス）、ghazaros（24 views、p=0.1）、Program 079（再試行） | すべて区間推定で 31〜32 | NVARC の枠内の調整 |
| DSL / 対称性 solver | atlas、copyable program search、BlackCat の DSL first pass、v54 の geometry | 単体で eval 0〜1% | 前段に入れても効果の確認なし |
| LLM-agent | Gladstone025（Qwen3.8、非公開） | 13.75 | /742796 |

**追加 SFT の素材**（Kaggle 外）:
- NVARC の合成 puzzle（`sorokin/nvarc-artifacts-puzzles`、`sorokin/nvarc-synthetic-puzzles`）
- `nvidia/Nemotron-SFT-ARC-AGI-v1`（HF）

/733930 では、追加 SFT を試した 2 人とも「改善しない、データが簡単すぎる」と報告している。

## 6. 自チームへの含意（解釈）

1. **public から「そのまま持ってきて期待値が上がる」ものはない。** 上位表示はすべて NVARC の単発の当たりか、その fork。
2. NVARC の枠内で、こちらの「候補生成が壁」という診断に合う公開アイデアは 3 つ。
   - (i) **独立した 2 パスのプール**（luxluxshan）
   - (ii) **空 / singleton の出力への集中再試行**（Program 079、ghazaros の Phase 2）
   - (iii) seed の固定（PYTHONHASHSEED、/742027）による測定ノイズの低減
3. (i) と (ii) は時間予算に直結する。**hidden は 240 タスク**なので、120 タスク前提で見積もった余裕（AN001 の充足率 208.9%）は約半分になる（discussion.md §5）。

## 7. cdeotte の「EDA n - Gemini 4 Argon」（2026-10-18 公開・10 本・10-19 取得）

- https://www.kaggle.com/code/cdeotte/eda-2-gemini-4-argon ・ https://www.kaggle.com/code/cdeotte/eda-4-gemini-4-argon ほか EDA 1〜10（`kaggle kernels list --user cdeotte --search argon`）。作者の順位は確かめていない（ユーザー: 1 位の人）。
- 中身（10 本とも同じ型）: competition の **training** の 1,000 タスクから seed で 1 タスクを選び、①train を画像で表示 ②規則を文章で書く ③規則を numpy の `solve_xxx(grid)` に書いて train で一致を確かめる ④test に当てる前に、test の盤の具体的な座標で手順を文章に書き下す ⑤正解を開いて照合。モデル名は「Gemini-4-Argon」（ノートの本文と答えの両方を書いた外部のモデル）。
- pull したソースには出力が無く、正解したかはこちらでは確かめていない。タスクはすべて training（ARC-1 由来の易しめのものを含む）で、eval / hidden の難度ではない。
- 含意（解釈）: 型は「規則を文章で → コード → train で照合」で、exp011 のゲームや exp083 の REPL と同じプログラム合成の側。前線のモデルが training で解ける形で、27B の直答が eval でゲームに勝った（exp020）・REPL が no_gain（exp083）という手元の測定を覆す材料ではない。④の「test の座標で書き下す」は、直答の書き間違い（ideas の「状態を持つ盤を単純な操作で作る」）と同じ所を補う動き。

