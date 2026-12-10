# exp007 — Qwen3.8-Flash-Next（LoRA なし）+ vLLM を L4×4 で動かし、プログラム合成させるスモーク

> 実験ノート（EN）。実験をまたぐ一覧は [wiki/experiments/results.md](../../wiki/experiments/results.md)、提出と LB の数字は [submissions.csv](../../wiki/experiments/submissions.csv) が正。
> **状態: Kaggle preflight 済み・smoke は 10-03（L4×4）。Colab eval120（27B・N=8）完了: oracle 12/120・top-2 12.67。NVARC との照合: gross 4.67・net +3.92 → 事前登録の線では NO-GO（SOFT）。thinking 予算の A/B: N=4×24k が N=8×12k に +9.0 タスク（top-2 21.67 対 12.67・同じトークン数以下）→ 深さを採る。B の NVARC 追加照合待ち**（2026-10-03）。

- **起点**: 新系統（NVARC とは別の候補生成器）。ユーザー決定（2026-10-01）: ARC3 で「vLLM × Qwen3.8-Flash-Next で文脈を増やすと効く」と分かったので、LoRA なしの Flash-Next を L4×4 で動かし、grid を Python で組み立てさせる
- **関連**: [flash-next-on-4xl4](../../wiki/research/external/flash-next-on-4xl4.md)（移植の検討・出典つき）· [AN002](../../wiki/analysis/AN002-2026-10-01-rerun-240-tasks.md)（240 タスク・GPU 予算 ~104%）· [landscape-2026-10](../../wiki/research/external/landscape-2026-10.md) · [ideas](../../wiki/experiments/ideas.md)

## 事前仮説

この run で確かめるのは**動くかどうかと速度**だけで、正答率は読まない（n=4）。

- Flash-Next（Intel W4A16 AutoRound・168.8 GiB、うち PLE が BF16 で 95.4 GiB）を TP4 + EP で起動し、PLE をホスト RAM に置けるか
- **go の線（結果を見る前に固定）**: 起動 OK・32k の窓が 4 本以上同時に入る（起動ログの `Maximum concurrency`）・4 本同時の生成 ≥ 150 tok/s（**4 本の単発 tok/s の和**で判定。全体 wall で割った値は後半に 1〜3 本しか走らず低めに出るので併記だけ）・`transform` が **content から** 4 本中 3 本以上抽出できる（thinking から拾えた数は別に記録）
- 揃えば本格配線（public eval 120 での「NVARC が外したのに train を通るプログラムが当てた数」の測定と、NVARC との 12h の時間配分）へ進む。**hybrid に載せるかは tok/s を見るまで決めない**（240 タスクで NVARC が予算を ~104% 使っている）
- 予想（外れてよい）: ホスト RAM が最大の不確定要素（L4×4 機の RAM は非公開。GCP g2-standard-48 なら 192 GB）。速度は合計 150〜400 tok/s

## 設定

`python experiments/exp007/build_notebooks.py` が 2 本を生成する（`synth.py` を埋め込む。notebook を直接編集しない）。

| notebook | Kaggle | GPU | 中身 |
|---|---|---|---|
| `exp007_preflight` | `hiranorm/arc-agi2-exp007-preflight` | なし（クォータを使わない） | wheelhouse の offline install・torch / vllm の sm_89 カーネル・重みの量子化設定と PLE サイズ・サンドボックスの動作 |
| `exp007_smoke` | `hiranorm/arc-agi2-exp007-smoke` | L4×4（安全弁 2.5h ≒ クォータ 5h） | ゲート（RAM）→ install → Flash-Next 起動・4 タスク → 27B FP8 で同じこと |

- ソース: dataset `aihelpme/kcc-vllm0300-wheelhouse`（vllm 0.30.0・torch 2.13.0 cu130・cp312・`requirements.lock` 付き）、model `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1`、`mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1`（Apache-2.0）、docker image `57e612b4…`（v1 で使った exp004〜006 の `320043e1…` は Python 3.11 で不可）
- Flash-Next: `--tensor-parallel-size 4 --enable-expert-parallel --kv-cache-dtype auto（BF16） --gpu-memory-utilization 0.93 --max-model-len 32768 --max-num-seqs 4 --enable-prefix-caching --reasoning-parser qwen3`、env `VLLM_PLE_CPU_OFFLOAD=1 VLLM_USE_FLASHINFER_SAMPLER=0`。variant は `compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}` → `--enforce-eager` の 2 つ。起動待ちは安全弁の残りで打ち切る。ゲートは `min(/proc/meminfo の MemAvailable, cgroup の残り)` ≥ 120 GiB と driver ≥ 580（未満なら install 前に止める）
- 27B: TP4・`--max-model-len 32768 --max-num-seqs 8 --enable-prefix-caching`
- リクエスト: T 1.0 / top_p 0.95 / top_k 20、`max_tokens 16384`、`reasoning_effort=medium`（chat template kwargs）、`thinking_token_budget 12000`（400 が返ったら順に外す）
- プロンプト（`synth.py`）: train ペアと test 入力を空白区切りのテキストで渡し、`transform(grid)` を標準ライブラリだけで書かせる。抽出は `def transform` を含む最後の ```python ブロック。検証は別プロセス・10 秒制限
- タスク: public eval からプロンプト長の分位点 1/5〜4/5 で 4 件（`247ef758`・`c7f57c3e`・`7b80bb43`・`4c7dc4dd`）
- CPU 自己テスト: `python3 experiments/exp007/test_exp007.py`（抽出・サンドボックス・timeout・notebook の未定義名・metadata）

## Colab 版（精度の測定・2026-10-02 追加）

[ST001](../../wiki/strategy/ST001-2026-10-02.md) の分業: **Colab で「当たるか」、Kaggle L4×4 で「12h に収まるか」**を測る。Colab の tok/s は L4×4 の見積もりに使わない（GPU と並列度が違う）。

- 生成器: `python experiments/exp007/build_colab.py` → `notebooks/exp007_colab.ipynb`。`synth.py`（Kaggle 版と同一）と `runner.py`（再開できる評価ループ・集計）を埋め込む
- 環境: Colab Pro+ の **G4（RTX PRO 6000 Blackwell・96GB・8.9 units/h）**を推奨。重みと wheelhouse は Kaggle 版と同じものを kagglehub で `/content` に落とす（Drive に GB 級を置かない）。vLLM は wheelhouse（vllm 0.30.0 一式）を uv の venv に、だめなら PyPI の `vllm==0.30.0`
- 運用点（Kaggle と違うところ）: TP1・`--max-num-seqs` は 27B が 32、Flash-Next が 8。生成の設定（T 1.0 / top_p 0.95 / top_k 20・max_tokens 16384・reasoning_effort medium・thinking budget 12000・窓 32k）とプロンプトは Kaggle smoke と同じ。サンプルごとに seed を固定（`crc32(task) + 1009k`）
- **中断対策**: タスクの N サンプルが全部返ったら `runs/colab/<RUN_ID>/tasks/<task>.json`（要約）と `raw/<task>.json.gz`（全文）をアトミックに書く。同じ RUN_ID で全セルを再実行すると保存済みを飛ばす（判定はファイル単位: config のハッシュ・サンプル数・k の揃いを検査）。設定が違えば止まる。`STOP` ファイルで新しいタスクを投げずに止まる。`MAX_HOURS` で units の上限を切る。最後のセル・例外フック・`MAX_HOURS` + 20 分の watchdog のどれかで `drive.flush_and_unmount()` → `runtime.unassign()`。通信エラー（5xx・接続断・timeout）を含むタスクは保存しない（入力で決まる 400 だけ保存）。Colab の窓は 40960（入力が ~16.5k トークンのタスクがあるため・max_tokens 16384 は Kaggle と同じ）
- タスク: `smoke4`（Kaggle smoke と同じ）→ `eval120`（exp004 の層化 32 を先に、残り 88。途中で止まっても 32 で exp004 と照合できる）。層化 32 は exp004 の `selected_tasks.json` と一致することを確かめた（`synth.stratified_tasks`）

### 事前登録: thinking 予算の A/B（Colab・2026-10-03・結果を見る前に固定）

> 既存記録の grep（`grep -rln -i "thinking 予算\|thinking_token_budget\|思考予算" wiki/ experiments/*/README.md`）: exp007 の EN・handoff・flash-next-on-4xl4（設定値の記述だけ）。予算を振った測定は初。

- **問い**: 同じ生成トークン数なら、thinking を深くする（1 本を長く）のと、本数を増やす（幅）のどちらが当たるか。eval120 は 96% が 12k で打ち切られていた（即時監査）
- **arm A（済み）**: `eval120_q27b_n8_v1`（N=8・THINK_BUDGET 12000・MAX_TOKENS 16384・窓 40960）。生成 13.33M トークン
- **arm B**: `eval120_q27b_n4_t24k_v1`（N=4・THINK_BUDGET 24000・MAX_TOKENS 28672・窓 49152）。それ以外（モデル・プロンプト・サンプリング・seed の式・32 並列・TP1・G4）は A と同じ。notebook は `exp007_colab_v2.ipynb`（既定値の RCFG が A と同じハッシュになることをテストで確認）
- **比較**（単位は test input 分数・exp004 と同じ）:
  ① **同じトークン数**: B（4 本）対 A（8 本）の oracle と top-2。実際のトークン数を併記し、大きくずれたら（±20% 超）A の部分集合（先頭 k 本）で揃え直す
  ② **同じ本数**: B（4 本）対 A の不偏 oracle@4（タスク二値 9.57。分数版も計算する）＝ 1 本を深くした効果そのもの
- **判定**: ①の top-2 で **B − A ≥ +2 タスク → 深さを採る**、≤ −2 → 幅を採る、間は「差なし（分解能未満）」（arc2 規則の 2 タスク）。打ち切り率と false pass も並べる
- **予想**: ユーザー「ARC3 では深さを足して精度が出たので同じ方向」（10-03）。私の予想も B ≥ A。ただし差が 2 タスクに届くかは五分（A の当たり 12 タスクのうち 7 が打ち切られたサンプルだけで当てており、深さで伸びる余地はある。一方、打ち切られなかった 36 本は易しいタスクに偏る）
- **ついでに確かめる**: 再開（途中で `STOP` → 新しいランタイムで同じ RUN_ID を再実行し、保存済みを飛ばすこと）。即時監査で「一度も動いていない」とされた点
- 費用: ~13M トークン・32 並列でも長い系列で KV が詰まるので A（5.2h）より長めを見込む。MAX_HOURS 6.5（≒ 58 units）。終わらなければ再開で続ける

### 事前登録: ハーネスの核 — train の差分を返して直させる（refinement・代表 32 タスク・Colab・2026-10-04・結果を見る前に固定）

> 既存記録の grep（`grep -rln "refinement\|差分を返\|ハーネス" wiki/experiments/ experiments/exp007/README.md`）: ideas の「差分を返して直させる」「学習なしのハーネス」の行だけ。multi-turn の実験は初。

- **問い**: 1 回書いて終わりのプログラムに、train ペアで走らせた結果（例ごとの合否・違うセルの一覧・出力グリッド・例外）を返して直させると、当たりが増えるか。ハーネス（REPL で走らせて直す）の核が効くかの最小の検証（ユーザーと合意・10-04: 結果を見て ST001 を「ハーネス主・NVARC 予備」へ寄せるかを決める）
- **run**: `rep32_q27b_n2_t24k_refine2_k8_v1`（notebook `exp007_colab_v6.ipynb`・PRESET "rep32_refine"・`harness.py`）。**1 ターン目は対照 `rep32_q27b_n4_t24k_k8_v1` の k=8,9 の生成をそのまま使う**（GPU を払い直さない・対応のある比較になる）。train を全部通らなかった本だけ、差分を返して最大 2 回直させる（直しのターンは thinking 12k・max_tokens 16384・seed は k とターンから）。train を通ったところで止める。thinking の途中で止まってコードが無い本は、前のターンの考えの末尾を見せて「コードを書け」と返す（救う）。鎖の最終プログラム = train を通った最初のターン、無ければ最後にコードが出たターン。多数決は今と同じ
- **比較**（test input 分数・/32）: ① **対応のある比較**: 同じ 1 ターン目（対照の k=8,9 = 24k × 2: top-2 9.00・top-1 9.00）＋直し 対 直しなし ＝ 直しの効果そのもの ② **ほぼ同じトークン数**: 対照の 24k × 4（top-2 12.67・top-1 11.17・3.15M トークン）対 24k × 2 ＋ 直し（1.58M ＋ 直しの分）
- **判定（実施前レビューで主を ① → ② に替えた・2026-10-04・結果の前）**: ① は計算量と交絡する（対照の k=8,9 → k=8..11 は計算を足しただけで top-2 9.00 → 12.67・+3.67。差分が効かなくても ① の +2 は越えうる）→ **主は ②**: 24k × 2 ＋ 直し − 24k × 4 の top-2 **≥ +2 → ハーネスの核は効く**（画像・盤面の道具・MoE の検証へ進み、ST001 の見直しを提案する）。±2 未満 → 同等（直しの方がトークンが少なければ「同じ当たりを少ない計算で」と記録・効率の比はトークンと wall で出す）。≤ −2 → この形では本数（幅）の方がよい → 直した本の中身（直った・救えた・過適合）を開いてから次を決める。① は直しの絶対量として記録だけ（純粋な対照「差分を返さず同じ 12k で引き直す」は置いていない）
- **副指標**: 直しに入った本・train を通るようになった本・**そのうち test を外す本（train に合わせ込んだ過適合）**・救えた本・ターン数・直しのトークン
- **予想**: ① +2〜+4（直しに入る本 ~51・train を通るようになる本 8〜15・その 4 割は過適合）。② は 4 本と同程度
- 費用: 直しのターンだけ ~1.0〜1.3M トークン ≒ ~0.8h ≒ **~7 units**
- 注意: 代表 32 の 1 seed（①は対応があるので seed の揺れは 1 ターン目が共通な分だけ小さい）

- **実施前レビュー（`pre-run-reviewer`・2026-10-04）**: 判定「投入可」・🔴 0。1 ターン目の対応（base の k=8,9 を現行の synth で再評価して食い違い 0・top-2 9.00 を再現）と、正解が漏れないこと（test は例外・非グリッドしか返さない）を確認。🟡 → 直した: ①2 ターン目の窓が最大級のタスクで足りず thinking 12k を割る → 窓を 1 ターン ~10k で見込み 57344 に・max_tokens の見積もりを「1 ターン目の実測プロンプト + 足した文字数 / 2」に ②主の判定を ② に（上）③ターンごとの max_tokens・extras・prompt_tokens・エラーと、返した文を残す ④`samples_extras_not_first` は 1 ターン目で終わった本を数えない ⑤2 ターン目の経路（履歴 6 通・max_tokens の縮小）をテストに足した。🟢: 過適合（直して train は通ったが test を外す本）とターン別の直った数を refine_stats に・base の tasks と config のハッシュ照合。テスト 116/116

### 事前登録: プロンプトの numpy 解禁（代表 32 タスク・24k × N=4・Colab・2026-10-04・結果を見る前に固定）

> 既存記録の grep（`grep -rln "numpy" wiki/experiments/ experiments/exp007/README.md`）: ideas の「numpy を外す」の 1 行だけ。プロンプトの文言を変える実験は初。

- **問い**: プロンプトの「標準ライブラリだけ（numpy is NOT available）」を「numpy も使ってよい」に変えると当たるか（ユーザー判断・10-04・thinking は 24k のまま）
- **run**: 処理 `rep32_q27b_n4_t24k_np_k8_v1`（notebook `exp007_colab_v5.ipynb`・PRESET "rep32_t24k_np"・PROMPT "numpy"）。**対照は済みの `rep32_q27b_n4_t24k_k8_v1`**（同じ 32 タスク・同じ k=8..11・同じ 24k・同じ G4）。違いはプロンプトの 1 文だけ（`synth.LIBS`）。検証のサブプロセスは numpy の配列を list に直し、BLAS を 1 スレッドにした（stdlib のコードの検証は変わらない）
- **指標**: 主 = top-2（test input 分数・/32）。副 = **正解のサンプル数**（train 全一致かつ test 全一致・/128。対照は 22）— 本数の単位なのでタスク単位より揺れが小さい。ほかに top-1・oracle・train 全一致・false pass・コード抽出率・実行エラーの率（import 失敗・例外・timeout）・生成トークン・numpy を import した本の割合
- **判定**: top-2 の差 ≥ +2 かつ 正解のサンプル数が増える → numpy を採る（以後の介入と提出のプロンプトを numpy に）。≤ −2 → 採らない。間 → 差なしとして stdlib のまま（Kaggle の検証環境の違いで落ちる経路を増やさない）。**物差しの注意**: 代表 32 の 1 seed の比較は seed だけで top-2 が ~3〜4.5 タスク揺れる（48k の即時監査）→ ±2 の判定は SOFT。差が 2〜4 なら別 seed（k=12..15）を両方に足してから決める
- **予想**: top-2 で +0〜+2・正解のサンプル数 +2〜+6（numpy は配列操作・回転・連結成分などの記述が短くなる。thinking の中でコードを書く量が減る）。実行エラーは import 由来で少し増える
- 費用: ~1.6h ≒ **~15 units**

- **実施前レビュー（`pre-run-reviewer`・2026-10-04）**: 判定「投入可」・🔴 0。stdlib のプロンプトは 1360 タスクでバイト一致・保存済みのコード 624 本で検証結果が旧と完全一致（1 因子の比較が保たれる）。🟡 → 直した: ①Colab の検証サブプロセス（カーネルの python 3.13・-I・RLIMIT_AS 4GB）で numpy が動くかは手元（macOS では RLIMIT_AS が効かない）で確かめられない → PLAN（install の前）で numpy のコードを実際に検証させて assert し、numpy の版と rlimit を log に残す ②テスト名から「RLIMIT_AS の下」を外した ③`analyze_rep.py` に正解のサンプル数・エラーの種類・import したライブラリを足した。🟢（記録だけ）: `int(c)` は float を切り捨てる（旧と同じ・float を返すプログラムは分析で数える）・Colab には scipy などもあり介入は事実上「numpy 以上」（numpy 以外の import を数える）・GPU が G4 かは env で事後に確認。テスト 100/100

### 事前登録: thinking 48k × N=2 対 24k × N=4（代表 32 タスク・Colab・2026-10-04・結果を見る前に固定）

> 既存記録の grep（`grep -rln "48k\|rep32\|代表タスク" wiki/ <memory>/`）: handoff・ideas に「48k × N=2（深さの先）」の名前があるだけ。代表タスクでの実験は初。

- **問い**: 24k でも 87% が予算で打ち切られていた。同じトークン数なら、さらに深く（48k × 2 本）と、24k × 4 本のどちらが当たるか。深さは他の介入（refinement・持ち越し・プロンプト）の土台になるので先に測る（ユーザー判断・10-04）
- **タスク**: 代表 32 タスク `task_sets/rep32_v1.json`（`make_rep_set.py`・分類は [analysis/task-classes](analysis/task-classes.md)）。A + B + B2 の 16 本の結果で 5 クラスに分け（1 安定 7・2 時々 16・3 false pass だけ 15・4 train の一部だけ 36・5 何も通らない 46）、2 は全部・3 と 4 から 6・1 と 5 から 2 をサイズで等間隔に選んだ。**2・3 は過去のサンプルで選んでいるので平均への回帰がある → 過去の数字とは比べず、同じ 32 タスクを新しい seed（k=8..）で回す対照とだけ比べる**
- **run**（notebook `exp007_colab_v4.ipynb`・PRESET で切り替え・それ以外は B と同じ）:
  - 処理 `rep32_q27b_n2_t48k_k8_v1`: THINK_BUDGET 48000・MAX_TOKENS 52672・窓 69632・N=2（k=8,9）
  - 対照 `rep32_q27b_n4_t24k_k8_v1`: THINK_BUDGET 24000・MAX_TOKENS 28672・窓 49152・N=4（k=8..11）
  - 窓が違うので G4 の KV に入る本数が違う（精度には効かない想定・速度は別に読む）
- **指標**（test input 分数・32 タスク）: top-2・top-1・oracle・train 全一致・false pass・打ち切り率・生成トークン。**同じ本数**の比較として、対照の k=8,9 だけの値（24k × 2）も出す
- **判定**: ① 同じトークン数: 処理 − 対照の **top-2 ≥ +2 タスク → 深さを採る**（以後の介入は 48k の上で）、≤ −2 → 24k × 本数を採る、間は「差なし」→ 24k のまま（L4×4 の KV で同時に入る本数が多く安い）。top-1 も並べる ② 同じ本数: 処理 − 対照の k=8,9（24k × 2）= 1 本を深くした効果そのもの
- **120 タスクへの換算**: クラスごとの平均の差 × クラスのタスク数で重みを付けて出す（代表は効果の出やすいクラスに寄せたので、32 タスクでの差をそのまま全体の差と読まない）
- **速度**: 両 run の `vllm_series.<session>.json`（10 秒ごとの本数・tok/s・KV%）と、1 本あたりの wall・トークン。G4 の値で、L4×4 の値ではない（48k の窓は L4×4 の KV 722k に ~10 本しか入らない）
- **予想**: ユーザー「深さは効く方向」。私は ① 差なし（−1〜+2）が 55%・深さが +2 以上が 35%。打ち切り率は 48k で 50〜70%
- 費用: 対照 ~1.5h・処理 ~2.2〜2.5h（長いコンテキストで KV が詰まる・レビューの模擬）＋ セットアップ 2 回 ≒ ~4.5h ≒ **~40 units**（処理の MAX_HOURS 3.5 は上限）。処理を先に回す（48k の窓でモデルが起動するかを先に確かめる）

- **実施前レビュー（`pre-run-reviewer`・2026-10-04）**: 判定「修正後に投入」・🔴 1 → 直した: 48k は 1 本 ~50k トークンで KV が詰まり（32 本 × ~56k ≒ 1.8M > KV ~0.8M）、待ちが乗って request_timeout 3600s を超える（模擬で 64 本中 13〜19 本・連続 8 本で run が止まり、最も長く考えた本が系統的に欠ける）→ MAX_TOKENS > 28672 では 10800s。🟡 → 直した: watchdog が 10 分ごとに run.log と vLLM の系列を Drive へ・`thinking_token_budget` が 400 で落ちた本数を summary に（`samples_extras_not_first`）・タスク一覧の sha を config に入れ、`make_rep_set.py` は中身が変わるなら上書きしない・48k の MAX_HOURS 3.5。🟡 比較は両 arm で保存済みのタスクの共通部分に限る（解析側）。🟡 同じランタイムで手で中断して再実行すると旧 watchdog が新しい run を止めうる → 各 run は新しいランタイムで回す（直さない）。テスト 96/96

### 事前登録: L4×4 の 27B 速度を eval の負荷で測る（`speed-eval`・2026-10-04・結果を見る前に固定）

> 既存記録の grep（`grep -rln "speed-eval\|eval の負荷\|214 tok/s" wiki/ <memory>/`）: handoff・ideas に「速度を eval の負荷で測る」の名前があるだけ（submit v2 の即時監査から）。

- **問い**: 提出と同じ vLLM 設定（TP4・窓 49152・同時 16）で、public eval のタスクを 16 本同時に回したときの生成速度。12h の rerun に 240 タスク × 何本入るか（24k と 12k それぞれ）
- **設定**: `build_speed.py` → `hiranorm/arc-agi2-exp007-speed-eval`（`speed_main.py`）。eval の 16 タスク（プロンプト長の分位点）× 1 本を同時に、段 t24k（thinking 24000・max_tokens 28672・上限 50 分）→ 段 t12k（12000・16384・上限 25 分）。提出はしない
- **指標**（`exp007_speed.json`）: 段ごとの vLLM 10 秒系列（走っている本数・生成 tok/s・KV%）→ 「16 本が走っている区間の生成 tok/s の平均」と KV% との関係・preempt の行数・KV のピーク・各リクエストの wall とトークン
- **使い方（結果の前に固定）**: 1 本あたりの平均トークン（Colab: 24k 25.2k・12k 13.9k）と、16 本区間の tok/s から「12h の生成枠 X 時間で 240 タスクに何本」を 24k・12k で出す。hybrid の net は本数の表（24k: 1 本 3.30・2 本 4.78／12k: 1 本 1.19・2 本 1.75・4 本 2.55・EN「N=8 × 24k と B の hybrid」）で補間し、**同じ時間で net の大きい側を hybrid の設定に採る**。差が 2 タスク未満なら、時間の短い側（NVARC に残せる時間が長い側）を採る
- **予想**: t24k の 16 本区間は ~214 tok/s（submit v2 のログの当てはめ・190〜260）。t12k は短いコンテキストの分だけ速く ~240。preempt は 0（16 本 × 最大 ~45k = 720k は KV 722k の上限に近いが、全部が同時に窓いっぱいにはならない）
- 費用: L4×4 ~1.3〜1.6h（クォータ ~2.6〜3.2h）。Kaggle の ARC2 枠は同時 1 本（ユーザー OK 済み・10-04）

- **実施前レビュー（`pre-run-reviewer`・2026-10-04）**: 判定「投入可」・🔴 0。🟡 2 → 直した: ①v1 の scheduler は preemption をログに出さないことがある → 段の前後で `/metrics` の `num_preemptions_total`・`generation_tokens_total` の差を取り、preempt と段の平均 tok/s はこちらを正にする ②打ち切った t24k のリクエストが t12k に混ざりうる → 段の間で running + waiting = 0 まで待つ（上限 8 分・待った秒数を記録）。🟢: prefill の区間を除き中央値も出す・waiting > 0 の区間数・t12k は seed k=1（正誤を独立に）・eval 120 を assert。テスト 92/92

### 事前登録: N=8 × 24k（B に k=4..7 を足す・Colab・2026-10-04・結果を見る前に固定）

> 既存記録の grep（`grep -rln "k_offset\|K_OFFSET\|N=8 × 24k\|N=8×24k" wiki/ <memory>/`）: handoff の「次の手」に名前があるだけ。seed をずらして run を足すのは初。

- **問い**: ① 24k でも本数を増やすと hybrid が使う 1 位が当たるか（B は top-1 18.67 と top-2 21.67 の差 3.0 を同票で失っていた。深さの効果と、本数を減らしたことによる多数決の劣化が交絡）② B の +9.0 は seed の当たり外れでどれだけ揺れるか ③ 同じ本数（N=8）での深さの効果（12k → 24k）
- **run**: `eval120_q27b_n4_t24k_k4_v1`（notebook `exp007_colab_v3.ipynb`・N_SAMPLES 4・**K_OFFSET 4** で k=4..7）。それ以外は B と同じ（テストで「config は B と `k_offset` だけ違う」を確認）。B（k=0..3）と k 順に連結すると、seed の式も同票の順位も 1 本の N=8 run と同じになる（vLLM のバッチの非決定性は除く）。集計は `analyze_merge.py`（A を半分に割って足し直すと A と一致する自己テストを通した）
- **効果量の物差し（結果の前に、既存の A で計算）**: A を k=0..3 と k=4..7 に割ると top-2 は 10.67 / 7.67（**seed だけで 3.0 動く**）。N=4 の平均 → N=8 で top-2 9.17 → 12.67（+3.5）・top-1 9.0 → 12.67（+3.7）
- **判定**（単位は test input 分数・2 タスク未満は読まない）:
  ① **N の効果（24k）**: N=8 × 24k の top-1 − （B と B2 の top-1 の平均）≥ +2 → 24k でも本数が効く（L4×4 の 12h は周を回すほど上がる）。< +2 → 24k では本数が飽和に近い（次は 48k × N=2 の深さを優先）
  ② **seed の揺れ**: B2 − B（top-2）を記録する。B2 − A ≥ +2 なら「深さが効く」は seed の揺れを越えている。B2 − A < +2 なら、A/B の判定（+9.0）は再検討して handoff と results を直す
  ③ **同じ本数での深さ**: N=8 × 24k の top-1 − A の top-1（12.67）≥ +2 → 深さは多数決の交絡を外しても効く
- **予想**: B2 の top-2 は 18〜23（A の割り方から ±3 の揺れ）。N=8 × 24k の top-1 は 21〜23（①は +2 を越える方に 6 割）・top-2 は 23〜26。③は +8 以上
- **再開のテストを兼ねる**（即時監査の保留）: 実際に怖いのは Colab の切断なので、**強制切断**で試す。`progress.json` の `done_total` が 15 前後になったら（開始から ~1h）「ランタイムを接続解除して削除」→ 新しいランタイムで同じ RUN_ID のまま全セル実行。成功の印: plan の行の「保存済み」が切断前の `done_total` と一致・最終的に 120 タスク・各タスクの k が 4..7 に揃う（`load_task` が通る）・`tasks/` に一時ファイル（`.tmp-`）が残らない・切断時に生成中だったタスクは 2 セッション目でやり直される
- 費用: B が 322.7 分（1 セッション）。セットアップ（install・DL・起動）を 2 回払うので ~6h ≒ **53 units**。MAX_HOURS は両セッションとも 6.5（各セッションの開始から・config のハッシュには入らない）
- hybrid での読み: B の NVARC 追加照合（crosscheck-b）が返ったら、B+B2 を `--write-merged eval120_q27b_n8_t24k_merged` で書き、`analyze_crosscheck.py --colab-run` に渡して net を A・B と並べる（判定線は B と同じ「A との差 ≥ +2」）

- **実施前レビュー（`pre-run-reviewer`・2026-10-04）**: 判定「投入可」・🔴 0。🟡 1（CONFIG の書き換え忘れで K_OFFSET=0 のまま B の複製を 6h 回しうる）→ v3 の CONFIG に今回の値を焼き込み、`RUN_ID` の `_k` と `K_OFFSET` の食い違いを install 前に assert。🟢 マージで k が 0..N-1 に揃うことを assert（直した）・2 セッション目の GPU が G4 以外なら EN に書く（`env.<session>.json` で確かめる）・units の合計は `env.*` / `run.log.*` から足す。テスト 84/84

### 事前登録（Colab・結果を見る前に固定・2026-10-02）

> 既存記録の grep（`grep -rln -i "プログラム合成\|program synth\|transform(grid)" wiki/ <memory>/`）: guardrails の「base 4B の zero-shot 合成は LB 0（public eval の commit テストでは 1/5）」と、landscape-2026-10 の「素の 27〜35B は eval でほぼ 0」が先行の観測。Colab での測定は初。

- 指標（`summary.json`・定義は `runner.summarize`）: **oracle**（train 全一致かつ test 全正解のサンプルが 1 本でもあるタスク数）・**top-2**（train 全一致プログラムの予測の多数決で 2 attempts を作ったときの競技スコア、タスク数換算）・oracle@k（k=1..N）・false pass（train は通るが test を外すプログラムがあるタスク数）・抽出率・content からの抽出率・finish=length 率
- 計器が写すもの: oracle / top-2 は「当てたタスク」しか写さない。hybrid で NVARC の答えを**押し出して負ける経路**は false pass で見る（train 全一致を NVARC より優先する設計なら、false pass のタスクは NVARC の正解を潰しうる）
- **go/no-go**（ideas で固定済みの線を再掲）: public eval 120 で「NVARC が外したのに train を通るプログラムが当てた」タスク ≥ 5。NVARC 側は当たったタスクについてだけ照合する（exp004 の 32 は kernel output、それ以外は当たったタスクだけ NVARC を回す）
- 予想（外れてよい）: 27B × N=8 で oracle 3〜8 タスク。混入（public eval が Qwen3.8 の学習データに入っている可能性）で上振れしうる。false pass は oracle と同程度
- 回す順: ① preflight `pf_q27b_v1`（smoke4・N=2・1h 上限 ≒ 9 units）で install・DL・起動・保存・再開を確かめる ② `eval120_q27b_n8_v1`（N=8・上限 6h ≒ 54 units）③ Flash-Next は G4 のホスト RAM が ≥ 110 GiB のときだけ

## 実施前レビュー（Colab 版・`pre-run-reviewer`・2026-10-02）

- 判定「修正後に投入」。🔴 2 件はどちらも直した: ①vLLM が落ちる・5xx のとき、エラーだけのサンプルが N 本揃ったタスクを「完了」として保存し、再開でも飛ばす（CPU で再現済み）→ 通信エラーを含むタスクは保存しない・連続 8 本で run を止める ②途中のセルで例外が出ると `runtime.unassign()` に届かず units を食い続ける → 例外フック（`set_custom_exc`）と watchdog で解放
- 🟡 も反映: config の照合・STOP の消し忘れ・全タスク保存済みの判定を install の前に／起動待ちを deadline で打ち切る／STOP と deadline を 30 秒ごとに確認し、deadline + 10 分で走っている分を見捨てる／`env.<session>.json` に分け、タスクにセッションと GPU を記録／install 元を config に入れ、PyPI へ黙って切り替えない／40GB GPU を install 前に弾く／Drive 書き込みを backoff で再試行／窓を 40960 に（`981571dc` などが ~16.5k トークン）
- 🟢 も反映: 同じランタイムでの再実行で古い vLLM を pkill して port を確かめる／cuda-compat の逃げ道／自己テストは一時ディレクトリに生成。kagglehub が Colab で `/kaggle/input` に mount する経路は止めずに記録だけする（`model_source`）
- 未確認のまま: Colab の driver・vllm の sm_120 カーネル・モデルの Colab mount 対応と読み込み速度・wheelhouse の lock が uv で解けるか・実トークン長・Drive FUSE 上の rename と STOP の見え方 → preflight `pf_q27b_v1` で確かめる

## 実施前レビュー（`pre-run-reviewer`・2026-10-01）

- 判定「修正後に投入」（preflight はそのままで可）。🔴 2 件はどちらも直した: ①起動待ちが variant ごとに 3600 秒で安全弁を無視しうる → 残り時間で打ち切り ②窓 16384 の variant は max_tokens 16384 と両立せず全部 400 → variant を削除。テストに回帰チェックを足した
- 🟡 も反映: vLLM ログを `/kaggle/working/exp007_vllm_{arm}_{i}.log` に保存し concurrency / KV / load を正規表現で記録・go 判定に concurrency を追加／抽出元（content / reasoning）を区別／cgroup のメモリ上限でゲート／driver ゲート／`exp007_smoke.json` を段ごとに保存／サーバをプロセスグループで止めて GPU の解放を確認／preflight で env 名・flag・`thinking_token_budget`・auto-round・architecture の登録を vLLM 0.30.0 のソースで確認
- 🟢 も反映: `HF_HUB_OFFLINE`、サンドボックスに RLIMIT_AS 4 GiB、```` ```python3 ```` / 大文字の抽出。見送り: 量子化の明示 variant（preflight の結果を見てから決める）

## 実行（runs）

| run_id | 環境 | 何をしたか | 指標 | 成果物 |
|---|---|---|---|---|
| preflight v1（2026-10-01） | Kaggle CPU・internet off | wheelhouse の install | **ERROR**: 固定した image（`320043e1…`、exp004〜006 と同じ）の Python が **3.11.13** で wheelhouse（cp312）と合わない。さらに ensurepip が無く `venv` 作成で失敗。ホスト RAM 31 GiB（CPU 機）・`/kaggle/working` 20G | `runs/preflight_v1/arc-agi2-exp007-preflight.log` |
| preflight v2（2026-10-01） | 同上 | image を `57e612b4…`（ARC3 本番・ARC2 の L4 公開 kernel 2 本と同じ）に替え、`venv --without-pip` + image の pip に `--python` で install | **COMPLETE（233s）**。下の「preflight の結論」 | `runs/preflight_v2/exp007_preflight.json`・同 `.log` |
| colab `pf_q27b_v1`（2026-10-02） | Colab G4 | smoke4 × N=2・27B FP8・TP1 | **COMPLETE（0.28h ≒ 2.5 units）**。下の「Colab preflight の結論」 | `runs/colab/pf_q27b_v1/` |
| colab `eval120_q27b_n8_v1`（2026-10-02〜03） | Colab G4 | public eval 120 × N=8・27B FP8・TP1・32 並列 | **COMPLETE（5.21h ≒ 46 units・1 セッション）**。下の「Colab eval120 の結果」 | `runs/colab/eval120_q27b_n8_v1/` |
| colab `eval120_q27b_n4_t24k_v1`（2026-10-03） | Colab G4 | thinking 予算 A/B の arm B: N=4・THINK_BUDGET 24000・MAX_TOKENS 28672・窓 49152 | **COMPLETE（322.7 分・1 セッション・再開テストはしていない）**。下の「thinking 予算の A/B」 | `runs/colab/eval120_q27b_n4_t24k_v1/` |
| colab `eval120_q27b_n4_t24k_k4_v1`（2026-10-04〜） | Colab G4 | B と同じ設定で k=4..7（K_OFFSET 4）。B と足して N=8 × 24k・再開のテストを兼ねる（上の事前登録） | **COMPLETE**（2 セッション・≥ 5.8h ≒ ~52〜53 units・120/120）。下の「N=8 × 24k と B の hybrid」。**再開テスト: 成功**（10-04: 1 セッション目 25 タスク保存・68.2 分で強制切断 → 新しいランタイムで plan「25/120 は保存済み -> 残り 95」・切断時に生成中だったタスクはやり直し・保存済み 33 ファイルとも k=4..7・一時ファイル 0・GPU は 2 セッションとも RTX PRO 6000）。**欠け: 1 セッション目の `run.log.<session>` が Drive に無い**（ログは cleanup でだけコピーする作り → 強制切断で消える。進捗の行は `tasks/` と `progress.json` で代わりが利く。直すのは notebook を閉じた後） | `runs/colab/eval120_q27b_n4_t24k_k4_v1/`・`merge_analysis.json` |
| kaggle `nvarc-crosscheck` v1（2026-10-03） | Kaggle L4×4 | NVARC 本家設定で照合 22 タスク × 2 周（安全弁 3h・キュー待ち ~2h 超） | **COMPLETE**（pass 1: 52.6 分・pass 2: 45.6 分・22/22 タスクとも出力あり・打ち切りなし）。下の「NVARC との照合」 | `runs/crosscheck_v1/`（`nvarc_crosscheck.json`・`crosscheck_analysis.json`・kernel log・`pass{1,2}/`） |
| colab `rep32_q27b_n4_t24k_kvfp8_k8_v1`（2026-10-05〜） | Colab G4 | 対照 rep32_q27b_n4_t24k_k8_v1 と `--kv-cache-dtype fp8` だけが違う（notebook v8・PRESET "rep32_kvfp8"）（上の事前登録） | **COMPLETE**（生成 70.6 分・32/32・backend FLASHINFER）。下の「27B の KV を FP8 にした結果」 | `runs/colab/rep32_q27b_n4_t24k_kvfp8_k8_v1/` |
| colab `rep32_q27b_n4_t24k_kvfp8_k12_v1`（2026-10-05〜） | Colab G4 | FP8 KV の seed 追加（k=12..15・notebook v9・PRESET "rep32_kvfp8_k12"）（上の事前登録） | **COMPLETE**（生成 72.6 分・32/32・backend FLASHINFER）。下の「FP8 KV の 8 本 対 BF16 の 8 本」 | `runs/colab/rep32_q27b_n4_t24k_kvfp8_k12_v1/` |
| colab `rep32_q27b_n4_t24k_k12_v1`（2026-10-05） | Colab G4 | 対照と同じ設定（24k × 4・stdlib）を k=12..15 で。対照を 8 本の pool にして 48k・直し・numpy を読み直す | **COMPLETE**（1.63h・~14.5 units・32/32）。下の「対照の seed 追加と 3 比較の読み直し」 | `runs/colab/rep32_q27b_n4_t24k_k12_v1/`・`runs/colab/rep32_pool_ctrl_k8_15/pool_analysis.json` |
| colab `rep32_q27b_n2_t24k_refine2_k8_v1`（2026-10-04〜） | Colab G4 | 対照の k=8,9 の 1 ターン目に train の差分を返して最大 2 回直させる（上の事前登録） | **COMPLETE**（0.89h・7.9 units）。下の「ハーネスの核の結果」 | `runs/colab/rep32_q27b_n2_t24k_refine2_k8_v1/` |
| colab `rep32_q27b_n4_t24k_np_k8_v1`（2026-10-04〜） | Colab G4 | 代表 32 タスクで numpy を許すプロンプト（対照は rep32_q27b_n4_t24k_k8_v1）（上の事前登録） | **COMPLETE**（1.48h・~13 units）。下の「numpy 解禁の結果」（差なし → stdlib のまま） | `runs/colab/rep32_q27b_n4_t24k_np_k8_v1/` |
| colab `rep32_q27b_n2_t48k_k8_v1` / `rep32_q27b_n4_t24k_k8_v1`（2026-10-04〜） | Colab G4 | 代表 32 タスクで thinking 48k × N=2（処理）対 24k × N=4（対照）（上の事前登録） | **COMPLETE**（処理 1.61h・対照 1.64h・計 ~29 units）。下の「thinking 48k × N=2 対 24k × N=4 の結果」 | `runs/colab/rep32_*` |
| kaggle `speed-eval` v1（2026-10-04） | Kaggle L4×4 | eval の 16 タスク × 1 本を同時に、t24k → t12k（上の事前登録） | **COMPLETE**（0.92h・エラー 0・preempt 0）。下の「L4×4 の 27B 速度」 | `runs/speed_eval_v1/`（`exp007_speed.json`・`vllm_0.log`） |
| kaggle `nvarc-crosscheck-b` v1（2026-10-04 push） | Kaggle L4×4 | B だけが train 全一致を得た 12 タスクを、v1 と同じリグ・NVARC 本家設定で 2 周（安全弁 2h） | **COMPLETE**（pass 1 49.1 分・pass 2 40.5 分・12/12 出力あり。**221dfab4 は両周で打ち切り**（v1 は 0）・周の予算が v1 より短い） | `runs/crosscheck_b/` |
| kaggle `smoke` v1（2026-10-03 push） | Kaggle L4×4 | 事前登録どおりの smoke に 2 点を足した（結果を見る前）: ①**27B を先に**起動（Flash-Next の起動が固まっても 27B の速度を取るため）②27B の後に**同時 16 本の速度測定**（4 タスク × 4 本・`--max-num-seqs` 8→16。12h の時間配分の見積もり用）。go の線は不変 | **キャンセル**（キュー 2h 超・提出の commit に入れ替え・ideas の見送り） | `hiranorm/arc-agi2-exp007-smoke` の output（`exp007_smoke.json`） |
| kaggle `submit-q27b` v1（2026-10-03 push） | Kaggle L4×4 | 提出用: 27B のプログラム合成だけ（NVARC なし）・thinking 24k・周単位・10.9h で打ち切り。commit は 16 タスク × 1 本を同時に（L4×4 の速度測定を兼ねる） | **キャンセル**（キュー中・レビューの 🟡 を直した v2 に入れ替え） | `hiranorm/arc-agi2-exp007-submit-q27b` の output（`exp007_submit_log.json`）・LB は台帳 |
| kaggle `submit-q27b` v2（2026-10-03 push） | Kaggle L4×4 | v1 + 実施前レビューの 🟡 修正（サーバ再起動・起動待ち・GPU 解放・速度の記録）。**Submit はこの版** | **COMPLETE（commit 0.54h・16/16 エラー 0・sum tok/s 276.7）**。下の「提出 commit の結果」 | `runs/submit_v2/`・LB は台帳（submission 56802670・**public 6.11**） |

## 結果

### preflight の結論（v2・2026-10-01）

- **install**: image の Python は 3.12.13。wheelhouse（`requirements.lock`）が internet off で 199 秒で入る。vllm 0.30.0 / torch 2.13.0+cu130 / CUDA 13.0
- **L4（sm_89）のカーネル**: vllm の `_C_stable_libtorch.abi3.so` に sm_89 の ELF が 57 個ある。torch は sm_75/80/86/90/100/120（sm_86 の SASS は sm_89 で動く）
- **重み**: Flash-Next は `Qwen4ExpForConditionalGeneration`（vllm に登録済み）・auto-round 4bit・group_size 128・sym・168.79 GiB（PLE 95.37 GiB）。27B は `Qwen3_5ForConditionalGeneration`（登録済み）・FP8 e4m3 block 128・28.77 GiB
- **smoke で使う機能**: `VLLM_PLE_CPU_OFFLOAD`（既定で 1）・`VLLM_USE_FLASHINFER_SAMPLER`・chat request の `thinking_token_budget`・auto-round・qwen3 reasoning parser はソースに実在。flag（`--enable-expert-parallel` / `--compilation-config`（`mode`・`cudagraph_mode=FULL_DECODE_ONLY`）/ `--reasoning-parser` / `--limit-mm-per-prompt` / `--enforce-eager` ほか）は preflight 内の `--help` 検査では false と出たが、これは GPU の無い機で help が取れなかったため。wheel をローカルに落として `vllm/engine/arg_utils.py` で全部の定義を確かめた（生成器も grep 方式に直した）
- 実害のない警告: Kaggle の sitecustomize が `wrapt` を import しようとして venv で失敗する（`Error in sitecustomize`）
- サンドボックス（synth.py）は Kaggle の python で動く。eval の solutions も competition 入力にある
- **未確認のまま土曜へ**: L4×4 機のホスト RAM・cgroup・driver（CPU 機は RAM 31 GiB・cgroup 30 GiB・ディスク `/kaggle/working` 20G で参考にならない）、PLE の TP4 での共有/複製、実速度

### Colab preflight の結論（`pf_q27b_v1`・2026-10-02）

- **機構は全部通った**: wheelhouse の install 57 秒（vllm 0.30.0 / torch 2.13 cu130・torch に sm_120 あり）・重みは kagglehub の通常 DL（Colab mount ではない）で 28.8 GiB / 308 秒・vLLM 起動 170 秒（variant 0）・KV 792k トークン（40,960 の窓で 19.3 本）・タスクごとの保存・summary・cleanup。G4 は driver 580.82・ホスト RAM 176.9 GiB（Flash-Next の PLE を置ける）・`/content` の空き 193 GiB（Flash-Next 169 GiB の DL がアーカイブ経由だと足りない可能性）
- 正答: 4 タスク × 2 本で train 全一致 0・oracle 0（n=8 なので読まない）。抽出は 8/8 とも content から
- **thinking は 8/8 とも予算 12,000 で打ち切られた**（`reasoning_tokens` = 11,999）。応答は平均 14.0k トークン・1 本 ~6 分（単発 ~36 tok/s・8 本同時で合計 ~250〜290 tok/s）。c7f57c3e の 2 本は max_tokens 16,384 に達した（content が ~4.4k）が、コードは取れて実行できた
- ~~**惜しいプログラムが多い**~~ → **撤回（即時監査）**: セル誤り数は入力をそのまま返す identity と同程度で（247ef758 は identity 27/216・33/150・18/140、7b80bb43 は identity 13/480・18/672 で k=1 より少ない）、「規則にほぼ届いた」と「何もしない」を区別できない計器だった。元の記述（手元で train に適用して数えた・事前登録外）: 247ef758 k=1 は train 3 ペアで 2/216・36/150・5/140 セルの誤り、c7f57c3e k=1 は 9/324・12/324、7b80bb43 k=1 は 26/480・19/672。reasoning の末尾は規則の検証の途中で切れている（247ef758 は規則の主要部を言い当てた後の細部で切れた）
- 含意（解釈・即時監査で格下げ）: 「予算を使い切って切られる」は ①thinking 予算を増やす余地を示す。②差分を返して直させる案の根拠に「数セル違い」は使えない（上の撤回）。どちらも**同じ生成トークン数の対照**が要る

### Colab eval120 の結果（`eval120_q27b_n8_v1`・2026-10-03）

一次データ: `runs/colab/eval120_q27b_n8_v1/summary.json`（`per_task` にタスク別）・`tasks/*.json`・`raw/*.json.gz`。

| 指標（事前登録の定義・`runner.summarize`） | 値 |
|---|---|
| oracle（train 全一致かつ test 全正解のサンプルが 1 本でもあるタスク・**タスク二値**） | **12 / 120**（10.0%） |
| oracle（exp004 と同じ **test input ごとの分数**・train 全一致に絞る） | 12.67（1ae2feb7 が 3 test 中 2） |
| top-2（train 全一致の予測の多数決で 2 attempts・test input ごとの分数） | **12.67**（10.6%）。分数定義の oracle と等しい（選抜の取りこぼし 0） |
| 層化 32（exp004 の物差し・分数定義） | oracle 1.67・top-2 1.67（45a5af55 と 1ae2feb7 の 2/3） |
| oracle@k（不偏推定・タスク二値・k = 1..8） | 5.25, 7.21, 8.52, 9.57, 10.43, 11.11, 11.62, 12.0（k の順に並べた 1 本の曲線は 6, 8, 9, 10, 10, 11, 12, 12 で、並び順の偶然を含む） |
| train 全一致のプログラムがあるタスク | 22 |
| false pass（train 全一致だが test を外すプログラムがあるタスク） | 11（うち 1 タスク db695cfb は当たりのプログラムもある） |
| 抽出率（content から） | 0.964 |
| finish=length の率 | 0.222（213 / 960 本） |
| **thinking が予算 12,000 で打ち切られた率** | **0.963（924 / 960 本）**。打ち切られなかった 36 本は易しいタスクに偏る（31 本が train 全一致）。当たり 12 タスクのうち 7 は打ち切られたサンプルだけで当てた |
| train 全一致のプログラムのうち test 全正解 | 42 / 73 本（58%）。train 全一致があるのは 22 タスクで、うち 10 タスクは誤答の全一致プログラムしか無い |
| 生成トークン / 本 | 13,889 |
| 速度（G4・32 並列・L4×4 には使わない） | 合計 ~756 tok/s |

- 当たった 12 タスク: 1818057f・2ba387bc・38007db0・45a5af55・58490d8a・58f5dbd5・7ed72f31・8f215267・a395ee82・aa4ec2a5・bf45cf4b・db695cfb。**exp004 の層化 32 に入っているのは 45a5af55 だけ**（残り 11 は NVARC 側の結果が手元に無い）
- **12/120 は「thinking を 12k で強制的に切った 27B」の値**（96% が打ち切り）で、27B の上限ではない
- 事前の予想（oracle 3〜8）より点推定では多いが、12/120 の 95% CI は ~7〜20 で予想の上端を含む。混入（public eval が Qwen3.8 の学習データに入っている可能性）は切り分けていない。**public eval の値を hidden への転移の根拠にしない**（guardrails: base 4B の合成は public eval 1/5 → LB 0）
- サンプル数の伸び: 不偏 oracle@k の増分は単調に減り、k=7→8 で +0.38。N=8 より先は外挿できない（N=16 の run でしか分からない）
- **go/no-go の定義を固定（2026-10-03・照合の結果を見る前）**: 単位は test input ごとの分数（exp004 と同じ）。①gross =「NVARC の top-2（`score_kgmon`）が外した test input のうち、プログラムの top-2（train 全一致の多数決）が当てた分数の合計」②net = hybrid（attempt 1 = プログラムの多数決 1 位、attempt 2 = NVARC の top-1。プログラムが無ければ NVARC の top-2）の得点 − NVARC 単体の得点。NVARC は 2 周の平均で数える。**go は gross ≥ 5 かつ net > 0**（≥ 5 は ideas で固定済みの線。net は false pass の押し出しを差し引くため追加）
- **go/no-go は未判定**: 「NVARC が外して当てた数 ≥ 5」の NVARC 側を、当たり 12 + false pass 11（計 22 タスク）について Kaggle で 2 周取る（`build_nvarc_crosscheck.py` → `hiranorm/arc-agi2-exp007-nvarc-crosscheck`・L4×4・安全弁 3h ≒ クォータ 6h）。false pass を入れるのは、プログラムの誤答が NVARC の正解を attempt から押し出す経路を同じ表で数えるため

### thinking 予算の A/B（2026-10-03）

一次データ: `runs/colab/eval120_q27b_n8_v1/`（A）・`runs/colab/eval120_q27b_n4_t24k_v1/`（B）の `tasks/*.json`。集計は test input 分数（`runner.top2_attempts`）で、事前登録どおり。

| | A: N=8 × thinking 12k | B: N=4 × thinking 24k |
|---|---|---|
| 生成トークン（合計） | 13.33M | 12.07M（A の 0.91 倍） |
| **top-2（分数）** | 12.67 | **21.67** |
| oracle（分数 / タスク二値） | 12.67 / 12 | 21.67 / 20 |
| train 全一致のサンプル | 73 / 960 本 | 71 / 480 本 |
| false pass のタスク | 11 | 17 |
| thinking が予算で打ち切られた率 | 0.963 | 0.867（416 / 480） |
| finish=length | 213 / 960 | 97 / 480 |

- **判定（事前登録 ①・同じトークン数）: プログラム単体の top-2 で B − A = +9.0 タスク ≥ +2 → 深さを採る**（タスク bootstrap の 95% CI 3.0〜15.5・不一致タスク 11 対 1・符号検定 p ≈ 0.006）。**範囲の限定（即時監査）**: hybrid が実際に使うプログラムの 1 位で見ると A 12.67 → B 18.67、差 **+6.0（CI 1.0〜11.5）**。N=4 では誤答の train 全一致プログラムと同票になりやすく、B の当たりのうち 3 タスク（31f7f899・db0c5428・b0039139）は attempt 2 にしか乗らない（深さの効果と、本数を減らしたことによる多数決の劣化が交絡）
- トークンは B が 0.91 倍だが、**wall は B が 1.10 倍**（G4 で 293.9 分 → 322.7 分・tok/s 756 → 623）。「少ない費用で勝つ」とは読まない（費用の実体は 12h の時間）
- 同じ本数（事前登録 ②）: B（4 本）21.67 対 A の不偏 oracle@4（分数）10.24 → 1 本を深くした効果は ~+11
- 当たったタスク: A 13 → B 23。B だけ: 0934a4d8・16de56c4・247ef758・31f7f899・5961cc34・6e453dd6・8b9c3697・9aaea919・b0039139・c4d067a0・db0c5428（11）。A だけ: 8f215267（1）
- 予想（ユーザー「ARC3 と同じく深さ」・私「B ≥ A、2 タスクに届くかは五分」）より大きい
- 24k でも 87% が打ち切られている。**言えるのは「12k → 24k は効いた。24k 超は未測定」まで**（打ち切り率は中間量で伸びしろを示さない。反証・確認には 48k × N=2 の 1 点が要る）
- false pass は 11 → 17 タスク。ただし train 全一致のうち test 全正解の割合は A 58%・B 55% でほぼ同じで、増えたのは train 全一致を持つタスクが 22 → 31 に増えたため。プログラムの 1 位が外れる train 全一致タスクは 10 → 14
- B だけが当てた 11 タスクのうち 9 は 4 本中 1 本の当たり（B は 1 run なので大きさは揺れうる。符号は揺れにくい）
- 解釈の注意: public eval の値（混入・hidden への転移は未確認）。B は 1 run。L4×4 での時間の費用（1 本 ~26k トークン）は smoke の速度測定待ち
- **既存の照合 22 タスクだけで B の hybrid を数えると gross 3.67・net +3.42 で、A（+3.92）を下回る**（8f215267 を失い、31f7f899・b0039139 は attempt 2 にしか乗らない）。B の hybrid 上の利得は追加照合の 12 タスクにかかっている
- **gross の定義を訂正（2026-10-03・即時監査）**: hybrid が使うのはプログラムの 1 位だけなので、gross も「NVARC が外し、プログラムの 1 位が当てた分」で数える（当初はプログラムの top-2 で、使えない attempt 2 の当たりを数える穴があった）。arm A は top-1 = top-2 なので値は不変（gross 4.67・net +3.92）
- **B の hybrid の判定線（追加照合の前に固定・2026-10-03）**: 照合 v1 + b（34 タスク）で数えた B の net と、A の net（+3.92）を比べる。**hybrid に B（24k）を採るのは net_B − net_A ≥ +2** のとき。差が ±2 未満なら hybrid では差なしとして、L4×4 の時間の費用が安い側を採る。hybrid 全体の go は net > 0 に加え、smoke の速度で見積もる時間の費用で決める
- **NVARC との照合は未完了**: B で train 全一致を得たタスクのうち 12（0934a4d8・16de56c4・221dfab4・247ef758・4c3d4a41・5961cc34・6e453dd6・8b9c3697・9aaea919・c4d067a0・db0c5428・dbff022c）は照合の 22 に入っていない → 同じリグで追加照合してから B の gross / net を数える（事前に書き直した gate どおり）

### N=8 × 24k と B の hybrid（`eval120_q27b_n4_t24k_k4_v1` + `crosscheck_b`・2026-10-04）

一次データ: `runs/colab/eval120_q27b_n4_t24k_k4_v1/`（B2・`merge_analysis.json`）・`runs/colab/eval120_q27b_n8_t24k_merged/tasks/`（B + B2 を k 順に連結）・`runs/crosscheck_b/`（`nvarc_crosscheck.json`・`crosscheck_analysis_{A,B,B2,BB2}.json`・kernel log）。集計は `analyze_merge.py`・`analyze_crosscheck.py`（照合は v1 22 + b 12 = 34 タスク・NVARC 2 周の平均）。単位は test input 分数（/120）。

**プログラム単体**（事前登録の判定）

| | A: N=8 × 12k | B: N=4 × 24k（k=0..3） | B2: N=4 × 24k（k=4..7） | **B+B2: N=8 × 24k** |
|---|---|---|---|---|
| top-2 | 12.67 | 21.67 | 17.67 | **23.67** |
| top-1 | 12.67 | 18.67 | 16.83 | **20.17** |
| oracle | 12.67 | 21.67 | 17.67 | 24.17 |
| train 全一致のサンプル / false pass のタスク | 73 / 11 | 71 / 17 | 64 / 16 | 135 / 22 |
| 生成トークン | 13.33M | 12.07M | 12.08M | 24.15M |

- ① **N の効果（24k）**: top-1 20.17 − （18.67 と 16.83 の平均 17.75）= **+2.42**。点推定は線 +2 の直上で、test input 1 個分にも満たない差（タスク bootstrap の 95% CI 0.0〜+5.17・同票の割り方で +2.73〜+3.42 に動く）→ **「プログラム単体の top-1 で N=4→8 は効く向き・大きさは線の上で読めない」**。12k での同じ量は +3.7。top-2 では +4.0。事前登録に書いた含意「L4×4 の 12h は周を回すほど上がる」は運用点（1.2〜1.8 本）の外への外挿で、この結果からは言わない
- ② **seed の揺れ**: B2 − B = **−4.0**（A を割った 2 組の差 3.0 より大きい）。B2 − A = +5.0 ≥ +2 → 「深さが効く」は seed の揺れを越えて残る。ただし **B の +9.0 は揺れの上側**で、N=4 × 24k の 2 本の平均（top-2 19.67）で見ると A に +7.0
- ③ **同じ本数での深さ**: N=8 × 24k の top-1 − A = **+7.5 ≥ +2 → 多数決の交絡を外しても深さは効く**（top-2 では +11.0・CI 3.0〜13.0）。ただしトークンは 24.15M 対 13.33M（1.81 倍）で、計算量をそろえた比較ではない
- 予想との比較: B2 の top-2 17.67 は予想 18〜23 の下にわずかに外れた。N=8 × 24k の top-1 20.17 は予想 21〜23 の下、top-2 23.67 は予想 23〜26 の内側。③ +7.5 は予想「+8 以上」をわずかに下回った（どれも下振れの向き）
- oracle 24.17 > top-2 23.67: 多数決が正解を 2 位の外に押し出したのが 0.5（test input 1 つ分）

**hybrid（NVARC と照合・34 タスク・2 周平均）**

| | NVARC 単体 | hybrid | gross | **net** | hybrid で NVARC より悪くなったタスク |
|---|---|---|---|---|---|
| A（N=8 × 12k） | 15.92 | 19.83 | 4.67 | +3.92 | eee78d87・78332cb0 |
| B（N=4 × 24k） | 15.92 | 22.83 | 7.67 | **+6.92** | 78332cb0・4c3d4a41 |
| B2（N=4 × 24k・別 seed） | 15.92 | 21.50 | 5.83 | +5.58 | 78332cb0 |
| B+B2（N=8 × 24k） | 15.92 | 23.33 | 8.17 | +7.42 | 78332cb0・4c3d4a41 |

- **B の hybrid の判定（事前登録の線 net_B − net_A ≥ +2）: +3.0 で点推定は線を越えた。ただし分解能の内側**（差が出たのは 34 タスク中 8 タスク・6 対 2・bootstrap CI −1.0〜+7.5）。**反復の B2 では +1.67 で線の下**（「差なし」の領域）、B と B2 の平均では +2.33、24k の 8 本から 4 本を選ぶ 70 通りの平均で +2.68。→ 判定は「**事前登録の点推定では通過・seed の反復では線を割る（SOFT）**」
- hybrid 全体の go: **未決（時間の費用待ち）**。事前登録（上の「B の hybrid の判定線」）は go を「net > 0 に加え、速度で見積もる時間の費用」で決めると固定しており、arm B の gross ≥ 5 は即時監査で参考扱いにした（多重比較）。gross 7.67 は参考値。net +6.92 タスク ≒ +5.8pt は N=4・NVARC は 34 タスクを時間の圧力なしで回した値
- **運用点に近い本数での net（部分集合から・即時監査が計算）**: 24k は 1 / 2 / 4 本で 3.30 / 4.78 / 6.60、12k は 1 / 2 / 4 本で 1.19 / 1.75 / 2.55（B2 を含む組は照合外の 3 タスクがあるので上限側）。**同じトークン数の運用点付近（24k × 1 対 12k × 2）での深さの利得は ~+1.5 で線 +2 の下**。L4×4 で回せるのは 1 タスク 1〜2 本なので、hybrid の 12h 配分はこの列で見積もる
- N=8 × 24k の hybrid は B に +0.5、N=4 の 2 本の平均に +1.17 → **hybrid では N=4 → 8 の差は 2 タスク未満で読まない**（プログラム単体の top-1 で +2.42 でも、増えた当たりの一部は NVARC も当てている）
- **照合の穴**: B2 で新しく train 全一致が出た 4 タスク（97d7923e・b5ca7ac4・b99e7126・edb79dae）は照合の 34 に入っていない。4 つともプログラムの 1 位は外れ（false pass）。b99e7126 は唯一の全一致サンプルが test の実行で TypeError になり予測が無いので hybrid は NVARC のまま → 押し出しうるのは 3 タスク → **B2・B+B2 の net は上限側**（最大で 3 タスク分下がりうる・未測定）。B と A は照合で全部覆われている
- **照合の条件の差**: crosscheck-b は v1 より周の予算が短く（end in 56 / 60 分 対 v1 87 / 117 分）、**221dfab4 が両周で打ち切られた**（v1 は打ち切り 0）。今の net には影響しない（プログラムの 1 位も NVARC の top-2 も外れ）が、NVARC が完走して attempt 2 で当てていれば B 側に押し出しが出た可能性があり、24k 側に有利な偏りが最大 ~1.0 ありうる
- 費用: B2 は 2 セッションで ≥ 5.8h（1 セッション目 ≥ 1.30h・2 セッション目 4.49h ≒ 40 units）≒ **~52〜53 units**。crosscheck-b は pass 1 49.1 分・pass 2 40.5 分（12/12 タスクとも出力あり）
- 範囲: すべて public eval（混入・hidden への転移は未確認・提出 56802670 の LB 待ち）。L4×4 で 12h に回せるのは 240 タスク × 1.2〜1.8 本（N=4 にも届かない）なので、ここでの N=4・N=8 は Kaggle の運用点より多い。**hybrid に入れるときの本数は、NVARC と 12h を分け合う時間の配分で決まる**（NVARC 単体で ~104%）

### NVARC との照合（`crosscheck_v1`・2026-10-03）と go/no-go

一次データ: `runs/crosscheck_v1/nvarc_crosscheck.json`（NVARC の test input ごとの oracle と top-2 予測・2 周）→ `python3 experiments/exp007/analyze_crosscheck.py runs/crosscheck_v1/nvarc_crosscheck.json` → `crosscheck_analysis.json`。定義は上の「go/no-go の定義を固定」（test input 分数・NVARC top-2 = `score_kgmon`・2 周の平均）。

| | pass 1 | pass 2 | 平均 |
|---|---|---|---|
| NVARC 単体（22 タスク） | 11.17 | 10.67 | 10.92 |
| hybrid（[プログラム 1 位, NVARC 1 位]） | 15.33 | 14.33 | 14.83 |
| **gross**（NVARC が外し、プログラムが当てた） | 4.67 | 4.67 | **4.67** |
| **net**（hybrid − NVARC） | +4.17 | +3.67 | **+3.92** |

- **判定: 点推定が線の下（gross 4.67 < 5）＝ 事前登録の基準では NO-GO。ただし差 0.33 は test input 1 個ぶんで、分解能（2 タスク）の内側**。タスク二値で数えても 4 で線の下。net > 0 の条件は満たす（プログラム側をタスク内 bootstrap しても net の 5〜95% は +1.9〜+4.4・P(net ≤ 0) = 0.002。bootstrap は新しい当たりを作れないので下に偏る）。プログラム側は 1 run（N=8・seed 固定）で、gross を支える当たりは 8 本中 1〜2 本に乗っている（a395ee82 は 1 本、8f215267・58490d8a は 2 本、db695cfb は正答 2 票対誤答 1+1 票）。閾値 5 には効果量のモデルが無かった
- プログラムだけが当てたのは 8f215267・a395ee82・58490d8a・db695cfb（各 1.0）と 1ae2feb7（NVARC 0.33 → 1.0）。両周で同じ。当たり 12 タスクのうち 8 タスク（aa4ec2a5・2ba387bc・58f5dbd5・45a5af55・7ed72f31・38007db0・1818057f・bf45cf4b）は NVARC も両周で解く（12 = プログラムだけの 4 + 重なり 8。1ae2feb7 は二値の 12 に入らない）
- **gross の帰属**: 平均 1.5 / 4.67 は NVARC が正解を生成していたのに選抜で落とした分（8f215267 は両周で NVARC の oracle = 1・top-2 = 0、58490d8a は pass 2 で同じ）。新しい候補を足した寄与は ~3.17。この 22 タスクでは NVARC の oracle − top-2 が 2.0（pass 1）・3.33（pass 2）タスクあり、guardrails の「選抜の伸びしろ 0.5 タスク」（exp004・層化 32）と緊張する。ただし 22 タスクはプログラムが通る＝易しい側に偏った集合で直接は比べられない
- 押し出し（false pass が NVARC の正解を潰す）: 78332cb0（pass 1 で −0.5）・eee78d87（pass 2 で −1.0）。合計 −1.5 / 2 周
- 事後（事前登録外）: 配線を [NVARC 1 位, プログラム 1 位] にしても net は +4.17 / +3.67 で同じ
- 解釈（SOFT）: **「27B・thinking 12k・N=8 の合成を足すと、public eval 120 で NVARC に +3.9 タスク（≒ +3.3pt）」**。この値は ①public eval（Qwen3.8 にも NVARC の SFT checkpoint にも混入は未切り分け・hidden への転移は未確認）②L4×4 の 12h に 27B を載せる時間の費用 ③NVARC は 22 タスクだけを時間の圧力なしで回した値（打ち切り 0・本番は 240 タスクで充足率 ~104%）④プログラム側は 1 run、を含まない。net +3.27pt は現在地と金線の差（3.33pt）とほぼ同じ大きさで、**この軸の優先度は下げない**（心構え 1）。NO-GO は「この設定では線に届かない」であって、軸を閉じる根拠ではない（net は正・両周で同符号）。次の判断は「費用込みの net」で行う（L4×4 の時間配分の実測が要る）。**arm B の gate を結果を見る前に書き直す（2026-10-03）**: arm B 単独（A∪B は数えない・トークンが 2 倍になるため）。arm B で新しく train 全一致のプログラムを得たタスクは、同じリグで NVARC を追加照合してから gross / net を数える。A と B の良い方を固定の線と比べる多重比較を避けるため、arm B の主の読みは事前登録どおり「A との差（≥ 2 タスク）」で、gross ≥ 5 は参考に留める

### 実施前レビュー（提出リグ・`pre-run-reviewer`・2026-10-03）

- 判定「投入可」（🔴 なし）。v1 は待ち順を取るためレビュー前に push した。🟡 は Submit する版（v2）で直した: ①rerun の途中で vLLM が死ぬと残り時間を使わずに終わり、LB の低さが「転移しない」と交絡する → 通信エラーが 8 本続いたらサーバを再起動し、失敗したジョブを投げ直す ②起動待ちを variant ごとに deadline で打ち切る ③variant を切り替える前に GPU の解放を待つ ④commit の速度は 1 バッチの平均で低く出る → 各リクエストの tok/s の和と、vLLM ログの KV・同時数・throughput・preemption を `exp007_submit_log.json` に残す
- 🟢 も反映: 上位が 30 超なら 3 位以下で埋める・`max_tokens` を窓 − 推定プロンプトで頭打ち・打ち切り理由の記録・`no_proxy`。ジョブ内の例外（バグ）は投げ直さない（自己テストで無限に投げ直す経路を見つけた）
- 未確認のまま（commit で初めて分かる）: L4×4 での 27B の起動（driver・FP8 / FLA の sm_89 経路・NCCL）・49k 窓での同時数・11h の安定性

### 提出による検算（27B 単体・2026-10-03・事前登録）

- **問い**: public eval の当たり（arm B: top-2 21.67/120）は hidden に転移するか。Qwen3.8 に public eval が混入していれば、hidden では大きく落ちる
- **設定**: `build_submit.py` → `hiranorm/arc-agi2-exp007-submit-q27b`。arm B と同じプロンプト・抽出・検証・多数決・thinking 24k。本数は時間に任せる（周単位・240 タスク・10.9h）。NVARC は使わない。fallback は test input をそのまま返す（~0 点）
- **読み方（結果を見る前に固定）**: 本数は N=4 より少なくなりうる（L4×4 の速度次第。commit の速度測定から何周回るかを先に見積もって併記する）。public 120 の LB が **≥ 10 なら「転移する」**、**≤ 3 なら「混入か難度差で転移しない」**、間は「部分的に転移」。単発 LB の分解能は ±4.5pt なので、間の値で細かい大きさは読まない
- **予想**: 周回数が 2〜3 なら public eval 換算で ~15、hidden での割引を入れて 8〜14
- 提出は台帳（`sync_submissions_csv.py`）に `kernel=arc-agi2-exp007-submit-q27b` で書く

### 提出 commit の結果（submit v2・L4×4 の 27B 速度・2026-10-04）

一次データ: `runs/submit_v2/`（`exp007_submit_log.json`・`vllm_0.log`・kernel log・`submission.json`）。commit が回すのは公開の test（= training のコピー）なので、**当たり（train 全一致 14/16）は精度の指標にならない**。読むのは起動・エラー・速度だけ。

- 起動: install 176s・vLLM（variant 0 = cudagraph あり）300s で起動。サーバ再起動 0・エラー 0/16・preemption 0。`Error in sitecustomize: wrapt` は image 側の警告で、vLLM の import と起動には影響なし
- KV: 722,320 トークン・窓 49,152 での最大同時数 14.70。preempt 0 は commit の負荷（KV 使用率の最大 21.7%）での事実で、eval 相当の rerun の根拠にはならない
- 速度（16 本同時・24k・ただし 16 本が走ったのは最初の ~2.5 分だけ）: 各リクエストの tok/s の和 **276.7**・vLLM の生成スループット最大 296・中央値 144（後半は走っている本数が減る）。wall 全体の tok/s 153.4（24.3 分で 16 本・223k トークン）
- **12h での見積もり（即時監査で格下げ・2026-10-04）**: 生成に使える ~10.75h。commit の 280 tok/s は **16 本が走った最初の ~2.5 分・1 本あたりのコンテキスト ~5〜7k** でしか測れていない（commit のタスクは training のコピーで平均 14.0k トークン・24k に届いたのは 4/16。arm B は平均 25.2k・87% が届く）。同じ log の 128 区間に「step 時間 = c0 + c1·本数 + c2·総コンテキスト」を当てはめると、16 本 × 18k（eval 相当のデコード中の平均）で **~214 tok/s**（測った範囲の外への外挿）。prefill（~2.4M プロンプトトークン・~0.45h）も引くと **~7.5〜10.8M トークン ≒ 240 タスク × 1.2〜1.8 本・中央 ~1.4 本**。下がる理由はコンテキスト長・prefill・deadline 後の末尾（grace 15 分で打ち切り）で、周の境の待ちは無い（`run_generation` は空いた枠にすぐ次を投げる。当初「各周の終わりの待ち」と書いたのは誤り）
- **完全に転移したときの期待値（LB を見る前に計算）**: arm B を軽い順に予算で打ち切る模擬で、1.8 本 14.28・1.4 本 12.49・1.2 本 11.42 タスク / 120 → public LB 換算 **~9.5〜11.9pt**。単発の分解能 ±4.5pt
- **読み方の改訂（LB を見る前・2026-10-04）**: 元の線（≥ 10 転移・≤ 3 転移しない・間は部分転移）は、完全転移の期待値が ≥ 10 の線の上下にまたがるので「間 = 部分転移」が成り立たない（本数の少なさと部分転移を区別できず、hidden の rerun はログが出ないので事後に本数で補正もできない）。改訂: **LB ≥ 6 → 転移と矛盾しない**（完全転移の期待値 − 分解能）・**≤ 3 → 転移しない（混入か難度差）か、rerun の経路が壊れた**（下の未確認）・**3〜6 → 判定不能**。部分転移の大きさは単発 LB では読まない
- 判定: **Submit してよい**（範囲: 起動・エラー・submission の形の点で、落ちて 0 点になる危険が低い）。rerun の経路（2 周目以降・deadline と grace の打ち切り・restart）は CPU の模擬サーバのテスト（2 周・deadline 後に投げない・5xx で再起動・再起動できなければ止まる）だけで、実機では一度も動いていない。11h の安定性も未確認。submission.json は 240 タスク・test input 数が一致・各 `attempt_1/2`（fallback で全タスク埋まっている）
- 速度の物差しを本番の負荷に合わせる追試（eval の 16 タスク × 1 本を commit で ~1h・L4×4 クォータ ~2.6h）は ideas へ。hybrid の 12h 配分にも要る

### thinking 48k × N=2 対 24k × N=4 の結果（代表 32 タスク・2026-10-04）

一次データ: `runs/colab/rep32_q27b_n2_t48k_k8_v1/`（処理）・`runs/colab/rep32_q27b_n4_t24k_k8_v1/`（対照）。集計は `analyze_rep.py` → `runs/colab/rep32_q27b_n2_t48k_k8_v1/rep_analysis.json`（共通 32 タスク・タスク bootstrap 10,000 回）。単位は test input 分数（/32 タスク）。

| | 処理: 48k × 2 | 対照: 24k × 4 | 対照の先頭 2 本（24k × 2） |
|---|---|---|---|
| top-2 | 9.67 | **12.67** | 9.00 |
| top-1 | 8.83 | **11.17** | 9.00 |
| 生成トークン | 2.36M | 3.15M | 1.58M |
| 1 本の平均 wall（G4） | 2250s | 1202s | |
| 実時間 / units | 1.61h / 14.3 | 1.64h / 14.6 | |
| oracle（分数） | 9.67 | 12.67 | 9.00 |
| train 全一致のサンプル（正解 / 誤答） | 21（12 / 9） | 31（22 / 9） | 13（10 / 3） |
| false pass のタスク | 7 | 6 | 3 |
| thinking が予算で打ち切られた本 | 19/64（30%） | 103/128（80%） | |
| thinking の途中で止まった本（下） | **16/64（25%）** | 4/128（3%） | |
| コードが出なかった本 | 14/64（22%） | 6/128（5%） | |

- **判定 ①（同じトークン数・事前登録）: 処理 − 対照 = top-2 −3.0（CI −7.0〜+1.0）・top-1 −2.33 → 線 −2 以下 → 24k × 本数を採る**。ただし CI は 0 を含み、動いたのは 5 タスク（4 対 1・符号検定 p = 0.375）。「差なし（24k のまま）」と読んでも採るものは同じ。**負けた 4 タスクのうち 3 つ（6e453dd6・c4d067a0・db0c5428）は対照の k=11 の 1 本だけが当てていた** → 差の大半は本数（2 対 4）で、対照の 2 本ずつ 6 通りの部分集合でも top-2 は 7.17〜11.67 と 4.5 タスク揺れる。実際のトークンは処理が 0.75 倍（内訳: 予算で打ち切り 19・途中停止 16・正常に考え終えた 29 = 45%）。**時間**: 生成区間だけで比べると処理 91.7 分・対照 86.3 分（処理が 6% 長い。セッションの 1.61h 対 1.64h は対照だけが重みの DL 449s を払っている）。「同じ時間なら 24k × 4 本の方が当たる」は G4・32 並列での傾向で、CI が 0 を含むので言い切らない
- **判定 ②（同じ本数）: 48k × 2 − 24k × 2 = top-2 +0.67（CI −2.33〜+3.67）・top-1 −0.17**（対照の 2 本 6 通りの平均と比べても +0.28 / +0.25）→ **差は検出できない**（+2 の効果は否定できない）。rep32 上の同じ単位で 12k → 24k は +5.4（A の 2 本 28 通り 4.27 → B+B2 の 2 本 9.67・選抜に使った run なので上に偏る）、24k → 48k は +0.3 → 深さの利得は 24k 付近で小さくなる向き（SOFT・32 タスク・1 seed）。同じ本数で 48k は train を通る本が多い（21 対 13〜18）が増えた分は誤答側（誤答 9 対 3〜6）→ 深さが過適合のプログラムを増やす兆し（seed の揺れの内側）。②は途中停止 16 本を含むので「深さ＋途中停止」の効果
- **120 タスクへの換算（事前登録）は読めない**: クラス 5（46 タスク）の代表が 2 タスクしかなく、e8686506（対照だけが当てた・16 本の過去サンプルでは 1 度も train を通らなかった）1 タスクが −23 タスク分の重みを持つ（換算 top-2 −20.0）。換算の設計（クラス 5 の代表 2）が分解能を持たなかった
- **見つかった失敗: thinking の途中で生成が止まる**（`finish=stop`・content が空・completion = reasoning + 1 トークン・文の途中で切れる）。率: 12k 1/960（0.1%）・24k 14/480・19/480・4/128（3〜4%）・**48k 16/64（25%・うち 2 本は reasoning からコードを拾えた → コード無しは 14）**。止まった位置: 12k 6.1k・24k 14.6k〜23.9k・48k 23.4k〜47.1k。**位置ごとのハザード**（100 万 thinking トークンあたり）: 14k 未満 ~0・14k〜24k 1.8〜4.3・24k〜48k 18.0 → 予算ではなく位置に依存して急増する。**①の負けへの寄与は小さい**（負けた 4 タスクで停止が関わるのは e8686506 だけ）。原因（モデルの長い thinking での EOS か、vLLM の thinking 予算の処理か、KV の詰まり）は未確認
- 速度（G4・`vllm_series`・prefill の区間を除く）: 30 本以上が走っている区間の生成 tok/s は 48k 587・24k 658。48k は KV の最大 99.9%（99% 以上は 550 区間中 83）・平均の同時本数 24.4（24k 29.7）・待ちのある区間 133（24k は 0）。両 arm で request_timeout も違う（10800 対 3600・エラー 0 なので結果には効いていない）。L4×4 では 48k の窓に同時 ~10 本しか入らない
- 予想との比較: 私「差なし 55%・深さ +2 以上 35%」・ユーザー「深さは効く」→ どちらとも違い、同じ時間では 24k の本数が勝った
- **再開条件（SOFT）**: ①途中で止まった本を救い（ideas）、②を seed の反復つきでやり直して +2 を越えるなら深さを再検討する。救った本が当たる率は対照の同じタスクで ~1/4 程度で、救うだけで①が逆転する見込みは小さい
- **物差しの注意**: 代表 32 タスクで N=2〜4 の 1 seed の比較は、seed だけで top-2 が ~4.5 タスク揺れる（対照の部分集合）。線 ±2 は単発ではこの揺れの内側にある

## 即時監査（agent・2026-10-04・L4×4 の速度）

| 指摘 | 処置 |
|---|---|
| 「大きいタスクは 27B」は N=8 でだけ成り立ち、運用点の 1 本では大の top-1 が最低（1.62 対 4.27 / 4.75）・hybrid の net も大に偏らない | 受け入れ → 撤回。task-classes と ideas（重い順）も直した |
| 24k の採用は線を越えたからではなくタイブレーク。「時間の短い側」の読み替えは事後。どの X でも差は線 2 の下・seed の幅の内側 | 受け入れ → 明記 |
| 物差しを結果の後に KV で補正した（事前登録どおりなら 1.49 / 2.84 本） | 受け入れ → 帯で併記 |
| 予想 214 と比べる量は KV 40% 台の 223.5 | 受け入れ → 訂正 |
| 「部分転移・途中停止の方が尤もらしい」は根拠不足（6% の裾は棄却しない） | 受け入れ → 「棄却しない」に留めた |
| NVARC の平均の率と 27B を比べている（要るのは限界の損失）・NVARC の時間は ~11.5h | 受け入れ → 「割に合わない」を未確立に・数字を訂正 |
| 「4.6h」は速度が混ざっている（4.86h） | 受け入れ → 訂正 |
| KV ~90% になる「大きいタスクが 1 周目の末尾に固まる」状態は未測定 | 受け入れ → 記録（大きい 16 タスクだけの段は ideas へ） |

## 即時監査（agent・2026-10-04・48k 対 24k）

| 指摘 | 処置 |
|---|---|
| 「同じ時間なら 24k × 4 が当たる」は CI が 0 を含み、負けの 3/4 タスクは対照の k=11 の 1 本だけ。時間はセットアップ込みで、生成区間では処理が 6% 長い | 受け入れ → 限定し、生成区間の時間を併記 |
| 「7 割が考え終えた」は途中停止 16 本を含む（正常に考え終えたのは 45%） | 受け入れ → 内訳に訂正 |
| ②「変わらない」は「検出できない」。12k → 24k の対比は同じ単位（rep32・2 本）で +5.4 | 受け入れ → 訂正 |
| 途中停止は 16/64（25%）でコード無し 14 と別。位置は 23.4k〜47.1k。①の負けへの寄与は小さい（e8686506 だけ） | 受け入れ → 訂正し、「負けの多くは途中停止」を撤回 |
| 事前登録した oracle・train 全一致・false pass が表に無い。48k は train を通る本が多いが増えた分は誤答 | 受け入れ → 表に足し、過適合の兆しを記録 |
| 速度は prefill を除いた値・KV 99.9% は最大値（99% 以上は 15%）・request_timeout が両 arm で違う | 受け入れ → 定義と内訳を併記 |
| 代表 32 の 1 seed 比較は seed だけで ~4.5 タスク揺れる | 受け入れ → 物差しの注意として記録（次の numpy の A/B の読み方に反映） |

### L4×4 の 27B 速度（eval の負荷・`speed-eval` v1・2026-10-04）

一次データ: `runs/speed_eval_v1/`（`exp007_speed.json`・`vllm_0.log`・kernel log）。eval の 16 タスク（プロンプト長の分位点）× 1 本を同時に。preempt は `/metrics` の差で 0（両段）・エラー 0・打ち切り（段の上限）0・段の間の drain 0 秒。起動: install 180s・vLLM 300s（variant 0）。kernel 全体 0.92h。

| 段 | 16 本が走る区間の生成 tok/s（prefill を除く・平均） | KV% ごと（16 本の区間） | 1 本の平均トークン | 段の wall | 正解 / train 全一致 |
|---|---|---|---|---|---|
| t24k | **242.9**（113 区間） | 10% 台 278・20% 台 262・30% 台 241・40% 台 223・50% 台 215 | 24.7k | 31.3 分 | 1 / 4 |
| t12k | **254.8**（71 区間） | 10% 台 278・20% 台 262・30% 台 242 | 13.4k | 16.0 分 | 2 / 2 |

- 予想（24k ~214 は「16 本 × 18k ≒ KV 40%」での値・190〜260・preempt 0）: 同じ KV 40% 台の実測は **223.5**（+4%）。16 本区間の全体の平均は 242.9。t12k の予想 ~240 に対し 254.8。速度はコンテキスト（KV%）とともに下がる（submit v2 の当てはめの向きは正しかった）。KV の最大は 58%（24k・終盤の 14 本）。ただしこの 16 タスクのプロンプトは平均 5.3k で、提出は軽い順なので 1 周目の末尾に大きいタスク（プロンプト平均 8.6k・最大 16.5k）が固まる → 16 × (12k + 28.7k) ≒ KV ~90% の状態は未測定
- **12h の rerun での本数（事前登録の使い方）**: rerun では 16 本の進み具合がばらけるので、平均のコンテキストは各本の中ほど → KV ~40%（24k）/ ~25%（12k）の速度 ~230 / ~258 tok/s とし、prefill に 4% を引く。生成枠 10.75h で 24k: ~8.5M トークン ÷ 25.2k = **~340 本 ≒ 240 タスク × 1.4 本**・12k: ~9.6M ÷ 13.9k = ~690 本 ≒ × 2.9 本。**事前登録の物差し（16 本区間の平均 tok/s）のままなら 1.49 / 2.84 本** → 帯で **24k 1.4〜1.5 本・12k 2.8〜2.9 本**（物差しを KV で補正したのは結果を見た後。hidden のプロンプト長・deadline 後に捨てる分・16 タスク 1 run は入っていない）
- **24k / 12k の判定（事前登録）**: hybrid の net の本数の表で補間すると 24k（1.4 本）~3.9・12k（2.9 本）~2.1 → 差 ~1.8 で線 2 の下。27B に割く時間 X を変えても差は X = 2 / 4 / 6 / 7.6 / 10.75h で +0.23 / +0.51 / +1.08 / +1.54 / +1.81 で、**どの X でも 24k ≥ 12k だが線 2 に届かない**（seed の幅: 24k の 1 本で net 1.83〜5.42・12k の 2 本で 0.17〜3.42 の内側）。事前登録の「時間の短い側を採る」は同じ X では定義できないので、**「同じ net に要る時間」と結果を見た後に読み替えた**（12k の 2.1 は 24k なら ~0.64 本 ≒ 4.86h）→ **24k を採る。ただし線を越えたからではなくタイブレークによる**（「24k が勝った」とは書かない）。12k は提出していないので hidden への転移率が 24k と同じかも分からない
- **含意 1（提出の LB の読み直し）**: 健全な rerun なら 1.4〜1.5 本 → 完全転移の期待値 ~12.6 タスク（B + B2 からの予測分布で P(≤ 7.33) ≈ 6%）→ **LB 6.11 は完全転移の下側 6% の裾（棄却はしない）**。部分転移・途中停止を「尤もらしい」と言う根拠（対立仮説の尤度・途中停止の正の証拠）は無い。速度測定で本数の帯が狭まっただけ
- **含意 2（hybrid の時間配分）**: 27B（24k）は 240 タスクに 1 本ずつで ~7.6h の L4×4 を使い、public eval で net +3.3 タスク → **~0.43 タスク / L4×4 時間**（public eval の値・hidden では LB 6.11 から見てもっと小さいかもしれない）。NVARC は ~11.5h（AN002 の充足率 ~104% の定義）で ~36 タスク → **平均** ~3.1 タスク / 時間。ただし判断に要るのは NVARC を削ったときの**限界**の損失で、平均ではない（台帳 55002175: per-task 上限 1200 → 1800s で +0.84pt・ノイズの範囲 → NVARC の末端の時間は効きが薄い兆候）。「NVARC を削るのは割に合わない」は**未確立**。NVARC の時間は大きいタスクに偏る（exp004 の層化 32: 1 タスクの wall は小 378s・中 599s・大 1034s・大きい三分位が ~52%・打ち切り 2 件も大）。**一方「プログラムは大きいタスクに強い」は N=8 の top-1 でだけ成り立つ**: 運用点の 1 本では top-1 が小 4.27・中 4.75・**大 1.62**（/40・B+B2 の 1 本の部分集合の平均）・1 本あたりの正解率も大が最低（0.041 対 小 0.091・中 0.116）・1 本の hybrid の net（34 タスク）は小 0.80・中 1.50・大 1.00。大きいタスクは 1 本あたりのトークンも多い（プロンプト 8.6k 対 2.8k）→ **「大きいタスクは 27B に振り分ける」は運用点では根拠がない（撤回）**。決めるには、運用点（1〜2 本）での net を三分位ごとに時間あたりに直した値と、NVARC のタスク別の当たり・削ったときの限界の損失が要る

### ハーネスの核（差分を返して直させる）の結果（代表 32 タスク・2026-10-05）

一次データ: `runs/colab/rep32_q27b_n2_t24k_refine2_k8_v1/`（summary.json の refine・tasks・raw に返した文）。集計は `analyze_rep.py --treat rep32_q27b_n2_t24k_refine2_k8_v1 --ctrl rep32_q27b_n4_t24k_k8_v1`（ctrl_first2 = 同じ 1 ターン目・直しなし）。費用 0.89h ≒ 7.9 units（生成 43.7 分）。

| | 24k × 2 ＋ 直し（処理） | 24k × 2（同じ 1 ターン目・直しなし） | 24k × 4（対照） |
|---|---|---|---|
| top-2 | 10.33 | 9.00 | **12.67** |
| top-1 | 9.50 | 9.00 | 11.17 |
| 生成トークン | 2.81M（1 ターン目 1.58M ＋ 直し 1.24M） | 1.58M | 3.15M |
| 正解のサンプル（train と test を両方通る） | 13 | 10 | 22 |
| train 全一致のサンプル | 23 | 13 | 31 |

- **判定（主・事前登録 ②）: 処理 − 24k × 4 = top-2 −2.33（CI −6.33〜+1.67）・top-1 −1.67 → 線 −2 を 0.33 越えた → 「直しは本数（幅）に勝てなかった（差なし〜負け・SOFT）」**。動いたのは 5 タスク（1 勝 4 敗・符号検定 p = 0.375）。**負けた 6e453dd6・c4d067a0・db0c5428 は対照の k=11 の 1 本だけが当てていた**（48k の比較で負けた 3 タスクと同じ）→ 対照の 2 本の組は top-2 7.17〜11.67 と揺れ、処理の 10.33 はその内側。トークンは生成だけで処理が 0.89 倍（直しのターンはプロンプトが伸び、prompt_tokens 1.02M・prefix cache の効きは未測定・事前登録した wall の効率比は出していない）
- ①（記録だけ・計算量と交絡）: 同じ 1 ターン目に直しを足すと top-2 +1.33（CI 0.0〜+3.67）。内訳: 5961cc34 +1.0 が差分で直した唯一の当たり・1ae2feb7 +0.33 は救い（差分は見せていない）。**top-1 は +0.5 で、247ef758 は −0.5**（差分で直した k=8 が train は通すが test 1 を外し、同票で k 順が先なので正解の k=9 を 1 位から押し出した = hybrid で懸念している押し出しの経路）。足したトークンあたりでは 2 本を足す方が ~2 倍効率がよい（どちらも 1 seed）
- 直しの中身（refine_stats）: 直しに入った 51 本 → train を通るようになった **10 本**（差分で 9・救いで 1）・救えた本 3。train を通るようになった 10 本のうち 7 本は test を外す（うち 3 本は test が複数で一部は正解）。**比べる相手は同じタスクの自然な false pass 率**: 対照が同じタスクで自然に train を通した本の外れ率は 7/15 = 47%（k=10,11 では 5/9）→ 70% との差は検出できない（Fisher p = 0.41・全体の 23% と比べるのは選抜の交絡）
- 生の例（31f7f899 k=8）: 差分を返すと、規則を言い直したプログラムで train を全部通したが、test の 289 セル中 1 セルだけ外れた（リテラルの分岐ではない）。ただし near miss と言えるのは外した 7 本中 3 本（31f7f899 1 セル・247ef758 1/216・7ed72f31 4/784）で、残り 4 本は遠い（1ae2feb7 122/200・5961cc34 k9 40/729・c4d067a0 224/729・b0039139 はサイズ違い）。リテラル分岐の有無は正規表現の簡易検査だけ
- 予想（+2〜+4・train を通るようになる本 8〜15）との比較: 直った本の数は予想どおり、当たりへの効き（① +1.33）は予想より小さい
- **交絡**: 直しのターンの 95%（88/93）が thinking 12k の上限で打ち切られた（1 ターン目は 24k）。直した本の質が低いのが「差分の情報」のせいか「浅さ」のせいか「タスクの難しさ」のせいかは分けられない（差分なしで引き直す対照は置いていない）
- 言えること（SOFT・1 seed・32 タスク・G4 の生成トークン）: **この形（差分を返す・直しは 12k）では、同じ程度のトークンで 2 本足す対照に勝ちは示せなかった**。直しは train を通す本を増やす（13 → 23）が、正解の本は 10 → 13 しか増えない。「差分は一般化を生まない」「Kaggle の時間で本数に勝てない」は言えない（L4×4 の時間は測っていない）
- 再開条件（近い順）: (a) 対照の k=11 への依存を外す seed の追加（下の物差しの問題）(b) 直しのターンを 24k に (c) 差分なしで引き直す対照 (d) 直したプログラムを train の leave-one-out で選ぶ (e) 規則を言葉で書き直させる・画像を足す
- **物差しの問題（48k と直しの両方に効く）**: 2 つの介入の採否が、対照 `rep32_q27b_n4_t24k_k8_v1` の k=11 の 1 本（3 タスクを当てた）で決まっている。対照に seed を足す（k=12..15・24k × 4・~15 units）と、対照の値が安定し、48k・直し・numpy の 3 つの比較を同時に読み直せる

## 即時監査（agent・2026-10-05・ハーネスの核）

| 指摘 | 処置 |
|---|---|
| 判定②は線を 0.33 越えただけ・負けた 3 タスクは対照の k=11 の 1 本だけ（48k と同じ 3 タスク）・seed の揺れの内側 | 受け入れ → 「勝ちは示せなかった（差なし〜負け・SOFT）」に下げ、対照に seed を足す案を記録 |
| 「過適合 7 割」の比較相手は同じタスクの自然な false pass 率（47%）で、差は検出できない | 受け入れ → 訂正 |
| 直しのターンの 95% が 12k で打ち切り → 差分の効果と深さが交絡 | 受け入れ → 交絡を明記・再開条件に (b)(c) |
| ①の内訳: 差分で増えた当たりは 1 本・救いで 0.33・247ef758 で押し出し（top-1 −0.5） | 受け入れ → 記録 |
| near miss は 7 本中 3 本だけ（1 例を全体に広げない） | 受け入れ → 訂正 |
| 「Kaggle の時間で本数に勝てない」は L4×4 を測っていない・トークン比は生成だけ | 受け入れ → 限定 |

### numpy 解禁の結果（代表 32 タスク・24k × 4・2026-10-05）

一次データ: `runs/colab/rep32_q27b_n4_t24k_np_k8_v1/`（numpy の確認: 検証のサブプロセスで numpy 2.1.3・RLIMIT_AS 4GB の下で動いた）。集計は `analyze_rep.py --treat rep32_q27b_n4_t24k_np_k8_v1 --ctrl rep32_q27b_n4_t24k_k8_v1`。費用 1.48h ≒ 13.2 units。

| | numpy 可（処理） | stdlib（対照） |
|---|---|---|
| top-2 / top-1 | 12.00 / 9.50 | 12.67 / 11.17 |
| 正解のサンプル / train 全一致のサンプル | 19 / 32 | 22 / 31 |
| 生成トークン / 1 本の平均 wall | 3.09M / 1180s | 3.15M / 1202s |
| oracle / コード抽出率 | 12 / 0.930 | 12 / 0.953 |
| false pass（サンプル / タスク） | 13 / 8 | 9 / 6 |
| 実行エラーのうち構文エラー・timeout | 構文 3（IndentationError 含む）・timeout 1 | 0 / 0 |

- **判定（事前登録）: top-2 −0.67（CI −5.0〜+3.67）・正解のサンプルは 22 → 19 で増えない → 差なし → stdlib のまま**（Kaggle の検証環境の違いで落ちる経路を増やさない）
- numpy を import した本は 40/128（31%）。その正解は 5/40（12.5%）・import しない本は 14/88（16%）。両方が混ざるタスクに限っても 4/31 対 8/36 → 観察として numpy の本が当たりやすくはない（numpy を使うかはモデルが選ぶのでタスクの難しさと交絡・「numpy が害」とは言えない）。誤りの型: numpy 特有（`ndarray` に list のメソッド）1 本のほか、処理側だけに構文エラー 3 本（うち 2 本は numpy を import）と timeout 1 本。副指標（抽出率・false pass）も処理側がやや悪い
- 動いたタスク: 8f215267 +1.0・9aaea919 +1.0・1ae2feb7 +0.33 / 6e453dd6 −1.0・c4d067a0 −1.0・e8686506 −1.0。単発の 1 本だけで当てたタスクは両側にある（対照: 6e453dd6・c4d067a0 は k=11・e8686506 は k=9／処理: 9aaea919 は k=11）→ 対称に読んでも差はほぼ 0。**判定は確定**（差 0.67 は事前登録の「2〜4 なら両方に seed を足す」条件に当たらない）。対照に seed を足す run（`rep32_q27b_n4_t24k_k12_v1`）は対照の揺れを見積もるためのもので、この判定のやり直しではない
- 予想（top-2 +0〜+2・正解のサンプル +2〜+6）は外れた（正解のサンプルは −3）

### 対照の seed 追加と 3 比較の読み直し（代表 32 タスク・24k × 8 本の pool・2026-10-05）

一次データ: `runs/colab/rep32_q27b_n4_t24k_k12_v1/`（k=12..15）＋ 既存の対照 `rep32_q27b_n4_t24k_k8_v1`（k=8..11）。集計は `analyze_pool.py` → `runs/colab/rep32_pool_ctrl_k8_15/pool_analysis.json`。
- 読み方（run の前に固定・2026-10-04 の会話）: 対照を 8 本の pool にし、処理と同じ本数の組を pool から全通り取って（4 本 70 通り・2 本 28 通り）、対照の期待値（組の平均）と処理 − 対照の差を出す。判定の線は各事前登録のまま（±2）
- 同じ設定か: config の違いは `synth_sha`・`k_offset`・作成時刻だけ（synth.py に numpy 用の分岐・`.tolist()`・スレッド数 1 を足した版）。**プロンプトのトークン数は 32 タスクすべてで一致**（stdlib の文面は不変）

| 対照 | top-2 | top-1 | 正解のサンプル |
|---|---|---|---|
| k=8..11（従来の対照） | 12.67 | 11.17 | 22 / 128 |
| k=12..15（追加） | 10.67 | 10.33 | 21 / 128 |
| 4 本の組 70 通りの平均（範囲） | **11.65**（8.50〜15.17） | 10.89 | — |
| 2 本の組 28 通りの平均（範囲） | **8.88**（6.50〜12.67） | 8.35 | — |
| 8 本すべて | 15.50 | 14.17 | 43 / 256 |

- **1 回の run（4 本）の top-2 の揺れ（SD）は ~2（1.9〜2.3）タスク**（組の SD 1.64 に非復元抽出の補正を戻した目安。k=11 が 3 タスクを同時に当てた偶然の相関を除くと 1.9・補正の取り方で 2.3。pool で 0/8 のタスクは分散 0 として数えるので過小評価の向き）。2 本では ~1.6〜1.8。従来の対照（12.67）は 70 通りの中で上側にいた（12.67 以上は 30%・程度は小さい）
- **k=11 への依存は偶然の範囲**: 6e453dd6・c4d067a0・db0c5428 は 8 本中 k=11 の 1 本だけが正解（当たる率は点推定で ~1/8・CI は広い）。単発で当たった 5 タスクのうち 3 つ以上が同じ k に重なる確率は独立なら ~0.13。k=11 のトークン・wall・打ち切りに異常は無い（即時監査）。e8686506 も k=9 の 1 本だけ。8f215267 は k=14 の 1 本だけ

| 処理 | top-2 / top-1 | 同じ本数の対照との差 top-2（平均・範囲・処理 ≥ 対照の組の割合）/ top-1 | 4 本の対照との差 top-2（同 70 通り）/ top-1 | 従来の判定（対照 1 run・top-2） |
|---|---|---|---|---|
| 48k × 2 | 9.67 / 8.83 | **+0.79**（−3.0〜+3.17・71%）/ +0.48 | **−1.98**（−5.5〜+1.17・16%）/ **−2.05** | −3.0 |
| 24k × 2 ＋ 直し | 10.33 / 9.50 | **+1.45**（−2.33〜+3.83・82%）/ +1.15・同じ 1 ターン目（k=8,9）とは +1.33 | **−1.31**（−4.83〜+1.83・26%）/ −1.39・k=8,9 を含む 15 通りとは −1.12 | −2.33 |
| numpy × 4 | 12.00 / 9.50 | — | **+0.35**（−3.17〜+3.5・60%）/ **−1.39** | −0.67 |

副指標も pool で並べ直す（即時監査の指摘）: 正解のサンプル・false pass（train 全一致で test を外した本）の、対照の組の平均（範囲）

| | 正解のサンプル | false pass（本 / タスク） |
|---|---|---|
| 対照 4 本の組 70 通り | 21.5（17〜26） | 13.0（7〜19）/ 8.34（5〜10） |
| 対照 2 本の組 28 通り | 10.75（7〜16） | 6.5（3〜10）/ 5.46（3〜8） |
| 従来の対照 k=8..11 / 追加 k=12..15 | 22 / 21 | 9 / 6 ・ 17 / 10 |
| 48k × 2 | 12 | 9 / 7 |
| numpy × 4 | 19 | 13 / 8 |

- **48k（線の上で判定不能・採るものは同じ・SOFT）**: 同じ本数の 4 本との差は top-2 −1.98・top-1 −2.05 で、どちらも線 −2 の上（差 0.02〜0.05）。処理側 1 run の揺れ（2 本で SD ~1.6〜1.8）の内側なので、区分（「差なし」か「24k × 本数」か）は決められない。どちらでも採るもの（24k のまま）は同じ。「同じトークン数」は実際には 48k 2.36M 対 4 本 ~3.16M（0.75 倍）。同じ本数では +0.79（1 本を深くする効果は検出できない）。正解のサンプルの率は 48k 12/64（0.19）対 pool 43/256（0.17）
- **直し（判定を「負け寄り」から「差なし」に改める・SOFT）**: 主の比較 ②（同じ程度のトークンで 2 本足す対照）は −1.31（1 ターン目が共通の k=8,9 を含む 15 通りで −1.12）→ 線 ±2 の内側 →「差なし」。従来の −2.33 が線を越えた分（0.33）は対照側の揺れで説明できるが、処理側の揺れ（未測定）でも同じ大きさの説明ができる。対応のある比較 ①（同じ 1 ターン目に直しを足す）は +1.33。**トークンあたりでは**: 直しは 1.24M トークン（93 ターン・12k が上限）で +1.33〜1.45、2 本足すのは 1.57M トークンで +2.77（2 本の組 8.88 → 4 本の組 11.65）→ 100 万トークンあたり直し ~1.1 対 本数 ~1.8。**ただし直し側は 1 seed の 1 実現で、+1.33 は 2 タスク（5961cc34 +1.0・1ae2feb7 +0.33）だけ。直しのターンは 95% が 12k で打ち切り（深さと交絡）・prompt 1.02M は入っていない → 比 ~0.6 は向きの点推定**。直しのターンは履歴つきでプロンプトが長く、L4×4 では prefill の分さらに不利になりうる（未測定）
- **numpy（判定は変わらない）**: top-2 +0.35 → 差なしを補強。stdlib のまま。ただし **top-1 は −1.39**（hybrid が使うのは 1 位）。正解のサンプル 19 は pool の 4 本組の 21.5（17〜26）の内側。**numpy 節の「false pass も処理側がやや悪い（13/8 対 9/6）」は pool では成り立たない**（13/8 は pool の期待値そのもの・従来の対照の 9/6 が下側だった）
- **48k の「過適合の兆し」（誤答 9 対 3〜6）も pool では弱まる**: 対照 2 本の組の false pass は 6.5（3〜10）で、9 はその内側
- 物差しの更新: 代表 32 タスクで「4 本 1 run 対 4 本 1 run」の差の SD は ~2.7〜3.3（1.9〜2.3 × √2）で、線 ±2 は単発の run の揺れの内側。**処理にも seed を足さない限り、±2 の線は 1 run ずつでは判定できない**。対照を pool で読むと対照側の揺れは消えるが、処理側の ~2.2 は残る

### 事前登録: 27B の KV を FP8 に（代表 32 タスク・2026-10-05・結果を見る前に固定）

> 既存記録の grep（`grep -rln -i -E "fp8 KV|kv-cache-dtype|kv_cache_dtype" wiki/ experiments/*/README.md <memory>/`）: handoff（同時本数の外挿）・exp010 の事前登録（L4×4 の速度）だけ。27B の FP8 KV の精度の記録は無い。

- 目的: L4×4 で KV を FP8 にすると同時本数を増やせ、外挿で +57%（同時 32 本）の速度が見込める（速度は exp010 で L4×4 を測る）。**精度が落ちないか**をここで測る。FP8 の KV は scale 1.0 のまま量子化する（checkpoint に KV の scale が無い）ので、24k の長い thinking で劣化しうる
- run: `rep32_q27b_n4_t24k_kvfp8_k8_v1`（notebook `exp007_colab_v8.ipynb`・PRESET "rep32_kvfp8"）。対照 `rep32_q27b_n4_t24k_k8_v1` と **`--kv-cache-dtype fp8` だけが違う**（同じ 32 タスク・同じ seed k=8..11・同じ 24k・G4）。既定の backend が FP8 KV を扱えなければ TRITON_ATTN を名指しする variant に落ちる（backend は env に記録）
- 対照: 24k × 8 本の pool（k=8..15）の 4 本の組 70 通り: top-2 平均 11.65（8.50〜15.17）・正解のサンプル 21.5（17〜26）・抽出率 0.95 前後
- **判定**: ① top-2 ≥ 9.65（pool の平均 − 2）かつ 正解のサンプル ≥ 17（pool の組の最小）→ **大きな劣化は無い → v1 の候補に残す**（速度は exp010） ② どちらかを割る → 同じ設定で k=12..15 を足して 8 本で読み直してから決める（1 run の SD ~2 で、劣化が無くても ~16% は ① の top-2 を割る） ③ 抽出率が 0.5 未満・または打ち切り（finish=length）が対照の 2 倍超 → 壊れている → その場で落とす
- 予想: 差なし（top-2 10〜13・正解のサンプル 18〜24）。G4（Blackwell）と L4（Ada）では FP8 KV のカーネルが違うので、**ここで測れるのは FP8 の量子化そのものの影響まで**（L4 の backend の数値差は含まない・SOFT）
- 費用: ~1.6h ≒ ~15 units
- 実施前レビュー: 設定値の変更（`--kv-cache-dtype` と backend の variant を足しただけ）として省略。CPU 自己テスト exp007 117/117（PRESET の検査に rep32_kvfp8 を追加）

### 27B の KV を FP8 にした結果（代表 32 タスク・24k × 4・2026-10-05）

一次データ: `runs/colab/rep32_q27b_n4_t24k_kvfp8_k8_v1/`（env の server: variant 0・`--kv-cache-dtype fp8`・backend **FLASHINFER**）。集計は `analyze_pool.py`（TREATS に kvfp8_x4 を追加・既存の 3 処理と対照の値は不変を確認）→ `runs/colab/rep32_pool_ctrl_k8_15/pool_analysis.json`。

| | FP8 KV（処理） | 対照 4 本の組 70 通り（平均・範囲） | 対照 k=8..11 / k=12..15 |
|---|---|---|---|
| top-2 / top-1 | **11.17 / 10.33** | 11.65（8.50〜15.17）/ 10.89 | 12.67 / 11.17 ・ 10.67 / 10.33 |
| 正解のサンプル（/128） | **19** | 21.5（17〜26） | 22 ・ 21 |
| train 全一致 / false pass（本） | 40 / **21** | — / 13.0（7〜19） | 31 / 9 ・ 38 / 17 |
| 抽出率 / max_tokens で打ち切り / thinking の打ち切り（reasoning ≥ 予算の 99% = 23,760） | 0.977 / 16 / 96 | — | 0.953 / 15 / 104 ・ 0.969 / 17 / 109 |
| 1 本の平均トークン | 24.0k | — | 24.6k ・ 24.8k |
| KV トークン（G4・窓 49152 で何本） | **1,465,505（29.8 本）** | — | 812,788（16.5 本） |
| 生成の時間（同時 32 本・G4） | **70.6 分**（725 tok/s） | — | 86.3 分 ・ 87.1 分（~608 tok/s） |

- **判定（事前登録）: top-2 11.17 ≥ 9.65・正解のサンプル 19 ≥ 17・抽出率 0.977（壊れていない）・打ち切り 16 対 15 → ① 大きな劣化は無い → v1 の候補に残す**（L4×4 の速度と backend は exp010）。4 本の対照との差は top-2 −0.48（処理 ≥ 対照の組 46%）・top-1 −0.55・oracle 10（pool 10.56）
- **門の検出力（即時監査）**: 処理 1 run の SD ~2.2 で、真に −2 劣化していても門を通る確率は 50%（−3 で 32%・−4 で 18%）→ 言えるのは「**出力は壊れていない・4 タスク級の劣化は概ね無い**」まで。2 タスク級（arc2 規則の分解能）の劣化は未判定。hybrid が使う top-1 は門に入っていなかった → seed の追加（k=12..15・下の事前登録）で読む
- 違い（訂正）: 対照との違いは `--kv-cache-dtype fp8` **とそれに伴う attention backend（FLASHINFER・対照の backend は env に記録が無い）**の一体。config では synth_sha も k8 の対照と違う（k12 の対照と同じ版・判定の再現は前回の監査で確認済み）。プロンプトのトークン数は 128/128 一致
- 動いたタスク: 単発の当たりのタスク（6e453dd6・c4d067a0・db0c5428 は対照の k=11 だけ・e8686506 は k=9 だけ・981571dc は k12 の 1 本だけ）で −0.5、b99e7126 +1.0・8f215267 +0.5 など。同じ seed でもコードの一致は 0/128・reasoning の共通の先頭は中央値 175 文字（違う seed 同士は 46 文字）→ 生成はすぐ分かれ、対応のある比較にはならず、pool との比較で読む（分かれる原因が KV の数値か、vLLM のバッチの非決定性かは測っていない）
- **観察（事前登録の門ではない・SOFT）: false pass が 21 本・11 タスクで、pool の 4 本の組（本 7〜19・タスク 5〜10）のどれより多い**。train 全一致も 40 本（対照 31・38）で、train を通った本のうち test も当てた割合は 19/40 = 0.48（pool 43/69 = 0.62）。ただし seed 単位の置換検定では false pass ≥ 21 は p ≈ 0.053 で、従来の対照（k8 の 9 本）が低かった分もある（同じ synth の k12 の対照とは 21 対 17）。hybrid では 1 位のプログラムが NVARC の答えを押し出すので効く向き → **seed の追加（k=12..15・下の事前登録・走行中）で false pass と top-1 を 8 本で読む**
- 速度（G4・FLASHINFER・参考）: KV が 1.80 倍・同時 32 本の生成時間が −19%。**ただし対照も preemption 0・waiting ほぼ 0 で、同時本数はどちらも 32 で頭打ち → 速くなったのは容量ではなく 1 step の速さ（32 本の区間で 797 対 657 tok/s・FP8 の帯域と backend が交絡）**。G4 は L4 と GPU も backend も違うので、L4×4 の見積もりには使わない（exp010 で測る）

### 事前登録: FP8 KV の seed 追加（k=12..15・2026-10-05・結果を見る前に固定）

- 目的: FP8 KV の 1 run で false pass 21（pool の範囲 7〜19 の上）・top-1 −0.55。hybrid では 1 位のプログラムが NVARC の答えを押し出すので、false pass と top-1 は v1 で FP8 を採るかに直結する → FP8 も 8 本にして、対照の pool（8 本）と同じ単位で比べる
- run: `rep32_q27b_n4_t24k_kvfp8_k12_v1`（notebook `exp007_colab_v9.ipynb`・PRESET "rep32_kvfp8_k12"）。rep32_kvfp8 と k だけが違う
- 指標: FP8 の 8 本 対 対照の 8 本で ①4 本の組 70 通りの平均 top-1・top-2 ②false pass（本・/256: 対照 26）③正解のサンプル（/256: 対照 43）④8 本すべての top-2（対照 15.50）
- **判定**: FP8 の 4 本の組の平均 top-1 ≥ 対照 − 1（10.89 − 1 = 9.89）**かつ** false pass ≤ 39/256（対照の 1.5 倍）→ **精度の面で FP8 を採ってよい**（v1 で採るかは exp010 の L4×4 の速度と合わせて決める）。どちらかを割る → v1 は BF16 のまま同時本数だけ上げる
- 予想: false pass は 30〜38（1 run 目の多さの半分は揺れ）・top-1 は差 −0.5 前後 → 採ってよい側
- 費用: ~70 分（G4）≒ ~11 units。CPU 自己テスト exp007 118/118

### FP8 KV の 8 本 対 BF16 の 8 本（代表 32 タスク・2026-10-05）

一次データ: `runs/colab/rep32_q27b_n4_t24k_kvfp8_k12_v1/`（＋ k8 の FP8・BF16 の対照 2 run）。集計は `analyze_fp8_pool.py` → `runs/colab/rep32_pool_fp8_vs_bf16/fp8_pool_analysis.json`。

| | FP8 KV（8 本） | BF16（対照・8 本） |
|---|---|---|
| 4 本の組 70 通りの平均 top-2 / **top-1**（範囲） | 12.24（10.67〜14.17）/ **11.05**（9.33〜13.17） | 11.65（8.50〜15.17）/ 10.89（8.17〜15.17） |
| 2 本の組 28 通りの平均 top-2 / top-1 | 8.81 / 8.34 | 8.88 / 8.35 |
| 8 本すべての top-2 / top-1 | 16.17 / 14.17 | 15.50 / 14.17 |
| 正解のサンプル / train 全一致 / **false pass**（/256） | 41 / 75 / **34**（12 タスク） | 43 / 69 / 26（11 タスク） |
| run ごとの false pass（k=8..11 / k=12..15） | 21 / 13 | 9 / 17 |
| 抽出率 / max_tokens 打ち切り / thinking 打ち切り（≥ 99%） | 0.977 / 32 / 203 | 0.961 / 32 / 213 |
| train を通った本の test 正解率 | 0.547 | 0.623 |

- **判定（事前登録）: FP8 の top-1（4 本の組の平均）11.05 ≥ 9.89・false pass 34 ≤ 39 → 門は通った**。ただし下の監査で「精度の面で採ってよい」は「プログラム単体で 3 タスク級の劣化なし・hybrid の net は同じ本数で −0.2〜−0.3」に限定した。予想（false pass 30〜38・top-1 −0.5 前後）との差は雑音の内側
- 1 run 目の false pass 21 は 2 run 目で 13 → 揺れの上側だった。seed を塊にした置換検定（16 seed から 8 を割り直す 12,870 通り）で、false pass の差 +8 以上は p = 0.143・正解の差 −2 以下は p = 0.437
- 門の分解能（即時監査）: 4 本の組の平均 top-1 の差の SD は ~1.36（seed の塊の置換）で、劣化が無くても門を割る確率 24%・真に −2 でも通る確率 ~23%。言えるのは「**プログラム単体の top-1 / top-2 に 3 タスク級の劣化は概ね無い**」まで。1 run 目の false pass 21 → 2 run 目 13 も、高かったのを見て足した seed なので回帰は予期どおりで、無害の証拠にはならない（FP8 の run 平均 17 対 BF16 13）
- ~~top-1 は差なしなので、運用点では効いていない~~ → **撤回（即時監査）**: top-1 は「誤った 1 位が NVARC を押し出す」経路を写さない。誤った 1 位を持つ test input は 1 本で 3.42 対 2.42・2 本で 5.02 対 3.86（FP8 対 BF16）
- **hybrid の net で直接比べた（GPU なし・`analyze_fp8_hybrid.py` → `fp8_hybrid_analysis.json`）**: NVARC の照合データがある rep32 の 21 タスクで、analyze_crosscheck と同じ定義（周の平均）

| 本数 | net FP8 / BF16 | うち押し出し（NVARC が当てていたのに外した）FP8 / BF16 | gross FP8 / BF16 |
|---|---|---|---|
| 1 | 1.58 / 1.85 | 0.06 / 0 | 1.65 / 1.85 |
| 2 | 2.34 / 2.61 | 0.13 / 0 | 2.46 / 2.61 |
| 4 | 3.20 / 3.38 | 0.25 / 0 | 3.45 / 3.38 |

  - 同じ本数では FP8 の net が −0.2〜−0.3（21 タスク中・1 run ずつの組の平均・有意性は見ていない）。押し出しは実際には小さく（0.06〜0.25）、差の多くは gross（NVARC が外したタスクを当てる分）。照合外の rep32 タスク（11）では NVARC の出力が無く、押し出しは測れない（train 全一致が出たタスクは FP8 0.62・1.14 本 / BF16 0.62・1.21 本で同程度）
  - **v1 への含意（SOFT）**: BF16 の net は 1 → 2 本で +0.75。FP8 で同じ時間の本数が 1.3 倍以上になれば、本数の増分で −0.2〜−0.3 を取り返す見込み（1.4 本 → 1.8 本 ≒ +0.3）。**exp010 の L4×4 で FP8 の速度が BF16 比 +30% 以上なら FP8、未満なら BF16 のまま同時本数だけ上げる**
- 交絡（記録）: FP8 の 2 run は backend FLASHINFER、BF16 の 2 run は backend が未記録。比べているのは「FP8 KV と backend の一体」対 BF16。BF16 k8 だけ synth_sha が旧版（判定の再現は確認済み）
- 適用範囲: G4（Blackwell）・backend FLASHINFER での FP8 KV。L4（Ada）で選ばれる backend の数値は含まない（exp010 で backend を記録）

## 即時監査（agent・2026-10-05・FP8 KV の 8 本 対 BF16 の 8 本）

| 指摘 | 処置 |
|---|---|
| 「top-1 差なし → 運用点では効いていない」は計器の取り違え（押し出しを写さない）。誤った 1 位を持つ test input は FP8 が 1〜2 本で +1.0〜1.2 | 受け入れ → 撤回。照合データで hybrid の net を直接比べた（FP8 が −0.2〜−0.3・押し出し 0.06〜0.25）→ v1 の判断を「L4 で +30% 以上速ければ FP8」に |
| 門の分解能: top-1 差の SD ~1.36 → 「3 タスク級の劣化なし」まで・2 タスク級は未判定のまま | 受け入れ → 本文・results・handoff に範囲 |
| 1 run 目 → 2 run 目の false pass の低下は、適応的に足した seed の回帰で無害の証拠ではない | 受け入れ → 本文に |
| backend の交絡（FP8 = FLASHINFER・BF16 は未記録）がこの節に無い | 受け入れ → 書いた。BF16 の backend を記録する手は exp010（L4）で backend を記録しているので、そちらで見る |
| 予想の当たり外れは雑音の内側 | 受け入れ → 「情報なし」に |

## 即時監査（agent・2026-10-05・27B の KV を FP8 に）

| 指摘 | 処置 |
|---|---|
| 門 ① の検出力が低い（真に −2 でも 50% で通る）→「大きな劣化なし」は 4 タスク級までで、2 タスク級は未判定。top-1 は門の外 | 受け入れ → 本文・results・handoff に範囲を付けた。seed の追加（k=12..15）を事前登録して走行中 |
| 「1 因子だけ違う」は偽（backend が FLASHINFER に替わる・synth_sha も違う・対照の backend は未記録） | 受け入れ → 「FP8 KV と backend の一体」に訂正 |
| false pass はタスク単位でも範囲外（11 対 5〜10）だが、seed の置換検定では p ≈ 0.053 で本文の書き方より弱い。train を通った本の test 正解率は 0.48 対 0.62 | 受け入れ → 両方を本文に |
| 「ideas に追試」と書いたが ideas に行が無い | 受け入れ → ideas ではなく事前登録（k=12..15）として走らせた |
| thinking の打ち切りの定義が無い | 受け入れ → 表に定義（≥ 予算の 99%） |
| G4 の速さは容量ではなく 1 step の速さ（同時 32 で頭打ち・preemption 0） | 受け入れ → 速度の行に書いた |
| 同じ seed で分かれる原因を KV の数値と帰属したのは未検証 | 受け入れ → 原因は未測定と書いた |

## 即時監査（agent・2026-10-05・対照の seed 追加と 3 比較の読み直し）

| 指摘 | 処置 |
|---|---|
| 48k の区分変更（−1.98 → 差なし）は線から 0.02 の差で、事前登録で並べるとした top-1 は −2.05 で線を越えている | 受け入れ → 「線の上で判定不能・採るものは同じ」に。表に top-1 を足した |
| トークンあたり ~1.1 対 ~1.8（~6 割）は 1 seed・2 タスク・12k の交絡つきの点推定 | 受け入れ → 本文と results に限定を付けた |
| 副指標（false pass・正解のサンプル）を pool で読み直していない。k=12..15 は false pass 17 本・10 タスクで従来の約 2 倍 → numpy 節の「false pass も処理側が悪い」と 48k の「過適合の兆し」は pool では成り立たない／弱まる | 受け入れ → 副指標の表を足し、本文に訂正を書いた（元の numpy・48k 節には訂正リンクを付けない — この節が正） |
| SD の補正 √(7/4) は小さめ・タスク間の偶然の相関で大きめ → 帯 1.9〜2.3 | 受け入れ → 「~2（1.9〜2.3）」に |
| 「−2.33 の超過分は対照の運」は対照側だけを見た読み | 受け入れ → 処理側の揺れでも説明できると併記 |
| numpy の top-1 −1.39 が書かれていない | 受け入れ → 表と本文に足した |
| k=12..15 の false pass 増は検証器の差（synth_sha が違う）でないか | 記録: 現行の synth で k8・k12 の保存済み判定は再現（食い違い 0）・プロンプト同一・numpy import 0 本。旧 synth は無いのでここまで |

## 即時監査（agent・2026-10-05・numpy 解禁）

| 指摘 | 処置 |
|---|---|
| 「仮の判定」は負けた側だけを seed 運とみなす非対称な読み（単発の当たりは両側にある）・差 0.67 は seed 追加の条件に当たらない | 受け入れ → 判定を確定 |
| 事前登録の副指標（抽出率・false pass・構文エラー・timeout）が本文に無く、どれも処理側が悪い向き | 受け入れ → 表と本文に足した |
| numpy の本の正解率の比較はモデルの選択とタスクの難しさに交絡 | 受け入れ → 「観察として当たりやすくない」に留めた |
| `analyze_rep.py` の error_kinds の切り出しが壊れている（`le>`・`ck`） | 受け入れ → 最終行の例外名で数えるよう直した |
| units の根拠が env / log に無い | 記録: summary.json の colab 欄（経過時間 × 8.9）による概算 |

### 提出の LB（submission 56802670・2026-10-04）

- **public LB 6.11**（= 44/720 ≒ 120 タスク中 7.33 タスク相当・27B 単体・thinking 24k・NVARC なし・hidden の rerun で本数は不明）
- **事前に改訂した読み方（LB の前に固定）**: ≥ 6 → 転移と矛盾しない・≤ 3 → 転移しない（混入か難度差）か rerun の経路が壊れた・3〜6 → 判定不能 → 6.11 は線の直上。**ただし線 6 は期待値の幅（9.5〜11.9）の中ほどから引いた値で、本数の仮定で位置が動く**（即時監査）。完全転移を仮定した予測分布（B + B2 の 8 本から seed を無作為に・タスクを bootstrap・`runs/submit_v2/sim_lb_predictive.py`）で P(≤ 7.33 タスク) は **1.0 本 0.17・1.2 本 0.13・1.4 本 0.06・1.8 本 0.03** → 「本数が少なければ矛盾しない・中央の 1.4 本なら完全転移の下側 6% の裾」
- 言えること: **「public eval が Qwen3.8 に混入していて hidden では ~0」の極端な仮説は否定**（fallback は public eval で 0/172 正解なので、点はプログラムの予測から来ている）。**guardrails の「base LLM（TTT なし）のプログラム合成単体は LB 0・TTT 済みとの併用が前提」は、27B では成り立たない**（base 4B での観測。27B の単体で hidden 6.11）
- 言えないこと: 転移が完全か部分か・混入で public eval が膨らんでいる程度。rerun が途中で止まった可能性も排除できない（round 1 を軽い順に 60 タスク ≒ 0.5 本まで進んで落ちた場合の期待値 7.15 タスクは観測とほぼ同じ）
- 完全転移の期待値より低い理由の候補: ①部分的な転移（難度差・混入の一部）②hidden の rerun での本数が少ない（速度の不足、または途中停止）③**hidden が別の 120 タスクであることによるタスク抽出の揺れ**（予測分布の sd ~3.7 タスクのうち ~3.3 がこちら）④seed の揺れ（運用点 1.4 本で ~1.7 タスク。当初「B と B2 の差 4.0」と書いたのは N=4 の 2 run の差で、運用点の値ではなかった）。**speed-eval は「健全な rerun で期待される本数の帯」を狭めるだけ**で、途中停止と hidden のタスクの大きさの違いは写らない。単発では分けない
- 期待値の数字（11.42 / 12.49 / 14.28 タスク）は submit v2 の即時監査が B だけで模擬した値。B + B2 の 8 本から無作為に選ぶと 11.22 / 12.64 / 13.73（1.2 / 1.4 / 1.8 本）。B は揺れの上側なので後者を正とする
- hybrid への含意: **単体の転移の手がかりであって、hybrid の net への換算式は無い**（net は NVARC が外したタスクでの当たりから押し出しを引いた量で、hidden での当たりが NVARC も解く易しいタスクに偏れば net の残り率は単体より低い。hybrid では 12h を NVARC と分けるので本数もさらに少ない）。運用点付近の net は public eval で 24k × 1 本 +3.30・2 本 +4.78（≒ +2.8〜4.0pt）。我々の public の最高は 30.56（金線 33.89）

## 即時監査（agent・2026-10-04・提出の LB）

| 指摘 | 処置 |
|---|---|
| 「矛盾しない」は本数の仮定で反転する（1.4 本で完全転移なら下側 6%・1.8 本で 3%） | 受け入れ → 本数ごとの裾の確率を併記。台帳の verdict と results の行も直した |
| 差の候補に「タスク抽出の揺れ」（最大の分散源）が無い・seed の揺れの数字は運用点の値でない | 受け入れ → ③④として書き直した |
| speed-eval で本数の不足を「切り分けられる」は過信（途中停止・hidden のタスク分布は写らない） | 受け入れ → 「本数の帯を狭めるだけ」に弱めた |
| rerun の途中停止（~0.5 本で落ちる）でも観測値と同じ値が出る | 受け入れ → 「言えないこと」に足した |
| 「hybrid の上乗せの下限側の手がかり」は導けない | 受け入れ → 「換算式は無い」に書き換え、運用点の net を並べた |
| 期待値の模擬スクリプトが残っていない・B だけの値は上振れしうる | 受け入れ → 監査の再現スクリプトを `runs/submit_v2/sim_lb_predictive.py` に保存し、B + B2 の値を正とした |
| guardrails の「base LLM 単体は LB 0」への反例なのに訂正リンクが無い | 受け入れ → guardrails に 1 行の訂正リンクを足した |
| 読み方の改訂が LB の前だったか（Drive に git が無く時刻を取れない） | 記録: 改訂は submit v2 の即時監査（10-04 未明・Submit の前の会話）で書いた。LB は 10-04 昼に出た。会話の記録が根拠 |

## 即時監査（agent・2026-10-04・N=8 × 24k と B の hybrid）

| 指摘 | 処置 |
|---|---|
| 「事前登録の go の線を越えた」は、同じ EN の事前登録（go は時間の費用込み・arm B の gross ≥ 5 は参考）に反する | 受け入れ → 本文を「go は未決（時間の費用待ち）」に直し、handoff・results の行も直した |
| 「hybrid でも 24k」の +3.0 は分解能の内側（CI −1.0〜+7.5）・反復の B2 では +1.67 で線の下 | 受け入れ → 「点推定では通過・seed の反復では線を割る（SOFT）」に限定 |
| net +6.92 は N=4・時間の圧力なしの値。運用点付近（24k × 1 対 12k × 2）の深さの利得は ~+1.5 で線の下 | 受け入れ → 本数 1/2/4 の net を併記。hybrid の 12h 配分はこの列で見積もる |
| ① +2.42 は線の直上（CI 0〜5.2・同票の割り方で動く）。「L4×4 は周を回すほど上がる」は運用点の外への外挿 | 受け入れ → 本文を限定 |
| ③ はトークン 1.8 倍の比較 | 受け入れ → 併記 |
| 照合外で押し出しうるのは 3 タスク（b99e7126 は予測なし） | 受け入れ → 4 → 3 に訂正 |
| crosscheck-b で 221dfab4 が両周打ち切り（v1 は 0・周の予算が短い）。24k 側に最大 ~1.0 有利な偏り | 受け入れ → runs 表と本文に記録。再照合は保留（ideas） |
| 「+1.66」は丸めの誤り（+1.67）・1 セッション目は ≥ 1.30h | 受け入れ → 訂正 |
| 照合外の 3 タスクを NVARC 照合に足せば上限の注記を外せる | 保留 → ideas（221dfab4 の再照合と一緒に・Kaggle 1 枠） |

## 即時監査（agent・2026-10-04・提出 commit の結果）

| 指摘 | 処置 |
|---|---|
| 280 tok/s は短いコンテキストの 2.5 分だけの値。eval 相当（16 本 × 18k）なら当てはめで ~214 → 1.8 本は上限寄り、中央は 1.2〜1.4 本 | 受け入れ → 本文を 1.2〜1.8 本・中央 ~1.4 に直した |
| 「各周の終わりの待ちで下がる」は機序が誤り（周の境に待ちは無い） | 受け入れ → 本文を訂正 |
| 「hidden の割引を入れて 6〜11pt」は割引の効果量モデルが無い | 受け入れ → 割引の数字を消し、完全転移の期待値（~9.5〜11.9pt）と分解能で読む形に替えた |
| 線 ≥ 10 / ≤ 3 を残すと、完全転移の期待値が線をまたぎ「間 = 部分転移」が機能しない。低い LB を混入に誤帰属しうる | 受け入れ → LB を見る前に読み方を改訂（≥ 6 矛盾しない・≤ 3 転移しない or 経路故障・間は判定不能） |
| KV は commit では最大 21.7% までしか使われておらず、rerun で preempt 0 の根拠にならない | 受け入れ → 「preempt 0 は commit の負荷での事実」に限定（速度の追試で KV のピークも見る） |
| 「Submit してよい」は rerun の経路（2 周目・deadline/grace・restart）が実機で未確認 | 受け入れ → 判定の範囲を「落ちる危険が低い」に限定し、未確認を明記 |
| eval のタスクで commit を回し、速度・KV・preempt を測る（~1.3h・クォータ ~2.6h） | 保留 → ideas へ（Kaggle 枠は同時 1 本・crosscheck-b と順番をユーザーに確認） |

### smoke

- 未実行

## 採否と考察

- 未実行

## 即時監査（agent・2026-10-03）

対象: 「Colab preflight の結論」「Colab eval120 の結果」。数値（oracle 12・top-2 12.67・false pass 11・抽出率・length 率・トークン）は一次データから独立に再計算されて一致した。

| 指摘 | 処置 |
|---|---|
| eval120 でも thinking の 96.3%（924/960）が予算で打ち切られている事実が本文に無い | 受け入れ → 表と「12/120 は打ち切った条件の値」を追記 |
| preflight の「惜しいプログラム」はセル誤り数が identity と同程度で、計器として不適 | 受け入れ → 撤回。②（差分を返して直させる）の根拠から外した。identity との差で測り直すのは ideas の当該項目に回す |
| oracle（タスク二値）と top-2（test input 分数）の単位が違う。層化 32 では 1.67 / 1.67 | 受け入れ → 両定義を併記・層化 32 の行を追加 |
| oracle@k の曲線は並び順の偶然を含む | 受け入れ → 不偏推定に置き換え |
| 「予想より多い」は CI が予想上端を含む。public eval → hidden の転移を疑う既存記録を引いていない | 受け入れ → 本文を弱め、guardrails を引用 |
| 「当てた」の定義（二値か分数か）が go/no-go の前に固定されていない | 受け入れ → 照合の前に gross / net の定義を固定 |
| guardrails「train 全一致を最優先する構造は維持してよい」と、train 全一致 22 タスク中 10 が誤答のみという結果の緊張 | 受け入れ → guardrails に 1 行の訂正リンク。採否は照合の net で決める |
| 「再開」は一度も動いていない（どちらも 1 セッション） | 保留 → 次の Colab run を途中で STOP → 再実行して確かめる（追加の units はほぼ 0） |
| 「ホスト RAM 176.9 GiB（Flash-Next の PLE を置ける）」は必要条件にすぎない | 受け入れ → 「起動は未確認」と読む（本文の記述は容量比の事実として残す） |

## 即時監査（agent・2026-10-03・照合と go/no-go）

数値（NVARC・hybrid・gross 4.67・net +3.92・押し出し −1.5・配線を逆にしても同値）は一次データから独立に再計算されて一致した。照合の 22 タスクは train 全一致のプログラムを持つタスクと完全に一致し、120 タスク全体の net = 22 タスクの net が成り立つ。

| 指摘 | 処置 |
|---|---|
| 「0.33 届かない」で NO-GO と読むのは分解能を超える。プログラム側の run 間ばらつきは未測定 | 受け入れ → 「点推定が線の下・分解能の内側」に書き換え、bootstrap の幅と票の内訳を追記 |
| gross の平均 1.5 は NVARC の選抜の取りこぼし（生成はしていた）で、新しい生成器の寄与は ~3.17 | 受け入れ → 帰属を追記。22 タスクでの NVARC の oracle − top-2（2.0 / 3.33）は guardrails の選抜の結論と緊張 → 保留: 120 タスクで NVARC の選抜の取りこぼしを測る追試を ideas へ |
| 「重なる 7 タスク」は 8 の誤り | 受け入れ → 訂正 |
| 再開条件「arm B で gross ≥ 5」は測れない形（22 外の当たりに NVARC 側が無い・A∪B か単独か未定・多重比較） | 受け入れ → arm B の gate を結果を見る前に書き直した |
| 注意書きの不足（NVARC は時間の圧力なし・NVARC の SFT checkpoint の混入も未確認・プログラム側 1 run） | 受け入れ → 解釈に追記。net +3.27pt は金線との差とほぼ同じなので優先度は下げない |
| 閾値 5 に効果量モデルが無い（experiment-method 違反） | 受け入れ → 本文に明記。次の判断は費用込みの net で行う |
| プログラム側の分散は別 seed の N=8 を 1 本回せば測れる | 保留 → arm B の結果を見てから（Colab の units の配分次第）。ideas へ |

## 即時監査（agent・2026-10-03・thinking 予算の A/B）

数値（トークン・top-2・oracle・train 全一致・false pass・打ち切り・length）は両 arm の tasks から独立に再計算されて一致した。両 arm の差は生成の設定（予算・max_tokens・窓）だけ。

| 指摘 | 処置 |
|---|---|
| hybrid が使うのはプログラムの 1 位。top-1 では差 +6.0（CI 1.0〜11.5）で、N=4 の同票による多数決の劣化が深さと交絡 | 受け入れ → 判定に範囲（プログラム単体の top-2）と top-1 を併記 |
| wall は B が 1.10 倍。「少ないトークン」は「少ない費用」ではない | 受け入れ → 併記。費用の判断は L4×4 の smoke で |
| 「天井はまだ見えていない」は打ち切り率からの外挿 | 受け入れ → 「12k → 24k は効いた。24k 超は未測定」に書き換え |
| gross を top-2 で数える定義の穴（attempt 2 の当たりを数える） | 受け入れ → `analyze_crosscheck.py` を top-1 に訂正（A の値は不変） |
| B の go の線が無い。既存 22 タスクでは B の net（+3.42）が A（+3.92）を下回る | 受け入れ → 追加照合の前に B の判定線（net_B − net_A ≥ +2）を固定 |
| B だけの当たりの多くが 4 本中 1 本で、大きさの分散が大きい（1 run） | 保留 → 別 seed の run（ideas の「プログラム側の run 間ばらつき」に統合） |
| 再開テストは今回も未実施 | 保留 → 次の Colab run で行う |
