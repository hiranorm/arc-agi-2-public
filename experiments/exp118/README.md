# exp118 — Flash-Next（Intel W4A16）の当たりの関門: h1 の 33 タスクで直答と 1 回書き（プログラム）を 1 本ずつ（Colab G4 × 2 本並列）【10-23 設計・生成器 v94・事前登録 → 実施前レビュー「修正後に投入」（🔴 0・🟡 5 を直した・CPU テスト 522 passed）→ 10-23 完了: **直答 raw 19.5（27B 18.25）・1 回書き oracle 16.0（27B 15.5）= 両方「間」・1 本の当たりは 27B と区別できない** → k1 は足さず **REAP ＋ L4×4 の軸を閉じる（SOFT）**】

> **2026-11-03 追記（1 行）**: 再開条件 ②③ は public 15 位の writeup で成立（Flash-Next の多ターン REPL agent 75.69・自作 engine で 1,100 tok/s。このノートは agent の様式を測っていない）→ [writeup-15th-flash-next-agent](../../wiki/research/competition/writeup-15th-flash-next-agent.md)

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp070](../exp070/README.md)（同じ重みを L4×4 で: PLE の patch で起動・KV 9.4 万トークン・1 本 6 tok/s・V ≈ 0.05〜0.09 → L4×4 では 27B のまま・SOFT・再開条件「1 枚の重み ≲ 12 GiB」）・[exp106](../exp106/README.md)（Spark の同じ形の関門・h1 の対照の選び方）・[exp008](../exp008/README.md)（Flash-Next の medium 24k が training で 1 本 ~9.7k・190 中 151 タスクに正解のプログラム）・ideas「Flash-Next の REAP 版を L4×4 に」（10-23 の机上: REAP-288 で 1 枚 ~12.2 GiB・帯域の上では同時本数を積めれば 27B と並ぶ）
> 方向: ユーザー（10-23）「大きいモデルを削る方で Flash-Next を REAP するのは可能か」→「速度不利が払拭できないか」→（最初の関門は当たり）→「作って。一度 train データで話した通り、プログラム作成も強い可能性があるので、両方見たい」
> 既存記録の grep（`grep -rln -i "flash-next\|flashnext\|REAP" wiki/experiments/ experiments/*/README.md <memory>/`）: exp007 / exp008（training のプログラム・27B と同じタスクで比べていない）・exp010（vLLM 0.30 で起動せず）・exp070（L4×4・易しい 2 本だけ当たり）・ideas（10-23 の REAP の 2 項）= **Flash-Next の ARC-AGI-2 の eval の当たりは一度も測っていない**

## 目的

REAP ＋ 量子化 ＋ L4×4 の速さの測定（数日・Kaggle のクォータ）に投資する前に、**Flash-Next の 1 本の当たりが 27B より十分に高いか**を安く確かめる。速さが帯域の上限まで並んでも、当たりが 27B と同じなら同点にしかならない（ideas 10-23）。プログラム（1 回書き）は train で検証して選べるので、直答と別の候補の生成器になりうる（exp008 の training の 151 / 190）→ 両方を測る

## 設計（生成器 `experiments/exp007/build_colab.py` v94・ARM "flashnext"）

- **重み**: HF `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`（revision `4c67bf6` 固定・29 ファイル 168.8 GiB・W4A16・PLE は BF16）= exp070 と ARC3 の本番と同じ重み（ARC3 は Kaggle の写し `dfranzen/...` を使う）。REAP した版はこれより当たりが下がる側 = **この関門は REAP 版の上限**
- **環境**: vLLM 0.30.0（27B と同じ Kaggle の wheelhouse の venv）＋ **exp070 の PLE の patch**（`vllm/models/qwen4_exp/nvidia/ngram_embedding.py` の量子化の分岐に「INCConfig → 量子化なし」の 1 分岐・印 1 か所を assert・冪等・pyc を消す・文字列は exp070 と同じことをテストで照合）。PLE は CPU（`VLLM_PLE_CPU_OFFLOAD=1`・~95 GiB・G4 のホスト 177 GiB）
- **サーバ**: TP1・util 0.92・batched tokens 8192（27B の Colab と同じ・exp070 は 4096 / util 0.93〜0.95）・`--dtype bfloat16`・prefix cache・qwen3 の reasoning parser・content format は既定（対照と同じ・exp070 の openai は付けない）・**KV は auto（BF16）**（ARC3 の記録: vLLM の経路の Flash-Next は「QSA requires BF16 KV」）・同時 16（KV が縛る見込み）・variant は graph → FULL_DECODE_ONLY → eager（速さは関門でない・どれで動いたかは env に残る）
- **未検証の経路**: exp070 で生成まで通ったのは **eager × 窓 65,536 × TP4** だけ。graph の variant（PLE の pinned の lookup を CUDA graph で回す）と G4（sm_120）・TP1 の backend はこのプロジェクトで初めて → preflight に**答えの中身（2, 3, 5 の並び）と ~3k トークンの先頭の合言葉（3 seed で 2 回以上）**を足した（壊れていれば投入の前に止まる）
- **要求**: 27B の対照と同じ（`chat_template_kwargs.reasoning_effort` xhigh ＋ `thinking_token_budget` 61,440・1 要求 65,536・温度 1.0・top_p 0.95・top_k 20・公式の直答のプロンプト）。preflight（思考が reasoning に分かれ・予算 64 で止まり・content が空でない）は直答と 1 回書きの両方
- **DL**: HF からファイルごと（展開なし）・install の後に uv の cache を消し Xet の chunk cache を 0 にして、その時点の /content の空きが「残り ＋ 5 GiB」未満なら DL の前に止める（G4 の初期の空き 193 GiB に対して 169 GiB・venv などの大きさは env の `du_before_dl` に残す）。ホスト RAM の関門は 140 GiB（PLE の 95.4 GiB の pinned が 2 のべきに丸められると ~128）

| PRESET（notebook `experiments/exp118/notebooks/`） | 中身 | 対照（既存・回し直さない） | 対照との差 |
|---|---|---|---|
| `s65h1_direct_fnext_k0`（`exp118_fnext_direct_colab_v94.ipynb`） | 直答・1 本（k0）・解析のやり直し 2 | 27B の直答 xhigh 61k の k1 / k2（`exp053/runs/colab/strat65h1_q27b_direct_xhigh_t61k_k{1,2}_v1`・raw 17.0 / 19.5 = 平均 **18.25**）。k0 は h1 の層を決めた引きなので使わない（VN001・exp106 と同じ） | RUN_ID・k（0）・腕・重み・KV（BF16 対 FP8）・同時（16 対 32）・保存先・G4 の指定・MAX_HOURS（テストで確認） |
| `s65h1_oneshot_fnext_k0`（`exp118_fnext_oneshot_colab_v94.ipynb`） | 1 回書き（`transform` を書かせて train で検証）・1 本（k0） | 27B の 1 回書き xhigh 61k（`exp007/runs/colab/strat65h1_q27b_n2_t61k_xhigh_fp8kv_v1`・1 本の oracle k0 17 / k1 14 = 平均 **15.5**） | RUN_ID・本数（1）・MAX_HOURS（6.0）・腕・重み・KV・同時・保存先・G4 の指定 |

- 参考の並び（判定に使わない）: Spark の h1（exp106: 直答 1 本の当たり 0.435・1 回書きの 1 本の oracle 3〜6）・27B の INT4 W4A16 の h1（exp067・4 bit の目減りの目安）
- 結果: `experiments/exp118/runs/colab/<RUN_ID>/`（`strat65h1_fnext_direct_xhigh_t61k_v1`・`strat65h1_fnext_oneshot_xhigh_t61k_v1`）
- 回し方: G4 で 2 本並列（別の notebook）。終わらなければ同じ notebook で再開（済んだタスクは飛ばす・ただし解放で /content が消えるので DL と起動 ~30 分を払い直す）。**33 タスクが揃うまで読まない**
- **費用の見込み**（実施前レビューで引き直し）: DL 169 GiB（HF の実測 ~330 MB/s で ~9 分）＋ 起動 10〜20 分 ＋ 生成: 直答 **46 test input** × ~55k × 1.1 ≈ 280 万トークン・1 回書き 33 タスク × ~50k ≈ 170 万トークン。G4 の vLLM の経路の速さは未測定（ARC3 の SGLang の別の経路で同時 10 本 ~700 tok/s・こちらは MTP なし・同時は KV で ~3〜10 本）→ 200〜400 tok/s なら直答 ~2.5〜4.5h・1 回書き ~1.7〜3h ≈ **1 本 ~20〜45 units・2 本で ~40〜80 units**（MAX_HOURS 6.0 で 1 本 ~53 units が上限）。`.claude/rules/arc2.md` の「Colab は 1 本 ~15 units」を超える（モデルが大きい・ユーザーが両方の形を指定）
- **速さの見切り（事前登録）**: 起動から 30 分後の `progress.json` の `tok_s` が **< 80 tok/s**（exp070 の L4 の eager 級）なら STOP を置いて止め、記録して相談する（その速さでは 1 セッションで数タスクしか揃わない）
- CPU テスト: `python3 experiments/exp007/test_exp007.py` → **522 passed**（v94 で追加 16: PRESET 2 本と対照の差・重みの定数・設定のセル → PLAN が 4 本で通り RCFG の差は腕・重み・本数・同時・KV・記録の項だけ（extras の chain・sampling・予算は同じ）・サーバの引数・禁止の組（FP8 KV・effort・revision・game）は PLAN で止まる・PLE の patch を vLLM 0.30.0 の実物（exp070 の fixture）に 2 回当てて patched → already・文字列が exp070 と同じ・preflight と DL の検査の分岐・notebook 2 本）

## 実施前レビュー（pre-run-reviewer・2026-10-23）

- 判定「修正後に投入」・🔴 0・🟡 5・🟢 3 → 🟡 は全部直した（テスト 522 passed・notebook を作り直した）
  - ①DL の前の空きの関門（181 GiB）を install の後に割る恐れ（余裕 ~0〜5 GiB）→ uv の cache を消す・Xet の cache 0・余白 12 → 5・du を env に
  - ②未検証の graph の経路で PLE が壊れても preflight を通る → 答えの中身（2, 3, 5）と ~3k の合言葉を flashnext にも
  - ③`--chat-template-content-format openai` は 1 回書きの system を list に包む（exp070 は user だけの直答でしか通っていない）→ 外した（対照と同じ auto）
  - ④MAX_HOURS 4.0 では 46 test input が 1 セッションで揃わない公算 → 6.0・費用を 46 で引き直し・「33 が揃うまで読まない」
  - ⑤速さの関門が無い → 30 分後の tok/s < 80 で止めて相談（事前登録に足した）
- 🟢 → 直した: ホスト RAM の関門 110 → 140（pinned の丸め）。EN の「~38 test input」→ 46。→ 記録だけ: 同時 16 は KV が 3〜5 本ぶんなら preemption が続く（起動ログの `Maximum concurrency` を見て、再開するなら 8 に下げる）
- 確かめられなかった点（未検証として扱う）: install の後の実際の空き・G4 × TP1 で Flash-Next の attention / indexer / Marlin MoE が起動するか・graph での PLE の lookup・template が `reasoning_effort: xhigh` を描画に使うか（exp070 は拒否されないまで）・TP1 の KV の実容量と tok/s・HF の版と Kaggle の写し（exp070・ARC3）が同じテンソルか

## 事前登録（2026-10-23・回す前）

**読みの単位**: 1 本の当たり（33 タスク・タスクの点 = test input の平均）。1 本の SD は ~2.5〜3 タスク（27B の k1 17.0 対 k2 19.5）→ **差 3 タスク未満は読まない**

- **主（直答）**: Flash-Next の raw（k0）を 27B の 18.25 と比べる
  - **raw ≥ 21.5**（+3.25・~1.2 倍）→ GO（REAP 版の量子化 → L4×4 の速さの測定へ）
  - **raw ≤ 18.25** → この軸の直答は NO
  - 間 → k1 を足して 2 本の平均で読む（相談）
- **主（1 回書き）**: Flash-Next の 1 本の oracle（train 全一致かつ test 正解のタスク数）を 27B の 15.5 と比べる
  - **oracle ≥ 19**（+3.5）→ GO（プログラムを直答と別の候補の生成器として、REAP 版の L4 の設計に入れる）
  - **oracle ≤ 15.5** → この軸の 1 回書きは NO
  - 間 → k1 を足す（相談）
- **全体**: どちらかが GO → REAP の段（REAP-288 の bf16 から W4A16 を作る・L4×4 で graph ＋ 同時本数 ＋ tok/s）に進む。両方 NO → **Flash-Next の REAP の軸は閉じる（SOFT・適用範囲「Intel W4A16・vLLM 0.30 ＋ PLE の patch・xhigh 61k・h1」）**
- **副（判定にしない・全部 dump）**: 1 test input のトークン（exp008 の 1 本 ~9.7k = 短く解くなら実効の速さは上）・思考の上限に当たった率・自然に終えた本の当たり・解析の率・**予算で思考を切った後に content で推論を続けて答えを出さない率**（exp070 の短い確かめで見えた・当たりを下げる経路）・G4 の生成 tok/s と KV のトークン・どの variant で起動したか・extras_idx・1 回書きの false pass（train 全一致で test 外れ）・タスクごとの 27B との 2×2

**この計器に負けうる経路は写るか**: 写る —— 当たりが低い・予算の後に答えない（解析の率と content の中身）・4 bit の目減り（27B の INT4 の並びで見る）・起動しない（PLE の patch・ホストの RAM・ディスク）。**写らないもの**: REAP の目減り（この重みは刈り込む前 = 上限）・L4×4 の速さ・hidden・**public eval の混入**（Flash-Next の学習データは不明 → 高く出る向き。進むなら hidden の検算 = 提出が要る）・SGLang（ARC3 の経路）との当たりの差

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| Colab G4 `strat65h1_fnext_direct_xhigh_t61k_v1` | 直答 × k0 | **完了**（33 / 33・46 test input・1.82h・~16.2 units・variant 0 = graph） |
| Colab G4 `strat65h1_fnext_oneshot_xhigh_t61k_v1` | 1 回書き × k0 | **完了**（33 / 33・1.41h・~12.6 units・variant 0 = graph） |

## 結果 1: 1 回書き（10-23・`python3 experiments/exp118/analyze.py oneshot` → [analysis/oneshot.json](analysis/oneshot.json)）

- **起動**: variant 0（graph）・PLE の patch 済み・DL 525 s・起動 660 s・KV 575,232 トークン（1 要求 86,016 で同時 6.69 本）・G4 = RTX PRO 6000 Blackwell
- **oracle 16.0**（全 test input 正解 16 タスク・train 全一致 18・false pass 2 = dbff022c / 78332cb0）対 **27B の 1 本 17.0 / 14.0 = 平均 15.5** → **差 +0.5**（事前登録の読みの単位 3 タスク未満）
- 事前登録の区分は「間」（15.5 < 16.0 < 19）= **k1 を足すか相談**。ただし GO（2 本の平均 ≥ 19）には k1 が **≥ 22** 必要で、27B の 1 本の最大 17 を 5 上回る値 → 足しても GO に届く公算は低い（推測・効果量の上の算術）
- 副: 1 本のトークン 57,026（27B 56,490 / 58,865 と同じ・**思考の予算で切られた本 22 / 33 対 27B 21 / 23 = 予算が縛った値**。exp008 の ~9.7k は training・medium 24k で母集団と effort の 2 因子が違う = 「短く解く」性質の有無はここからは言えない）・窓の length 0（27B 1 / 4）・抽出 32 / 33
- タスクの 2×2（Flash-Next の 1 本 対 27B の 2 本のどちらか）: 両方 14・Flash-Next だけ 2（332f06d7・e8686506）・27B だけ 8・どちらも 0 が 9（27B は 2 本ぶん = 比べ方が 27B に有利）
- **速さ（判定にしない・即時監査で訂正）**: 同時本数の帯で切ると、running 16〜19 で Flash-Next **683** 対 27B **353** tok/s（~1.9 倍）。27B が並ぶのは running ≥ 32（638）で、Flash-Next は max_num_seqs 16 と KV（BF16・575k トークン）で 16 本に止まる = **同じ同時本数なら Flash-Next が ~1.8〜1.9 倍速い・飽和した総量は同じ桁**（運用点が同時本数・KV の型で違う）。L4×4 の速さは写らない（REAP 版でないと載らない）

## 結果 2: 直答（10-23・`python3 experiments/exp118/analyze.py direct` → [analysis/direct.json](analysis/direct.json)）

- **raw 19.5**（全 test input 正解 18 タスク・どれか 21）対 **27B の k1 17.0 / k2 19.5 = 平均 18.25** → **差 +1.25**（読みの単位 3 タスク未満）= 区分は「間」（18.25 < 19.5 < 21.5）
- GO（2 本の平均 ≥ 21.5）には k1 が **≥ 23.5** 必要（27B の 1 本の最大 19.5 を 4 上回る）→ 足しても GO に届く公算は低い（推測・算術）
- **解析できない 4 / 46 test input**（解析の率 0.909 対 27B 0.985 / 1.0）。4 件とも思考が予算 61,439 で 2 回切られ（やり直し込み）、うち 3 件は content が 76〜375 字で finish=stop（生の例 800d221b: content が `[[3, 3, 3, …, 6, 6,` の途中で止まる = 予算で切られた後に盤面を書き始めて EOS）・1 件は content で推論を続けて length。**4 件とも 27B も 2 本とも外したタスク**（13e47133 × 2・332f06d7・800d221b）→ この経路の損は raw にはほぼ写らない
- **思考の予算で切られた test input 18 / 46**（最後の試行の思考 ≥ 61,439）対 27B 14 / 14・**切られなかった試行の当たり 0.893（28 件）対 27B 0.719（32）/ 0.750（32）**（Flash-Next は切られない件数が少ない = 易しい側への選抜込み・質の差として読まない）。予算 61k が Flash-Next の当たりを縛っている公算（事前登録の「写らないもの」に無かった経路）。窓の length の率 0.015（27B 0.015 / 0）・finish≠length の当たり 0.600（45）対 0.533 / 0.543
- 1 試行のトークン **55,802 対 27B 46,412 / 47,543（+18〜20%）**（タスクあたりは 77,785 対 64,695 / 66,272・差は test input 数 46 / 33 の換算で、どちらもやり直し込み）。やり直しが起きた試行 7 対 2 / 2
- タスクの 2×2（Flash-Next の 1 本 対 27B の 2 本のどちらか）: 両方 19・Flash-Next だけ 2（62593bfd・e376de54）・27B だけ 5・どちらも 0 が 7
- **別のモデルの 2 本目の多様さは 27B の 2 本目と区別できない**: 2 本の oracle（test input のどれかの本が正解）は Flash-Next ＋ 27B の k1 / k2 が 22.5 / 23.5（平均 23.0）・27B の k1 ＋ k2 が 23.0（1 回書きも 21.0 / 20.0 対 21.0）
- 速さ（判定にしない）: running 16〜19 で 681 対 27B 380 / 356・27B の running ≥ 32 は 730 / 735。生成の経過は Flash-Next 84.2 分（257 万トークン）対 27B 108.9 / 110.6 分（213 / 219 万）

## 判定（10-23）

- **直答・1 回書きとも事前登録の「間」**（+1.25 / +0.5・どちらも読みの単位の中）。事前登録の処置は「k1 を足す（相談）」
- 読み: **Flash-Next の 1 本の当たりは h1 で 27B と区別できない**（両方の形・paired bootstrap の 95% CI は直答 [−2.75, +5.25]・1 回書き [−4.5, +5.5] = 0 も GO の差も含む）。2 本の平均で読むなら（事前登録は「2 本の平均で読む」までで線は未記入）、GO と同じ線には k1 が 27B のどの 1 本より 4〜5 タスク上でなければならない
- 含意（推測）: **当たりの上積みは示されなかった**（否定ではない）。この重みは REAP の前で、REAP と自前の W4A16 が当たりを上げない前提なら上限。**価値が残るのは速さ**: G4 では同じ同時本数で ~1.8〜1.9 倍速い（即時監査で訂正・最初は「同じ」と書いた）。L4×4 の KV が縛る運用点で 1 本あたりの速さが効くかは未測定
- 「Flash-Next を教師に正解のプログラムを 4B / 9B に」（ideas）: eval h1・xhigh 61k では 1 回書きの当たりが 27B と区別できない。教師の用途（training・medium の短い本）とは点が違う = 外挿（license の不確かさは別の理由として残る）
- **k1 は足さない**（10-23・ユーザー「足さずでいいと私も思う」）→ **Flash-Next の REAP ＋ L4×4 の軸を閉じる（SOFT）**
  - 適用範囲: Intel W4A16（REAP の前の重み）・vLLM 0.30 ＋ PLE の patch・xhigh 61k・直答と 1 回書き・h1 の 33 タスク・1 本ずつ
  - 根拠: 1 本の当たりが 27B と読みの単位の中（+1.25 / +0.5）・GO には k1 が 27B のどの 1 本より 4〜5 タスク上でなければならない・別のモデルの 2 本目の多様さも区別できない・REAP は当たりを下げる側
  - **即時監査の後の注記**: 閉じる判断はユーザーに「速さも 27B と同じ」と伝えた上でのもの。同じ同時本数で ~1.8〜1.9 倍と訂正した → **再開条件 ② が生きた問い**（下の相談）
  - **未立証の問い / 再開条件**: ①k1（〜k3）を足して 2〜4 本の平均が 27B ＋ 3 以上（直答 ≥ 21.5）なら再開（今回の 1 本は真の値の下振れの可能性が残る）②L4×4 で Flash-Next（REAP 版）が 27B の 1.3 倍以上の tok/s で回ると示されたとき（同じ当たりでも被覆で勝つ）③hidden で Flash-Next の解法の LB（ARC3 の受賞解法の類）が 27B の系統より高いと分かったとき
- 「見送った選択肢」: k1 を足す（ideas の 10-23 の行）

## 即時監査（agent・2026-10-23）

| 指摘 | 処置 |
|---|---|
| 速さ「27B と同じ」は同時本数の違う点（8+ 対 24+）の比較。同じ帯（16〜19）では Flash-Next 681〜683 対 27B 353〜380 = ~1.9 倍・飽和の総量は同じ桁 | **受け入れ**: 結果 1 / 2・判定・results・ideas を直した。閉じる判断の根拠の片方だったので、ユーザーに伝え直す |
| 「上限に当たった率」が窓の length しか数えていない（事前登録は思考の上限） | **受け入れ**: analyze.py に思考の予算の打ち切り（最後の試行の思考 ≥ 61,439）と、切られなかった試行の当たりの列を足した（直答 18 / 46・0.893 / 28・agent の数え方では 19 / 0.889 = 定義の差）。予算が Flash-Next を縛る経路を本文に |
| 「1 test input のトークン 55,802 対 64,695」は単位が違う・「やり直し込み」のラベルが誤り | **受け入れ**: 1 試行で 55,802 対 46,412 / 47,543（+18〜20%）に直した |
| 1 回書きの「短く解く利点は無い」は母集団と effort の 2 因子が違う外挿 | **受け入れ**: 「ここからは言えない」に |
| 「別のモデルの 2 本目は多様さを足さない」は強い | **受け入れ**: 「区別できない」に |
| 「当たりの上積みでは正当化されない」は CI が GO を含むので強い | **受け入れ**: 「示されなかった」に |
| GO の 2 本平均の線は事前登録に未記入・SD ~2.5〜3 は 2 本の差そのもの | **受け入れ**（記録）: 判定に注記。k1 を回すなら線を先に書く |
| 「REAP 版の上限」は量子化の手順が違うので前提つき | **受け入れ**: 判定に前提を書いた |
| 「教師として 27B に勝る点は見えない」は用途の点への外挿 | **受け入れ**: 判定と ideas を直した |
| 設計の「util 0.92・batched 8192 は 27B と同じ」は誤り（27B は 0.90・指定なし）・対照の表に direct_sha の違いが漏れ（prompt_tokens 46 / 46 一致） | **受け入れ**（記録）: ここに残す。当たりへの影響は小さい見込み・速さの比較には入る |
| 解析失敗 3 件の finish=stop がモデルの EOS かハーネス側か未確認 | **保留**: 生のトークン id は無い。Flash-Next を再び回すときに logprobs か stop_reason を保存 |
| 事前登録で「写る」とした 4 bit の目減り（27B の INT4 の並び）を照合していない | **保留**: 判定に効かない（どちらも間）。再開するときに exp067 と並べる |

## 机上の見積もり: REAP-288 の W4A16 を L4×4 に載せたら（10-23・ユーザー「机上の見積もりから」・GPU 0）

| 項 | 値 | 出どころ |
|---|---|---|
| GPU 側の重み（Intel W4A16・TP1） | 68.72 GiB | この run の vLLM ログ（Model loading took） |
| うち routed expert | ~56 GiB（~82%） | ideas 10-23 の内訳（73.4 中 ~60）の比 |
| REAP-288 の GPU 側 | 56 × 288 / 512 ＋ 12.5 ≈ **44 GiB** → TP4 で 11.0 ＋ 複製の上乗せ 1.44（exp070: 18.62 − 68.72 / 4）≈ **12.5 GiB / 枚** | 計算 |
| L4 1 枚の重み ＋ KV の枠（util 0.92） | ~18.9 GiB（27B: 重み 7.36 ＋ KV 11.5） | exp070 |
| → Flash-Next の KV | ~6.4 GiB / 枚 | 計算 |
| KV / トークン / 枚（BF16・TP4 で KV head 2 を複製） | 14.2 KiB（exp070: 1.27 GiB = 93,723 トークン・G4 の TP1 は 28.9 KiB = 15.85 GiB / 575,232） | exp070・この run |
| → KV のトークン | **~47 万**（27B の 1,235,423 の 38%）。FP8 KV は使えない見込み（ARC3 の記録「QSA requires BF16 KV」） | 計算 |
| 同時本数 | 27B は 21 本 = 1 本 ~5.9 万の枠 → Flash-Next は 47 万 ÷ 5.9 万 × (47k / 55.8k のトークン比) ≈ **~7 本** | 計算 |
| 1 本の速さ | G4 で同時 4〜11 本のとき 48〜58 tok/s（27B の G4 は同時 20〜31 で ~20）。27B の L4×4 / G4 の比 ≈ (19.5 ÷ MTP 1.4) ÷ 20 ≈ 0.7 を当てて **~34〜41 tok/s** | この run・exp053・exp068 |
| 総量 | 7 本 × 34〜41 ≈ 240〜290 tok/s → 1 試行のトークン +18% を引いて 27B 換算 **~200〜245 対 27B 409（MTP 2 込み）** = **V ≈ 0.5〜0.6**。Flash-Next の MTP が vLLM 0.30 で効いて ×1.4 なら **0.7〜0.84** | 計算 |
| 差し引くもの | REAP の目減り（未測定）・読み込み: 重み 44 GiB ＋ PLE 95 GiB を今の遅いストレージで（exp117: 27B の 28.75 GiB に ~20 分）→ ~95 分 対 27B ~20 分 = 12h の ~−10%・ホストの RAM（exp070: PLE の pinned で cgroup 172.3 / 173 GiB）・PCIe の EP の通信（G4 の比 0.7 は TP の 27B の値で、MoE の all-to-all は未測定） | exp117・exp070 |

- **読み: 楽観側でも V ≈ 0.84 < 1**。G4 で見えた「同じ同時本数で ~1.9 倍」は、L4×4 では KV が同時本数を 1/3 に縛ることで打ち消される（KV の枠が 27B の ~0.56 倍 ＋ 1 トークンあたりのバイトが 27B の FP8 の ~1.45 倍 = BF16 しか使えないため）
- **閉じたまま（SOFT）**。再開条件に足す: FP8 KV が Flash-Next の経路で使える（KV ×2 → 同時 ~14 本・V ≈ 1.0〜1.7）と分かったとき・REAP-176 級（1 枚 ~8 GiB）の当たりが REAP-288 と同じと示されたとき
