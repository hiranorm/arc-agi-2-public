# exp026 — 27B を NVARC の推論の形で（TTT なし・思考なし・8 view・尤度で選ぶ）: 層別 65 タスク（Colab G4）【完了・見送り（SOFT）—— 測ったのは主に「思考なしモードで本文に考えを書き 8k で切れる」腕。即答は自発的な 60 view で 0 / 60・強制した即答は未測定】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp019](../exp019/README.md)（直答 = 公式の形・プロンプトと解析はここと同じ）・[exp022](../exp022/README.md)（直答の正解は 4〜6 万トークンの思考から出る・上限で強制的に答えさせた本は 6〜11%）・[exp023](../exp023/README.md)（層別 65 タスク・層の重み）・[AN004](../../wiki/analysis/AN004-2026-10-08-nvarc-pool-qwen-select.md)（NVARC の外れの 86% は正解がプールに無い）

## 背景と目的

- ユーザー（2026-10-10）「NVARC の test time tuning なしの Qwen3.8 27B ってどうなんだろう？ シンプルで試してないよね」→ ideas に転記 →「preset を作って進めて。軽く検証して見ておこう」
- NVARC の推論は「思考なしでグリッドを直接出す → 8 view（回転・転置・色の置換）で候補を集める → 候補を 8 view の尤度で採点して top-2」。NVARC の強さは 325 万サンプルの SFT と per-task の TTT から来る。ここではそのどちらも無い素の 27B に、推論の形だけを当てる
- 事前の見立ては低い: 公式 LB の Qwen3.8-27B は effort None（思考なし）で **public eval 2.5%・semi-private 1.5%**（[qwen38-effort](../../wiki/research/external/qwen38-effort-2026-10.md)）。8 view の票と尤度でどこまで上がるかが問い
- それでも測る理由: 費用が小さい（1 view 数百〜3k トークン・思考なし）。直答や 1 回書きが取らないタスクを取るなら、hybrid でほぼ時間を使わない部品になる。尤度の採点が効くなら、直答・1 回書きの候補の選び直しにも使える
- TTT は L4 の 27B では回らない。NVARC の DFS は KV の巻き戻しが前提で、Gated DeltaNet の hybrid では使えない（[small-model-training-2026-10b](../../wiki/research/external/small-model-training-2026-10b.md)）→ view ごとに greedy の 1 本 ＋ vLLM の prompt_logprobs で採点、に置き換える

## 設計（v30）

- **タスク**: 層別 65 タスク（`task_sets/strat65_v1.json`・exp023 と同じ・T 36 / S 16 / F 13・重み T 1.0 / S 1.94 / F 4.08）。test input 89・要求 712
  - h1（33）にしない理由（10-10 ユーザーの問いに答えて追記）: 思考なしは 1 タスクが軽い（65 でも G4 1.5〜2.5h・主は採点）。当たりは ~2.5% の見込みで、33 では 0〜1 件・F 層の 1 件（h1 では重み 7.6）で推定が跳ねる。ユーザー「費用が安いなら今のままでいい」→ 65 のまま（見送った h1 は ideas）
- **生成**: 27B FP8（vLLM 0.30・G4 1 枚・FP8 KV・同時 32）。chat template の `enable_thinking: False`（生成の頭が `<think>\n\n</think>\n\n`）。**400 が返っても思考ありに落とさない**（extras は 1 つだけ）。greedy（temperature 0）・max_tokens 8192。プロンプトは exp019 の直答と同じ公式の形（グリッドは JSON・view 0 は一字一句同じ）。解析も同じ（boxed → 末尾の JSON）
- **8 view**: D4（転置の有無 × 時計回り 0〜3 回）× 色の置換（1〜9 を並べ替え・0 は固定・view 0 は恒等・置換は crc32(タスク:view) で決まる）。train の入出力と test の入力を写して投げ、答えを逆変換して元の向き・色に戻す。同じ答えを 1 つの候補にまとめる
- **採点**: 候補が 3 つ以上の test だけ（2 つ以下なら top-2 の集合は採点で変わらない）、候補ごとに、8 view それぞれで「その view のプロンプト（生成と同じ描画）＋ 変換した候補の JSON」の対数尤度（`/v1/completions` の `prompt_logprobs`）を足す（NVARC の 8 view の再スコアに相当・EOS は含めない）
- **top-2 は 3 通り全部残す**: score（尤度の和）/ vote（票 → 尤度）/ view0（view 0 の 1 本 = 思考なしの直答 1 試行）。oracle（候補のどれかが正解）も
- **preflight**（起動後・止める条件）: ①最長の view のプロンプト ＋ 8192 が窓に収まる ②生成の頭が空の思考ブロック（`/detokenize` で末尾が `</think>`）・出力が返る ②' 生成の prompt_tokens が `/tokenize`（思考なし）の数と一致（止める）③採点: 最小のタスクと**最長の view のプロンプト**の両方で尤度が負、その後 `/health` が 200（落ちていれば止める）—— **③の尤度が通らなければ止めずに採点なしで回す**（票と view 0 だけで主の問いは読める・env の `nothink_preflight.score_ok`・行の `score_ok`・summary の `tests_need_score_full` に残る。採点の欠けた test があれば、判定は score ではなく vote で出す）
- 窓 40,960（最長のプロンプト 23,135 文字 ＋ 512 ＋ 8,192）。prefill の chunk は 2,048（`--max-num-batched-tokens`・prompt_logprobs の一時領域を抑える）。MAX_HOURS 3.5（install と重み ~25 分 ＋ 生成 ~20 分 ＋ 採点 ~45〜120 分: prompt_logprobs は prefix cache を読まない見込みで、候補ごとにプロンプトを丸ごと prefill し直す。test ごとの採点の wall を行に残して検算する）
- notebook: `notebooks/exp007_colab_v30_s65_nothink_v8.ipynb`（PRESET `s65_nothink_v8`・RUN_ID `strat65_q27b_nothink_v8_greedy_v1`・結果は `exp026/runs/colab/`）
- コード: [nothink.py](nothink.py)（view・生成・採点・集計）・解析 [analyze_nothink.py](analyze_nothink.py)（→ `runs/nothink.json`・偽の run で通した）・[build_colab.py](../exp007/build_colab.py) の MODE "nothink"・テスト [test_exp026.py](test_exp026.py)（27・偽のサーバで 8 view → 逆変換 → 票と尤度 → 集計・採点の 400・通信エラー）・exp007 の CPU テスト 253

## 事前登録（2026-10-10・回す前）

- （レビュー後の追記）判定の score は「採点が要る test の全候補に尤度が付いた」ときだけ使う。欠けがあれば同じ閾値を vote に当てる（`analyze_nothink.py` の `verdict_key`）

> 既存記録の grep（`grep -rln -E "nothink|思考なし|enable_thinking|8 view|prompt_logprobs" wiki/ experiments/*/README.md <memory>/`）: AN003〜AN006・exp014（NVARC 側の 8 views）・public-notebook・ideas（この案の転記）。27B を思考なしで回した記録・27B の尤度で候補を採点した記録は無い

- **主の指標**: 120 タスクへの推定 = Σ（層の重み × タスクの点）。タスクの点は test input ごとの正解の平均（公式の採点）。区間は層の中でタスクを復元抽出する bootstrap の 5〜95%（exp023 と同じ）
- **比べる相手**（同じタスクの既存の run・新しく回さない）: 直答 xhigh 61k 1 試行（exp020 の rest88a/b ＋ exp023 の h1 の rep32 側 —— h2 ∩ rep32 の 11 タスクは直答の run が無い）・1 回書き xhigh 61k × 2（h1 のみ）と 24k × 2（h1 のみ —— rest88 の 24k の run は tasks が手元に無い・即時監査）
- **判定**:
  - **部品の候補（hybrid で検討する）**: score の top-2 が 120 推定で **≥ 6**（公式の None の 2.5% ≈ 3 の 2 倍）**かつ**、直答 xhigh の run があるタスクで「直答 xhigh が外し、ここが当てる」タスクが **≥ 2**（ものさしの規則「2 タスク未満は読まない」）
  - **見送り（SOFT）**: score の top-2 が 120 推定で **< 3**、または直答 xhigh が外すタスクを 1 つも取らない。適用範囲は「SFT・TTT なしの素の 27B・greedy・JSON の形」。再開条件は下
  - その間: 記述だけ（追加の判断は結果を見てユーザーと）
  - 分解能の注意: F 層の 1 タスクは重み 4.08 で、1 つ当たるだけで推定が 4 動く（偽の run で解析を通したとき、生の 2 タスクで 5.08）。だから 120 推定だけで決めず、生のタスク数の条件（直答 xhigh が外すタスクを ≥ 2）を並べる
- **副（判定に使わない）**: 尤度は票より選べているか（score と vote の top-2・oracle との差）・view0 と公式の None（2.5%）の比較・view ごとの当たり（view_pass）・解析率・長さで切れた率・思考が漏れていないか（`reasoning_nonempty`・`parse_from_reasoning`）・1 タスクのトークン（L4 での費用の見込み）・層ごとの内訳
- **この計器に写らない負け筋**: greedy の 1 本では、NVARC の DFS が拾う「確率の高い第 2 候補」が出ない（oracle が過小）。JSON の形は NVARC の詰めた形と違う。どちらも「素の 27B が弱い」と読む向きに効く → 見送りの判定は SOFT に留める
- **再開条件**（見送りのとき）: ①27B を NVARC の形式で SFT した重みが手に入る ②view ごとに複数の候補（beam・サンプリング）を出すと oracle が 2 タスク以上動く ③尤度の採点が直答・1 回書きの候補の選び直しで効く（別の実験）

## 実施前レビュー

- pre-run-reviewer（2026-10-10）: **修正後に投入・🔴 1・🟡 4・🟢 2 → 全部直した**（CPU テスト exp026 27 / exp007 253）
  - 🔴 採点の preflight が最小のタスク（2.5k 文字）だけ → 本番は LPT で 3 本目に最長 23k を採点。prompt_logprobs は chunk × 全語彙の logits を作り、既定 8,192 の chunk では gpu-memory-utilization の外の余り（~9 GB）を超えうる（OOM は推定・未確認）→ chunk を 2,048 に・最長の view でも採点して `/health` を確かめる
  - 🟡 採点の時間（prefix cache を読まない見込みで 44〜125 分）→ 候補 ≤ 2 は飛ばす・MAX_HOURS 3.5・test ごとの wall を記録／採点なしで score が view 順になる → 尤度が無ければ vote の順・解析は欠けがあれば vote で判定／思考ありの描画で走っても止まらない → 生成の prompt_tokens と思考なしの描画の一致を止める条件に／採点の通信エラーで生成ごと捨てる → 2 回やり直して score None で保存
  - 🟢 行に score_ok・候補に答えのトークン数（answer_tokens）
  - 確かめられなかった点（GPU 上で）: vLLM 0.30 の prompt_logprobs のメモリと prefix cache の扱い・`/tokenize` の chat_template_kwargs・qwen3 の reasoning parser の振り分け・hybrid × FP8 KV × prompt_logprobs —— どれも preflight で止まるか、採点なしに落ちる

## 結果（2026-10-10・G4・1 回目のセッションは preflight の直後で止まり（ログに理由なし）、2 回目で 65 全部・2.19h ~19.5 units・`runs/nothink.json`・`python3 experiments/exp026/analyze_nothink.py`）

- **主の指標**: score の top-2 = **1 / 65**（120 推定 **1.0**・90% 区間 0〜3）。vote・view0・oracle も同じ 1（`2ba387bc`・T 層）。直答 xhigh が外して、ここが当てたタスク = **0**（直答の run がある 54 タスク）。直答 xhigh が当てたのにここが外したタスク = 30
- **事前登録の判定: 見送り（SOFT）**（120 推定 < 3・直答が外すタスクを取らない）
- **ただし、測りたかった腕になっていない**（生の出力を開いて確かめた）:
  - 思考を切っても（`enable_thinking: False`・生成の頭が `<think>\n\n</think>\n\n` = preflight で確認・思考の漏れ 0）、27B は**答えの本文に「Step 1: Analyze the Training Examples …」と考えを書く view が 652 / 712（92%）**。グリッドから始めた（即答した）view は 60 / 712（8.4%・26 タスク・全部 stop・中央値 1,981 トークン）。公式のプロンプトは「Respond in the format of the training output examples」だけで即答を求めていない → 範囲は「このプロンプトでは」
  - **この形は preflight の時点で見えていた**（即時監査）: 2 セッションとも preflight の生成は finish = length・8,192 トークン・解析なし・本文は「Step 1: …」で始まる（env の `nothink_preflight`）。止める条件が「思考ブロックが空か」しか見ていなかったので、狙いと違う腕に 2.19h（~19.5 units）を使った → **今後の preflight は「生成が length で切れる／本文が想定の形で始まらない」でも止める**
  - その結果 **712 view のうち 624（88%）が 8,192 トークンで切れた**（finish = length）。解析できた view は 114（16%）・中央値 2,701 トークン —— うち 28 は切れた途中の出力から backscan で拾ったもの（stop で解析できたのは 86・中央値 2,188）。候補 89 のうち 20 は切れた view だけから来ていて、7 は test input の写し・12 は train のグリッドと同じ（即時監査）。view の当たりは 2 / 712（0.28%・view を単位に数えた値。タスクごとの平均では 0.38%）
  - 候補は test あたり平均 1.0（0 候補 39・1 候補 27・2 候補 10・3 以上 13）→ 8 view の票と尤度で選ぶ余地がほぼ無い。採点が要った test は 13 / 89 で、そこは全部採点できた（尤度の経路は機械的に動いた: 最長 23,947 トークンでも OOM せず）。選べたかは言えない: 正解を含んで採点が要った唯一の test（2ba387bc）では score の 1 位が外れ（短いグリッドが −76.3・正解が −87.2）、票と view 0 の 1 位が正解（top-2 では全部当たり・n = 1）
  - 「1 タスクが軽い」という前提も崩れた: 1 タスク平均 82,796 トークン（8 view × 8k で切れる分）。同じ 54 タスクの 27B の直答 xhigh（69,467）より重い
- → 測ったのは主に「思考なしモードで、本文に考えを書いて 8k で切れる」腕。NVARC の推論の形（考えずにグリッドを即答 → 8 view で票と尤度）を**強制した腕は測っていない**。ただし**自発的に即答した 60 view は 0 / 60 が正解**（test input の写し 7・形が合った 41 のうち 14 はセルの 95% 以上が一致する惜しい外れ）。正解した 2 view（2ba387bc の view 0 と 4）はどちらも本文で考えた view。自己選択の標本なので強制の代わりにはならないが、0 / 60 の上側 95% は ~5% で、即答の当たりが高い見込みは薄い
- 公式の None（public eval 2.5% ≈ 3 / 120・pass@2）との差は**区別できない**（ここの 120 推定 1.0 の区間 0〜3 が含む・計数の形も違う・公式の max_tokens は不明 —— models.yml に Qwen3.8-27B の行は無い）。即時監査で「8k で切った分だけ低い向き」を取り下げた

### 判定の適用範囲と再開条件

- 見送りの範囲: 27B FP8・思考なしモード・公式のプロンプト（JSON）・本文の上限 8k・greedy。**「素の 27B に NVARC の形は効かない」とは言えない**（即答を強いていない）
- 再開条件（安い追試）: アシスタントの本文を `[[` で始めさせる（`continue_final_message` で prefill）→ 考えを書く余地を無くし、グリッドを即答させる（1 view ~数百〜3k トークン・65 タスクで G4 ~1h）。それで view の当たり（view を単位に数える）が 2% を超えるなら票と尤度を測る意味が出る。事前の情報: 自発的な即答 60 view は 0 / 60（上側 95% ~5%・2% は棄却も支持もできない）。強制した view と自発的に即答した view を分けて数える。見込みは低い（SOFT）

## 即時監査（agent・2026-10-10）

| 指摘 | 処置 |
|---|---|
| 「即答は検証できていない」は書きすぎ: 自発的に即答した 60 view（26 タスク）があり 0 / 60 | 受け入れ → 本文を「強制した即答は未測定・自発的な即答は 0 / 60（上側 95% ~5%）」に。再開の追試で両者を分けて数える |
| 「1 / 65 は 8k で切った分だけ公式 None より低い向き」は根拠不足（区間 0〜3 が 2.5% ≈ 3 を含む・上限 100k は推定・計数の形が違う） | 受け入れ → 「区別できない」に改めた |
| 腕が狙いから外れていることは preflight（finish = length・本文が Step 1）で見えていた。止める条件が思考ブロックしか見ていなかった | 受け入れ → 本文に記録。今後の preflight は「length で切れる／本文が想定の形で始まらない」でも止める（次に preflight を書くリグで入れる） |
| 解析できた 114 view のうち 28 は切れた途中から拾ったもの・候補 20 は切れた view だけから・写し 7・train と同じ 12 | 受け入れ → 本文に内訳を追記 |
| 「view の当たり 0.4%」の定義（タスクの平均 0.38%・view の単位 0.28%） | 受け入れ → 両方を書き、再開条件は view の単位と明記 |
| 「27B の直答（67,863）より重い」の 67,863 は h1 の 33 タスクの値 | 受け入れ → 同じ 54 タスクの 69,467 に直した（大小は不変） |
| 尤度の経路が「動いた」は選別の性能を意味しない: 唯一の正解入り test で score の 1 位は外れ | 受け入れ → 本文に追記（n = 1） |
| 比べる相手の「24k × 2（h1 ＋ rest88）」は rest88 の 24k の tasks が手元に無い | 受け入れ → 設計の記述を h1 のみに（判定には使っていない） |
