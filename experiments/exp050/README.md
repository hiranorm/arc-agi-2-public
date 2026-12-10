# exp050 — Muse Glimmer-30B（Meta・RedHat の FP8-block）の直答を、27B と同じ運用点で h1 の 33 タスクに（Colab G4）【10-13 実装（生成器 v43）→ **v43 は preflight で 400**（vLLM 0.30 の thinking_token_budget が muse_glimmer の parser で使えない）→ 10-14 **v44: 思考の上限の強制を自前で（mgforce）**・実施前レビュー 🔴 1（答えの区切りは `to=user` 付き）を直した → **10-14 完走: raw 5.5 / 33（27B 18.0）→ 事前登録の ≤ 16 で見送り（SOFT）**】

> 実験ノート（EN）。一覧は [results](../../wiki/experiments/results.md)。前提: [exp049](../exp049/README.md)（Gemma 4 31B: raw 3.33 / 33・見送り —— AIME が高くても ARC の直答は当たらない例）・[exp027](../exp027/README.md)（MoE 2 種）

## 背景と目的

- ユーザー（2026-10-13）: llm-stats の AIME 2026 で「同じくらいの規模の meta-models/Muse-Glimmer-30B」→「試そう！」
- モデル（[HF](https://huggingface.co/meta-models/Muse-Glimmer-30B)・2026-08-10 公開・Apache 2.0）: Muse Spark から蒸留した dense の VLM（画像の encoder ~1.8B ＋ text の decoder ~28B）。52 層 = sliding window 2,048 が 39 層 ＋ 全体 13 層（NoPE）・KV head 2 × 128 → 長い文脈の KV が軽い。思考の強さは system の「Reasoning strength: low / medium / high / xhigh」（template の kwargs `reasoning_strength`）
- 公表値（Meta の自己申告・High）: AIME 2026 94.7（Qwen3.6-27B 94.1・Gemma 4 31B 89.2）・GPQA Diamond 83.5（84.2）・SWE-Bench Verified 76.0（77.2）→ 紙の上は Qwen3.6-27B と並ぶ。ARC の値は無い
- 懸念: exp049 で AIME は ARC の直答を予測しなかった・39 層は直近 2,048 しか見ない・vLLM の thinking budget が muse_glimmer の parser で効くかは未確認（exp049 の即時監査: budget × parser の相互作用で思考が早く閉じた疑いを分けられなかった）

## 設計（生成器 `experiments/exp007/build_colab.py` v43 → **v44**・PRESET **"s65h1_direct_mg30b"**）

> v44（10-14）: 思考の上限の強制はサーバの thinking budget ではなく [mgforce.py](mgforce.py) が書く（下の runs の v44 と実施前レビュー）。以下の v43 の記述のうち、preflight・notebook・保存先は v44 で置き換わった

- 重み: `RedHatAI/Muse-Glimmer-30B-FP8-block`（revision 1deb4641・2026-09-18）。重み・活性とも FP8・128×128 ブロック・画像の encoder と embedding は BF16
- サーバ: vLLM 0.30（Muse Glimmer は 2026-08-14 に main へ merge・0.29 のリリースノートに修正あり）・`--reasoning-parser muse_glimmer` と `--tool-call-parser muse_glimmer --enable-auto-tool-choice` を一緒に（vLLM の recipe: parser が skip_special_tokens を切る）・FP8 KV・同時 32・prefix caching
- template: Meta の repo の最新（a4e59da・`experiments/exp050/muse_glimmer_chat_template_meta_a4e59da.jinja`）を `--chat-template` で渡す（RedHat の repo の版は古く、effort の言い換えと日付の kwargs が無い）。要求の `chat_template_kwargs` = `{"reasoning_strength": "xhigh", "current_date": "2026-10-13"}`（template は既定で今日の日付を入れる → 固定）。手元で描画して system に「Reasoning strength: xhigh.」が入ることを確かめた
- 運用点は exp049 と同じ: h1 の 33 タスク・1 試行・思考 61,440 で強制回答・1 要求 65,536・解析のやり直し 2・sampling は model card の推奨（温度 1.0・top_p 0.95・top_k 64）。preflight（予算 64 で思考が reasoning に分かれて止まり、答えが本文に出る・3 seed まで —— **budget が muse_glimmer の parser で効かなければここで止まる**）
- exp049 との差（テストで確かめた）: ARM・重み・extras（reasoning_strength・日付）・template の版・parser・保存先
- notebook: v43 `exp007_colab_v43_mg30b.ipynb` → **v44 `experiments/exp007/notebooks/exp007_colab_v44_mg30b.ipynb`**（G4 1 本）。結果は **`experiments/exp050/runs/colab/strat65h1_mg30b_direct_t61k_v2/`**（v1 は preflight で止まり保存 0 件）
- 費用の見込み: 重みの DL ~33 GB ＋ install ~0.5h ＋ 33 タスク ~0.5〜1.5h（思考の長さ次第）→ **~5〜15 units**
- 実施前レビュー: v43 は対象外とした（exp049 と同じ経路に腕を 1 つ足しただけ）→ v43 が preflight で止まり、v44 は要求の経路を新しく書いたのでレビューに通した（下）

## 事前登録（2026-10-13・回す前）

> 既存記録の grep（`grep -rn -i "glimmer\|muse" wiki/ experiments/*/README.md`）: なし

- **対照**（既存）: 27B の直答 xhigh 61k 1 試行（h1）= **raw 18.0 / 33**（h1 の 46 試行: 思考の中央値 46.7k・上限に当たった率 39%・生成 2.24M —— exp049 の即時監査で再計算）。in-sample で上限寄り
- **主**: raw を 27B の 18.0 と比べる
  - **≥ 20** → L4×4 で速度と本番の流れを測る commit に進む（KV が軽く同時本数を増やせる見込み・DFlash の drafter もある）
  - **≤ 16** → 見送り（SOFT）
  - 17〜19 → 読まない。KV の実容量（系列で測る —— exp049 の即時監査の方法）と、局面を揃えた速度の比で判断材料にする
- **副（記録）**: 思考の長さの分布と上限に当たった率・**思考の終わり方**（まとめの語で終わるか・検討の途中で切れるか —— exp049 で不自然だった点）・解析率・G4 の速度（局面を揃えて 27B の最初の 67 点 777.6 / 735.9 と比べる）・KV の報告値と系列で測った実容量・27B との対（どちらだけが当てたか）
- **この計器に負けうる経路は写るか**: 写る（外れ・解析の失敗は raw に出る）。写らないのは L4×4 の速度と hidden

## 実行（runs）

| run | 内容 | 状態 |
|---|---|---|
| v43 | `exp007_colab_v43_mg30b.ipynb`・G4 | **10-13 preflight で停止（保存 0 件・~1h 未満）**: 重みの DL 104 s・サーバ起動 190 s（窓 86,016・**KV 5,204,157 トークン** = 報告値・27B の G4 ~1.6M の ~3.2 倍）→ 思考の preflight（予算 64）の /v1/chat/completions が **400**。起動ログに「Auto-initialization of reasoning token IDs failed. Please check whether your reasoning parser has implemented the `reasoning_start_str` and `reasoning_end_str`」→ muse_glimmer の parser は thinking budget に思考の印を渡さない → budget つきの要求を拒否した公算（400 の本文は未取得・直前の /tokenize（template の kwargs 込み）は 200 で template は原因でない）。事前登録の懸念（budget が parser で効かなければ preflight で止まる）がそのまま起きた |
| v44 | 生成器 v44（`exp007_colab_v44_mg30b.ipynb`・RUN_ID `strat65h1_mg30b_direct_t61k_v2`）: [mgforce.py](mgforce.py) が direct._one_try を差し替え、強制を自前で書く（ユーザー選択: 「強制を自前で書く」・見送った案は ideas）。/tokenize で描画（末尾 `<|start|>assistant`）→ /v1/completions で生の出力（special token を残す・stop `<|eot|>`）を思考 61,440 まで → 答えの channel が無ければ `<|eom|><|start|>assistant<|message|>` を足して答え 4,096（答えの途中で上限なら続き）。サーバに budget は渡さない。preflight: ATEM の印 4 つが 1 トークン・描画の末尾・予算 64 で思考を開き強制され答えが出る（3 seed）。運用点（思考 61,440・合計 65,536・投げ直し 2）は 27B と同じ → 事前登録の読みはそのまま。テスト: [test_mgforce.py](test_mgforce.py) 9 passed（止まり方 4 通り・400・attempt 経由）・exp007 354 passed | 実施前レビュー「修正後に投入」→ 🔴 1 / 🟡 4 / 🟢 1 を直した（テスト 354 ＋ 12 passed）→ **10-14 完走**（G4・1.52h・~13.6 units・33 / 33・解析率 1.00） |

## 実施前レビュー（agent・2026-10-14・v44）

判定「修正後に投入」・🔴 1。🔴 と 🟡 4・🟢 1 を直した（test_mgforce 9 → 12 passed・exp007 354 passed）。

| 指摘 | 処置 |
|---|---|
| 🔴 答えの区切りの取り違え: template は通常の答えを `<|start|>assistant to=user<|message|>…<|eot|>` で描く（recipient の既定 "user"・system に `# Valid recipients: "self", "user".`）。`<|start|>assistant<|message|>` だけを探すと、モデルが template どおり答えても「思考のまま止まった」扱いになり、答えの後ろに区切りを足して 2 段目を投げ、本物の答えは reasoning に入る（偽サーバで再現） | 直した → 区切りは正規表現 `<|start|>assistant( to=user)?<|message|>` の最後の一致・強制で足す区切りは template と同じ `to=user` 付き。テストに to=user / なしの両方 |
| 🟡 preflight は強制の経路しか通さず、区切りの取り違えを投入前に検出できない | 直した → 「What is 2+3?」（予算 2,048）で自然に答えの channel まで書き切り `<|eot|>` で止まることを assert（3 seed まで・1 段目の生テキストを env に保存） |
| 🟡 区切りの検出が逐次デコードの文字列に頼る（special token の間に空白が入ると一致しない） | 直した → `spaces_between_special_tokens: False` を明示（id で区切る形は見送り —— 自然の経路の preflight で文字列の一致を確かめる） |
| 🟡 `<|eom|>` が generation_config の EOS なら、1 段目は思考の 1 通目の閉じで止まる | 直した → preflight で eos_token_id と `<|eom|>` の id を env に書き、入っていれば 1 段目だけ `ignore_eos`（`<|eot|>` の stop で止める） |
| 🟡 思考が早く閉じても答えが 4,096 で頭打ち（27B は残り全部を使える） | 直した → 2 段目の上限を「思考の上限 ＋ 4,096 − 1 段目のトークン」（1 試行の合計 65,536 は同じ） |
| 🟢 2 段目の失敗で 1 段目（~61k）の記録が捨てられる | 直した → `stage2_error` に残し、1 段目のトークンを数える（答えが無ければ attempt が投げ直す） |
| 🟢 EN の設計節が v43・_v1 のまま | 直した |

確かめられなかったこと（レビュー）: モデルが実際に `to=user` 付きで答えるか（自然の経路の preflight で見る）・`<|eom|>` が EOS か（preflight で記録）・逐次デコードの空白・vLLM 0.30 の completions がトークン列の prompt と `skip_special_tokens` を受けるか（preflight）・G4 の所要時間

## 結果（2026-10-14・v44・`runs/colab/strat65h1_mg30b_direct_t61k_v2/`）

| | Muse Glimmer-30B（FP8-block・mgforce） | 27B（h1 を定義した直答 61k k0） |
|---|---|---|
| **raw（1 試行・33 タスク）** | **5.5**（当たり 1818057f・1ae2feb7・2ba387bc・53fb4810・62593bfd・c4d067a0） | **18.0** |
| 対（タスク） | Muse だけ 2（53fb4810・62593bfd）・両方 4 | 27B だけ 14 |
| 試行 / 解析率 / 投げ直し | 46 / 1.00（1 回目 0.957）/ 要求 48 | — |
| 思考の上限（61,440）で強制 | 24 / 46（52%・強制の当たり 1）・自然に閉じた 22（当たり 7 = 32%）。summary の think_cut_rate 0.543（25 本）は 2c181942（思考 61,365 で答えを書き始め、1 段目の上限で途切れて続きを書かせた本）を含む | 18 / 46 = 39%（強制の当たり 1・自然 28 の当たり 23 = 82%） |
| 思考の長さ p10 / p50 / p90 | 24.5k / 61.4k / 61.4k | 中央値 46.7k |
| 1 試行の生成（平均） | 55.4k | 48.7k |
| 生成の合計 | 2.55M | 2.24M |
| G4 の生成速度（局面を揃えた比 = 最初の 67 点） | **1,155 tok/s**（running ≥ 24 の中央値 976） | 777.6 / 735.9（rest88a / b の最初の 67 点）→ **Muse は ~1.5 倍**（即時監査で訂正: 初版の 977 対 534 = 1.8 倍は、27B 側に KV 99.9〜100% の後半が混ざる素の比） |
| KV | 報告値 5,204,157（窓 86,016）・同時 32 本で使用率の最大 **19.5%**・**系列で測った実容量 ~11M**（生成 ÷ 使用率の増分・3 区間で 10.9〜12.1M —— 即時監査）| 報告値 1.6M・rest88 で 99.9〜100% |

- **事前登録の判定: raw 5.5 ≤ 16 → 見送り（SOFT）**。適用範囲: 素のモデル・RedHat の FP8-block（rev 1deb4641）・FP8 KV・reasoning_strength xhigh・Meta の template a4e59da・自前の強制（mgforce）で思考 61k・直答・G4。トークンあたりの当たりは 27B の ~0.27 倍（5.5 / 2.55M 対 18.0 / 2.24M）。速度は G4 で ~1.5 倍（局面を揃えた比）・KV はずっと軽い（同時 32 で使用率 2 割）が、**この運用点（xhigh・思考 61k・同時 32）では**当たりの差を埋めない（速度 × トークンあたりの当たり ≈ 0.40 倍）。他の運用点（思考の強さ・上限・同時本数）への外挿はしない（即時監査）。層別 bootstrap（層の中でタスクを復元抽出・5,000 回）の Muse − 27B は 5 / 50 / 95% 点で −17.0 / −12.5 / −8.0・120 換算で 13.8 対 47.3（h1 は 27B の結果で層を作った in-sample だが VN001 の偏り ±3pt では覆らない）。Muse だけが当てた 62593bfd は F 層（既存の run がどれも当てない層）
- **思考の終わり方**（exp049 の宿題）: exp049 の Gemma（上限に届かず途中で終わる）と違い、Muse は 52% が上限まで考える（27B の 39% より長い）。自然に閉じた 22 本の当たりは 32%・強制の 24 本は 1 本。強制の時点の思考は検算や仮説の途中（例: 13e47133 は盤の行ごとの数え上げ・136b0064 は規則の仮説の途中）。27B の上限で切られた本との比較は開いていない（初版の「27B と同じ型」は撤回 —— 即時監査）
- **損の分解**（即時監査・試行の対 46）: Muse が強制・27B が自然に閉じて正解 = **12 試行**（Muse は 1 本だけ当てた）／両方が自然に閉じた 14 試行（正解 Muse 6・27B 10・不一致 5 対 1）／両方が強制 10（27B の当たり 1）／Muse が自然・27B が強制 8（Muse の当たり 1）→ **27B が勝った試行の大半は Muse が 61k に収まらなかった本**。強制した本の当たりは Muse 1 / 24・27B 1 / 18 でほぼ同じ → mgforce の強制の書き方が不利という証拠は無い。強制の 24 本が自然に閉じた本の率（32〜43%）で当たったと仮定しても raw ~11〜13（上振れ側）で判定は動かない
- **計器の確認**: preflight の自然の経路で 1 段目が `…<|eom|><|start|>assistant to=user<|message|>5` と書き切った → 答えの区切りは template どおり `to=user` 付き（v44 の実施前レビュー 🔴 の指摘が実機で正しかった。直さなければ自然に閉じた本の答えが reasoning 側に入り、2 段目で答え直させる経路になっていた —— 当たりがどれだけ残ったかは測っていない）。46 本すべてで reasoning に `to=self` 1 個・`to=user` 0・content に special token なし（即時監査）。`<|eom|>` は EOS に入っていない（eos = [200001, 200008]）→ 1 段目で EOS を無視する必要は無かった
- 速度と KV の材料（L4 に載せるならの話・今回は進まない）: 系列で測った実容量 ~11M は報告値 5.2M の ~2 倍（Gemma と同じく報告値は実容量を表さない —— sliding window の層の解放）
- 再開条件: ①**思考の強さを下げる（reasoning_strength high / medium）か上限を延ばす（窓 131k・KV は空いている）**で h1 の部分集合（~15 タスク）を測る —— 損の主経路が「61k に収まらない」なので一番安い反証（即時監査）②ARC で学習した Muse の重みや、外部の ARC-AGI-2 の値が出たとき ③27B の土台を学習で強くする軸（exp053）が止まり、速度（~1.5 倍）を生かす別の使い方（例: 2 枠目の安い候補）を考えるとき。**因子が 1 つではない**（モデル・量子化の提供元・template・parser・強制の実装・top_k 64 対 20・思考の knob）→「この組み合わせ」の見送りで、「Muse は ARC に弱い」へは一般化しない

## 即時監査（agent・2026-10-14）

主判定（raw 5.5 対 18.0 → 見送り）は残る（正解ファイルで採点し直して一致・層別 bootstrap の 95% 点で −8）。周辺の 3 点を直した。

| 指摘 | 処置 |
|---|---|
| 速度「~1.8 倍」は局面を揃えない比（27B 側に KV 99.9〜100% の後半）・事前登録と exp027 / exp049 の慣行は「最初の 67 点」→ 1,155 対 777.6 / 735.9 = ~1.5 倍 | 受け入れ → 本文と伝播先 4 か所（results・handoff・guardrails・research）を ~1.5 倍に直した |
| 「速度 × トークンあたりの当たり ≈ 0.5 倍」→ 0.40 倍・1 運用点の積で外挿できない | 受け入れ → 数値を直し「この運用点では」に限定 |
| KV「桁が合う」は測定でない → 系列で実容量 ~11M（報告値の ~2 倍） | 受け入れ → 本文に実容量を書いた |
| 損の主経路は「Muse が 61k に収まらない」（Muse 強制 × 27B 自然正解 12 試行）を本文が分解していない・強制の当たりは両者 ~5% で mgforce の不利の証拠なし | 受け入れ → 分解を本文に足した |
| 再開条件に「思考の強さを下げる・上限を延ばす」が無い | 受け入れ → 再開条件 ① に足した（h1 の部分集合 ~15 タスクで high・61k） |
| 「27B と同じ型」は 27B の raw を開いていない | 受け入れ → 撤回 |
| 「直さなければ全部取り落とし」は反実仮想で未測定 | 受け入れ → 「答え直させる経路になっていた・当たりは未測定」に |
| 強制 52% と summary の 0.543 の差の説明が無い | 受け入れ → 表に注記（2c181942） |
| 因子が 1 つではない（モデル・提供元・template・parser・強制の実装・top_k・knob） | 受け入れ → 適用範囲に「この組み合わせの見送り」と書いた |
| guardrails「長く考えるが当たらない」は 2 経路が混ざる | 受け入れ → guardrails を 2 経路に分けた |
| run.log の「hit False」が当たったタスクでも False（表示のバグの疑い） | 保留（summary の採点には影響しない・generator の表示は別に見る） |
