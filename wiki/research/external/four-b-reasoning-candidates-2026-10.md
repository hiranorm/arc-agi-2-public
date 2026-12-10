# 4B 級（3〜5B）の推論モデル候補 — Qwen3.5-4B 系を中心に（2026-10）

> 取得 2026-10-23（subagent 調査）

関連: [nine-b-reasoning-candidates-2026-10](nine-b-reasoning-candidates-2026-10.md)（同じ形式の 9B 版）・[small-model-candidates-2026-10](small-model-candidates-2026-10.md)・[small-model-training-2026-10b](small-model-training-2026-10b.md)・[spark-x26-4b-2026-10](spark-x26-4b-2026-10.md)・[ideas の「27B の解けた直答の列を Qwen3.5-4B に SFT」](../../experiments/ideas.md)

表記: **[事実]** = 一次情報（HF API・config.json・README・tokenizer.json・safetensors の header を自分で取得して比べたもの）。**[解釈]** = そこからの推論。**[未検証]** = 確かめられなかったもの。
HF の downloads は API の値（直近 30 日）で、取得日はすべて 2026-10-23。「重みが同じ / 違う」は、5 個の tensor（embed・layer 0 の `in_proj_qkv`・layer 3 の `q_proj`・layer 10 の `gate_proj` と `input_layernorm`）の先頭 256 KB を HTTP の Range で読み、md5 を比べた抜き取り検査。全量は比べていない。

---

## 結論

### 前提として分かったこと

- **[事実] Qwen3.5-4B の `tokenizer.json` は Qwen3.5-9B のものとバイト単位で同一（sha256 `5f9e4d49…`）。** Qwen3.5-2B も同じファイル。tokenizer_config.json も 4B と 9B で同一（sha1 `1553ca6f…`）。9B 版のノートで確かめた「Qwen3.5-9B と Qwen3.8-27B はテキストで一致（差は audio / TTS の added token 7 個だけ）」と合わせると、**4B・9B・27B は同じ token id 列を共有する。**
  実際に `tokenizers` 0.22.1 で、ARC の盤面・Python のコード・`<think>` を含む chat 形式・多言語の 3 文を encode して比べた。4B・9B・27B・Flash-Next の id 列は完全に一致した。
- **[事実] `Qwen3.5-4B-Base` の `tokenizer.json` だけは別のファイル（`fe000e3e…`）。** vocab 248,044 件・merges 247,587 件・pre_tokenizer は一致する。ただし added_tokens から `<tool_response>` `</tool_response>` `<think>` `</think>`（id 248066〜248069）の 4 個が抜けていて、tokenizer.json だけを読むと `<think>` が複数の token に割れる（実測）。
  一方で、`transformers` の AutoTokenizer は tokenizer_config.json の `added_tokens_decoder`（33 件・`<think>` を含む）で 4 個を補う。transformers 4.57.1 では instruct 版と同じ id 列になった（`<think>` = 248068）。Base の eos は `<|endoftext|>`（instruct は `<|im_end|>`）で、chat_template は無い（15 バイトのファイル）。
  **[解釈]** Base から SFT するときは、tokenizer を `Qwen/Qwen3.5-4B` から読む。`tokenizers` を直接使う経路（自前の前処理や一部の serving）で Base の tokenizer.json を使うと、`<think>` の境界がずれる。
- **[事実] Qwen3.8-Flash-Next の tokenizer（ユーザーの確認依頼）:**
  - `Qwen/Qwen3.8-Flash-Next` の tokenizer.json は **Qwen3.8-27B のものとバイト単位で同一**（sha256 `0997f410…`）。tokenizer_config.json（sha1 `f26c83fa…`）と chat_template.jinja（sha1 `08a763ee…`）も 27B と同一。したがって Qwen3.5-9B とも vocab・merges・pre_tokenizer・normalizer・decoder がすべて一致し、違いは 27B と同じ audio / TTS の added token 7 個だけ。config は `vocab_size` 248,320・`Qwen4ExpForConditionalGeneration`・`qwen4_exp`・`tie_word_embeddings` false。
  - `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`（sha `4c67bf68…`・2026-08-28 作成・DL 19,779）の tokenizer.json は**再シリアライズ版**（19.99 MB・sha256 `06b95093…`）。vocab と merges は一致する。違うのは 3 点: pre_tokenizer の Split の正規表現が `\p{L}+`（Qwen は `[\p{L}\p{M}]+`）、ByteLevel の `trim_offsets` が true、decoder の ByteLevel の flag。added token は 33 個で 27B と同じ。chat_template.jinja は 27B と同一。
    実測では、ARC の盤面・コード・英語の文は Qwen3.5-4B と同じ id 列になった。結合文字（デーヴァナーガリー）を含む文だけが、20 token 目からずれた。
  - **[解釈]** Flash-Next のトレースは、Qwen3.5-4B / 9B に**同じ token id 列のまま蒸留できる**。Intel の量子化版で生成する場合も、学習側の tokenizer は `Qwen/Qwen3.8-27B`（または公式の Flash-Next）のものを明示して読み込めば、ずれの心配は無い。ARC の盤面とコードの文字種では、Intel 版の tokenizer でも差は出ない。
  - **ライセンスの注意:** Flash-Next は `qwen-community-1.0`。MIT 型の許諾に 2 つの条件が付く。①月間 1 億 MAU か月商 2,000 万ドルを超える商用の製品では、モデル名を表示する。② Model-as-a-Service / AI Work Assistant の事業者が商用に使うときは、別途 license が要る。
    **[解釈]** これは OSI 承認のライセンスではなく、商用利用の制限もある。Flash-Next の出力で学習した小型モデルが「派生物」に当たるかは、条文からは読み切れない **[未検証]**。後述の ARC Prize の規約 3 項（互換性の無い pretrained model は公開義務の対象外）との関係も含めて、要確認として扱う。
- **[事実] ≤5B の公式 Qwen は 2026-10-23 の時点でも Qwen3.5 の 0.8B / 2B / 4B（と各 Base）だけ。** Qwen org の 2026-02 以降の一覧には、Qwen3.6 / 3.7 / 3.8 の小型は無い（ほかは `Qwen-Drive-1.0-4B` という自動運転用の派生だけ）。"Qwen3.8-4B" という名前は有志の `empero-ai/Qwen3.8-4B-Distill` だけ。
- **[事実] `base_model:*:Qwen/Qwen3.5-4B` の派生 2,495 件（finetune 1,099・adapter 813・quantized 562・merge 21）と、Base の派生 391 件を API で全件列挙した。** 名前とタグを reasoning / RL / math / code / logic / puzzle / ARC で絞り込み、上位のカードを読んだ。
  大半は次のどれか: 量子化、uncensored、"decision model"（JevBench 系の分類器・2026-09 から急増）、agent / SWE 向け、蒸留 SFT。**ARC・抽象推論のベンチを報告する派生は 1 件も無かった。**
- **[事実] Qwen3.5-4B 自身の第三者による測定がある。どちらも私たちの運用点（61k）に近い。**
  - MathArena: max 65,500 token・T1.0 / top_p 0.95 / top_k 20 / presence 1.5 で、AIME 2026 は 89.67%（IRT による推定）・平均出力 27,853 token。HMMT Feb 2026 は 72.92%・32,653 token。
  - NoemaAI の評価（vLLM 0.30.0・BF16）: Qwen の preset で、上限 81,920 のとき AIME 2026 85.4（平均 36.3K token）、HMMT Feb 2026 64.0（46.9K）、LCB v6 57.1（43.6K）。
    ただし T0.6 にすると、LCB v6 は 36.9 に落ちる（59% の答えが 81,920 で打ち切り）。また、32,768 上限の stress test（難問 1,000 問）では doom loop が 29.6%（preset）〜65.0%（greedy）。
  - **[解釈]** 4B は長く考えるほど伸びるが、**途中で終わらない答えとループの割合が大きい**。最初の関門では正答率に加えて、打ち切りの率とループの率も記録する必要がある。
- **[事実] 4B 級の LLM が長い思考で直答した ARC-AGI-2 の公表スコアは見つからなかった**（詳しくは「ARC-AGI の公開評価」の節）。9B 版と同じく、以下の順位は「測る価値がある順」であって、「当たる順」ではない。

### 最初の精度の関門（h1 × 直答 × 1〜2 本）に入れる 3 本

1. **`Qwen/Qwen3.5-4B`（対照・必須）** — どの派生を評価するにも土台の値が要る。Apache-2.0（LICENSE ファイルあり）。vLLM はネイティブの `Qwen3_5ForConditionalGeneration` で動き、vLLM 0.30.0 での評価例が 2 件ある（Noema・h2o）。MTP の重み（15 tensor）は学習済み。tokenizer は 9B と sha が一致し、27B とはテキストで一致。公式の推奨は、thinking の汎用で T1.0 / top_p 0.95 / top_k 20 / presence 1.5、競技の難問で max 81,920。L4 の 1 枚に BF16（9.32 GB）が載る。
2. **`empero-ai/Qwen3.8-4B-Distill`** — Qwen3.8-2.4T-A95B の思考トレース約 4.5 万件を full SFT したもの。**私たちの計画（Qwen3.8 系の正解トレースを 4B に SFT）に一番近い既製品で、その計画の安い予備実験になる。** tokenizer は Qwen3.5-4B と sha 一致、chat template も同一。
   弱点: 自己申告の評価は gsm8k_cot が **−6.5pt**（0.850 → 0.785）、MMLU CoT が +19.9pt（ただし base 0.354 という値自体が公式の 79.1 と大きく食い違い、harness が怪しい）だけ。MTP の 15 tensor は base の写し（抜き取りで一致）。teacher の license は `qwen3.8-max`。
3. **`wflying/Qwen3.5-4B-RL-MATH`** — 候補の中で、推論系の伸びの自己申告が一番大きい。AIME25 58.54（base 38.33）・HMMT25 50.42（30.0）・**ZebraLogic 89.8（82.6）・LCB v6 62.65（52.13）**。数学 15k の GRPO（RLVR）。
   重大な注意: **non-thinking（`enable_thinking=False`）で学習・評価されている**（9B 版の wflying と同じ作者・同じ注意）。DL 149 の個人のリリース。MTP は base の写し。
   - **プログラム合成の路線を先に見るなら、3 本目は `microsoft/FrogNano-4B-2609` に替える。** 他モデルのトレースを使わず、実行可能なテストの報酬だけで RL した SWE agent（Python 中心・1,500 タスク・5 反復）。SWE-bench Verified は Avg@3 で 39.4 → 61.5。ただし ARC の `transform(grid)` に近い単発のコード生成の値（LCB など）は報告が無い。license の表記が食い違う（後述）。

**見送り（思考の短縮が売り・ユーザーの条件で除外）**:
- `NoemaAI-labs/Noema-1.5-4B-Fast`（"reasons briefly"・トークンを 2〜4 分の 1 に）
- `NoemaAI-labs/Noema-1.5-4B-Deep`（"far fewer tokens"・1.2〜3.1 倍少ない）
- `Jackrong/Qwen3.5-4B-Neo`（"more concise and efficient"・思考の文字数を 6,962 → 3,955 に）
- `Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled(-v2)`（9B 版と同系）
- `budget-internalization-iclr2027/*`（16k 以下の token 予算での GRPO。予算超過は報酬 0）

なお Noema-Deep は、**数学の思考ベンチを出力 token 数込み・上限 81,920 で base と並べて測った唯一の派生**。T0.6 では AIME 2026 が 80.0 vs 77.3、LCB v6 が 55.9 vs 36.9 で base を上回る。ただし Qwen の preset では AIME 2026 が 80.4 vs **85.4** で base を下回る。条件で外したが、base のループ率の測定（上の数字）は対照の解釈に使える。

---

## 表 1: メタデータ（HF API と config.json）

順位は「最初の関門に入れる価値」の順（[解釈]）。sha は HF API の `sha`（main）。params は safetensors の総数で、vision tower（297 tensor）と MTP を含む場合がある。text だけの版（`Qwen3_5ForCausalLM`）は 4,205,751,296。
vLLM 列の「ネイティブ」は、main の registry に arch があることを指す。さらに `Qwen3_5ForConditionalGeneration` と `Qwen3_5ForCausalLM` については、vLLM 0.30.0 で動かした記載が第三者のカードにある（Noema・h2o）。

| # | repo | revision sha | 作成 | DL(30d) | base | architectures / model_type | vLLM | params | dtype・容量 | vocab / tokenizer | MTP | license |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | 2026-02-27 | 7,468,587 | Qwen3.5-4B-Base | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ（0.30.0 で実績） | 4,659,865,088 | BF16・9.32 GB | 248,320・**9B と sha 一致・27B とテキスト一致** | あり（15 tensor・学習済み） | Apache-2.0（LICENSE あり） |
| 2 | empero-ai/Qwen3.8-4B-Distill | c83cb7aa2999d2f35c43e9ae0634a30eb8985a1e | 2026-08-15 | 258,449 | Qwen/Qwen3.5-4B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 4,659,865,088 | BF16・9.32 GB（1 ファイル） | 248,320・sha 一致 | あり（**base の写し**） | Apache-2.0（LICENSE ファイル無し・teacher は `qwen3.8-max`） |
| 3 | wflying/Qwen3.5-4B-RL-MATH | 34d5086f9735608e5f4418ded98ab9c1367d7fa9 | 2026-08-12 | 149 | Qwen/Qwen3.5-4B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 4,659,865,088 | BF16・9.32 GB | 248,320・sha 一致 | あり（base の写し） | Apache-2.0（LICENSE あり） |
| 4 | microsoft/FrogNano-4B-2609 | b90468c11a913c1916b4542b4b7a530ec42024a4 | 2026-09-17 | 2,227 | Qwen/Qwen3.5-4B（本文。タグ無し） | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ（作者は SGLang で rollout） | 4,659,865,088 | BF16・9.32 GB（index の total_size 25.46 GB は誤記） | 248,320・sha 一致 | あり（base の写し） | **YAML は MIT・本文は Apache-2.0**（LICENSE ファイル無し） |
| 5 | TokenRhythm/NeoHorse-1-4B | 56f0584bb40578a2c33b1b40a08ccd17243ad710 | 2026-09-05 | 5,925（likes 2,554） | Qwen/Qwen3.5-4B | **Qwen3_5ForCausalLM / qwen3_5_text**（text のみ） | ネイティブ | 4,205,751,296 | BF16・8.41 GB | 248,320・sha 一致 | **無し**（config は mtp_num_hidden_layers 1 のまま） | Apache-2.0（LICENSE あり） |
| 6 | jsbaicenter/Aztec-Coder-4B（旧名 JSBAI-Coder-4B） | 782366132c15364d175b87a51999faac82ee5b7e | 2026-09-25 | 3,258 | Qwen/Qwen3.5-4B | Qwen3_5ForCausalLM / qwen3_5_text | ネイティブ | 4,205,751,296（＋ MTP 120,599,552） | BF16・8.41 GB ＋ `mtp/mtp-boosted.safetensors` | 248,320・19.99 MB の再シリアライズ版（pre_tokenizer が別） | 別ファイル（"boosted"・再学習と思われる **[未検証]**） | Apache-2.0（LICENSE ファイル無し） |
| 7 | InternScience/Agents-A1-4B | 945c40a4aa6f534d434a353207b8d42ecf7a5293 | 2026-07-13 | 85,519 | Qwen3.5-4B（表の比較相手。タグ無し） | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 4,539,265,536 | BF16・9.08 GB | 248,320・19.99 MB 版（pre_tokenizer は一致） | **無し** | Apache-2.0（LICENSE ファイル無し） |
| 8 | XINLI1997/DN-MOPD-Qwen3.5-4B | 7ae4234370695e310eb4abd5893af274ab0779a3 | 2026-09-30 | 29 | Qwen/Qwen3.5-4B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 4,539,265,536 | BF16・9.08 GB | 248,320・sha 一致 | 無し（カードに明記） | Apache-2.0（LICENSE あり） |
| 9 | Qwen/Qwen3.5-4B-Base | 1001bb4d826a52d1f399e183466143f4da7b741b | 2026-02-27 | 731,575 | — | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 4,659,865,088 | BF16・9.32 GB | 248,320・**tokenizer.json は別ファイル**（上述）・chat_template 無し | あり（重みは instruct と別） | Apache-2.0（LICENSE あり） |
| 10 | Qwen/Qwen3.5-2B | 15852e8c16360a2fea060d615a32b45270f8a8fc | 2026-02-28 | 2,933,129 | Qwen3.5-2B-Base | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 2,274,069,824 | BF16・4.55 GB | 248,320・4B / 9B と sha 一致 | あり | Apache-2.0（LICENSE あり） |
| 11 | empero-ai/Qwen3.8-2B-Distill | e37a2dc4acc68ad75a91e07e63168cb04cc06345 | 2026-08-15 | 3,098 | Qwen/Qwen3.5-2B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 2,274,069,824 | BF16・4.55 GB | 248,320・sha 一致 | あり | Apache-2.0（LICENSE ファイル無し） |

参考（別の tokenizer）:
- `Nanbeige/Nanbeige4.2-3B`（b82e54bd・2026-07-21・DL 116,119・Apache-2.0・`NanbeigeForCausalLM`・trust_remote_code・vocab 166,144）。NeoHorse のカードが「公式値」として LCB v6 72.5 を引いている。
- `XHToken/Spark-X2.6-4B`（測定済み・h1 の直答 1 本 0.435・vocab 131,072）。
- Gemma-4-E4B（262,144）。

### 構造（Qwen3.5-4B・[事実]・config.json と README）

- 32 層 = 8 ×（3 ×（Gated DeltaNet → FFN）→ 1 ×（Gated Attention → FFN））。hidden 2560・FFN 9216。
- full attention は Q16 / KV4 × head 256、rope 64 次元。DeltaNet は V 32 / QK 16 head × 128。
- embedding は **tied**（9B は untied）。文脈 262,144（YaRN で 1,010,000）。MTP は 1 層で multi-step で学習。
- 2B は 24 層（full 6）・hidden 2048・KV 2。
- **[解釈]** KV は full attention の 8 層だけ持つので、1 token あたり 4 × 256 × 2（K と V）× 2 byte × 8 層 = 32 KB。61k の 1 本で約 2 GB。L4 の 24 GB に BF16 の重み 9.3 GB と数本分の KV が載る（ideas の 10-19 の見積もりと同じ計算）。

### tokenizer の照合（[事実]・sha256 と中身の diff、`tokenizers` での encode の比較）

- **Qwen3.5-4B / 9B / 2B と sha が一致**: empero 4B・2B、wflying 4B、FrogNano、NeoHorse、DN-MOPD、GRM-2.5、Noema の Deep / Fast、h2o-lightning、Tev1、hamishivi、absorb、Holo-3.1-4B。
- **Qwen3.8-27B と sha が一致**: Qwen/Qwen3.8-Flash-Next（tokenizer_config と chat_template も同一）。
- **19.99 MB の再シリアライズ版**（vocab と merges は一致）には 2 系統ある。
  - (a) `06b95093…`: Aztec / JSBAI-Coder、Polaris-V1、budget-internalization、reduction-coldstart、EVIE、Jackrong の DeepSeek-V4-Pro-Qwen3.5-4B、Intel の Flash-Next W4A16。pre_tokenizer が `\p{L}+`、`trim_offsets` が true、decoder の flag も違う。結合文字の入る文だけ id 列が変わる。
  - (b) `87a7830d…` / `94a639c4…`: Mica、tmax-4b、KIMI-Distill、Agents-A1-4B、Jackrong Neo、Intern-Decision（+`<decision>` の 1 個）。pre_tokenizer と decoder は一致し、added token に 27B と同じ audio / TTS の 7 個が増えているだけ。
  - **[解釈]** どちらも ARC の盤面とコードの token 化は同じ。学習と推論では `Qwen/Qwen3.5-4B` の tokenizer を明示して読み込むのが安全。
- chat template: Qwen3.5-4B と 9B は同一（sha1 `f54c154d…`）で、`reasoning_effort` は無い（27B / Flash-Next の template には 5 か所ある）。Qwen3.5-2B の template は **thinking が既定で off**（`enable_thinking` を明示して true にしたときだけ `<think>` を開く）。Agents-A1・tmax・Polaris・Tev1 は独自の template。

---

## 表 2: 公表値・学習法・思考の制御

Δ は base（素の Qwen3.5-4B）との差。すべて作者の自己申告で、第三者の再現は無い（Qwen3.5-4B の MathArena と Noema の測定を除く）。

| # | repo | 推論系の公表値（base 比） | 評価の予算・設定 | 学習法 | 思考の短縮を狙うか | 思考の knob |
|---|---|---|---|---|---|---|
| 1 | Qwen3.5-4B | GPQA-D 76.2・HMMT Feb25 74.0・HMMT Nov25 76.8・LCB v6 55.8・OJBench 24.1・MMLU-Pro 79.1・SuperGPQA 52.9・PolyMATH 51.1・ZEROBench 3.0・BabyVision 16.0/19.1。第三者: MathArena の AIME 2026 89.67（est.）/ HMMT Feb26 72.92（max 65.5k）、Noema の AIME26 85.4 / HMMT Feb26 64.0 / LCB v6 57.1（max 81,920・preset） | カードに予算の記載は無い。推奨は「通常は 32,768、数学・プログラミングの競技は 81,920」。文脈は 128K 以上を勧める | Qwen 公式の post-train（「million-agent の環境で RL を scale」） | いいえ | `enable_thinking`（既定 on）。`/think` `/nothink` は非対応。reasoning_effort は無い |
| 2 | empero Qwen3.8-4B-Distill | gsm8k_cot 0.785（**−0.065**）・MMLU CoT 0.553（+0.199・base 0.354 は harness 由来で公式値と乖離） | lm-eval-harness の HF backend・T0.6 / top_p 0.95 / top_k 20・max_new_tokens 16,384 推奨 | Qwen3.8-2.4T-A95B の約 4.5 万トレースで full SFT（off-policy 蒸留・TRL）。数学・推論・IF 中心 | いいえ（"dense chain-of-thought" を継ぐ） | Qwen3.5 互換 |
| 3 | wflying RL-MATH | AIME24 74.38（+16.05）・**AIME25 58.54（+20.21）**・HMMT25 50.42（+20.42）・GPQA-D 76.89（+5.68）・**ZebraLogic 89.8（+7.2）**・**LCB v6 62.65（+10.52）** | **non-thinking**・生成上限の記載なし | `math-rlvr-15k` での GRPO 型 RLVR（SFT の段の記載なし） | 明記なし。ただし non-thinking の学習 | 学習・評価は `enable_thinking=False` |
| 4 | FrogNano-4B-2609 | SWE-V Avg@3: 39.4（base）→ 61.5（5 反復）・Pass@3 71.0。held-out は SWE-Pro 37.6・TB2.0 31.1・PatchEval 47.3。数学・一般ベンチは「未評価」と明記 | Leaf harness・150 step・文脈約 131K・**1 turn あたり生成 ≤ 8,192**・T0.6 | RL のみ（他モデルのトレース・patch は不使用）。TaskPilot が方策に合わせて生成・較正した合成 SWE タスク約 1,500。テストを実行して報酬 | 狙いではない。ただし 1 turn 8k の予算で学習 | Qwen3.5 互換（template 同一） |
| 5 | NeoHorse-1-4B | **LCB v6 59.43（+5.72）**・HumanEval 96.95（+9.75）・IFBench 65.33（+5.0）・agent 系 +0.8〜+10.5・10 本平均 64.87（+5.93） | SGLang 0.5.17・T1.0 / top_p 0.95 / top_k 20 / presence 1.5・**thinking on** | routing を使った curriculum SFT ＋ on-policy 蒸留（agent harness 向け） | いいえ | `enable_thinking` |
| 6 | Aztec-Coder-4B | 自前の held-out 94 bug: 7.0 → 60.8%（per-attempt。初版の 82.9% は混入で訂正済み）・TB1.0 33.8（±0）・**TB2.1 11.2（−3.4）**・MMLU-Pro 70.0（+6）・IFEval 87.21（+2.6） | T1.0 / top_p 0.95 | GLM-5.3 の検証済みトレース 1,875 本で SFT → SWE 237 問で on-policy GRPO 145 batch。Nemotron-Post-Training-v2 の一部を混ぜる | いいえ | `qwen3` reasoning parser・interleaved thinking |
| 7 | Agents-A1-4B | LCB v6 59.6（+3.8）・SciCode 29.6（+13.5）・IFEval 94.8（+5.0）・IFBench 69.1（+9.9）・BrowseComp 66.8（+19.6）・GAIA 95.1（+36.8） | T0.85 / top_p 0.95 / presence 1.1 推奨・system prompt 推奨 | 全領域 SFT → 領域別の teacher → multi-teacher の on-policy 蒸留 | いいえ | 独自 template |
| 8 | DN-MOPD-Qwen3.5-4B | 領域平均: Math（AIME25/26）54.0（+1.8）・Code（LCB v5/v6）45.4（+7.3）・IF 58.2（+5.4） | **non-thinking・上限 16,384**・T1.0 / top_p 1.0 | 同じ 4B の math / code / IF の GRPO expert（応答 ≤ 8,192）から on-policy 蒸留（80 update） | 明記なし。8k で学習 | non-thinking |
| 9 | Qwen3.5-4B-Base | 値なし（fine-tune 用） | — | 事前学習のみ | — | template 無し |
| 10 | Qwen3.5-2B | thinking: GPQA 51.6・HMMT Feb25 22.9・HMMT Nov25 19.6・MMLU-Pro 66.5（同じ表で Qwen3-4B-2507 は 65.8 / 57.5 / 69.6 / 74.0） | thinking は T0.6 | Qwen 公式 | — | **既定は non-thinking** |
| 11 | empero Qwen3.8-2B-Distill | （未確認・4B と同系の作り） | — | Qwen3.8-2.4T の蒸留 SFT | いいえ | — |

見送り（表に入れていない）:
- **思考の短縮が売り**: Noema-1.5-4B Fast / Deep、Jackrong の Qwen3.5-4B-Neo と Claude-4.6-Opus-Reasoning-Distilled(-v2)、budget-internalization-iclr2027 の 45 本（4k〜32k の予算での GRPO / SFT。Reasoning Gym・LCB・Lean を含む）。
- **中身が base と同じ**: `OrionLLM/GRM-2.5`（0dcf5739・"4B reasoning model" と称するが、抜き取りの 5 tensor がすべて Qwen3.5-4B と一致。公表値も公式とほぼ同じ: GPQA 76.7 vs 76.2、LCB 56.9 vs 55.8）、`hamishivi/Qwen3.5-4B`（template だけ変更・重みは一致）。
- **信頼性が低い**: `nitrai-research/Polaris-V1`（34dfa5ae・F16 に変換されている・MTP 無し）。比較表に "Claude Opus 5 96.8%" "Kimi K3" などの値を "Ideal" として並べ、文脈 1.59M を謳う。評価の手順は書かれていない。
- **用途が違う**:
  - decision model（1 forward で選択肢の確率を返す）: h2o-lightning-4b、Mica、Tev1-4B-experimental（license 未定）、Intern-Decision-4B、Wald-4B、JevK5 など。
  - GUI agent: Holo-3.1-4B（MTP 無し）。
  - deep research: allenai/tmax-4b・BAAI/AREX-Turbo。
  - 埋め込み: tencent/EVIE（`ColQwen3_5`）。
  - 医療 CT: nvidia/NV-Reason-CT（license `openmdw-1.1`）。
  - 証明問題の self-distillation: shuoxing/qwen-3.5-4b-absorb（LoRA r=64・709 問・生成 4,096 で学習）。
  - 問題の言い換え: RichardEllis の reduction-coldstart（下流の正答率は −8.3pt）。
  - KIMI-K2.5 の SFT: clzoro（カードの値は base のまま）。
  - Jackrong の DeepSeek-V4-Pro-Qwen3.5-4B: 数学・STEM の LoRA SFT。GSM8K 91.77 と MMLU-Pro だけで、思考の長さのデータは無い。

---

## モデルごとのメモ

### 1. Qwen/Qwen3.5-4B（と Qwen3.5-4B-Base）

- [事実] カードの比較相手は GPT-OSS-120B / 20B、Qwen3-Next-80B-A3B-Thinking、Qwen3-30B-A3B-Thinking-2507、Qwen3.5-9B。4B の HMMT Feb25 74.0 は GPT-OSS-20B の 76.7 に近く、Qwen3-30B-A3B-Thinking-2507 の 63.1 を上回る。LCB v6 55.8 は 9B（65.6）と 20B（74.6）を下回る。
- [事実] 推奨は 4 系統。
  - thinking の汎用: T1.0 / top_p 0.95 / top_k 20 / presence 1.5
  - thinking の精密なコード: T0.6 / presence 0
  - non-thinking の汎用: T0.7 / top_p 0.8
  - non-thinking の推論: T1.0 / top_p 1.0 / top_k 40 / presence 2.0
  
  出力長は「通常 32,768、競技の難問は 81,920」。vLLM の MTP の例は `{"method":"qwen3_next_mtp","num_speculative_tokens":2}`。`--language-model-only` で vision を外せる。
- [事実] Noema の測定（vLLM 0.30.0・同じ harness・BF16）では、Qwen3.5-4B は T0.6 で弱い。LCB v6 は 57.1 → 36.9 に落ち、81,920 での打ち切りが 59%。GPQA-D の平均出力は 22.8K。Qwen の preset（presence 1.5）でも、32,768 の上限での doom loop は 29.6%。
  **[解釈]** 私たちの 61k の運用点では、温度と presence penalty の選び方が正答率を大きく動かしうる。対照を測るときは、Qwen の preset（T1.0・presence 1.5）を既定にする。
- [事実] Base は 2026-02-27 作成（instruct より 1.5 時間早い）。重みは instruct と別（抜き取りで不一致）。tokenizer.json の違いは「前提」の節に書いた。
- [解釈] SFT の起点を instruct にするか Base にするかは、9B 版と同じ問題。27B のトレースの量が数百本なら、思考の型を既に持つ instruct を起点にするのが自然。

### 2. empero-ai/Qwen3.8-4B-Distill

- [事実] カードのタイトルは "Qwen3.8-4B" だが、Qwen 公式ではない。teacher は Qwen3.8 2.4T A95B（"internal distillation datasets"）で、約 45,000 トレースを full SFT した。"for the strongest code performance … use Qwen3.8-9B" と書いてあり、4B は数学・推論・IF の配合。寄付のアドレスが載っている。
- [事実] 重みは base と違う（抜き取りの 5 tensor すべて）。MTP の 3 tensor は base と一致した。full FT と書いてあるが、MTP の head は学習されていないと読める。
- [解釈] 評価が gsm8k と MMLU だけで、しかも gsm8k が下がっている。強いという根拠は無い。測る価値は「Qwen3.8 の思考の型を数万本の SFT で入れた 4B が、ARC の直答で base より上か下か」を、私たちが自前で SFT する前に 1〜2 本で見られること。下がるなら、ideas の懸念（数百本の SFT は 4B に移りにくい・短い列は当たりを落とす）の傍証になる。

### 3. wflying/Qwen3.5-4B-RL-MATH

- [事実] 作者は 9B 版の `Qwen3.5-9B-RL-IF-MATH-LOGIC` と同じ。4B は 1 段目（数学 15k）だけで、logic（Reasoning Gym・Guru）の段は無い。それでも ZebraLogic +7.2 と LCB +10.5 を報告している。比較相手に Qwen3.5-35B-A3B の non-thinking の値（AIME25 60.0・ZebraLogic 90.6）を並べている。
- [解釈] non-thinking の RL が thinking on の長い思考に移るかは不明（9B 版と同じ）。本数の予算を考えると、関門では thinking on の 1 本をまず測る。thinking off の直答も安いので（出力が短い）、同じ本数で on / off の両方を測る価値はある。

### 4. microsoft/FrogNano-4B-2609

- [事実] 学習は 2026 年 6〜8 月、公開は 9-22。技術報告は https://aka.ms/frognano-tech-report （本文は未取得）。harness は https://github.com/microsoft/FrogNano 。
  - 最初の 4 反復は文脈 65,536・75 turn、5 反復目は約 131K・150 turn。
  - 報酬の hacking は「解析した範囲では見つからなかった」。
  - 「数学・一般の能力は未評価で、base の値を FrogNano に帰すな」と明記している。
- [事実] license の表記が食い違う。YAML は `license: mit`、本文の表は "Apache License 2.0. … derived from Qwen/Qwen3.5-4B"。LICENSE ファイルは無い。
- [解釈] 「他モデルのトレースを使わず、実行報酬の RL だけで base から +22pt」は、私たちが考えている「Python の `transform(grid)` を書かせて実行で検証する RL」と同じ型の成功例。ただし多 turn・道具ありの SWE であって、単発の関数を合成する能力が上がったかは分からない。直答の関門より、プログラム合成の関門（関数を書かせて train ペアで実行検証）で測るべき候補。

### 5. TokenRhythm/NeoHorse-1-4B

- [事実] likes 2,554 は 4B 派生で突出しているが、DL は 5,925 と少ない。text だけに再パッケージされている（vision を除去・tensor 名を変更）。MTP の tensor は無いのに、config は `mtp_num_hidden_layers: 1` のまま。
- [解釈] vLLM で MTP の speculative を有効にすると、読み込みで失敗するか、乱数の head になる。使うなら MTP は off。thinking on で LCB +5.7 は、自己申告の中では「長い思考 × コード」の伸びとして一番素直な値。プログラム合成の路線では、FrogNano と並ぶ 2 番手。

### 6. jsbaicenter/Aztec-Coder-4B

- [事実] PREVIEW。"git checkout / restore / stash で未コミットの作業を消す" という既知の問題をカード自身が書いている。混入の訂正（82.9 → 60.8%）を自分で公表しているのは誠実。TB2.1 は base より下がった（14.6 → 11.2）。
- [解釈] SWE の agent に特化していて、単問の推論への効果は不明。後回し。

### 7–8. Agents-A1-4B・DN-MOPD-Qwen3.5-4B

- [事実] Agents-A1-4B は 35B-A3B の Agents-A1 の小型版。LCB v6 +3.8、SciCode +13.5。MTP 無し、独自の template と推奨の system prompt あり。DN-MOPD は non-thinking・16k の上限で、Code が +7.3。
- [解釈] どちらも ARC の直答に効く根拠が薄い。後回し。

### 10–11. Qwen3.5-2B と empero Qwen3.8-2B-Distill（簡単に）

- [事実] 2B は thinking でも HMMT Feb25 が 22.9 と、4B（74.0）より大きく弱い。既定は non-thinking。
- [解釈] L4 での速さ（重み 4.55 GB）は魅力だが、数学の公表値から見て、長い思考の直答では 4B の対照より上に来る見込みは薄い。測るなら 4B の対照の後。

---

## ライセンスの要注意（ARC Prize の公開要件に照らして）

- [事実] 本コンペの規約（`data/inputs/kaggle/2026-10-16/arc-prize-2026-arc-agi-2/pages/rules.md`）は次の 3 点。
  - 入賞者のライセンスは **CC BY 4.0**（"Open Source - CC BY 4.0"）。
  - 使う open source のコードは「OSI 承認かつ商用利用を制限しない」もの。
  - 「互換性の無い license の入力データや pretrained model を使った場合、そのデータ・モデルには open source の license を付与しなくてよい」（Winner License の 3 項）。
- **問題なし（permissive）**: Qwen3.5-4B / Base / 2B、wflying、NeoHorse、DN-MOPD、Agents-A1、Aztec、empero（重み）は Apache-2.0。
  ただし empero・Aztec・Agents-A1・FrogNano は repo に LICENSE ファイルが無い（タグだけ）。再配布するときは Qwen3.5 の Apache-2.0 の文面を同梱する（[解釈]）。
- **要確認**:
  - FrogNano: YAML（MIT）と本文（Apache-2.0）が食い違う。どちらも permissive だが、どちらで受けるかを決めて記録する。
  - empero Qwen3.8-4B / 2B-Distill: teacher が Qwen3.8-2.4T（`qwen3.8-max` license）。
  - Qwen3.8-Flash-Next（と Intel の量子化版）: `qwen-community-1.0`。OSI 承認ではなく、MaaS の商用に別 license が要る。その出力を小型モデルの蒸留に使う場合の扱いは **[未検証]**。
  - Tev1-4B-experimental: "release license … is being finalized"（未確定）。
  - Noema（除外済み）: YAML に license が無く、`LICENSE-Qwen3.5` だけがある。
  - 学習データ: Aztec の GLM-5.3 のトレース、Jackrong 系の Claude / DeepSeek の出力は、提供元の利用規約に触れうる。

---

## ARC-AGI の公開評価（4B 級）

- [事実] 4B 級の LLM が長い思考で直答した ARC-AGI-1 / 2 の公表スコアは見つからなかった。調べた範囲は次のとおり。
  - web 検索（"Qwen3.5-4B ARC-AGI-2 score"、"4B model ARC-AGI-2 2026 arxiv" など）。
  - MathArena の Qwen3.5-4B のページは数学の競技だけで、パズル系の値は無い。
  - Kaggle CLI で本コンペの kernels を `qwen3.5-4b`・`qwen3-5-4b`・`qwen3.8-4b`・`noema`・`frognano`・`neohorse`・`aztec` で検索した。見つかったのは既知のものだけ。
    - rushkiller（Hansen）の G0 系: Qwen3.5-4B の LoRA r=16、eval 98 ケースで exact@1 が 9〜10、提出の LB は 0.00。[small-model-candidates-2026-10](small-model-candidates-2026-10.md) に既出。
    - `boristown/agi-arc-route-2-qwen3-5-4b-lora-compat`（2026-06-26）。
    - `russcore/arcagi2-qwen38-freeform-direct`（2026-08-23・Qwen3.8 の直答）。
- [事実] 小型を扱った 2025〜2026 の公表例（いずれも 4B の LLM の長い思考による直答ではない）:
  - NVARC（2025・Qwen3 4B 系の SFT ＋ per-task の TTT・盤だけを出力・思考なし）: Kaggle の private で 24.03%（The ARC of Progress の集計・https://arxiv.org/html/2603.13372v1 ）。私たちの計測リグの base `sorokin/qwen3_4b_grids15_sft139` はこの系統。
  - The ARC of Progress（2026-02・82 手法の survey）: Kaggle の制約下の 660M〜8B のエントリが競争的な結果を出していること、ARC-AGI-1 → 2 で全パラダイムの性能が 2〜3 分の 1 に落ちることを報告。
  - A Systematic Study of Small Language Models on Abstract Reasoning Tasks（arXiv 2610.08680・2026-10-06）: ARC-AGI ではなく ARC-TGI での 1,000 run 超の SFT の研究。abstract にモデル名・サイズ・数値は無い。主張は 3 点: 分布内では高精度が出せる、grid の大きさを変えただけで分布外になり急落する、「実行可能な規則」を出させると盤を直接生成しても出ない正解が一部出る。https://arxiv.org/abs/2610.08680
  - ARC-AGI-2 の技術報告（arXiv 2505.11831）: ARC-AGI-2 では 5% 未満のスコアは一般に意味のある差として扱わない。
- [解釈] 否定材料として使えるのは「4B の LLM の長い思考による直答で、ARC-AGI-2 の公開スコアは存在しない」ということだけ。「4B では解けない」という証拠は無い。
  手元の前例: Spark-X2.6-4B（別 tokenizer）は h1 の直答 1 本で 0.435。27B（Qwen3.8）は h1 raw 18.0。Qwen3.5-4B は素の状態ではまだ測っていない。ideas（10-19）の「4B は ARC-2 eval で 8 本ほぼ全部 0 点」は LoRA の提出（LB 0.00）由来の見立てで、長い思考の直答を測ったものではない。
  SLM の研究の「実行可能な規則のほうが盤の直接生成で出ない正解を拾う」は、FrogNano / NeoHorse をプログラム合成の路線で測る根拠の 1 つになる（ただし ARC-TGI での話）。

---

## 出典（2026-10-23 取得）

- HF API:
  - https://huggingface.co/api/models/Qwen/Qwen3.5-4B
  - https://huggingface.co/api/models?filter=base_model:finetune:Qwen/Qwen3.5-4B&sort=downloads （adapter / merge / quantized も同様に列挙）
  - https://huggingface.co/api/models?filter=base_model:finetune:Qwen/Qwen3.5-4B-Base
  - https://huggingface.co/api/models?author=Qwen&sort=createdAt
  - https://huggingface.co/api/models?filter=qwen3_5&sort=likes
- Qwen:
  - https://huggingface.co/Qwen/Qwen3.5-4B （README・config.json・tokenizer.json・tokenizer_config.json・chat_template.jinja・LICENSE）
  - https://huggingface.co/Qwen/Qwen3.5-4B-Base
  - https://huggingface.co/Qwen/Qwen3.5-2B
  - https://huggingface.co/Qwen/Qwen3.5-9B
  - https://huggingface.co/Qwen/Qwen3.8-27B
  - https://huggingface.co/Qwen/Qwen3.8-Flash-Next （tokenizer.json・tokenizer_config.json・chat_template.jinja・config.json・LICENSE）
  - https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
- 候補のカード:
  - https://huggingface.co/empero-ai/Qwen3.8-4B-Distill
  - https://huggingface.co/empero-ai/Qwen3.8-2B-Distill
  - https://huggingface.co/wflying/Qwen3.5-4B-RL-MATH
  - https://huggingface.co/microsoft/FrogNano-4B-2609
  - https://huggingface.co/TokenRhythm/NeoHorse-1-4B
  - https://huggingface.co/jsbaicenter/Aztec-Coder-4B
  - https://huggingface.co/jsbaicenter/JSBAI-Coder-4B
  - https://huggingface.co/InternScience/Agents-A1-4B
  - https://huggingface.co/XINLI1997/DN-MOPD-Qwen3.5-4B （arXiv 2609.35347）
  - https://huggingface.co/XINLI1997/DN-MOPD-Qwen3.5-4B-teacher-math
  - https://huggingface.co/Nanbeige/Nanbeige4.2-3B
- 見送り:
  - https://huggingface.co/NoemaAI-labs/Noema-1.5-4B-Deep
  - https://huggingface.co/NoemaAI-labs/Noema-1.5-4B-Fast
  - https://huggingface.co/Jackrong/Qwen3.5-4B-Neo
  - https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2
  - https://huggingface.co/Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B
  - https://huggingface.co/budget-internalization-iclr2027/qwen3.5-4b-16k-grpo-reasoninggym-restedmarlin-s300
  - https://huggingface.co/OrionLLM/GRM-2.5
  - https://huggingface.co/hamishivi/Qwen3.5-4B
  - https://huggingface.co/nitrai-research/Polaris-V1
  - https://huggingface.co/h2oai/h2o-lightning-4b
  - https://huggingface.co/sky7350/Mica-v0.1-4B
  - https://huggingface.co/togethercomputer/Tev1-4B-experimental
  - https://huggingface.co/internlm/Intern-Decision-4B
  - https://huggingface.co/Hcompany/Holo-3.1-4B
  - https://huggingface.co/allenai/tmax-4b
  - https://huggingface.co/shuoxing/qwen-3.5-4b-absorb
  - https://huggingface.co/RichardEllis/qwen3.5-4b-reduction-coldstart
  - https://huggingface.co/clzoro/Qwen3.5-4B-KIMI-Distill
  - https://huggingface.co/tencent/EVIE-Preview-4.5B
- 第三者の評価:
  - https://matharena.ai/models/qwen_qwen3_5_4b
  - Noema の README の Qwen3.5-4B の測定（上記のカード）
- ARC:
  - https://arxiv.org/html/2603.13372v1
  - https://arxiv.org/abs/2610.08680
  - https://arxiv.org/pdf/2505.11831
  - https://www.kaggle.com/code/rushkiller/n100-g0-rule-beam-and-ttt-ablation
  - https://www.kaggle.com/code/boristown/agi-arc-route-2-qwen3-5-4b-lora-compat
- 規約: `data/inputs/kaggle/2026-10-16/arc-prize-2026-arc-agi-2/pages/rules.md`（Winner License・Use of Open Source）
