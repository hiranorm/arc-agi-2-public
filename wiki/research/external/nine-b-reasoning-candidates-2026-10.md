# 9B 級（7〜12B）の推論モデル候補 — Qwen3.5-9B 系を中心に（2026-10）

> 取得 2026-10-23（subagent 調査）

関連: [ideas の「学習の器を 9B に」](../../experiments/ideas.md)・[small-model-candidates-2026-10](small-model-candidates-2026-10.md)・[small-model-training-2026-10b](small-model-training-2026-10b.md)・[spark-x26-4b-2026-10](spark-x26-4b-2026-10.md)・[base-model-candidates-30b-2026-10](base-model-candidates-30b-2026-10.md)

表記: **[事実]** = 一次情報（HF API・config.json・README・tokenizer.json を自分で取得して比べたもの）。**[解釈]** = そこからの推論。**[未検証]** = 確かめられなかったもの。
HF の downloads は API の値（直近 30 日）で、取得日はすべて 2026-10-23。

---

## 結論

### 前提として分かったこと

- **[事実] Qwen3.8-27B の tokenizer は Qwen3.5-9B の tokenizer と、テキストについては一致する。** 両方の `tokenizer.json` を取得して比べた。vocab 248,044 件・merges 247,587 件・pre_tokenizer・normalizer はすべて一致した。違うのは、Qwen3.8 側に added token が 7 個（`<|audio_start|>` `<|audio_end|>` `<tts_pad>` `<tts_text_bos>` `<tts_text_eod>` `<tts_text_bos_single>` `<|audio_pad|>`、id 248070〜248076）多いことだけ。どちらも `vocab_size` は 248,320（padded）。
  **[解釈]** 27B の正解トレース（テキスト）は、Qwen3.5-9B 系に同じ token id 列のまま SFT や RFT で入れられる。ideas.md にある「tokenizer の一致は未確認」はこれで解消した。
  ただし chat template は別物。Qwen3.8 は system に reasoning_effort の文（xhigh なら "Reasoning effort is set to xhigh. Please think carefully …"）を差し込むが、Qwen3.5-9B の template には `reasoning_effort` が無い。学習データを render するときは、この文を自前で入れるかどうかを決めておく必要がある。
- **[事実] ≤9B の dense な Qwen3.8 は、2026-10-23 の時点でも存在しない。** HF の Qwen org を新しい順に並べると、Qwen3.8 は `Qwen3.8-27B`（+FP8）、`Qwen3.8-Flash-Next`（`Qwen4ExpForConditionalGeneration`・179,999,981,459 params・license は `qwen-community-1.0`）、`Qwen3.8-2.4T-A95B`（license `qwen3.8-max`）の 3 系統だけだった。Qwen3.6 にも 9B は無い（27B と 35B-A3B のみ）。
  "Qwen3.8-9B" という名前の repo は有志のもの（`empero-ai/Qwen3.8-9B-Distill`。中身は Qwen3.5-9B に Qwen3.8 の出力を蒸留したもの）と、`asahi-jp/Qwen-3.8-9B-*-ov`（OpenVINO 版）しかない。
- **[事実] Qwen3.5-9B の派生で、推論精度を狙った RL を組織規模で行い、AIME・HMMT・ARC 系を報告しているものはほとんど無い。** `base_model:*:Qwen/Qwen3.5-9B` の派生 2,796 件を API で列挙したが、大半は量子化、uncensored、agent・tool・SWE 向けの post-train、それに Claude・Gemini・DeepSeek・GLM の出力を LoRA で SFT した有志のもの。
- **[事実] 9B 級の ARC-AGI-2 の公表スコアは見つからなかった**（詳しくは「ARC-AGI の公開評価」の節）。**[解釈]** 公表されたベンチ値が私たちの直答を予測しなかった前例は 3 件ある（Gemma 4 31B は raw 3.33 / 33、Muse Glimmer-30B は 5.5、Nemotron Bolt は 1 / 33。27B は 18.0。exp049 / 050 / 066）。だから以下の順位は「測る価値がある順」であって、「当たる順」ではない。

### 最初の精度の関門（h1 × 直答 × 1〜2 本）に入れる 3 本

1. **`Qwen/Qwen3.5-9B`（対照・必須）** — **[解釈]** どの派生を評価するにも土台の値が要る。Apache-2.0。vLLM はネイティブの `Qwen3_5ForConditionalGeneration` で動く（27B と同じ arch）。MTP の重み（15 tensor）も残っている。tokenizer は Qwen3.8 とテキストで一致。公式の thinking の推奨は max 81,920 token で、長い思考を前提にしたモデル。
2. **`ornith-ai/Ornith-1.5-9B`** — 自己申告の値で、推論系の伸びがいちばん大きい派生。GPQA-Diamond 86.4（素の 9B は 81.7）、HLE（道具なし）20.2（14.7）。RL は「タスク生成 → scaffold → rollout」を一緒に最適化する自己改善ループ。思考を短くする施策は書かれていない。MIT。`tokenizer.json` は Qwen3.5-9B と**バイト単位で同一**（sha 一致）、MTP も残っている。
   弱点: 中身は agentic coding 向けで、AIME・HMMT・パズル系の値は無い。学習データも非公開。
3. **`wflying/Qwen3.5-9B-RL-IF-MATH-LOGIC`** — 候補の中で唯一、**論理パズルで RL** されている（Nemotron-RL-ReasoningGym 7,486 件と Guru の zebra / ordering / graph の logic 3,266 件を含む）。自己申告で ZebraLogic 93.3（素の 9B は 71.5）、AIME25 85.0（51.66）、HMMT25 73.54（39.37）。
   重大な注意: **non-thinking（`enable_thinking=False`）で SFT・RL・評価されている**。thinking を on にした長い思考で効くかは不明。DL 19 の個人のリリースで、第三者の再現は無い。
   - 代わりの 3 本目は `empero-ai/Qwen3.8-9B-Distill`。Qwen3.8-2.4T の思考トレース約 7 万件を full SFT したもの。カードに「teacher の長い熟考を受け継ぐ」とあり、思考を短くする向きではない。ただし評価は gsm8k と MMLU だけで弱い（gsm8k は −1.5pt）。

**見送り（思考の短縮が売り）**: `Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2`（"think more economically"・トークンを 20% 以上削減と明記）と `Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash`（"efficient-inference"・8,000 件の LoRA SFT）。ユーザーの条件で外した。

---

## 表 1: メタデータ（HF API と config.json）

順位は「最初の関門に入れる価値」の順（[解釈]）。sha は HF API の `sha`（main）。params は safetensors の総数で、vision tower と MTP を含む場合がある。

| # | repo | revision sha | 作成 | DL(30d) | base | architectures / model_type | vLLM | params | dtype・容量 | vocab / tokenizer | MTP | license |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a | 2026-02-27 | 6,689,005 | Qwen3.5-9B-Base | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 9,653,104,368 | BF16・19.31 GB | 248,320・**Qwen3.8 とテキスト一致** | あり | Apache-2.0 |
| 2 | ornith-ai/Ornith-1.5-9B | 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 | 2026-08-18 | 460,907 | Qwen3.5 系（タグ無し・カードに記載） | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ（vLLM ≥ 0.19.1） | 9,653,104,368 | BF16・19.31 GB | 248,320・tokenizer.json は Qwen3.5-9B と sha 一致 | あり | MIT（LICENSE ファイルは repo に無い） |
| 3 | wflying/Qwen3.5-9B-RL-IF-MATH-LOGIC | 2f4c3c4898df8578a87a4b0a956de40757415cf8 | 2026-10-12 | 19 | Qwen/Qwen3.5-9B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 9,653,104,368 | BF16・19.31 GB | 248,320・vocab と merges は一致・pre_tokenizer の正規表現が別（後述） | あり | Apache-2.0（データは ODC-BY / CC BY 4.0 / MIT / Apache） |
| 4 | empero-ai/Qwen3.8-9B-Distill | 0934f3d2327ff2df2197495278c4c46ae5a56bd9 | 2026-08-15 | 9,608 | Qwen/Qwen3.5-9B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 9,653,104,368 | BF16・19.31 GB（1 ファイル） | 248,320・Qwen3.5-9B と sha 一致 | （index 無し・総数は base と同じ） | Apache-2.0（teacher は Qwen3.8-2.4T = `qwen3.8-max` license・要確認） |
| 5 | ornith-ai/Ornith-1.0-9B | 83dc1f5e24ef8527af019a6b3bf66ac0f1c2c999 | 2026-06-21 | 804,623 | Qwen3.5 系 | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 9,409,813,744 | BF16・18.82 GB | 248,320・pre_tokenizer が別 | **無し** | MIT |
| 6 | TokenRhythm/NeoHorse-1-9B | ba5b6e40d88a6ddf4591e176738254a3bc715765 | 2026-09-05 | 2,884 | Qwen/Qwen3.5-9B | **Qwen3_5ForCausalLM / qwen3_5_text**（text のみ） | ネイティブ（registry に Qwen3_5ForCausalLM あり） | 8,953,803,264 | BF16・17.91 GB | 248,320・sha 一致 | 無し | Apache-2.0 |
| 7 | XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B | 2367e865d009c13ac81713a2878291d33ab28177 | 2026-09-21 | 25,918 | Qwen/Qwen3.5-9B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ（template は MiMo 版・`--reasoning-parser mimo`） | 9,409,813,744 | BF16・18.82 GB | 248,320・pre_tokenizer が別 | 無し | MIT（LICENSE ファイル無し） |
| 8 | XINLI1997/DN-MOPD-Qwen3.5-9B | 1a970a891ed63ff9b4d00dac9582527c3bbe0a80 | 2026-09-30 | 23 | Qwen/Qwen3.5-9B | Qwen3_5ForConditionalGeneration / qwen3_5 | ネイティブ | 9,409,813,744 | BF16・18.82 GB | 248,320・sha 一致 | 無し（カードに明記） | Apache-2.0 |
| 9 | google/gemma-4-12B-it | 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 | 2026-05-23 | 1,695,067 | google/gemma-4-12B | Gemma4UnifiedForConditionalGeneration / gemma4_unified | main の registry にあり（0.30 で動くかは未確認） | 11,959,730,224 | BF16・23.92 GB | **262,144（別 tokenizer）** | —（assistant の drafter が別 repo にある） | Apache-2.0 |
| 10 | ibm-granite/granite-4.2-8b | a7042144125ce5ae64f89610e8289647fc000b9a | 2026-08-07 | 86,110 | granite-4.1-8b-base | GraniteForCausalLM / granite | ネイティブ（reasoning parser は repo 同梱の `granite_thinking_parser` か `nemotron_v3`） | 8,791,592,960 | BF16・17.58 GB | **100,352（別 tokenizer）** | — | Apache-2.0 |
| 11 | nvidia/Nemotron-Cascade-8B-Thinking | 922c4fe0b33248fa02d2ed450046755f6442e638 | 2025-12-08 | 1,167 | Qwen3-8B 系 | Qwen3ForCausalLM / qwen3 | ネイティブ | 8,190,735,360 | BF16・16.38 GB | **151,936（Qwen3 の tokenizer）**・max_pos 32,768 | — | **NVIDIA Open Model License**（要確認） |

参考（測定済み）: `XHToken/Spark-X2.6-4B`（66e3ae7bee54e0a523d692cb8ef841f35409807b・Apache-2.0・`Spark2_5ForCausalLM`・trust_remote_code と vLLM の外部 plugin が必要・vocab 131,072）。詳細は [spark-x26-4b-2026-10](spark-x26-4b-2026-10.md)。

### tokenizer の照合（[事実]・tokenizer.json の sha と中身の diff）

- **Qwen3.5-9B と sha が一致**: Ornith-1.5-9B、NeoHorse-1-9B、empero Qwen3.8-9B-Distill、DN-MOPD-Qwen3.5-9B。
- **19.99 MB の再シリアライズ版**: Ornith-1.0-9B、MiMo-V2.6-Distill、wflying。vocab と merges は Qwen3.5-9B と一致するが、pre_tokenizer の Split の正規表現が違う（Qwen3.5 は `[\p{L}\p{M}]+`、こちらは `\p{L}+`）。さらに ByteLevel の `trim_offsets` が true になっている。
  **[解釈]** 結合文字（\p{M}）を含む文字列の分割だけが変わる。数字・英語・ARC の盤面の token 化は同じになるはず。学習と推論では `Qwen/Qwen3.5-9B` の tokenizer を明示して読み込むのが安全。
- allenai/tmax-9b と Jackrong 系は別の 19.99 MB 版だが、pre_tokenizer は一致していた。
- Qwen3.8-27B と Qwen3.5-9B の差は、上に書いた audio / TTS の special token 7 個だけ。

---

## 表 2: 公表値・学習法・思考の制御

Δ は base（素の Qwen3.5-9B）との差。すべて作者の自己申告で、第三者の再現は無い。

| # | repo | 推論系の公表値（base 比） | 評価の予算・設定 | 学習法 | 思考の短縮を狙うか | 思考の knob |
|---|---|---|---|---|---|---|
| 1 | Qwen3.5-9B | GPQA-D 81.7・HMMT Feb25 83.2・HMMT Nov25 82.9・LCB v6 65.6・MMLU-Pro 82.5・SuperGPQA 58.2・OJBench 29.2・PolyMATH 57.3。VL の ZEROBench 3.0・BabyVision 28.6/25.8。第三者の転記（Spark のカード）では AIME 2026 88.2・HMMT Feb26 70.8 | カードに予算の記載は無い。推奨は「数学・プログラミングの競技は max 81,920」・thinking の汎用は T1.0 / top_p 0.95 / top_k 20 / presence 1.5 | Qwen 公式の post-train（「million-agent の環境で RL を scale」） | いいえ | `enable_thinking` だけ（reasoning_effort は無い） |
| 2 | Ornith-1.5-9B | GPQA-D **86.4**（+4.7）・HLE 道具なし **20.2**（+5.5）・道具あり 30.5（+6.0）・SWE-V 70.6（+17.4）・TB2.1 46.2（+24.9）・BrowseComp 56.4（+14.9） | 5 回平均・T1.0。数学・コードの単問ベンチは無い | Ornith-1.0（Qwen3.5 / Gemma4 に CPT・mid-train・post-train）に、タスク生成・scaffold・rollout を一緒に最適化する RL | 記述なし（いいえ） | Qwen 互換・`enable_thinking`（template は過去 turn の思考を残すよう改変） |
| 3 | wflying RL-IF-MATH-LOGIC | AIME24 90.21（+19.38）・**AIME25 85.0（+33.34）**・HMMT25 73.54（+34.17）・**ZebraLogic 93.3（+21.8）**・GPQA-D 76.52（**−2.02**）・IFBench 59.33（+25.75） | **non-thinking**・T0.6 / top_p 0.95・EvalScope・生成上限の記載なし | SFT（non-thinking のデータ）→ NGRPO の RLVR を 2 段（math 15k → IF・math・logic 46k） | 明記なし。ただし non-thinking の学習 | 学習・評価は `enable_thinking=False` |
| 4 | empero Qwen3.8-9B-Distill | gsm8k_cot 0.870（**−0.015**）・MMLU CoT 0.751（+0.205） | lm-eval-harness の HF backend・T0.6・max_new_tokens 16,384 推奨 | Qwen3.8-2.4T-A95B の約 7 万トレースを full SFT（off-policy 蒸留・TRL） | いいえ（「teacher の長い熟考を継ぐ」と明記） | Qwen3.5 互換 |
| 5 | Ornith-1.0-9B | 推論の単問ベンチは無い（SWE-V 69.4・TB2.1 43.1 など coding だけ） | 同上 | 自己改善 RL（rollout と scaffold） | いいえ | 同上 |
| 6 | NeoHorse-1-9B | LCB v6 65.14（**±0**）・HumanEval 98.17（+5.49）・IFBench ±0・agent 系 +0.5〜+11 | SGLang 0.5.17・T1.0・thinking on | routing を使った curriculum SFT ＋ on-policy 蒸留（agent 向け） | いいえ | `enable_thinking` |
| 7 | MiMo-V2.6-Distill-Qwen-9B | 推論の単問ベンチは無い（SWE-V 61.1 vs 60.0・SWE Pro 44.6 vs 32.0 など） | — | MiMo-V2.6 の出力 77.4B token の SFT（agent・code・cyber・visual） | いいえ | `enable_thinking` |
| 8 | DN-MOPD-Qwen3.5-9B | AIME25 58.9（+1.2）・AIME26 67.7（+5.1）・LCB v6 51.4（±0） | **non-thinking・上限 16,384**・avg@64 | 同じ 9B の math / code / IF の RL expert 3 体から on-policy 蒸留（80 update・応答 ≤ 8,192） | 明記なし。8k で学習 | non-thinking |
| 9 | Gemma-4-12B-it | AIME 2026 道具なし 77.5・LCB v6 72.0・GPQA-D 78.8・**BBEH 53.0**・HLE 5.2・MMLU-Pro 77.2（Google 公式） | 記載なし | Google の post-train | いいえ | thinking の on / off（system の `<|think|>`） |
| 10 | Granite-4.2-8B | AIME25 86.67・HMMT Feb25 78.33・GPQA 64.14・LCB v6 73.24（IBM 公式） | 推奨 T1.0 / top_p 0.95・thinking の max_new_tokens 8,192（難問は増やす） | SFT → multi-env の GRPO（NeMo RL / Gym）→ RLHF | **README のコメントアウト部に「最後の phase で CoT を短縮」とある**（後述） | thinking / non-thinking / **low-effort** |
| 11 | Nemotron-Cascade-8B-Thinking | AIME25 81.4（Qwen3-8B 67.3）・AIME24 88.8・LCB v6 71.4・GPQA-D 66.7 | **max 64K**・T0.6 / top_p 0.95 | 領域ごとの逐次 RL（Cascade RL） | いいえ | thinking 専用 |

見送り（表に入れていない）:
- 思考の短縮が売り: Jackrong の Claude-4.6-Opus-Reasoning-Distilled-v2、Qwen3.5-9B-DeepSeek-V4-Flash。
- 用途が違う: allenai の tmax-9b と qwen35-9b-*（terminal agent・DPPO）、feyninc/sqrl-9b（text-to-SQL）、ElvisWang111 の OutsideTheBox（WebShop）、khazarai の Kimi-k3-Distilled（agent の軌跡）、rishanthrajendhran/POLARIS-9B（創作・**gated manual**・license other）、IAAR-Shanghai/Metis-9B（独自 arch の `MetisForCausalLM`・trust_remote_code）。

---

## モデルごとのメモ

### 1. Qwen/Qwen3.5-9B（と Qwen3.5-9B-Base）

- [事実] Base は 2026-02-26 作成、sha 68c46c4b3498877f3ef123c856ecfde50c39f404、Apache-2.0、DL 366,124。カードにベンチの値は無い（「fine-tune 用。control token は LoRA の PEFT で使えるよう学習済み」とある）。
- [事実] 構造: 32 層 = 8 ×（3 ×（Gated DeltaNet → FFN）→ 1 ×（Gated Attention → FFN））、hidden 4096、FFN 12,288、full attention は Q16 / KV4 × 256、文脈 262,144（YaRN で 1,010,000）、MTP は multi-step で学習、embedding は untied。
- [事実] ベンチ表の比較相手は GPT-OSS-120B / 20B、Qwen3-Next-80B-A3B-Thinking、Qwen3-30B-A3B-Thinking-2507。GPQA-D 81.7 は GPT-OSS-120B の 80.1 を上回る。LCB v6 65.6 は GPT-OSS-20B の 74.6 を下回る。
- [解釈] 長い思考を前提とした推奨（81,920）なので、私たちの 61k 運用点とも整合する。最初の関門は素の 9B で、27B（h1 raw 18.0）や Spark（h1 で 1 本 0.435）と同じ運用点で測る。

### 2. ornith-ai/Ornith-1.5-9B

- [事実] カードの比較は Ornith-1.5-9B / Ornith-1.0-9B / Qwen3.5-9B / Qwen3.6-35B-A3B / Gemma-4-31B。推論の項目は HLE（道具なし）20.2 / 16.8 / 14.7 / 21.4 / 19.5、GPQA-D 86.4 / 82.5 / 81.7 / 86.0 / 84.3。HLE の採点者は Claude 4.6 Opus。
- [事実] vLLM の起動例に `--trust-remote-code` が付いているが、config は標準の `Qwen3_5ForConditionalGeneration` で auto_map は無い。つまり remote code は実際には不要。
- [事実] 系譜: Ornith-1.0 は "post-trained on top of Gemma 4 and Qwen 3.5"（9B は Qwen3.5 系）。1.5 では RL のループにタスク生成まで含めた。ブログは https://ornith.ai/ornith_1_5.html （本文は未取得）。
- [解釈] MTP の 15 tensor は残っているが、再学習されたか base の写しかは分からない。写しなら受理率が落ちる可能性があるので、MTP を使うなら受理率を実測する。思考の長さの傾向は未知。agent 向けの RL が単問の長い思考を短くしているおそれもあるので、関門では思考長の分布も記録する。

### 3. wflying/Qwen3.5-9B-RL-IF-MATH-LOGIC

- [事実] 2 段目の RL データ `wflying/rl-if-math-logic-46k`（2026-10-13・license other）の内訳: IF 15,994（allenai・ODC-BY）、Klear の math 15,000（Apache）、`nemotron_rl_reasoning_gym` 7,486（CC BY 4.0）、Guru 7,500（MIT・table 4,234 ＋ logic 3,266 = ordering 1,381 / graph 903 / zebra 982）。1 段目の `math-rlvr-15k` は allenai の RLVR-MATH と Dolci-RL-Zero-Mix から。
- [事実] カード自身が「GPQA-D は下がる」「SFT と各 RL 段の寄与は分離していない」「SFT のデータ名・全ハイパラは未記載」と書いている。
- [解釈] reasoning-gym 系のデータには ARC 由来のタスク（arc_1d / arc_agi / rearc）が含まれることがある。今回の 7,486 件にそれが入っているか、また ARC-AGI-2 の public eval と重なるかは**未検証**。ARC で効いた場合、それが汎化か混入かを切り分ける必要がある。
- [解釈] 一番のリスクは non-thinking で学習されていること。thinking を on にした 61k の直答で base より良くなる保証は無い。関門では thinking on と off の両方を見るのが本筋だが、本数の予算を考えると、まず thinking on の 1 本だけにするのが妥当。

### 4. empero-ai/Qwen3.8-9B-Distill

- [事実] カードのタイトルは "Qwen3.8-9B" で、Quickstart の id は `empero-ai/Qwen3.8-9B`（この repo 名と違う・存在しない）。評価は gsm8k と MMLU だけ。寄付のアドレスが載っている。
- [解釈] Qwen 公式ではない。teacher の Qwen3.8-2.4T-A95B は Apache ではなく `qwen3.8-max` の license なので、その出力で学習した重みをそのまま Apache と言えるかは確かめられなかった。私たちが 27B の自前のトレースで SFT するなら、この repo を出発点にする必然性は薄い。「Qwen3.8 の思考の型を既に持つ 9B」として測る価値はある。

### 5–8. agent・coding 向けの派生（Ornith-1.0・NeoHorse・MiMo・DN-MOPD）

- [事実] NeoHorse は LCB v6 が base と同じ 65.14。推論の単問ベンチでは伸びていない。MiMo-V2.6-Distill は SWE・agent の値だけ。DN-MOPD は non-thinking・8k で、AIME26 が +5.1 と伸びが小さい。
- [事実] MiMo の chat template は MiMo v2.6 版で、reasoning parser も `mimo`。Qwen3.5 の template とは違う。
- [解釈] どれも ARC の直答（長い単問の思考）に効く根拠が薄い。最初の関門の後回しにする。

### 9. google/gemma-4-12B-it

- [事実] "12B Unified" は encoder を持たない（画像・音声を線形層で embedding に直接射影する）。sliding 1024、文脈 256K。BBEH 53.0 は、公表値のある候補の中で唯一の抽象推論系の値。
- [解釈] 別の tokenizer（262,144）なので、27B のトレースは token id ではなく文字列からの再 token 化が必要。同系の Gemma 4 31B は h1 で raw 3.33（思考が上限前に終わる本が多い・exp049）。12B に期待する根拠は弱い。

### 10. ibm-granite/granite-4.2-8b

- [事実] README の Stage 3 に、コメントアウトされた文 "a closing phase shortens the model's chain-of-thought for improved token efficiency" がある（表示されている本文は RLHF までしか書いていない）。low-effort モードもある。
- [解釈] 実際の学習に CoT の短縮の phase が入っているかは不明。ユーザーの条件（短縮を売りにしない）からすると要注意。tokenizer も別。AIME25 86.67 は自己申告では強いが、公表値は ARC の直答を予測しなかった前例がある。

### 11. nvidia/Nemotron-Cascade-8B-Thinking（2025-12・参考）

- [事実] 2025-12 のリリースで、Qwen3-8B の構造と tokenizer。評価は 64K で行われている。
- **ライセンスの要注意**: NVIDIA Open Model License は OSI の permissive ではない。ARC Prize は入賞者に解法の permissive な公開を求めるので、組み込むなら規約の確認が必要（[解釈]）。

---

## ライセンスの要注意（ARC Prize の公開要件に照らして）

- **問題なし（permissive）**: Qwen3.5-9B / Base、NeoHorse、DN-MOPD、wflying（重み）は Apache-2.0。Ornith-1.0 / 1.5 と MiMo は MIT。Gemma-4-12B-it と Granite-4.2-8B は Apache-2.0。
  ただし Ornith-1.5 と MiMo は repo に LICENSE ファイルが無い（タグだけ）。Qwen3.5 由来の Apache-2.0 の表示義務もあるので、再配布するときは両方の文面を同梱する（[解釈]）。
- **要確認**:
  - empero Qwen3.8-9B-Distill: teacher が `qwen3.8-max` license。
  - Nemotron-Cascade: NVIDIA Open Model License。
  - wflying のデータセット `rl-if-math-logic-46k`: license other（構成要素は CC BY / MIT / ODC-BY）。
  - Jackrong 系: タグは Apache だが、本文は「学術研究と技術探索の用途に限る」。データは Claude・Gemini の出力で、提供元の利用規約に触れうる。
  - POLARIS-9B: gated manual・license other。

---

## ARC-AGI の公開評価（9B 級）

- [事実] 9B 級の ARC-AGI-1 / 2 の公表スコアは見つからなかった。調べた範囲は次のとおり。
  - web 検索（"Qwen3.5-9B ARC-AGI"、"9B ARC-AGI-2 2026 arxiv" など）。
  - Kaggle CLI で本コンペの kernels を `qwen35-9b`・`9b`・`ornith`・`gemma-4-12b`・`neohorse`・`mimo` で検索。見つかったのは `quarkliu/arc2-qwen35-9b-best-replay-public-20260828` だけ（2026-08-29 実行・中身は replay・スコアは不明）。https://www.kaggle.com/code/quarkliu/arc2-qwen35-9b-best-replay-public-20260828
  - benchmarklist の ARC-AGI-2 一覧（ARC Prize の v2 データを 2026-05-28 に取り込んだもの）。open-weight の最高は Kimi K2.5 の 11.81%（pass@2）で、≤15B の掲載は無い。https://benchmarklist.com/benchmarks/arc_agi_v2/
- [事実] 2026 年の論文で ARC-AGI-2 を小型で扱ったもの（いずれも 9B の LLM の直答ではない）:
  - The ARC of Progress（living survey・2026-02 時点）: TRM（7M params）が ARC-AGI-2 で 6.3%。NVARC（Qwen3 4B 系 ＋ TRM・2025）が Kaggle の private で 24.03%。https://arxiv.org/html/2603.13372v1
  - ARC-AGI-2 Technical Report（2026-02 の arXiv）: LongT5 約 200M ＋ TTT で semi-private 27.08%。Llama3.1 1B は 3.75〜5.00%。https://arxiv.org/html/2603.06590v1
  - DiARC（2026-06・Qwen3 約 3.6B の fine-tune・数値は本文未確認）: https://arxiv.org/abs/2606.26530
  - PotARCin（2026-09・ARC-AGI-1 の training で 5 モデル・モデル名とサイズは abstract に無い）: https://arxiv.org/abs/2609.27288
- [解釈] 否定材料として使えるのは「9B の LLM の長い思考による直答で、ARC-AGI-2 の公開スコアは存在しない」ということだけ。「9B では解けない」という証拠は無い。
  手元の否定的な前例（いずれも 2026・h1 の 33 タスク・直答・思考 61k の運用点）: Gemma 4 31B は raw 3.33、Muse Glimmer-30B は 5.5、Nemotron-3.5-Bolt（active 9B）は 1 / 33。27B（Qwen3.8）は 18.0。dense 9B はまだ一度も測っていない。

---

## 出典（2026-10-23 取得）

- HF API: https://huggingface.co/api/models/Qwen/Qwen3.5-9B ・ https://huggingface.co/api/models?filter=base_model:finetune:Qwen/Qwen3.5-9B&sort=likes ・ https://huggingface.co/api/models?author=Qwen&sort=createdAt
- Qwen: https://huggingface.co/Qwen/Qwen3.5-9B ・ https://huggingface.co/Qwen/Qwen3.5-9B-Base ・ https://huggingface.co/Qwen/Qwen3.8-27B （tokenizer.json と chat_template.jinja）・ https://huggingface.co/Qwen/Qwen3.8-Flash-Next ・ https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B
- 候補のカード: https://huggingface.co/ornith-ai/Ornith-1.5-9B ・ https://huggingface.co/ornith-ai/Ornith-1.0-9B ・ https://huggingface.co/wflying/Qwen3.5-9B-RL-IF-MATH-LOGIC ・ https://huggingface.co/datasets/wflying/rl-if-math-logic-46k ・ https://huggingface.co/datasets/wflying/math-rlvr-15k ・ https://huggingface.co/empero-ai/Qwen3.8-9B-Distill ・ https://huggingface.co/TokenRhythm/NeoHorse-1-9B （arXiv 2609.08183）・ https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B ・ https://huggingface.co/XINLI1997/DN-MOPD-Qwen3.5-9B （arXiv 2609.35347）・ https://huggingface.co/google/gemma-4-12B-it ・ https://huggingface.co/ibm-granite/granite-4.2-8b ・ https://huggingface.co/nvidia/Nemotron-Cascade-8B-Thinking
- 見送り: https://huggingface.co/Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2 ・ https://huggingface.co/Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash ・ https://huggingface.co/allenai/tmax-9b （arXiv 2606.23321）・ https://huggingface.co/feyninc/sqrl-9b ・ https://huggingface.co/ElvisWang111/Qwen3.5-9B-OutsideTheBox-RL ・ https://huggingface.co/khazarai/Qwen3.5-9B-Kimi-k3-Distilled
- vLLM の registry（main）: https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/registry.py （Qwen3_5ForCausalLM / Qwen3_5ForConditionalGeneration / Gemma4UnifiedForConditionalGeneration / GraniteForCausalLM / Qwen3_5MTP）
- ARC: https://arxiv.org/html/2603.13372v1 ・ https://arxiv.org/html/2603.06590v1 ・ https://arxiv.org/abs/2606.26530 ・ https://arxiv.org/abs/2609.27288 ・ https://benchmarklist.com/benchmarks/arc_agi_v2/ ・ https://arcprize.org/competitions/2026
