# 最終結果（private LB）と上位 writeup（2026-12-09）

> 関連: [上位 writeup の横断（11-05・public 時点）](writeups-synthesis-2026-11-05.md) · [leaderboard](leaderboard.md) · [提出台帳](../../experiments/submissions.csv) · 同じ作者の ARC-AGI-3 版 `old/arc3/wiki/research/final-results-and-top-writeups-2026-12-06.md`
>
> きっかけ: 12-04 に private LB と賞が発表された。依頼「公式の最終結果を記録し、上位 writeup を集めて要約する。11-05 の synthesis は更新する（重複させない）」。
> 一次資料はすべて [`data/reference/final_writeups_2026-12-09/`](../../../data/reference/final_writeups_2026-12-09/) にある（各ファイルの先頭に元 URL）。LB の生データは [`data/inputs/kaggle/2026-12-09/`](../../../data/inputs/kaggle/2026-12-09/)。
> 個々の writeup を読むときの補助として、agent 5 体の英語の要約 `_derived_agent_summaries_2026-12-09.txt` を同じフォルダに置いた（**派生物**。引用は原文で確かめる）。

**要点（11-05 の読みを変えるもの・確かめたもの）**

- **private 1 位は Chen 91.25・2 位は Tufa 90.00**（public と逆順）。85% を超えた 4 チーム（Chen・Tufa・3 位・4 位）が Grand Prize の上乗せの賞金枠を分け、Chen は $275k の Grand Prize も取った（公式ブログ）。
- **Chen の private に数えられた提出（57848658）は RL の重みの差分を読み込む版（x39）**。public 最高の 87.22（57747104・RL なし）ではない。ただし x39 は RL・thinking の上限・追加の solver・admission の 4 つを同時に変えているので、**RL の効果は切り分けられない**（技術報告 §4.4。自分たちでそう書いている）。
- **private 3 位（87.22）は public 10 位の notebook（amn / I have an overfitting problem）**。我々が締切後にそのまま出した exp162 の private（[台帳](../../experiments/submissions.csv)）は、点だけ比べれば 3 位の帯にいる（late なので順位は付かない）。
- **上位の大半は「Qwen3.8-Flash-Next の Python REPL agent・答えのモデルは未学習」**。private 上位 20 で writeup のある 16 チーム中 12 が Flash-Next 主体、2 が DeepSeek V4.1 Flash、2 が 27B（うち 1 は Flash-Next と混ぜる）。**TTT を使ったのは nvbanana（6 位）だけ**。
- **上位は動かず、中位の NVARC 系が下がった**。public と private の両方 30 点以上の 142 チームで private − public の平均は +0.06。一方 public 101〜1,000 位（NVARC 4B 系の帯）は中央値 −8 点。銀線が 27.50 まで下がったのはこのため。
- 我々: **private 40.83・93 位 / 3,543・銀**（public 50.56・69 位）。金線 78.33 まで −37.50。public → private の −9.73 は、両方 30 点以上の 142 チームの下から 4%。

## 0. 証拠の強さ

| 資料 | 種類 | 強さ |
|---|---|---|
| private / public LB・メダル・賞金圏 | Kaggle の leaderboard API（`private_leaderboard_with_medals.csv`・生 JSON `leaderboard_web_raw_2026-12-09.json`・12-09 取得） | **公式の数字**。メダルは API の `medal` 欄で、我々の計算ではない |
| ARC Prize 公式ブログ [results analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)（12-04） | 主催者（`arcprize_blog_2026_results_analysis.txt`・ARC-3 側で 12-06 に取得したものの写し） | 公式。賞金・順位・Paper Award・コードと writeup へのリンク |
| 各チームの writeup（45 本） | 本人の自己申告。**ほぼ全部 private 発表前（11-03〜11-10）に書かれた**。12 月に追記・投稿したのは Chen（1 行）・tascj（14）・ArcVN（15）・yu_kuo14（144）・Chih-Kai Wang（152） | 自己申告。数字は public LB と各自の手元の値。我々は再現していない（exp162 の 1 本を除く） |
| Chen の技術報告 *No Silver Bullets…*（`chen_frieder_tech_report_no_silver_bullets.txt`） | 自己申告だが、どの提出 ID が何の構成か・何本の平均かが明記されている | 一番細かい。private 発表前に書かれた |
| Discussion 9 本（`discussion_*.txt`） | 投稿者の申告 | 揺れの数字・締切後の採点の扱い・Grand Prize の条件 |
| shake-up の統計（§3） | 上の CSV から自分で計算（12-09） | 計算は再現可能。解釈は SOFT |

## 1. private 順位表とメダル線

**全体**: 順位の付いたチーム 3,543（参加者 3,942・提出 34,165・`competition_meta.json`）。賞金は上位 8 位（$75k / $50k / $40k / $35k / $25k / $20k / $15k / $15k）。Grand Prize（85% 超・全部の公開が条件）は Chen が $275k、85% を超えた 4 チームで $150k の上乗せ枠を分けた（ブログ）。

**メダル線（private・API の medal 欄）**

| | 最下位の順位 | その点 | 枠の数 |
|---|---|---|---|
| 金 | 17 位 | **78.33** | 17 |
| 銀 | 177 位 | **27.50** | 160 |
| 銅 | 354 位 | **25.42** | 177 |

目安: 10 位 82.36 / 20 位 76.67 / 30 位 72.22 / 50 位 63.61 / 100 位 37.22 / 200 位 26.81 / 500 位 24.72 / 1,000 位 23.47。**50 位から 200 位の間で 37 点落ちる**（Flash-Next agent の帯と NVARC 系の帯の境目・§3）。

**private 上位 30**（「数えた提出」= private に数えられた提出 ID が public 最高の提出 ID と同じか。主モデルは writeup から。—は writeup なし）

| private | チーム | private | public（順位） | 提出数 | 数えた提出 | 主モデル | writeup |
|---|---|---|---|---|---|---|---|
| 1 金・賞 | Yi-Chia Chen @ Fields Model | **91.25** | 87.22（2） | 40 | **違う**（x39 = RL 差分つき） | Flash-Next gEAN320・INT3 | [757496](../../../data/reference/final_writeups_2026-12-09/757496_p1_arc_agi_2_public_2nd_place_engineering_reasonin.md) ＋ 技術報告 |
| 2 金・賞 | Tufa Labs | 90.00 | 88.06（1） | 64 | 違う | Flash-Next REAP307・NVFP4 | [757513](../../../data/reference/final_writeups_2026-12-09/757513_p2_general_approaches_now_beat_domain_specific_tricks.md) |
| 3 金・賞 | I have an overfitting problem（amn） | 87.22 | 77.22（10） | 57 | 同じ | Flash-Next REAP448・W4A16（Merlin） | [756035](../../../data/reference/final_writeups_2026-12-09/756035_p3_qwen3_8_flash_next_agent_w_bad_luck.md) |
| 4 金・賞 | okiek（mp） | 85.56 | 75.69（15） | 37 | 同じ | Flash-Next 320・4/3 bit ＋ scale の RL | [755321](../../../data/reference/final_writeups_2026-12-09/755321_p4_solution_scaling_qwen_3_8_flash_next_and_dots_3.md) |
| 5 金・賞 | Majkel1337 | 83.61 | 78.89（8） | 57 | 同じ | Flash-Next 352・NVFP4 | [757252](../../../data/reference/final_writeups_2026-12-09/757252_p5_8th_public_place_solution_writeup.md) |
| 6 金・賞 | nvbanana | 83.47 | 83.89（3） | 158 | 同じ | **27B SFT ＋ TTFT** ＋ Flash-Next の blend | [756771](../../../data/reference/final_writeups_2026-12-09/756771_p6_arc_agi_2_public_3rd_place_solution.md) |
| 7 金・賞 | _hans | 83.47 | 73.89（23） | 35 | 同じ | Flash-Next 320・W4A16 | [757425](../../../data/reference/final_writeups_2026-12-09/757425_p7_spend_the_next_token_where_verification_cannot_rea.md) |
| 8 金・賞 | Ravi Teja Chilakala | 83.19 | 80.56（7） | 19 | 同じ | Flash-Next 384・NVFP4 | [757546](../../../data/reference/final_writeups_2026-12-09/757546_p8_public_7th_make_the_model_fit_multiply_the_attem.md) |
| 9 金 | S & M & N & S & Y | 82.50 | 77.36（9） | 86 | 同じ | Flash-Next REAP256・3 bit | [755824](../../../data/reference/final_writeups_2026-12-09/755824_p9_9th_public_lb_place_writeup.md) |
| 10 金 | guoqin gu | 82.36 | 76.39（12） | 18 | 違う | — | 未取得 |
| 11 金 | Domdolus Tolus | 81.94 | 83.47（4） | 51 | 同じ | Flash-Next 剪定なし・GSQ 2 bit | [755564](../../../data/reference/final_writeups_2026-12-09/755564_p11_domdolus_tolus_solution.md) |
| 12 金 | rabbithole | 81.81 | 81.39（6） | 130 | 同じ | **27B（蒸留 SFT ＋ RLAIF）**・FP8 | [757245](../../../data/reference/final_writeups_2026-12-09/757245_p12_arc_agi_2_public_6th_place_solution.md) |
| 13 金 | Datatech Club | 81.39 | 81.81（5） | 33 | 同じ | **DeepSeek V4.1 Flash** 2.5 bit ＋ 蒸留 LoRA | [756014](../../../data/reference/final_writeups_2026-12-09/756014_p13_fit_the_whale_in_running_deepseek_v4_1_flash_on_4.md) |
| 14 金 | tascj | 81.11 | 76.81（11） | **2** | 同じ | Flash-Next NVFP4・未学習 | [765164](../../../data/reference/final_writeups_2026-12-09/765164_p14_14th_place_solution.md) |
| 15 金 | ArcVN | 80.69 | 74.31（20） | 73 | 違う | Flash-Next REAP480・W4A16 | [765090](../../../data/reference/final_writeups_2026-12-09/765090_p15_no_post_training_pure_harness_inference_optimis.md) |
| 16 金 | この遥かなる旅路に祝福を | 80.00 | 70.14（32） | 92 | 違う | — | 未取得 |
| 17 金 | Youssef Nader | 78.33 | 72.64（27） | 68 | 同じ | — | 未取得 |
| 18 銀 | 復活の混テキスト | 78.06 | 73.47（25） | 103 | 違う | Flash-Next REAP256・INT4 | [756457](../../../data/reference/final_writeups_2026-12-09/756457_p18_test_judge_retry_a_self_auditing_python_agent_f.md) |
| 19 銀 | Daniel Franzen | 77.64 | 74.72（19） | 23 | 同じ | — | 未取得 |
| 20 銀 | V \| A \| M | 76.67 | 76.25（13） | 99 | 同じ | **DeepSeek V4.1 Flash** E128・2 bit | [755312](../../../data/reference/final_writeups_2026-12-09/755312_p20_deepseek_v4_1_flash.md) |
| 21 銀 | Dawid Kopiczko | 75.83 | 75.14（17） | 57 | 同じ | — | 未取得 |
| 22 銀 | Enes Kulak | 75.83 | 73.89（24） | 22 | 違う | Flash-Next REAP224・int4 | [757055](../../../data/reference/final_writeups_2026-12-09/757055_p22_twenty_days_no_training.md) |
| 23 銀 | ibyyue | 75.42 | 75.14（18） | 85 | 違う | — | 未取得 |
| 24 銀 | Rick | 75.00 | 71.25（28） | 34 | 同じ | — | 未取得 |
| 25 銀 | Lashen Learning | 74.58 | 76.11（14） | 13 | 違う | **Qwen3.5-9B 直答**（生成タスクで SFT ＋ RL） | [757517](../../../data/reference/final_writeups_2026-12-09/757517_p25_arc_agi_is_an_experience_problem_where_do_you_get.md) |
| 26 銀 | ALbert RUehlman | 74.31 | 75.56（16） | 27 | 同じ | — | 未取得 |
| 27 銀 | ARCane | 74.17 | 73.89（22） | 20 | 違う | — | 未取得 |
| 28 銀 | artificialagencylab.com | 72.78 | 73.19（26） | 21 | 違う | Flash-Next 256・3 bit | [757206](../../../data/reference/final_writeups_2026-12-09/757206_p28_arc_3_solutions_transfer_to_arc_2.md) |
| 29 銀 | mtg | 72.22 | 70.42（30） | 18 | 違う | — | 未取得 |
| 30 銀 | Ichnia | 72.22 | 74.03（21） | 23 | 同じ | **27B（SFT → GRPO → RSFT）** | [757644](../../../data/reference/final_writeups_2026-12-09/757644_p30_80_97_with_a_27b_model_sft_rl_rsft_and_state_p.md) |

注: 6 位と 7 位は 83.47 の同点。API は nvbanana を 6 位、公式ブログは _hans を 6 位（$20k）・nvbanana を 7 位（$15k）とする。賞金はブログに従う。

**31 位以下で writeup のあるチーム**（LB に紐付いた 44 本 ＋ 紐付きのない Oscar Ariza。全文は上のフォルダ）

| private | チーム | private / public（順位） | 中身（1 行） | ファイル |
|---|---|---|---|---|
| 40 銀 | ANKIT VIKAL | 67.92 / 60.83（49） | Flash-Next 320・Merlin・検証なし、2 本目は変換したタスクで | 757500_p40 |
| 46 銀 | Laureano Arcanio | 66.25 / 61.25（47） | Flash-Next 自前 3 bit・48 agent・学習なし | 757834_p46 |
| 49 銀 | Flying Pandas | 63.75 / 69.72（34） | Flash-Next 非一様の剪定・独立セッション | 756947_p49 |
| 63 銀 | KaggleARC（madarshbb ら） | 56.81 / 55.14（60） | Flash-Next 384・SGLang・時間を揃えたリハーサル（[既存ノート](writeup-60th-flash-next-rehearsal.md)） | 755313_p63 |
| 70 銀 | ARC Mutants（Jack Cole ら） | 52.50 / 50.83（67） | Flash-Next 192 ＋ RL・直答（Paper 佳作） | 757097_p70 |
| 86 銀 | Nikita Makarov | 42.50 / 47.08（75） | Flash-Next e384・Merlin・279 tok/s | 765178_p86 |
| 104 銀 | Mithil A Vakde | 36.67 / 35.69（141） | Looped mdlARC（0.1B をゼロから学習・TTT）（**Paper 2 位**） | 757667_p104 |
| 135 銀 | Null Hypothesis Enthusiasts | 30.69 / 34.31（156） | NVARC ＋ 27B 検証つきプログラム・取りこぼしの分析 | 757484_p135 |
| 144 銀 | yu_kuo14 | 30.00 / 36.11（136） | NVARC 半分 ＋ 27B 検証つきプログラム・private 後の分析あり | 757013_p144 |
| 152 銀 | Chih-Kai Wang | 29.17 / 33.89（167） | NVARC ＋ 27B プログラム合成・private 後の追記あり | 765065_p152 |
| 168 銀 | Richard Freinschlag | 27.92 / 39.17（110） | ゼロから学習の再帰モデル（mRRM） | 763346_p168 |
| 394〜3,524 | 13 チーム | 25.28〜0.00 | NVARC 4B TTT の改変・記号的な方法・混ぜ方の分析 | 757060_p394 ほか |

## 2. 我々の位置

正本は [`private_leaderboard_with_medals.csv`](../../../data/inputs/kaggle/2026-12-09/private_leaderboard_with_medals.csv) と [台帳](../../experiments/submissions.csv)（`private_lb` 列）。

- **Hira Norm: private 40.83・93 位 / 3,543（上位 2.6%）・銀**。public は 50.56・69 位。数えられた提出は 57861092（exp157 v2）で、public 最高と同じ提出。
- メダル線との差: **金線 78.33 まで −37.50**。銀は確定（銀線 27.50 に +13.33）。
- **締切内の exp161（private 46.25）は数えられた exp157 v2 より上**。46.25 なら 80 位相当（−13 位）で、メダルは銀のまま。exp157 v2 と exp161 は同じ経路の 2 本で、public は 50.56 対 40.28、private は 40.83 対 46.25 と**順序が逆になった**。1 本あたりの揺れが ±5 点の桁ある、という台帳の読み（exp161 の verdict）と矛盾しない（SOFT・n = 2）。
- **締切後の exp162（10 位の notebook を差分なしで）は private 89.17**。点だけなら **3 位相当**（Tufa 90.00 と 3 位 87.22 の間）。late なので順位は付かない（締切後に採点された提出は LB にも選択にも入らない・[discussion 760102](../../../data/reference/final_writeups_2026-12-09/discussion_760102.txt)）。同じ notebook の作者の 4 本は private 83.89〜88.06（[756035](../../../data/reference/final_writeups_2026-12-09/756035_p3_qwen3_8_flash_next_agent_w_bad_luck.md)・2 本は締切後）で、89.17 はその帯の上端の少し外。**我々の環境で土台が壊れていないことの確認であって、我々の手の効果ではない**。
- 位置の読み: public 60〜80 位の 21 チームの private 順位は 56〜108 位（中央値 70）で、我々の 93 位は下から 2 番目。public 51〜100 位の 50 チームの private − public の中央値は +0.97 で、我々の −9.73 は外れ値の側。原因は言えない（1 本の引き・SOFT）。

## 3. public → private の shake-up

両方の点がある 3,543 チームから計算（12-09）。

| 範囲 | n | Pearson | Spearman | private − public の平均（SD） |
|---|---|---|---|---|
| 全チーム | 3,543 | 0.972 | 0.831 | −4.64（3.96） |
| 両方 10 点以上 | 2,402 | 0.948 | 0.491 | −6.57（2.98） |
| 両方 30 点以上 | 142 | 0.970 | 0.946 | +0.06（4.89） |

| public 順位の帯 | n | 順位の移動の中央値 | private − public の中央値 |
|---|---|---|---|
| 1〜20 | 20 | 4.5 | +2.28 |
| 21〜50 | 30 | 5 | +1.87 |
| 51〜100 | 50 | 7 | +0.97 |
| 101〜300 | 200 | 210 | −8.20 |
| 301〜1,000 | 700 | 500 | −8.06 |
| 1,001〜 | 2,543 | 109 | −4.30 |

- **上は動かなかった**: public 上位 17（金の枠の数）のうち 13 が private でも上位 17。public 上位 30 のうち 29 が private 上位 30。public 上位 17 から外れたのは V|A|M（13→20）・Lashen（14→25）・ALbert（16→26）・Dawid（17→21）、入ったのは _hans（23→7）・ArcVN（20→15）・この遥かなる旅路に祝福を（32→16）・Youssef Nader（27→17）。public 4〜6 位（Domdolus 4→11・Datatech 5→13・rabbithole 6→12）は下がったが金のまま。
- **public 10 位 → private 3 位（amn・+10.00）と 15 位 → 4 位（okiek・+9.87）が一番大きく上がった**。どちらも Flash-Next の REPL agent で、amn は同じ notebook の 4 本が private 83.89〜88.06 なので、87.22 は引きの良い 1 本ではなく帯の中。
- **中位は NVARC 系がまとめて下がった**: public 101〜1,000 位の帯は中央値で −8 点。writeup の申告でも、NVARC 4B TTT 系は public ~29〜32 → private 20〜25（Group E の 10 チーム）、27B の検証つきプログラムに時間を回した混合は下げが小さい（yu_kuo14: private 26.11〜30.83 対 NVARC 主体 20.83〜25.28・重なりなし・[discussion 765114](../../../data/reference/final_writeups_2026-12-09/discussion_765114.txt)）。NVARC の sft139 の学習データに public eval の 120 タスクが全部入っていたという監査（757060_p394）があり、public 側の点が持ち上がっていた可能性がある（推測・SOFT）。
- public のメダル圏（354 位まで）のうち private でもメダルは 195。
- **揺れの申告**（同じコードの再提出）: Chen 5 本 84.31〜87.22・4 本 82.64〜87.64、amn 4 本 private 83.89〜88.06、Domdolus 5 本 public 72.36〜83.47、ArcVN 2 本 private 80.69 / 78.19（「1 本 ±2」）、_hans SD 2.7、復活の混テキスト 3 本 71.25〜74.86。我々の exp157 v2 / exp161 の入れ替わり（§2）も同じ桁。
- ArcVN（15 位）は **public で選んだ判断が private で逆向きだった**例を 3 つ挙げる（logit bias・推論の努力・INT8 dense）。private の並びは「12h で終わった仕事の割合」の見積もりと揃った、と書いている（自己申告）。

## 4. 上位の解法の横断

全チームが同じ条件（L4 24 GB × 4・12h・オフライン・出力 1 つに 2 回答）。表は **writeup が説明する構成**で、private に数えられた提出と同じとは限らない（§1 の「数えた提出」が「違う」チームは特に）。

### 4.1 モデルと圧縮

| private | チーム | 主モデル | expert の剪定 | 量子化 | 回復の学習 |
|---|---|---|---|---|---|
| 1 | Chen | Flash-Next | gEAN で 320 / 512（REAP-256 は −6.25） | INT3 W3A8・PLE は NVFP4 で host | **QAD**（FP8 を教師・自分の軌跡で reverse KL・1.15B トークン）: pass@1 81.63 → 85.00 |
| 2 | Tufa | Flash-Next | REAP で 307 | NVFP4（RadixArk）・KV は FP8（INT4 は損） | なし（MTP head だけ調整） |
| 3 | amn | Flash-Next ＋ 公開 fine-tune AZ-Focus のテンソル 50 本 | REAP で 448（512 より +8.75・1 本目） | Intel W4A16 | なし |
| 4 | okiek | Flash-Next | 320（saliency ＋ tool 呼び出しの routing） | 4/3 bit GPTQ | **scale と router 行だけの RL**（+7.0 pass@2・H200 最大 24 枚 × 2.5 日）。KL 蒸留は −3.9〜4.5 |
| 5 | Majkel1337 | Flash-Next | 352（router の量・反復） | NVFP4（NVIDIA）・KV K5/V6 | なし |
| 6 | nvbanana | Qwen3.8-27B（直答・推論なし）＋ Flash-Next 352 | — | 27B: GPTQ 4/8 bit 16.2 GB | **27B を全量 SFT（合成 ~600 万題）＋ 問題ごとの LoRA TTFT（+20〜25 点）** |
| 7 | _hans | Flash-Next | 320 | W4A16・int4 KV ＋ host 84 GiB | なし（SFT / GRPO は LB 63.5〜71.4 対 69.2 で不採用） |
| 8 | Ravi | Flash-Next | 384（出力誤差で反復除去） | NVFP4 | なし（DFlash2 の draft だけ） |
| 9 | S&M&N&S&Y | Flash-Next | REAP で 256 | 3 bit・INT4 KV | なし |
| 11 | Domdolus | Flash-Next | なし | GSQ 2 bit（ISTA） | なし（費用 ~$350） |
| 12 | rabbithole | ARC2-27B（Qwen3.8-27B を後学習） | — | FP8 | **大きな内部モデルの軌跡で SFT（4.5 万タスク）＋ 長さ罰則の RLAIF** |
| 13 | Datatech | DeepSeek V4.1 Flash | 60% を剪定（構造トークンの expert を保護） | 平均 2.54 bit | **蒸留 LoRA**（8×H20）: 剪定後 71.7 → 76.0 pass@1 |
| 14 | tascj | Flash-Next | MTP の expert だけ 320 | NVFP4・KV FP4 | なし（4 日・Claude Opus に速さを詰めさせた） |
| 15 | ArcVN | Flash-Next | REAP で 480 | W4A16・4 bit KV | なし |
| 18 | 復活の混テキスト | Flash-Next | REAP で 256 | INT4・4 bit KV | なし（自己蒸留は正答率を戻すが出力 1.2〜1.4 倍で −4.5） |
| 20 | V\|A\|M | DeepSeek V4.1 Flash | 128 / 384 | 2 bit | なし（SFT-QAT は間に合わず） |

### 4.2 serving

| private | チーム | エンジン | tok/s（申告） | 同時本数 | 1 本の文脈 | KV の工夫 |
|---|---|---|---|---|---|---|
| 1 | Chen | SGLang fork（DP2 × EP4） | 端から端 ~1,240（短い文脈で ~1,950） | 128 | 150k（compaction ~100k） | 疎 attention の KV 履歴を host に NVFP4・pool ~10.3M・DFlash（K=4） |
| 2 | Tufa | vLLM fork（PP2 × TP2） | ~900（12h 平均） | — | ~49k で要約して作り直し | CPU に退避（HiSparse 風）・MTP 4 |
| 3 | amn | Merlin（vLLM 0.30 fork） | 677（平均）・peak 1,081 | 64 | 196k | QSA の KV を host 76 GB・GDN 状態を退避 |
| 4 | okiek | vLLM 0.32 plugin（DP2 × TP2） | 1,087〜1,120 | 48 | 98k | host 側の int8 集約・server 側のセッションで prefill を 6.1 → 0.2 |
| 5 | Majkel1337 | vLLM（32 patch・TP2 × PP2） | ~700 | 28 | ~71k（64k で compaction） | 整数 KV・ターン間の prefix cache |
| 8 | Ravi | SGLang fork（TP4 ＋ EP） | — | 64 | 164k / 回 | KV の 89% を host・host 側の 8 bit all-reduce |
| 9 | S&M&N&S&Y | vLLM 改（TP4 ＋ EP4） | ~700 | 最大 240 slot | 262k | INT4 KV ~4.7M・道具待ちを host へ |
| 11 | Domdolus | vLLM 改（TP4 ＋ EP4・DCP） | — | 70 | 64k の短期記憶の窓 | 4 bit KV ~4.4M |
| 12 | rabbithole | SGLang ＋ HiCache | 420（平均） | — | — | DFlash2・host 経由の all-reduce |
| 13 | Datatech | SGLang 改 | ~425（平均） | 80 | — | KV 890 B / token / card・pool 4.75M |
| 14 | tascj | vLLM 改（TP2 × PP2） | 1,000+ | 110 | ~61k / run | HostKV・道具待ちも常駐 |
| 15 | ArcVN | SGLang 0.5.20 改 | ~500 | 12 | 65k / 試行 | 4 bit KV・DCP2 |

### 4.3 harness

| private | チーム | 中核 | 入力 | 1 タスクの試行 | 2 回答の選び方 |
|---|---|---|---|---|---|
| 1 | Chen | Codex（Rust）の coding agent・`transform()` を train で検算 | 数字の盤 ＋ 画像 | **独立の solver 2 本 ＋ 両方を読んで直せる refiner**（2 本目 +6.11・refiner +4.58・3 本目は益なし） | 投票と候補の順位付け |
| 2 | Tufa | Duck の変種（永続 REPL・`check` は任意） | 画像 ＋ REPL の配列（テキストを足すと −2.6・テキストだけは −6.2） | 独立の新しいパスを最大 10・1 パスで 2 グリッド | ≤2 パスは各 1 番目・≥3 は 1 位の数 → 2 位の数 → 自己申告の確信度 |
| 3 | amn | REPL ＋ submit・train で自動 backtest・3 つの規則違反の警告 | テキスト | 全タスクの 1 本目 → 2 本目 → 時間があれば最大 3 本追加 | 検証済み優先・次に投票 |
| 4 | okiek | `python` 1 本 ＋ helper・11 の不変量で検証 | 数字 | ~3 セッション・98k まで・最初の検証済みで終了 | 検証済みの投票 |
| 5 | Majkel1337 | 永続 workspace・`test_program`・notes の書き直しつき compaction | 数字（行・列番号つき） | **1 回だけ submit の独立 2 セッション**（2 回 submit の 1 本より上） | 2 セッションの出力 |
| 7 | _hans | 永続 interpreter・train を全部再現したものだけ submit | テキスト | 86k / タスク・難しいタスクに下限 160〜192k | 独立の 2 本目（同じ鎖の再試行 20% 対 独立 39.5% の救出率） |
| 8 | Ravi | sandbox ＋ submit | 画像を一目 → テキスト | 最大 4 試行 × 164k | 会話ごとに 1 票 |
| 9 | S&M&N&S&Y | **別々に作った 2 つの harness で 1 パスずつ** | 画像のみ / テキスト | 2 | 両パスの一致を最優先 |
| 11 | Domdolus | pivotools の REPL（Duck に着想） | 画像（テキストは REPL 経由） | 独立 2 本 × 200k | 一致したら別の関数で多様化 |
| 15 | ArcVN | Codex CLI の Python 再実装・stop hook で train 検算 | テキスト ＋ 画像 | 1 本目を全部 → 落ちたものに 2 本目 | predictions_alt を 2 本目に |

### 4.4 共通して書かれていること（自己申告の横断・SOFT）

1. **モデルが一番効く**: 同じ harness で Flash-Next は Qwen3.8-27B を大きく上回る、という申告が多い（Chen の選定表で public eval pass@2 88.61 対 ~59・artificialagencylab 91.1 対 44.6・Enes 61.2 対 30.8・Laureano 27B は 16.67）。ただし 27B でも、大きな教師の agent 軌跡で後学習すれば金に入る（rabbithole 12 位・Ichnia 30 位）。
2. **Flash-Next は agent にしないと強くない**: okiek の表で REPL agent 70.9 対 直答 45.9、KaggleARC で直答 7.0 対 12.5。amn は文脈を 65k に切ると −31〜36 点（模擬）。
3. **剪定と低ビットは「同時本数」のため**: 320〜480 に剪定・2〜4 bit・KV を 4 bit か host に。剪定の損は直答ではなく agent で見える（okiek・Datatech・ANKIT は tool 呼び出しが壊れる）→ tool の token を守る剪定（okiek・Datatech・V|A|M・ANKIT）。
4. **速さは必要条件だが 1 本の線ではない**: tok/s の申告は 420〜1,240 で、順位と単調ではない（Tufa ~900 で 2 位・rabbithole 420 で 12 位）。_hans は速さを倍にしても LB はほぼ動かず、Flying Pandas は「throughput is not score」。ArcVN は「12h で終わった割合」が private と揃った。**律速は「全タスクに十分な深さの試行を 1〜2 本回し切れるか」**と読める。
5. **2 本目は独立のセッションで**: Chen（2 本目を見せても良くならない）・_hans・Majkel・Ravi・ArcVN（1 本目を見せると負け）が同じ向き。例外は artificialagencylab の「少し違う、別の答えを」（46 本中 20 本を直した）と Enes の「別の読み」。
6. **残りの誤りは「train は全部通るが test で外れる」プログラム**: _hans 71 中 60・Ravi 26 中 17・artificialagencylab 72%。完璧な選択器の上積みは小さい（okiek +0.8・復活 1.5〜3.3）＝ 選び方より「正解を一度でも作れるか」。
7. **学習の多くは効かなかった**: Flash-Next に対する RL / SFT / 自己蒸留は、Tufa・_hans・Datatech・復活・Enes・amn が「効かない / 不採用」。効いたと言うのは Chen の QAD（量子化の回復）と okiek の scale だけの RL（量子化の回復）。どちらも「圧縮で失ったものを戻す」用途。
8. **評価は 12h を時間ごと模擬する手元の run**: Tufa（B200 で 12h を模擬・パラメータを同時に振って OLS / LASSO）・Chen（G4 で時間を伸縮した 240 タスクのリハーサル）・Datatech（H20 で L4 の速さを 0.995 倍で模擬）・okiek（Kaggle の 2h の検査）。手元は LB より楽観的（_hans ×0.86・復活 +9・artificialagencylab +6〜7）で、**差分だけ使う**のが共通。
9. **資源は律速ではなかった**: amn（3 位）は RunPod $150 ＋ Claude $300、Domdolus（11 位）~$350、tascj（14 位）は 4 日、Enes（22 位）は 20 日。多くのチームがエンジンの patch やカーネルを Claude Opus / Codex に書かせたと明記。
10. **共通の土台**: Tufa の Duck harness（ARC-3 で公開）・dfranzen の W4A16 と SGLang の bundle・halt95 の Merlin（vLLM fork）・albucino の INT4 MTP drafter・公開の AZ-Focus。上位の多くはこれらを組み合わせて始めている。

## 5. 我々との差（上位がやって、我々がやらなかったこと）

我々の側は [results](../../experiments/results.md)・[ST002](../../strategy/ST002-2026-10-27.md)・[台帳](../../experiments/submissions.csv) から。HARD = 記録で確かめられる事実、SOFT = 推測か未検証。

1. **主モデルを Flash-Next にしなかった**（HARD: 事実）。上位 20 の writeup 16 本中 12 が Flash-Next 主体。我々の本線は最後まで Qwen3.8-27B ＋ LoRA の直答（ST002）。Flash-Next は exp010（10-05・PLE の量子化設定で起動せず）→ exp070（patch で起動）→ exp118（10-23）で測ったが、**exp118 は直答と 1 回書きで測って「27B と区別できない」として軸を閉じた**（SOFT と明記・再開条件あり）。上位の申告では Flash-Next の強さは agent にしたときに出る（§4.4-2）ので、**我々は勝ち筋のセル（Flash-Next × 多ターン REPL agent × 100k〜200k の文脈）を測らずに閉じた**（HARD: 測っていないこと自体は事実）。11-05 の synthesis でも同じ指摘をしている。
2. **多ターンの検証つき agent を本線にしなかった**（HARD）。27B のゲーム harness（exp011 / exp012・LB 16.11）は試したが、主軸は直答に戻した。27B で agent が弱いのは他チームも同じ（okiek 27B REPL 33.75・Laureano 16.67・Enes 30.8）ので、**27B の上での判断としては妥当だった可能性が高い**（SOFT）。差はモデルとの組み合わせにある。
3. **同時本数を稼ぐ serving の工学**（HARD: 規模の差は事実）。上位は 4 bit KV・host への KV / 状態の退避・PP2 × TP2・ターン間の prefix / GDN 状態の保持・host 経由の all-reduce で 28〜128 本・文脈 100k〜260k を回した。我々の 27B は KV 1.11M トークン（11-05 synthesis）。Flash-Next は GDN 層が KV を持たないので、この工学の伸びしろがモデル側にあった（SOFT）。
4. **12h を丸ごと模擬する手元の評価**（HARD）。我々のものさしは public eval の 32 タスク（oracle と top-2）で、**「ローカルが LB を予測するか」は確かめないまま終わった**（CLAUDE.md の心構え 4 の記載のとおり）。上位は 120〜240 タスク × 12h を時間で揃えて模擬し、複数 seed の差分で判定した。
5. **final の選び方**（HARD: 数字は台帳）。我々は public 最高の exp157 v2 を選んだ（台帳の verdict に「public 最大値の回帰あり」と自分で書いていた）。同じ経路の exp161 の方が private は上だった。ただし最良を選んでも 80 位相当・銀のままで、**メダルの色は変わらない**。Chih-Kai Wang（事前に帯を決めて選ぶ）・ArcVN（public より手元 ＋ 速さの見積もり）が同じ教訓を書いている。
6. **公開の土台に乗る時期**（HARD: 日付）。上位の多くは 10 月中旬以降に Duck harness・dfranzen の W4A16・Merlin を組み合わせて始めている（§4.4-10）。我々が 10 位の notebook をそのまま出したのは締切後の 11-05（exp162）。その notebook がいつ公開されたかは未確認。
7. **我々との差に入らないもの**（SOFT）: TTT（上位で使ったのは nvbanana だけ）・RL（効いたのは量子化の回復の用途だけ）・大規模な SFT（上位 5 のうち答えのモデルを学習したのは Chen の QAD と okiek の scale の RL で、どちらも回復）・GPU 資源（3 位は $450）。**我々が時間を使った「27B の思考を短くする蒸留」は、上位のどのチームの勝ち筋にも出てこない**。ただし 27B の路線の天井を上位が測ったわけでもない（rabbithole は大きな教師の agent 軌跡で 27B を 81.81 まで上げている）。
8. **推測（SOFT）**: 金線との差 −37.50 の大半は 1（モデル）× 2（agent）の組み合わせで説明できる。根拠は、同じ notebook を差分なしで出した exp162 が private 89.17 だったこと（我々の環境・Kaggle の採点で 1 本）。我々の手で何点を足せたかは測っていない。

## 6. 11-05 の synthesis の主張のうち、確定したものと訂正するもの

| 11-05 の主張 | 12-09 の一次資料 | 判定 |
|---|---|---|
| 「勝ち筋の中心は Flash-Next × 検証つき多ターン agent × 200k 級の会話」 | private 上位 20 で writeup のある 16 チーム中 12 が Flash-Next の REPL agent | **確定**（SOFT のまま強まった）。例外は DeepSeek V4.1 Flash（13・20 位）と後学習した 27B（6・12・30 位） |
| 「nvbanana: Qwen3 4B で 77.08・Flash-Next なしで 81.39」（コメントの断片） | writeup 本文で確認: 27B（SFT ＋ TTFT）単体 81.39（8h04）・4B 77.08（~4h）・最終は Flash-Next の blend で public 83.89 / private 83.47 | **確定**（自己申告）。「小さいモデルの学習の系統を天井と読むのは誤り」も維持 |
| 「Tufa は selected がすべて未学習」 | ARC-2 の最終モデルは RL なし・REAP 307 は fine-tune なし・MTP head だけ調整 | **確定**（「未学習」は MTP head を除いて正しい） |
| 表の Chen「学習: QPAD ＋ RL（final は各 1）」 | private に数えられたのは **RL 差分つきの x39（57848658・public 85.97）**。public 87.22 の 57747104 は RL なし | **補足**: private 1 位の点は RL 版。ただし x39 は 4 つの変更の束で、RL の寄与は不明 |
| 解釈 6「RL は別れた」 | Chen の x39 が private 1 位・okiek の scale RL が private 4 位。Tufa・_hans・Datatech・Enes・復活は効かず | **維持**。効いた側は 2 本とも「量子化の損の回復」か、他の変更と束 |
| 解釈 2「tok/s は 1 本の線に乗らない」 | private でも Tufa ~900 で 2 位・rabbithole 420 で 12 位。_hans・Flying Pandas が「速さを上げても点は動かない」 | **確定**（SOFT） |
| 解釈 3「画像: 2・4・9 位が使い、15・60 位は使っていない」 | private 上位 5 のうち amn・okiek・Majkel はテキスト主体で 3〜5 位。Tufa は画像なしで −6.2、Chen は画像だけで 51.94 対 85.28 | **訂正**: 画像は必要条件ではない。効くかは harness 次第（両方渡す Chen・画像主体の Tufa） |
| 解釈 4「2 本目は独立に」 | Chen・_hans・Majkel・Ravi・ArcVN が同じ向き | **確定**（例外 2 件は §4.4-5） |
| 解釈 5「校正の良い公開の量子化が、自前の剪定 ＋ 蒸留の大半を置き換えた」 | Domdolus（剪定なし 2 bit）は private 11 位。amn は公開の W4A16 ＋ REAP448 で 3 位。一方 Chen（QAD）は 1 位 | **維持**（どちらでも金に届く） |
| 解釈 7「揺れは 1.6 より大きい・4pt の判定線では足りない」 | 同じ notebook で private 83.89〜88.06（amn）・84.31〜87.22（Chen）・我々も 2 本で順序が逆転 | **確定** |
| 「83 点台までは GPU 資源が律速ではなかった（4 位が反例）」 | private では $450 の amn が 3 位・$350 の Domdolus が 11 位・4 日の tascj が 14 位 | **確定・強まった** |
| 順位はすべて public（2 位 Chen・4 位 Domdolus・9 位・10 位 amn・15 位 mp・60 位） | private: Chen 1・Domdolus 11・S&M&N&S&Y 9・amn **3**・mp（okiek）**4**・KaggleARC 63 | 確定値に置き換え |
| 未公開: 1 位 Tufa・3 位 nvbanana・13 位 V\|A\|M・Chen の Paper Track | 4 本とも取得（§1 の表・Chen は技術報告） | **解消** |

## 7. 公式の発表（ARC Prize ブログ・12-04）

- ARC-AGI-2 の得点賞: 1 Chen 91.25% / 2 Tufa 90.00% / 3 I have an overfitting problem 87.22% / 4 okiek 85.56% / 5 Majkel1337 83.61% / 6 _hans 83.47% / 7 nvbanana 83.47% / 8 Ravi Teja Chilakala 83.19%。昨年の優勝の private 24.03% から。ARC-AGI-1 / -2 の形式を Kaggle で行うのは今年が最後。
- 「同じ 2 チームが 2 つのコンペの 1・2 位を逆順で取った」。Chen は ARC-2 で「2 つの agent が独立に解を書いて検算し、3 つ目が比べた」、Tufa は「静的な課題とゲームでほぼ同じ Python harness」。
- ブログの総括の段落は ARC-2 について「検証可能な報酬での RL でモデルがコードを書いて確かめるのが上手くなった」と書く（フロンティアモデルの話で、Kaggle 枠内の解法の話ではない）。
- Paper Award で ARC-2 に関係するもの: 2 位 Vakde *Looped mdlARC*（0.1B をゼロから学習・public 35.69）。佳作に Lashen *ARC-AGI Is an Experience Problem*（private 25 位）・Jack Cole *Programs, Explicit and Implicit: A Pruned Flash-Next*（ARC Mutants・70 位）・Case & Danger *AlexNot*（記号的・30 CPU 秒 / タスク）・Tufa・Chen & Frieder。

## 8. 未取得・未確認

- **金圏で writeup が見つからなかった 3 チーム**（10 位 guoqin gu・16 位 この遥かなる旅路に祝福を・17 位 Youssef Nader）と、銀上位の Daniel Franzen（19）・Dawid Kopiczko（21）・ibyyue（23）・Rick（24）・ALbert RUehlman（26）・ARCane（27）・mtg（29）。LB に link がなく、forum の一覧（`forum_topics_list_2026-12-09.csv`・`kaggle competitions topics list` で 202 本）にも本人の解法の投稿は無かった（12-09）。
- 各チームのもう 1 本の選択提出の private 値（API は数えられた 1 本しか返さない）。Tufa は数えられた提出（57872450）が public 最高（56916364）と違うが、どちらの構成かは writeup に無い。
- 公式ブログの 6 位 / 7 位（_hans / nvbanana）と API の順（nvbanana 6 位）が逆。同点の扱いの根拠は未確認。
- Paper Track の Kaggle ページ本体（_hans の writeup は paper track 側にもある）・Lashen と AlexNot の PDF・Vakde のブログは読んでいない。Tufa の GitHub Pages の補足（harness の完全な仕様・RL の記録）も ARC-2 版は未取得。
- 10 位 notebook（amn）が公開された日付。我々が締切前に使えたかどうかは未確認。
- 3 位の GitHub WRITEUP.md は 11-05 に取得済み（[個別ノート](writeup-10th-amn-reap448-host-kv.md)）。Kaggle の writeup（756035）は 12-09 に取得したが、両者の差分は見ていない。
