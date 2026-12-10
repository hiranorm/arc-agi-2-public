# TensorFold（2026-09 末に出た推論エンジン）— L4×4 の直答の律速に効くか

> 調査 2026-10-10（ユーザー「最近話題の tensorfold を使ってみる。調査しておきたい」）。関連: [exp015](../../../experiments/exp015/README.md)（vLLM の MTP を G4 で）・[exp021](../../../experiments/exp021/README.md)（直答の L4 は速度が律速）・[flash-next-on-4xl4](flash-next-on-4xl4.md)

## 何か

- 投機的デコード（drafter が数トークン先を出し、本体がまとめて検証）を中心にした推論エンジン。2026-09-25 頃に公開・10 月に 1.0.0（Zig の native 版。旧 Python 版は 0.6 系）。作者 1 人で、1 日に数回の release が続いた
- 売り: **出力がそのエンジンの逐次デコードとバイト単位で同じ**（draft は速度だけを変える）。Qwen3.8-27B の drafter は DFlash2（→ [dflash2-2026-10](dflash2-2026-10.md)・Nemotron は同梱の MTP head）
- API: OpenAI 互換（chat completions・Responses）＋ Anthropic Messages。サーバの flag に `--reasoning-effort`（low〜xhigh）・`--thinking-budget`・`--top-k` などがある。`chat_template_kwargs` は記載なし

## 主張されている数字（自己申告・独立の検証はほぼ無い）

| 条件 | 値 | 出典 |
|---|---|---|
| Qwen3.8-27B・DGX Spark 1 台・vLLM（MTP 3）比 | 2.70〜3.05 倍（64 トークン生成の中央値） | npaka |
| 同・Spark 2 台 | 1.94〜2.49 倍 | npaka |
| 27B・Spark 1 台・chat の decode | 45.8 対 vLLM 15.0 tok/s | flowtivity |
| 27B・Spark・単発 / 8 本 | ~58 / 220 tok/s 合計 | contextstudios |
| **同時 16 本（コミュニティの計測・Spark）** | **TensorFold 62 対 vLLM 253 tok/s 合計** | contextstudios |
| 1.0.0 の README | 「27B の served speed は Python 0.6.6 より遅い」・27B は 1.0.0 の qualified に入っていない | GitHub |

## このコンペへの当てはまり（[解釈]）

- **効くのは低い同時本数**。投機的デコードは「1 回の重みの読み出しで複数トークン」を狙うので、バッチが大きいと利得が縮む。同時 16 本で vLLM の 1/4 という計測がある。私たちの L4×4 は**同時 24 本の合計スループット**（直答で ~210 tok/s 想定）が律速 → 向きが逆
- 手元の証拠も同じ向き: exp015 で vLLM の MTP（Kaggle の FP8 に同梱の MTP 層）を G4・同時 32 で回すと gen tok/s は 1.06〜1.09 倍、KV の容量は −18%
- **Kaggle で動かす経路が無い**: CUDA で qualified なのは GB10（DGX Spark）。RTX 40 系以降・RTX PRO 6000 の記述はあるが L4（sm_89）・TP4 は記載なし（TP は 2 台まで）。Linux は NVIDIA の PyTorch コンテナで動かす前提（Kaggle は docker を選べない）。checkpoint は 4bit（NVFP4・EXL3・MLX）で、FP8 は記載なし。NVFP4 は L4 に native の経路が無い
- **検証した状態を出せない**: 出力が同じなのは「同じエンジンの逐次」とであって vLLM とではない。量子化も FP8 と違う → 直答の精度（exp020 / 022）を測り直す必要がある
- 使い道がありうるのは手元の DGX Spark（GB10）での低い同時本数の計測だが、Colab G4（vLLM・同時 32 で 450〜600 tok/s）より速くなる見込みは無い（Spark の 8 本で 220）

## 判定

**見送り（SOFT・資源の不適合）**: L4×4・同時 24・FP8・offline の条件に合う経路が無く、利得の出る領域（単発〜数本）が私たちの律速（合計スループット）と逆。

- **再開条件**: ①L4（sm_89）か TP4 が qualified になり、同時 16〜24 本の合計 tok/s が vLLM を上回る計測が出る ②私たちの運用が低い同時本数に移る（例: 1 タスクを長く考えさせる少数の並列が勝つと分かったとき）
- 投機的デコードの軸そのものは閉じていない: vLLM の MTP / DFlash を**直答**（道具なし・prefix の全外れが無い）の L4 で測った記録は無い（exp015 はゲーム・G4）→ [ideas](../../experiments/ideas.md)

## 再確認（2026-10-27・ユーザー「27B でも TensorFold とか試してみるか？」）

- README（Linux の quick start は `V=1.1.6`）: **Qwen3.8-27B は Mac（M5 Max / M3 Ultra）か GB10 1 台・MLX 4bit**。CUDA の drafter は 4bit だけ。確認済みの機材は RTX 3090・RTX PRO 6000・GB10 で、**L4（sm_89）の qualified の記載なし**（NVFP4 は sm_80〜89 で fallback の経路）。**TP は GB10 の 2〜3 台（GLM-5.3-Flash）だけで TP4 の記載なし**。FP8 の一般的な serving の記載なし。checkpoint は `tensorfold pull`（HF Hub）で、offline の手順の記載なし。同時本数の計測・vLLM との比較は README に無い（二次記事の Spark の同時 16 本 62 対 vLLM 253 tok/s のまま）
- **判定は据え置き（見送り・SOFT）**: 再開条件 ①（L4 / TP4 の qualified ＋ 同時 16〜24 本で vLLM を上回る計測）は満たされていない。加えて 27B の経路は 4bit で、**既製の 4bit（INT4 の PTQ）は直答の思考を +16% 伸ばし、上限に当たる率を 0.30 → 0.47 に上げた**（exp067・guardrails）= 律速（1 本のトークン）に逆向きの公算
- 出典: https://github.com/ashhart/TensorFold （2026-10-27 取得）・https://www.contextstudios.ai/blog/tensorfold-the-engine-that-makes-local-llms-2-3-faster-without-a-single

## 出典（取得 2026-10-10）

- GitHub: https://github.com/ashhart/TensorFold （fork の https://github.com/liumorrisclaw/TensorFold もある）
- npaka（note）: https://note.com/npaka/n/n3d3e09549bdd
- flowtivity のレビュー: https://flowtivity.ai/blog/tensorfold-inference-engine-review/
- Context Studios（同時本数の計測・独自の再現）: https://www.contextstudios.ai/blog/tensorfold-the-engine-that-makes-local-llms-2-3-faster-without-a-single
- 作者の告知（X）: https://x.com/ashxhart/status/2103643602937114924
- 出典間の食い違い: license（Apache-2.0 / MIT）・リポジトリの所有者名。1.0.0 の README は二次記事より新しい
