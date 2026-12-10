# Qwen3.8-27B の reasoning effort と ARC-AGI-2（公式 leaderboard・2026-10-08 取得）

> 出所: https://arcprize.org/leaderboard （描画は JS。数値は同サイトの `/media/data/evaluations.json`・`/media/data/models.json` を 2026-10-08 に取得し `data/inputs/arcprize-leaderboard-2026-10-08/` に保存）。きっかけ: ユーザーが X（https://x.com/Multi_Serio_Ai/status/2089387057093464337 ・ゲームを作らせた話）と公式 LB で「Qwen3.8-27B は low のほうが medium より良い・考えすぎ」という話を見た

## 数値（公式・Qwen3.8-27B・モデル公開 2026-08-14）

| effort | v2 Semi-Private | v2 Public Eval | v1 Semi-Private | 費用 / タスク（v2 Semi-Private） |
|---|---|---|---|---|
| None | 1.5% | 2.5% | 34.0% | $0.059 |
| Low | **22.8%** | 19.6% | 69.2% | $0.238 |
| Medium | **13.2%** | 17.1% | 68.7% | $0.286 |
| XHigh | **42.4%** | 38.8% | 87.5% | $0.447 |

- 公式の評価は**道具なしの直答**（ハーネスなし・思考の上限の記載なし）。費用 ∝ トークン数とみると、トークンは low ≈ 0.83 × medium、xhigh ≈ 1.56 × medium
- **medium が low より低い**（v2 Semi-Private で −9.6pt・Public Eval で −2.5pt。Public Eval 120 タスクでは差は ~3 タスクで揺れの範囲、Semi-Private は 120 タスク前後で ~11 タスク）

## このコンペの設定との関係

- 私たちはゲームも 1 回書きも **最初から medium 固定**（exp007 以降・low / xhigh は未試行）。選んだ理由は flash-next-on-4xl4 §「xhigh の thinking なら 1〜数回の試行で尽きる」（トークン予算）で、精度の比較はしていない
- chat_template（sha1 `08a763ee5e33`）の中身: **medium だけ system に何も足さない**。low は「思考は短く絞り、結論へ」、xhigh（既定）は「慎重に考え、前提を検証し、代案を検討し、正しさを優先」の 1 文を足す。effort は上限ではなく system の 1 文の指示
- 私たちのゲームはターンごとの思考を 8k で切っている（`thinking_token_budget`）。xhigh の利得が「長く考えること」由来なら、8k の上限で削られる。「指示文そのもの（検証・代案）」由来なら残りうる。low は AN008 の「transform を書く前に予算を使い切る」に効く向き
- → [exp018](../../../experiments/exp018/README.md)（G4 で low / xhigh をゲームの rep32 × 2 で）→ **2026-10-08: ゲームでは両方とも medium より低い**（low 19.67・xhigh 19.00 対 medium 23.72）。この LB の向きは、道具あり・思考 8k / ターンのゲームには移らなかった。直答（上限なし）の設定では未測定
- 公式の評価の道具（https://github.com/arcprize/arc-agi-benchmarking ）: プロンプト `prompts/system_prompt.txt`（system なしの user 1 通・グリッドは JSON・test pair ごとに 1 要求）と解析 `utils/parsing.py`（`\boxed{}` → 末尾から括弧を数えて最後の JSON）を 2026-10-08 に取得し `data/inputs/arc-agi-benchmarking-2026-10-08/` に保存。`models.yml` に Qwen3.8-27B の行は無い（Qwen3 の他の行は max_tokens 100,000）→ [exp019](../../../experiments/exp019/README.md) はこれと同じ形で測る
- **exp019（2026-10-09）**: 同じ形の直答を rep32 で。xhigh 25.75 / 32・low 13.0（公式と同じ順）。ただし rep32 は 27B のプログラム合成で解けるタスクに偏った部分集合で、公式の全 120 の 38.8% とは比べられない。1 タスク 2 試行で ~13 万トークン
