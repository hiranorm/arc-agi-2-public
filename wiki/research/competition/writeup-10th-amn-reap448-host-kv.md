# writeup: public 10 位（amn / I have an overfitting problem・77.22）— W4A16 ＋ REAP448 ＋ AZ-Focus・QSA の KV を host に

> 出典: https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2 の WRITEUP.md（CC-BY-4.0・取得 2026-11-05）。notebook: https://www.kaggle.com/code/nisshokuitsuki/arc-prize-2026-solution
> 原文: `data/inputs/kaggle/2026-11-05/arc-prize-2026-arc-agi-2/writeups/github-itsuitsuki-public10th-WRITEUP.md`。横断の読みは [synthesis](writeups-synthesis-2026-11-05.md)

## 要点（事実・著者の申告）

- **構成**: Intel W4A16（group 128）・REAP で 448 / 512・AZ-Focus（公開の fine-tune）の BF16 テンソル 50 本を override・n-gram は FP8（51 GB）・自前の MTP drafter（INT4・3 tokens・FR-Spec で 16,340 語彙）。Merlin engine（vLLM 0.30 の fork・sm89）で TP2 × PP2・同時 64・文脈 196,608
- **KV**: QSA の K / V を CPU メモリ（計 76 GB）へ。GPU の KV（3.9 GB / GPU）は QSA の index と GDN の状態だけ ＋ 直近 5,344 エントリ。GDN の状態は block 境界で保持し、道具待ちの間は host に退避
- **PCIe**: 同じ switch の 2 枚が同時に host を読むと ~5.5 GB/s → `CUDA_VISIBLE_DEVICES=0,2,1,3`
- **速さ**: 以前の設定（同時 64・文脈 131k）で public eval 120 タスク × 2 本 = 240 本が 5.37h。平均 677 tok/s・peak 1,081
- **harness**: 全 test を 1 軌跡で。Python ＋ submit の 2 道具。実行ごとに `transform` / `solve` を train で自動 backtest。submit が train を落とす / 1 本目と同じ答えなら 1 度拒否。推論した 3 規則（色・背景・非背景セル数）の違反で警告。2 本終わった後に時間があれば最大 3 本追加。1 本目の結果で 2 本目の優先度を決める
- **測定**（public eval 120・同じ機械・1 本目）:

| 比較 | 値 |
|---|---|
| 448 対 512（AZ-Focus なし） | 73.61 対 64.86 |
| AZ-Focus あり対なし（448） | 75.28 対 73.61 |
| 文脈 65,536 で切った場合（対 131,072・記録から模擬） | −31〜36 点 |
| 温度 0.7 対 1.0（105 タスク） | 82.70 対 81.90（SE 3.75） |

- **揺れ**: local（4×RTX 6000 Ada を L4 のメモリに制限）2 本 89.17 / 83.89。**LB 同じ notebook 2 本 77.22 / 78.06**（→ 11-06 訂正: 取得の後の上流 commit `48f95349` では 4 本 = 77.22・78.06・77.64・83.06。後ろ 3 本は締切後。83.06 は v1 と明記。[exp162](../../../experiments/exp162/README.md) の監査）
- **開発**: 速度は借りた 4×L4、精度は 4×RTX 6000 Ada。コードの多くは Claude Opus 5.5 ＋ 人の判断

## [解釈] 追試の土台として

- **`reap448_keep.json`（49 キー = 48 層 ＋ `mtp.layers`・各 448 の ID）を差し替えるだけで剪定が変わる**。`arc_reap` は読み込み時に experts を落とし router の行を切るので、モデルの上げ直しが要らない。ただし keep set の順位や REAP の統計は公開されていない（repo は keep の結果だけ）→ K < 448 には自前の統計が必要
- commit は `SCORING` が偽なら placeholder を書くだけ = GPU をほぼ使わない。**そのまま Submit できる**
- 4 位（同じ notebook 5 本の平均 77.53）と LB の平均は区別できない。最高点だけ見ると 4 位が上に見えるが、本数が違う
- 512 → 448 の +8.75 は `1 本目` で、精度ではなく KV ＝ 被覆を含むと読める（1 本比較・SE は温度の行から ~3.75 の桁）
