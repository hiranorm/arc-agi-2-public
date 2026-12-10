# writeup: public 60 位（madarshbb ら・55.14）— 8 agent の Flash-Next と、当たった「時間を揃えたリハーサル」

> 出典: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution （forum topic 755313・2026-11-03 07:29 UTC・取得 2026-11-05・著者は「進行中」と記載）
> 原文: `data/inputs/kaggle/2026-11-05/arc-prize-2026-arc-agi-2/writeups/755313-public60th.md`。横断の読みは [synthesis](writeups-synthesis-2026-11-05.md)

上位より 235 tok/s と遅いが、**素の部品に近い構成で、計測の作法の記述が最も具体的**なので残す。

## 要点（事実・著者の申告）

- **推移**: NVARC ~29 → 27B ＋ NVARC 36.94 → Flash-Next agent 55.14
- **構成**: Intel AutoRound の INT4・router 統計で 512 → 384・SGLang・TP4 ＋ EP4・INT4 MTP drafter・同時 8・**235 tok/s**・予算 32,768 / attempt
- **SGLang の罠**: prefix cache ＋ drafter で 1 req が mamba の slot を 5 個持ち、`slots // 5` に黙って制限（4 本しか走らない）→ 40 slots で 187 → 251 tok/s。server が 9.3h 黙った例 → watchdog ＋ fallback の段
- **force / rescue submit**: 失敗 29 本は全部 submit 0 回で予算切れ = diff を見ないまま終わる → 22,528 トークンで強制 submit ＋ 予算切れに 8,192 の救済 turn。空答 23〜24 → 3 / 60・検証済み 36 → 46・**31〜33 → 36.5 / 60 → LB 55.14**。**代償: 検証済みの誤答 4〜5 → 14**（強制は正解 ~50%・自発は ~84%）
- **python-first**: 思考でセルを数えると半分のトークンを使う → 配列を preload ＋ 事実のブロック
- **転置の 2 本目**: 3 救って 1 壊す（+2・不確か）。色の置換は −2 で不採用

## 計測の作法

- **リハーサル = 提出 notebook そのものを public eval の 1 つおき 60 タスクで**、タスクあたりの時間を本番に揃える（~3.5h の GPU）。リハーサルの % が LB に数点で追随、と著者は主張（Figure 6）
- **揺れ**: 同じ構成 3 本 31.0 / 33.0 / 30.5。同一の run 間で ~10 / 60 タスクが入れ替わる → ~3 タスク未満は読まない。組ごとの勝敗（7〜9 勝 2 敗 対 同一構成どうしの 6/4・2/4・3/3）で読む
- **LB の揺れ**: NVARC の同じ notebook 11 本: 平均 29.37・SD 1.23
- **処置が走ったかを監査**: 「負け」の 2 本は harness の bug（思考が off・flag が発火せず）。閉じる前にログで効いていることを grep
