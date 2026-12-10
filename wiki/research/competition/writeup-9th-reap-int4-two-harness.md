# writeup: public 9 位（S & M & N & S & Y・77.36）— 学習なし・REAP50 ＋ 3 bit ＋ INT4 KV・別々の 2 harness

> 出典: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup （forum topic 755824・maciejsypetkowski・2026-11-04 17:59 UTC・取得 2026-11-05）
> 原文: `data/inputs/kaggle/2026-11-05/arc-prize-2026-arc-agi-2/writeups/755824-public9th.md`。横断の読みは [synthesis](writeups-synthesis-2026-11-05.md)

## 要点（事実・著者の申告）

- **出発点**: Flash-Next は 256k の長い会話なら強い → 課題は精度を保って throughput を上げること。**学習は一切なし**
- **engine（改造 vLLM）**: REAP で 512 → 256 experts・3 bit・n-gram は FP8・**KV は本体も indexer も INT4**（~4.7M トークン）・8.05 GiB / GPU。文脈 262,144。TP4 ＋ EP4。**speculative decoding なし**
- **会話を host に退避**: 圧迫時は道具待ちの slot を host（~15.8 GiB / GPU）へ、次に開放量を満たす最小の slot。会話は 1 枚が所有し、GPU 間で移動できる
- **~700 tok/s**（総生成 25.97M トークン・起動 16 分）
- **2 passes = 独立に開発した別の harness**:

| | Pass 1 | Pass 2 |
|---|---|---|
| 入力 | **PNG のみ**（~64 visual tokens / 枚）・テキストは workspace のファイル | **テキスト**で train 最大 4 組・残りは Python 経由 |
| effort / sampling | xhigh・T 1.0 / top-p 0.95 / top-k 20 | medium・T 0.7 |
| 思考の上限 | 8,192 / turn | なし |
| 上限 | 262,144 / 会話 | 262,144・64 turns |
| 残りトークン | モデルに見せる | 見せない |
| 候補 | test 1 つに 2 | 1 |
| 道具 | Python（永続・60 s）・ファイル編集・端末 | Python（永続・30 s） |
| 出力の上限 | 1,000 字 | 32,000 字 |
| train の確認 | 自動 | なし |

- 2 本目は 1 本目を読まない・compaction なし・答えを随時保存・FIFO・新規の投入は 11h まで
- **投票**: 両 pass が一致した盤を 1 位 → あとは attempt 1 の候補か・pass の順
