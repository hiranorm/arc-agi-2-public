# writeup: public 4 位（Domdolus Tolus・83.47）— 公開の 2 bit GSQ ＋ vLLM の改造と REPL を ~$350 で

> 出典: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution （forum topic 755564・2026-11-03 23:19 UTC・取得 2026-11-05）
> 原文: `data/inputs/kaggle/2026-11-05/arc-prize-2026-arc-agi-2/writeups/755564-public4th-domdolus-flash-next.md`。コード / モデルは公開: https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-arc-agi-2/ （旧 docker image 用・未取得）
> 横断の読みは [synthesis](writeups-synthesis-2026-11-05.md)

## 要点（事実・著者の申告）

- **進め方**: 大半の期間は 35 を超えられず、ARC Prize の 27B verified と ARC3 M2 で Flash-Next に賭けた。コードはほぼ Claude Code（Colab MCP・L4 / RTX PRO 6000）。**費用 ¥54,929（~$350）**。新しい設定は Kaggle で 6h の public eval 検証を通してから提出
- **モデル**: **ISTA-DASLab の Q2_0（GSQ・2 bit）の experts と n-gram 表**を GGUF → safetensors に詰め替え（丸めの追加なし）、他は公式の BF16。attention / GDN / mixer / LM head / n-gram は FP8。**剪定も蒸留もなし**
- **harness**: pivotools の open-source の REPL が土台。**プロンプトは画像だけ**で、テキストは REPL で読む。補助関数 ＋ train を試す check 関数。全 train を通る関数を作らないと答えられない（ダメなら差し戻して継続）。2 tries・各 200k 生成。予算切れは最良の関数を使う。2 本が同じ答えなら途中の別答を使う（多様性）
- **短期記憶の窓**: 文脈が 64k に達すると **attention cache の中央を切り、system prompt と直近の計 48k を残す**。**DeltaNet の状態は保持**。これで同時 70。KV ~4.4M トークン（~63k / task）
- **KV 4 bit**: key に Hadamard をかけて大きな値を全 channel に散らす（query も同じ回転で score は不変）＋ トークンごとの scale / offset。indexer の key は FP8。DeltaNet の状態は FP16 ＋ 確率的丸め
- **通信**: DCP で head の重複を解消・partial attention を BF16 で転送・sampling を 1 枚に・各カードが上位 64 トークンだけ送る・vLLM の custom all-reduce より NCCL が PCIe では速い
- **再計算の防止**: prefix cache の命中を 800 トークンごと（既定 6,400）・DeltaNet の状態を 800 境界で保持・呼び出し末尾の状態を保存（exact resume）・再 tokenize のずれ対策に token id を再利用・追い出す KV を RAM に退避。**LRU が次に呼ばれる会話を追い出して連鎖する collapse → 圧迫時に呼び出しを保留して 1 本ずつ放す**
- **kernel**: indexed の MoE GEMM・split-K・butterfly の Hadamard・fused kernel・sparse CUDA graphs など
- **起動**: 13 分 → 4 分未満（並列読み込み・/dev/shm・kernel cache の復元）
- **総生成**: 12h に ~30M トークン（6h の検証からの推定）= 検算 ~712 tok/s

## 提出の履歴（本文 §IV の抜粋・差分の順）

| # | LB | 変えたこと |
|---|---|---|
| 1 | 51.67 | 初版（55 同時・1 try・100k・FP8 KV） |
| 2 | 65.14 | 3 rounds: そのまま → 転置 → 鏡像（最良コードを引き継ぐ） |
| 3 | 58.75 | 2 tries・盤をテキストで |
| 4 | 66.81 / 65.42 | 2 tries・**盤を画像だけで** |
| 6 | 66.25 | KV 4 bit で同時 100 |
| 8 | 71.53 | harness の修正（出力の切り方・背景色の既定・棄却後も会話を維持）・80 同時 |
| 9 | 59.72 | RAM 退避を切る ＋ token-id 再利用 ＋ **「別の規則を探せ」と 1 本目を見せる 2 本目** |
| 12 | 78.47 | 窓 48–64k・prompt の矛盾の解消・plain 3 tries・100k・60 同時 |
| 13 | 82.08 / 80.00 | **2 tries・150k** |
| 15 | 79.44 | 70 同時・collapse fix・200k・1M 窓 |
| 16 | **83.47** / 72.36 / 74.58 / 79.19 / 78.06 | sparse CUDA graphs・kernel の削り・**トークン数を prompt に書かない** |

final は 83.47 と 82.08。

## 効かなかった / 届かなかった（著者の申告）

- NVARC の vLLM 移植: 速くはなったが LB に出ない / "ARC is a vision problem" の模倣: 早く頭打ち / DeltaNet 状態の平均で初期化（PICASO）: 効果なし
- 他の GSQ（27B・35B-A3B）と Swift 派生は同じ設定で劣る / DeepSeek V4.1 Flash 1017 は L4 で速度が出ない
- 4 bit モデル ＋ 8 bit KV を RAM に: 間に合わず（「少ないトークンで同じ当たり」の兆候はあった）

## 揺れについての著者とコメントの見解

- 同じ notebook 5 本で 72.36〜83.47（平均 77.53・SD 4.29・[解釈] 検算）。著者は「local は毎回 ~86% で安定・差はインフラの問題」と解釈（確認はできていない）
- コメントの別参加者（xz）: offline は ~104/120（101〜109）だが、public は 240 のうち 120 なので揺れは自然に大きい
