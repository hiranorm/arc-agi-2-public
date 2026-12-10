# MiMo-V2.6-Pro（OpenRouter の API）を教師に使うときの license と規約（調べ 2026-10-24）

> きっかけ: ユーザー（10-24）「OpenRouter で MiMo-V2.6-Pro が使える・正解データを作って蒸留」→「流す前にライセンスチェック頼む」。案は [ideas](../../experiments/ideas.md) の「MiMo-V2.6-Pro（OpenRouter の API）を教師に」

## 事実

- **重み**: HF `XiaomiMiMo/MiMo-V2.6-Pro-RL`（2026-09-21・sha b61f218）と `XiaomiMiMo/MiMo-V2.6-Pro-MOPD`（09-27・RL の後に MOPD の段を足した版）。どちらも **model card の metadata が `license: mit`**・gated でない。**repo に LICENSE のファイルは無い**（siblings に無い・README の本文にも license の節は無い = 宣言は metadata の 1 行だけ）。README: 「Also available in ... Xiaomi MiMo Open Platform API, and OpenRouter」。OpenRouter の `xiaomi/mimo-v2.6-pro` が RL と MOPD のどちらかは書いていない
- **OpenRouter の Terms**（Last Updated 2026-08-31）: 6.1「出力の権利は各 Model の Model Terms に従う」・5.1「各 Model の規約を守る・確かめるのは利用者」・7.4「API の転売・競合のサービスの開発」の禁止。**出力で学習することを禁じる条項は無い**
- **OpenRouter の provider**（endpoints API・10-24）: DeepInfra fp8・Novita fp8・**GMICloud bf16**・**Xiaomi fp8（自社）**・StreamLake（不明）。出力 $0.78〜1.04 / M
- **Xiaomi MiMo Service Agreement**（2026-07-07 改定・Xiaomi の API 開放平台の規約・mimo.mi.com の JS の本文から英文を抜いた）: 3.2 の禁止事項は著作権表示の削除・リバースエンジニアリング（ソースコードの取得）・改ざん・ネットワークの安全・違法な内容・spam・無許可の外部ツールでの接続など。**出力で他のモデルを学習する・蒸留する・競合するモデルを作ることを禁じる条項は無い**。5.1「MiMo のモデル（パラメータ・アルゴリズム・コードなど）の知財は Xiaomi」・**出力の帰属を定める条項は無い**・8.3「明示的に許諾していない権利は Xiaomi に留保」
- **コンペのルール**（rules.md 6.a / b）: 外部データ / モデルは、公開で全参加者が等しく使え、費用が小さい（Reasonableness）なら可。2.5.1 = 勝った提出と code を CC BY 4.0 で・2.5.1.a = open source の system / model / weights（[discussion §9](../competition/discussion.md)）

- **公式の蒸留モデル**（ユーザーの共有 10-24）: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`（2026-09-21・sha 2367e86・**MIT**・base Qwen/Qwen3.5-9B）= MiMo の生成データで Qwen3.5-9B を SFT。データは 77.4B トークン（loss のかかる 27.2B・code / cyber / general の agent / visual coding）。表は agent と code の課題だけ（SWE Pro 32.0 → 44.6・AutomationBench 5.0 → 30.3 など・SWE Verified は 60.0 → 61.1）。数学・推論パズル・ARC の点は無い

## 解釈（SOFT）

- Xiaomi 自身が MiMo の出力で他社の base（Qwen）を SFT して MIT で出している = 出力での蒸留を Xiaomi が問題にしていない傍証（規約の文言ではない）

- **使える公算が高い**: 重みが MIT（metadata）なので、誰でも同じ重みを自分で回して同じ種類の出力を作れる = 6.a の「公開・等しく使える」に入る。出力 ~$10 の規模は 6.b の「小さい費用」。出力で学習することを禁じる文言は OpenRouter・Xiaomi の規約のどちらにも見つからない。学習した生徒（Spark / 27B の派生）を CC BY 4.0 で出すのと MIT は両立する（MIT は表示を求めるだけ）
- **弱い点**: ①LICENSE のファイルが無く、宣言は metadata だけ ②Xiaomi の自社の provider を通すと Xiaomi の規約の 8.3（明示していない権利の留保）がかかりうる（出力の扱いを明示していない）③API が RL / MOPD のどちらか不明（どちらも MIT なので license の差は無い）
- **運用**: provider は **GMICloud の bf16** に固定する（第三者が MIT の重みを回している経路 = Xiaomi の自社の規約が直接かからない・量子化なし）。賞の writeup では「MIT の open weights の MiMo-V2.6-Pro を教師に使った」と書き、重みの repo と版を残す
- 再開条件 / 反証: Xiaomi か OpenRouter が出力の学習の利用を禁じる規約を足す・HF の license が変わる・host が「API の出力での学習」について否定的な見解を出す
