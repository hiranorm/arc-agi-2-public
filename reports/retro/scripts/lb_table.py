"""振り返り用: LB に出した打ち手ごとの差（起点との差）と「今から見た効果」の判定、手元の計器と LB の対応。

判定の幅は pub_priv.py の「同じ構成の再提出」の pooled SD（public 2.95・private 3.23・df 6）。
  SE(差) = s * sqrt(1/n_arm + 1/n_base)、線 = 2 * SE（両側 ~5%）。
  あった（上げた/下げた）: public と private の両方で |差| > 線・同じ向き
  あった（public のみ / private のみ）: 片方だけ線の外
  なかった: 腕が 2 本以上で、public・private とも腕の平均 ≤ 起点の平均（効果ゼロの証明ではない）
  区別できない: それ以外
実行: python3 reports/retro/scripts/lb_table.py（プロジェクトのルートから）→ 標準出力と lb_table.json
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "wiki/experiments/submissions.csv"
S_PUB, S_PRIV = 2.95, 3.23


def load():
    d = {}
    with open(LEDGER, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if r["public_lb"] and r["private_lb"]:
                d[r["submission_id"]] = (float(r["public_lb"]), float(r["private_lb"]))
    return d


NVARC2972 = ["52207176", "53969389", "54072858", "54592282", "55069213"]
B068 = ["57291598", "57376106", "57619018"]
# (腕の名前, 腕の提出, 起点の名前, 起点の提出)
ARMS = [
    ("exp009 hybrid v0", ["56835218", "56862787"], "NVARC 本家 29.72 x5", NVARC2972),
    ("exp014 hybrid v1", ["56905663"], "NVARC 本家 29.72 x5", NVARC2972),
    ("exp012 ゲーム単体", ["56884234"], "exp007 1 回書き medium", ["56802670"]),
    ("exp017 SGLang ゲーム", ["56952049", "57015059"], "exp012", ["56884234"]),
    ("exp024 1 回書き xhigh", ["57030854"], "exp007", ["56802670"]),
    ("exp021 直答 xhigh", ["57058253"], "exp012 ゲーム", ["56884234"]),
    ("exp037+046 直答 MTP2", ["57088597", "57160574"], "exp021", ["57058253"]),
    ("exp042 lbl", ["57123083"], "exp037+046", ["57088597", "57160574"]),
    ("exp054 rescue", ["57199568"], "exp042", ["57123083"]),
    ("exp058 事実のブロック", ["57247578"], "exp042+exp054", ["57123083", "57199568"]),
    ("exp068 fill x3", B068, "exp058", ["57247578"]),
    ("exp071 並び", ["57337550"], "exp068 x3 (B)", B068),
    ("exp088 サーバ設定", ["57415100"], "exp068 x3 (B)", B068),
    ("exp082 code3", ["57458660"], "exp068 x3 (B)", B068),
    ("exp103 MTP probabilistic", ["57502665"], "exp068 x3 (B)", B068),
    ("exp117 prefetch x2", ["57543620", "57578412"], "exp068 x3 (B)", B068),
    ("exp127 sft126 LoRA", ["57646173"], "exp068 x3 (B)", B068),
    ("exp130 sft128", ["57684535"], "exp068 x3 (B)", B068),
    ("exp134 sft132", ["57720261"], "exp068 x3 (B)", B068),
    ("exp140 vLLM 0.32 (+sft132)", ["57755789"], "exp134", ["57720261"]),
    ("exp144 sft138 r32 (+0.32)", ["57790993"], "exp140", ["57755789"]),
    ("exp155 0.32+sft126+見捨て11.80h", ["57824214"], "exp127", ["57646173"]),
    ("exp157 v2 焼き込み", ["57861092"], "exp127", ["57646173"]),
    ("exp157 v2 焼き込み（対 exp155）", ["57861092"], "exp155", ["57824214"]),
    ("exp161 見捨て +0.1h", ["57888294"], "exp157 v2", ["57861092"]),
    ("adapter の経路 8 本（exp127〜161）", ["57646173", "57684535", "57720261", "57755789", "57790993",
                                    "57824214", "57861092", "57888294"], "exp068 x3 (B)", B068),
    ("exp162 10 位 notebook（late）", ["58015175"], "exp157 v2", ["57861092"]),
    ("exp162 10 位 notebook（late・対 adapter 8 本）", ["58015175"], "adapter の経路 8 本",
     ["57646173", "57684535", "57720261", "57755789", "57790993", "57824214", "57861092", "57888294"]),
]


def judge(dp, dq, lp, lq, n_arm):
    op, oq = abs(dp) > lp, abs(dq) > lq
    if op and oq and (dp > 0) == (dq > 0):
        return "あった（上げた）" if dp > 0 else "あった（下げた）"
    if op and not oq:
        return "あった（public のみ・" + ("上げた" if dp > 0 else "下げた") + "）"
    if oq and not op:
        return "あった（private のみ・" + ("上げた" if dq > 0 else "下げた") + "）"
    if op and oq:
        return "区別できない（public と private で逆向きに線の外）"
    if n_arm >= 2 and dp <= 0 and dq <= 0:
        return "なかった"
    return "区別できない"


def corr(a, b):
    def rk(x):
        o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
        for k, i in enumerate(o): r[i] = k + 1
        return r
    def pe(x, y):
        mx, my = st.mean(x), st.mean(y)
        return sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(
            sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))
    return round(pe(a, b), 3), round(pe(rk(a), rk(b)), 3)


def main():
    d = load()
    out = {"s_pub": S_PUB, "s_priv": S_PRIV, "arms": []}
    for name, arm, bname, base in ARMS:
        pa = st.mean(d[i][0] for i in arm); qa = st.mean(d[i][1] for i in arm)
        pb = st.mean(d[i][0] for i in base); qb = st.mean(d[i][1] for i in base)
        se = math.sqrt(1 / len(arm) + 1 / len(base))
        lp, lq = 2 * S_PUB * se, 2 * S_PRIV * se
        dp, dq = pa - pb, qa - qb
        row = {"arm": name, "n": len(arm), "base": bname, "n_base": len(base),
               "pub_arm": round(pa, 2), "priv_arm": round(qa, 2), "pub_base": round(pb, 2), "priv_base": round(qb, 2),
               "d_pub": round(dp, 2), "d_priv": round(dq, 2), "line_pub": round(lp, 2), "line_priv": round(lq, 2),
               "judge": judge(dp, dq, lp, lq, len(arm))}
        out["arms"].append(row)
        print(f"{name:40s} n={len(arm)} vs {bname:22s} dpub {dp:+6.2f} (線 {lp:4.1f})  dpriv {dq:+6.2f} (線 {lq:4.1f})  -> {row['judge']}")

    # exp068 の派生（10-20 以降・exp068 から 1 か所変えた新しい push）の private と exp068 の private
    deriv = ["57415100", "57458660", "57502665", "57543620", "57578412", "57337550"]
    out["exp068_derivs"] = {
        "deriv_pub": [d[i][0] for i in deriv], "deriv_priv": [d[i][1] for i in deriv],
        "b068_pub": [d[i][0] for i in B068], "b068_priv": [d[i][1] for i in B068],
        "deriv_mean": [round(st.mean(d[i][0] for i in deriv), 2), round(st.mean(d[i][1] for i in deriv), 2)],
        "b068_mean": [round(st.mean(d[i][0] for i in B068), 2), round(st.mean(d[i][1] for i in B068), 2)],
    }
    print("exp068 派生 6 本", out["exp068_derivs"])

    # 手元の計器と LB
    # (1) 予算のモデルの見込み（AN010 の中央の列）と LB
    proj = [("exp012 ゲーム", 19.4, "56884234"), ("exp007 1 回書き medium", 8.9, "56802670"),
            ("exp024 1 回書き xhigh", 23.1, "57030854"), ("exp021 直答", 22.6, "57058253")]
    a = [p for _, p, _ in proj]; b = [d[i][0] for *_, i in proj]; c = [d[i][1] for *_, i in proj]
    out["projection_vs_lb"] = {"rows": [[n, p, d[i][0], d[i][1], round(d[i][0] - p, 2)] for n, p, i in proj],
                               "pearson_spearman_pub": corr(a, b), "pearson_spearman_priv": corr(a, c),
                               "mean_lb_minus_proj_pub": round(st.mean(x - y for x, y in zip(b, a)), 2)}
    print("見込み対 LB", out["projection_vs_lb"])
    # (2) adapter の h1（Colab・33 タスク・2 本の平均）と、その adapter を入れた提出の LB
    h1 = [("素（exp068 x3 の平均）", 18.25, B068), ("sft126 → exp127", 20.58, ["57646173"]),
          ("sft128 → exp130", 22.00, ["57684535"]), ("sft132 → exp134", 19.50, ["57720261"]),
          ("sft138 → exp144（vLLM 0.32）", 20.50, ["57790993"])]
    a = [h for _, h, _ in h1]
    b = [st.mean(d[i][0] for i in ids) for *_, ids in h1]
    c = [st.mean(d[i][1] for i in ids) for *_, ids in h1]
    out["h1_vs_lb"] = {"rows": [[n, h, round(p, 2), round(q, 2)] for (n, h, _), p, q in zip(h1, b, c)],
                       "pearson_spearman_pub": corr(a, b), "pearson_spearman_priv": corr(a, c)}
    print("h1 対 LB", out["h1_vs_lb"])
    (ROOT / "reports/retro/scripts/lb_table.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
