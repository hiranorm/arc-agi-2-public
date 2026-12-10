"""振り返り用: public と private の関係・同じ構成の揺れ・仮の選択の順位を計算する。

入力（読むだけ）:
  wiki/experiments/submissions.csv（台帳）
  data/inputs/kaggle/2026-12-09/my_submissions_with_private.csv（Kaggle API の自分の提出）
  data/inputs/kaggle/2026-12-09/private_leaderboard_with_medals.csv（公式 private LB）
出力: 標準出力（facts.md の §4 が引用）と reports/retro/scripts/pub_priv.json

実行: python3 reports/retro/scripts/pub_priv.py（プロジェクトのルートから）
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "wiki/experiments/submissions.csv"
MYSUB = ROOT / "data/inputs/kaggle/2026-12-09/my_submissions_with_private.csv"
PLB = ROOT / "data/inputs/kaggle/2026-12-09/private_leaderboard_with_medals.csv"
DEADLINE = "2026-11-02 23:59"


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    return pearson(rank(a), rank(b))


def load_ledger():
    rows = []
    with open(LEDGER, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if r["public_lb"] == "" or r["private_lb"] == "":
                continue
            r["pub"] = float(r["public_lb"])
            r["priv"] = float(r["private_lb"])
            rows.append(r)
    return rows


def check_against_api(rows):
    api = {}
    with open(MYSUB, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["publicScore"] and r["privateScore"]:
                api[r["ref"]] = (float(r["publicScore"]), float(r["privateScore"]))
    led = {r["submission_id"]: (r["pub"], r["priv"]) for r in rows}
    mism = [k for k in led if k in api and led[k] != api[k]]
    only_api = [k for k in api if k not in led]
    only_led = [k for k in led if k not in api]
    return {"n_api_scored": len(api), "n_ledger_scored": len(led),
            "mismatch": mism, "only_api": only_api, "only_ledger": only_led}


def corr_block(name, rs):
    a = [r["pub"] for r in rs]
    b = [r["priv"] for r in rs]
    out = {"name": name, "n": len(rs)}
    if len(rs) >= 3:
        out["pearson"] = round(pearson(a, b), 3)
        out["spearman"] = round(spearman(a, b), 3)
    out["mean_pub"] = round(st.mean(a), 2)
    out["mean_priv"] = round(st.mean(b), 2)
    out["mean_priv_minus_pub"] = round(st.mean(b) - st.mean(a), 2)
    return out


def load_plb():
    teams = []
    with open(PLB, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            teams.append(r)
    return teams


def rank_if(teams, score, me="Hira Norm"):
    """自分を除いた全チームのうち score より高いチーム数 + 1（同点は上に置く楽観の順位と、下に置く悲観の順位）。"""
    others = [float(t["PrivateScore"]) for t in teams if t["TeamName"] != me and t["PrivateScore"]]
    hi = sum(1 for s in others if s > score)
    eq = sum(1 for s in others if s == score)
    return hi + 1, hi + eq + 1


def medal_lines(teams):
    lines = {}
    for m in ("GOLD", "SILVER", "BRONZE"):
        ss = [float(t["PrivateScore"]) for t in teams if t["Medal"] == m]
        rk = [int(t["PrivateRank"]) for t in teams if t["Medal"] == m]
        lines[m] = {"min_score": min(ss), "n": len(ss), "last_rank": max(rk)}
    return lines


# 同じ構成（同じ kernel の版の再提出・または台帳で「同じ物」と記録された組）
SAME_CONFIG = {
    "exp068 x3（同じ version 1）": ["57291598", "57376106", "57619018"],
    "exp017 x2（SGLang ゲーム単体・同じ版）": ["56952049", "57015059"],
    "exp117 v2 x2（同じ版）": ["57543620", "57578412"],
    "exp009 hybrid v0 x2（出し直し）": ["56835218", "56862787"],
    "exp037 / exp046 rerun（同じ物）": ["57088597", "57160574"],
}
# ほぼ同じ構成（見捨ての時刻 11.80h → 11.90h の 1 か所だけ違う）
NEAR_SAME = {"exp157 v2 / exp161（見捨て +0.1h）": ["57861092", "57888294"]}
# public が同じ 29.72 の 5 本（台帳 55069213 の verdict「本家系統 5 回目の同値」）
PUB2972 = ["52207176", "53969389", "54072858", "54592282", "55069213"]


def group_stats(by_id, ids):
    rs = [by_id[i] for i in ids]
    p = [r["pub"] for r in rs]
    q = [r["priv"] for r in rs]
    return {"ids": ids, "pub": p, "priv": q,
            "sd_pub": round(st.stdev(p), 2), "sd_priv": round(st.stdev(q), 2),
            "range_pub": round(max(p) - min(p), 2), "range_priv": round(max(q) - min(q), 2),
            "pub_argmax_is_priv_argmax": p.index(max(p)) == q.index(max(q))}


def pooled_sd(groups, key):
    num = 0.0
    df = 0
    for g in groups:
        xs = g[key]
        m = st.mean(xs)
        num += sum((x - m) ** 2 for x in xs)
        df += len(xs) - 1
    return round(math.sqrt(num / df), 2), df


def main():
    rows = load_ledger()
    by_id = {r["submission_id"]: r for r in rows}
    res = {"api_check": check_against_api(rows)}

    in_dl = [r for r in rows if r["date_utc"] <= DEADLINE]
    late = [r for r in rows if r["date_utc"] > DEADLINE]
    nonzero = [r for r in in_dl if not (r["pub"] == 0 and r["priv"] == 0)]
    pre = [r for r in nonzero if r["date_utc"] < "2026-10-01"]
    post = [r for r in nonzero if r["date_utc"] >= "2026-10-01"]
    post_27b = [r for r in post if r["date_utc"] >= "2026-10-11"]  # exp021 直答以降（27B 直答の系統）
    fork = [r for r in pre if r["pub"] >= 24]  # NVARC / sorokin 系の fork（public 24.72〜30.56）
    adapter = [r for r in post if "2026-10-26" <= r["date_utc"]]  # exp127 以降（adapter の経路）
    res["corr"] = [
        corr_block("締切内の採点済み全部", in_dl),
        corr_block("締切内・0/0 を除く", nonzero),
        corr_block("締切前・〜09-30（公開 notebook の fork の時期）", pre),
        corr_block("締切前・10-01〜（再開後）", post),
        corr_block("10-11〜（27B 直答の系統: exp021 以降）", post_27b),
        corr_block("〜09-30 の NVARC 系 fork（public ≥ 24）", fork),
        corr_block("10-26〜（adapter の経路: exp127〜161）", adapter),
        corr_block("late を含む全部（0/0 を除く）", nonzero + late),
    ]

    groups = {k: group_stats(by_id, v) for k, v in SAME_CONFIG.items()}
    near = {k: group_stats(by_id, v) for k, v in NEAR_SAME.items()}
    g2972 = group_stats(by_id, PUB2972)
    res["same_config"] = groups
    res["near_same"] = near
    res["pub2972"] = g2972
    gl = list(groups.values())
    res["pooled_sd_same_config"] = {"pub": pooled_sd(gl, "pub"), "priv": pooled_sd(gl, "priv")}
    res["pooled_sd_same_plus_near"] = {"pub": pooled_sd(gl + list(near.values()), "pub"),
                                       "priv": pooled_sd(gl + list(near.values()), "priv")}

    # 選択の比較
    teams = load_plb()
    res["medal_lines"] = medal_lines(teams)
    me = [t for t in teams if t["TeamName"] == "Hira Norm"][0]
    res["me"] = {k: me[k] for k in ("PrivateRank", "Medal", "PrivateScore", "PrivateSubmissionId",
                                    "PublicRank", "PublicScore", "SubmissionCount")}
    res["n_teams"] = len(teams)
    best_pub = max(in_dl, key=lambda r: r["pub"])
    best_priv = max(in_dl, key=lambda r: r["priv"])
    top2_pub = sorted(in_dl, key=lambda r: -r["pub"])[:2]
    res["choice"] = {
        "public 最大（締切内）": [best_pub["submission_id"], best_pub["exp"], best_pub["pub"], best_pub["priv"],
                             rank_if(teams, best_pub["priv"])],
        "public 上位 2 本の private の max": [[r["submission_id"], r["exp"], r["pub"], r["priv"]] for r in top2_pub],
        "private 最大（締切内）": [best_priv["submission_id"], best_priv["exp"], best_priv["pub"], best_priv["priv"],
                              rank_if(teams, best_priv["priv"])],
        "late exp162 の private を仮に入れた場合": [late[0]["submission_id"], late[0]["pub"], late[0]["priv"],
                                           rank_if(teams, late[0]["priv"])] if late else None,
    }
    # 締切内の private の順（上位 5）
    res["top5_priv_in_deadline"] = [[r["submission_id"], r["date_utc"], r["exp"], r["pub"], r["priv"]]
                                    for r in sorted(in_dl, key=lambda r: -r["priv"])[:5]]
    res["top5_pub_in_deadline"] = [[r["submission_id"], r["date_utc"], r["exp"], r["pub"], r["priv"]]
                                   for r in sorted(in_dl, key=lambda r: -r["pub"])[:5]]
    # public 順位の何位が private 最大だったか
    pub_order = [r["submission_id"] for r in sorted(in_dl, key=lambda r: -r["pub"])]
    res["private_best_public_rank_among_own"] = pub_order.index(best_priv["submission_id"]) + 1
    res["n_in_deadline_scored"] = len(in_dl)
    res["n_late_scored"] = len(late)

    out = ROOT / "reports/retro/scripts/pub_priv.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
