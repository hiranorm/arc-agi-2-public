"""振り返りのスライド用の図（SVG）を作る。

入力: wiki/experiments/submissions.csv（台帳）と facts.md の「金線と自分の public 順位の推移」の表（手で写した定数）。
出力: reports/retro/scripts/charts/*.svg と phase_means.json（局面ごとの平均・この表で計算）。
実行: プロジェクトのルートで `python reports/retro/scripts/charts.py`。
"""
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "charts")
os.makedirs(OUT, exist_ok=True)

TEAL = "#5eead4"
AMBER = "#fbbf24"
MUTE = "#94a3b8"
GRID = "rgba(148,163,184,0.18)"
TXT = "#e2e8f0"

rows = list(csv.DictReader(open(os.path.join(ROOT, "wiki/experiments/submissions.csv"), encoding="utf-8")))
rows = [r for r in rows if r["public_lb"] not in ("", "None")]
rows.sort(key=lambda r: r["date_utc"])

# 自作の時期（10-02〜締切）と late 1 本
own = [r for r in rows if "2026-10-02" <= r["date_utc"] <= "2026-11-02 23:59"]
late = [r for r in rows if r["date_utc"] > "2026-11-03"]
assert len(own) == 32, len(own)
assert len(late) == 1

# 局面（facts.md §2 の時系列に合わせた区切り・日付は UTC）
PHASES = [
    ("27B 単体・hybrid・ゲーム", "2026-10-02", "2026-10-10 23:59"),
    ("直答に足す", "2026-10-11", "2026-10-19 23:59"),
    ("exp068 の派生", "2026-10-20", "2026-10-25 23:59"),
    ("蒸留 adapter", "2026-10-26", "2026-10-30 23:59"),
    ("速さ", "2026-10-31", "2026-11-02 23:59"),
]


def phase_of(r):
    for i, (_, a, b) in enumerate(PHASES):
        if a <= r["date_utc"] <= b:
            return i
    raise ValueError(r)


means = []
for i, (name, a, b) in enumerate(PHASES):
    rs = [r for r in own if phase_of(r) == i]
    pub = [float(r["public_lb"]) for r in rs]
    pri = [float(r["private_lb"]) for r in rs]
    means.append({"phase": name, "from": a[:10], "to": b[:10], "n": len(rs),
                  "mean_pub": round(sum(pub) / len(pub), 2), "mean_priv": round(sum(pri) / len(pri), 2),
                  "max_pub": max(pub), "max_priv": max(pri)})
json.dump(means, open(os.path.join(OUT, "phase_means.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def fix_attrs(svg):
    """Slidev の UnoCSS attributify が font-size="12" を text-12 と読むので、style に移す。"""
    import re
    svg = re.sub(r' font-size="(\d+)" font-weight="(\d+)"', r' style="font-size:\1px;font-weight:\2"', svg)
    svg = re.sub(r' font-size="(\d+)"', r' style="font-size:\1px"', svg)
    return svg


def write_svg(name, parts):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(fix_attrs("".join(parts)))


def svg_open(w, h):
    return [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:inherit">']


# ---------- 図 1: 提出ごとの public / private（10-02〜11-02 と late） ----------
W, H = 900, 330
L, R, T, B = 44, 16, 26, 52
n = len(own)
slots = n + 2  # 1 つ空けて late
xw = (W - L - R) / slots
ymax = 100


def X(i):
    return L + xw * (i + 0.5)


def Y(v):
    return T + (H - T - B) * (1 - v / ymax)


s = svg_open(W, H)
# 局面の帯
shade = ["rgba(148,163,184,0.06)", "rgba(94,234,212,0.07)"]
for i, (name, a, b) in enumerate(PHASES):
    idx = [k for k, r in enumerate(own) if phase_of(r) == i]
    x0, x1 = L + xw * idx[0], L + xw * (idx[-1] + 1)
    s.append(f'<rect x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{H - T - B}" fill="{shade[i % 2]}"/>')
    s.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{H - B + 18}" fill="{MUTE}" font-size="12" text-anchor="middle">{name}</text>')
    s.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{H - B + 34}" fill="{MUTE}" font-size="11" text-anchor="middle">{a[5:10]}〜</text>')
# late の帯
xl = L + xw * (n + 1)
s.append(f'<rect x="{xl:.1f}" y="{T}" width="{xw:.1f}" height="{H - T - B}" fill="rgba(251,191,36,0.08)"/>')
s.append(f'<text x="{xl + xw / 2:.1f}" y="{H - B + 18}" fill="{MUTE}" font-size="12" text-anchor="middle">late</text>')
# 目盛り
for v in (0, 20, 40, 60, 80, 100):
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    s.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" fill="{MUTE}" font-size="11" text-anchor="end">{v}</text>')
# メダル線（private）
for v, lab, col, below in ((78.33, "金線 78.33（private）", "#fde68a", False), (27.50, "銀線 27.50（private）", "#cbd5e1", True)):
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{col}" stroke-dasharray="6 5" stroke-width="1.4" opacity="0.8"/>')
    if below:  # 右端の下（右側の点はどれも銀線より上）
        s.append(f'<text x="{L + xw * n - 6:.1f}" y="{Y(v) + 16:.1f}" fill="{col}" font-size="12" text-anchor="end">{lab}</text>')
    else:
        s.append(f'<text x="{L + 6}" y="{Y(v) - 5:.1f}" fill="{col}" font-size="12">{lab}</text>')
# 線
for key, col in (("public_lb", TEAL), ("private_lb", AMBER)):
    pts = " ".join(f"{X(k):.1f},{Y(float(r[key])):.1f}" for k, r in enumerate(own))
    s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"/>')
    for k, r in enumerate(own):
        s.append(f'<circle cx="{X(k):.1f}" cy="{Y(float(r[key])):.1f}" r="3.2" fill="{col}"/>')
    lv = float(late[0][key])
    s.append(f'<circle cx="{xl + xw / 2:.1f}" cy="{Y(lv):.1f}" r="5" fill="{col}"/>')
# 注記
ann = {"exp058": ("exp058", -1), "exp157": ("exp157 v2", -1), "exp161": ("exp161", 1)}
for k, r in enumerate(own):
    if r["exp"] in ann:
        lab, side = ann[r["exp"]]
        if side < 0:
            top = max(float(r["public_lb"]), float(r["private_lb"]))
            s.append(f'<text x="{X(k):.1f}" y="{Y(top) - 10:.1f}" fill="{TXT}" font-size="12" font-weight="700" text-anchor="middle">{lab}</text>')
        else:
            bot = min(float(r["public_lb"]), float(r["private_lb"]))
            s.append(f'<text x="{X(k):.1f}" y="{Y(bot) + 20:.1f}" fill="{TXT}" font-size="12" font-weight="700" text-anchor="middle">{lab}</text>')
s.append(f'<text x="{xl + xw / 2 - 4:.1f}" y="{Y(89.17) - 10:.1f}" fill="{TXT}" font-size="12" font-weight="700" text-anchor="end">exp162 89.17</text>')
# 凡例
s.append(f'<circle cx="{W - 190}" cy="12" r="5" fill="{TEAL}"/><text x="{W - 180}" y="16" fill="{TXT}" font-size="12">public</text>')
s.append(f'<circle cx="{W - 120}" cy="12" r="5" fill="{AMBER}"/><text x="{W - 110}" y="16" fill="{TXT}" font-size="12">private</text>')
s.append("</svg>")
write_svg("lb_timeline.svg", s)

# ---------- 図 2: public の金線の推移と自分の public（facts.md の定点） ----------
pts = [("10-01", 1, 33.89, 30.56), ("10-04", 4, 35.69, 30.56), ("10-11", 11, 41.81, 30.56),
       ("10-16", 16, 57.08, 35.83), ("10-22", 22, 66.53, 41.67), ("10-27", 27, 69.44, 44.86),
       ("10-28", 28, 69.72, 44.86), ("最終", 33, None, 50.56)]
W2, H2 = 900, 300
L2, R2, T2, B2 = 44, 150, 22, 36
d0, d1 = 0, 34


def X2(d):
    return L2 + (W2 - L2 - R2) * (d - d0) / (d1 - d0)


def Y2(v):
    return T2 + (H2 - T2 - B2) * (1 - v / 90)


s = svg_open(W2, H2)
for v in (0, 30, 60, 90):
    s.append(f'<line x1="{L2}" x2="{W2 - R2}" y1="{Y2(v):.1f}" y2="{Y2(v):.1f}" stroke="{GRID}"/>')
    s.append(f'<text x="{L2 - 8}" y="{Y2(v) + 4:.1f}" fill="{MUTE}" font-size="11" text-anchor="end">{v}</text>')
for lab, d, g, me in pts:
    if lab == "10-27":  # 10-28 と重なるので点だけ
        continue
    s.append(f'<text x="{X2(d):.1f}" y="{H2 - 12}" fill="{MUTE}" font-size="11" text-anchor="middle">{lab}</text>')
gp = [(d, g) for _, d, g, _ in pts if g is not None]
s.append('<polyline points="' + " ".join(f"{X2(d):.1f},{Y2(g):.1f}" for d, g in gp) + f'" fill="none" stroke="#fde68a" stroke-width="2.4"/>')
s.append('<polyline points="' + " ".join(f"{X2(d):.1f},{Y2(m):.1f}" for _, d, _, m in pts) + f'" fill="none" stroke="{TEAL}" stroke-width="2.4"/>')
for _, d, g, m in pts:
    if g is not None:
        s.append(f'<circle cx="{X2(d):.1f}" cy="{Y2(g):.1f}" r="3.6" fill="#fde68a"/>')
    s.append(f'<circle cx="{X2(d):.1f}" cy="{Y2(m):.1f}" r="3.6" fill="{TEAL}"/>')
for d, v, col, dx, dy, anc in ((11, 41.81, "#fde68a", 7, 18, "start"), (16, 57.08, "#fde68a", -7, -8, "end"),
                               (28, 69.72, "#fde68a", 7, -7, "start"), (33, 50.56, TEAL, 0, -10, "middle")):
    s.append(f'<text x="{X2(d) + dx:.1f}" y="{Y2(v) + dy:.1f}" fill="{col}" font-size="12" font-weight="700" text-anchor="{anc}">{v:.2f}</text>')
# 最終の private（右の欄）
xr = W2 - R2 + 30
s.append(f'<line x1="{W2 - R2 + 12}" x2="{W2 - R2 + 12}" y1="{T2}" y2="{H2 - B2}" stroke="{GRID}"/>')
s.append(f'<text x="{xr + 40}" y="{H2 - 12}" fill="{MUTE}" font-size="11" text-anchor="middle">private（最終）</text>')
for v, lab, col in ((78.33, "金線 78.33", "#fde68a"), (40.83, "自分 40.83", TEAL), (27.50, "銀線 27.50", "#cbd5e1")):
    s.append(f'<line x1="{xr}" x2="{xr + 18}" y1="{Y2(v):.1f}" y2="{Y2(v):.1f}" stroke="{col}" stroke-width="3"/>')
    s.append(f'<text x="{xr + 24}" y="{Y2(v) + 4:.1f}" fill="{col}" font-size="12" font-weight="700">{lab}</text>')
s.append(f'<circle cx="{L2 + 10}" cy="10" r="5" fill="#fde68a"/><text x="{L2 + 20}" y="14" fill="{TXT}" font-size="12">金線（public）</text>')
s.append(f'<circle cx="{L2 + 130}" cy="10" r="5" fill="{TEAL}"/><text x="{L2 + 140}" y="14" fill="{TXT}" font-size="12">自分の public（LB 上の最高）</text>')
s.append("</svg>")
write_svg("gold_line.svg", s)

# ---------- 図 3: private での位置（横棒） ----------
bars = [("private 1 位（Chen）", 91.25, MUTE), ("exp162（late・10 位の notebook）", 89.17, AMBER),
        ("金線（17 位）", 78.33, "#fde68a"), ("exp161（選ばなかった）", 46.25, TEAL),
        ("exp157 v2（採用・93 位）", 40.83, TEAL), ("exp127（final の 2 本目）", 37.92, TEAL),
        ("銀線（177 位）", 27.50, "#cbd5e1"), ("銅線（354 位）", 25.42, "#d6a46a")]
W3, H3 = 900, 300
L3, R3 = 330, 70
bh = H3 / len(bars)
s = svg_open(W3, H3)
for i, (lab, v, col) in enumerate(bars):
    y = i * bh + 6
    w = (W3 - L3 - R3) * v / 100
    op = "0.95" if "exp" in lab else "0.55"
    s.append(f'<text x="{L3 - 12}" y="{y + bh / 2:.1f}" fill="{TXT}" font-size="14" text-anchor="end">{lab}</text>')
    s.append(f'<rect x="{L3}" y="{y:.1f}" width="{w:.1f}" height="{bh - 14:.1f}" rx="6" fill="{col}" opacity="{op}"/>')
    s.append(f'<text x="{L3 + w + 8:.1f}" y="{y + bh / 2:.1f}" fill="{col}" font-size="14" font-weight="800">{v:.2f}</text>')
s.append("</svg>")
write_svg("private_position.svg", s)

print(json.dumps(means, ensure_ascii=False, indent=1))
