"""Count: keys where attempt_1 is wrong but the correct grid appears inside the reasoning.
usage: python3 -I scan.py ROOT OUTJSON
"""
import gzip
import json
import os
import re
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2]
SOL = json.load(open(os.path.join(ROOT, "data/inputs/arc-agi_evaluation_solutions.json")))
CH = json.load(open(os.path.join(ROOT, "data/inputs/arc-agi_evaluation_challenges.json")))
KEYS44 = json.load(open(os.path.join(ROOT, "experiments/exp007/task_sets/rest88hit_v1.json")))["hit_keys"]


def is_grid(g):
    return (isinstance(g, list) and g and all(isinstance(r, list) and r for r in g)
            and all(type(c) is int and 0 <= c <= 9 for r in g for c in r)
            and all(len(r) == len(g[0]) for r in g))


# ---------- A. JSON-like [[...]] ----------
def json_grids(s):
    out = []
    for m in re.finditer(r"\[\s*\[", s):
        i = m.start()
        depth = 0
        end = -1
        for p in range(i, min(len(s), i + 20000)):
            ch = s[p]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = p
                    break
        if end < 0:
            continue
        txt = s[i:end + 1]
        try:
            g = json.loads(txt)
        except Exception:
            try:
                g = json.loads(re.sub(r",\s*\]", "]", txt))
            except Exception:
                continue
        if is_grid(g):
            out.append((i, end + 1, g, "json"))
    return out


# ---------- B. row lines ----------
PREFIX = re.compile(r"^[ \t>*`'\"|\-•]*(?:[A-Za-z][A-Za-z ]{0,15}?\s*\d*\s*(?:\([^)]{0,30}\))?\s*[:=]\s*|\d+\s*[:.)]\s+(?=[\[\d]))?", re.I)
BODY_SEP = re.compile(r"^\[?\s*(\d(?:\s*[, ]\s*\d)*)\s*\]?\s*,?$")
BODY_NOSEP = re.compile(r"^\[?(\d+)\]?,?$")
TRAIL = re.compile(r"\s*(?:\(.*\)|#.*|←.*|<-.*|//.*|`+|\*+|\"|'|;)\s*$")


def parse_body(b):
    b = b.strip().strip("`*'\"|").strip()
    b = TRAIL.sub("", b).strip().strip("`*'\"|").strip()
    if not b:
        return None
    m = BODY_SEP.match(b)
    if m and re.search(r"[ ,]", m.group(1)):
        toks = re.split(r"\s*[, ]\s*", m.group(1).strip())
        if all(len(t) == 1 for t in toks):
            return [int(t) for t in toks]
        return None
    m = BODY_NOSEP.match(b)
    if m:
        return [int(c) for c in m.group(1)]
    return None


def line_rows(line):
    """returns list of row variants for a line ([] if not a row line)."""
    s = PREFIX.sub("", line, count=1)
    variants = []
    parts = re.split(r"\s*(?:→|->|=>|⇒|becomes|-->)\s*", s)
    for p in ([parts[0], parts[-1]] if len(parts) > 1 else parts):
        r = parse_body(p)
        if r is not None and r not in variants:
            variants.append(r)
    return variants


def row_lines(s):
    """(pos_start, pos_end, variants) for each row-like line."""
    out = []
    pos = 0
    for line in s.split("\n"):
        v = line_rows(line)
        if v:
            out.append((pos, pos + len(line), v))
        pos += len(line) + 1
    return out


def row_blocks(s, rl=None):
    """maximal runs of consecutive row-lines (adjacent lines, blank lines allowed between) per variant index."""
    rl = rl if rl is not None else row_lines(s)
    out = []
    runs = []
    cur = []
    for item in rl:
        if cur:
            gap = s[cur[-1][1]:item[0]]
            if gap.strip() == "" and gap.count("\n") <= 2:
                cur.append(item)
                continue
            runs.append(cur)
        cur = [item]
    if cur:
        runs.append(cur)
    for run in runs:
        for vi in (0, -1):
            g = [it[2][vi] if len(it[2]) > (vi if vi >= 0 else 0) else it[2][0] for it in run]
            # split the run into same-width sub-blocks
            st = 0
            for i in range(1, len(g) + 1):
                if i == len(g) or len(g[i]) != len(g[st]):
                    blk = g[st:i]
                    if is_grid(blk):
                        out.append((run[st][0], run[i - 1][1], blk, "rows"))
                    st = i
    # dedupe
    seen = set()
    res = []
    for a, b, g, h in out:
        key = (a, b, json.dumps(g))
        if key not in seen:
            seen.add(key)
            res.append((a, b, g, h))
    return res


def candidates(s):
    if not s:
        return []
    c = json_grids(s) + row_blocks(s)
    c.sort(key=lambda x: (x[1], x[0]))
    return c


def loose_find(s, sol, rl=None):
    """correct rows appear in order (each row as a row-line; rows may be interleaved with text, within 4000 chars between). return end pos or None."""
    rl = rl if rl is not None else row_lines(s)
    H = len(sol)
    last_end = None
    # greedy: try each start where row0 matches
    for i, it in enumerate(rl):
        if sol[0] not in it[2]:
            continue
        k = 1
        prev = it
        ok = True
        for jt in rl[i + 1:]:
            if k == H:
                break
            if jt[0] - prev[1] > 4000:
                ok = False
                break
            if sol[k] in jt[2]:
                k += 1
                prev = jt
            elif any(len(v) == len(sol[0]) for v in jt[2]):
                # a different same-width row breaks the contiguous sequence (unless it restarts)
                ok = False
                break
        if ok and k == H:
            last_end = prev[1]
    return last_end


def grid_hit_positions(cands, sol):
    return [c for c in cands if c[2] == sol]


def analyze(reasoning_list, content, sol, pred, test_input, train_grids):
    rs = [r for r in reasoning_list if r]
    rec = {"n_reason": len(rs), "reason_chars": sum(len(r) for r in rs)}
    allc = []
    hits = []
    loose = False
    for r in rs:
        rl = row_lines(r)
        c = json_grids(r) + row_blocks(r, rl)
        c.sort(key=lambda x: (x[1], x[0]))
        allc.append((r, c))
        hits += [(r, h) for h in c if h[2] == sol]
        if loose_find(r, sol, rl) is not None:
            loose = True
    last_r, last_c = allc[-1] if allc else ("", [])
    rec["n_cands"] = sum(len(c) for _, c in allc)
    rec["n_cands_last"] = len(last_c)
    same_shape = [x for x in last_c if len(x[2]) == len(sol) and len(x[2][0]) == len(sol[0])]
    rec["n_same_shape_last"] = len(same_shape)
    rec["hit_strict"] = bool(hits)
    rec["hit_loose"] = loose or bool(hits)
    rec["sol_eq_test_input"] = sol == test_input
    rec["sol_eq_train_grid"] = any(sol == g for g in train_grids)
    if last_c:
        rec["last_cand_correct"] = last_c[-1][2] == sol
        rec["last_same_shape_correct"] = bool(same_shape) and same_shape[-1][2] == sol
        rec["last_cand_eq_pred"] = pred is not None and last_c[-1][2] == pred
    else:
        rec["last_cand_correct"] = rec["last_same_shape_correct"] = rec["last_cand_eq_pred"] = None
    if hits:
        r, h = hits[-1]
        rec["last_hit_pos_frac"] = round(h[1] / max(1, len(r)), 3)
        rec["last_hit_in_final_reasoning"] = r is last_r
        # distinct same-shape grids after the last hit
        after = [x for x in last_c if x[0] > h[1]] if r is last_r else []
        rec["n_cands_after_last_hit"] = len(after)
        rec["distinct_after"] = len({json.dumps(x[2]) for x in after})
        rec["ctx_before"] = r[max(0, h[0] - 900):h[0]]
        rec["ctx_after"] = r[h[1]:h[1] + 700]
        rec["first_hit_pos_frac"] = round(hits[0][1][0] / max(1, len(hits[0][0])), 3)
        rec["n_hits"] = len(hits)
        rec["hit_kinds"] = sorted({h[3] for _, h in hits})
    # row-level: for rows where pred != sol, does the correct row appear anywhere in reasoning (as a row token)?
    toks = set()
    for r in rs:
        for m in re.finditer(r"\[\s*(\d(?:\s*,\s*\d)*)\s*\]", r):
            toks.add(tuple(int(x) for x in re.split(r"\s*,\s*", m.group(1).strip())))
        for it in row_lines(r):
            for v in it[2]:
                toks.add(tuple(v))
    rec["pred_shape_ok"] = pred is not None and len(pred) == len(sol) and len(pred[0]) == len(sol[0])
    if rec["pred_shape_ok"]:
        W = [i for i in range(len(sol)) if pred[i] != sol[i]]
        rec["wrong_rows"] = len(W)
        rec["wrong_cells"] = sum(a != b for i in W for a, b in zip(pred[i], sol[i]))
        rec["wrong_rows_present"] = sum(tuple(sol[i]) in toks for i in W)
        same_in = len(test_input) == len(sol) and len(test_input[0]) == len(sol[0])
        rec["wrong_rows_present_nontrivial"] = sum(tuple(sol[i]) in toks and not (same_in and test_input[i] == sol[i]) and
                                                   not any(list(sol[i]) == row for row in test_input) for i in W)
        rec["wrong_rows_sol_eq_input_row"] = sum(any(list(sol[i]) == row for row in test_input) for i in W)
    def acc(g):
        return sum(a == b for x, y in zip(g, sol) for a, b in zip(x, y)) / (len(sol) * len(sol[0]))
    full = [x[2] for _, c in allc for x in c if len(x[2]) == len(sol) and len(x[2][0]) == len(sol[0])]
    rec["pred_in_reasoning"] = pred is not None and any(g == pred for g in full)
    alts = {json.dumps(g) for g in full if g != pred}
    rec["n_alt_full"] = len(alts)
    rec["best_alt_acc"] = round(max([acc(json.loads(g)) for g in alts], default=0), 3)
    rec["pred_acc"] = round(acc(pred), 3) if rec["pred_shape_ok"] else None
    rec["alt_better_than_pred"] = sum(acc(json.loads(g)) > (rec["pred_acc"] or 0) for g in alts)
    flat = "".join(str(c) for row in sol for c in row)
    rec["flat_sol_in_digits"] = any(flat in re.sub(r"[^0-9]", "", r) for r in rs) if len(flat) >= 8 else None
    # labelled rows: "Row 13: [...]", "r13 = ...", "13 [...]" -> index-aware presence of the correct version of pred-wrong rows
    lab = {}
    LRE = re.compile(r"^[ \t>*`|\-•]*(?:row|r|line)?\s*(\d{1,2})\s*(?:\([^)]{0,20}\))?\s*[:=]?\s*(\[[\d,\s]+\]|[\d][\d ,]*)\s*(?:\S.*)?$", re.I)
    for r in rs:
        for line in r.split("\n"):
            m = LRE.match(line)
            if not m:
                continue
            body = parse_body(m.group(2))
            if body:
                lab.setdefault(int(m.group(1)), set()).add(tuple(body))
    if rec.get("pred_shape_ok"):
        W = [i for i in range(len(sol)) if pred[i] != sol[i]]
        rec["wrong_rows_labelled0"] = sum(tuple(sol[i]) in lab.get(i, ()) for i in W)
        rec["wrong_rows_labelled1"] = sum(tuple(sol[i]) in lab.get(i + 1, ()) for i in W)
        rec["all_wrong_rows_labelled"] = bool(W) and max(rec["wrong_rows_labelled0"], rec["wrong_rows_labelled1"]) == len(W)
    rec["content_has_sol"] = any(x[2] == sol for x in candidates(content or ""))
    return rec


def train_grids_of(t):
    gs = []
    for p in CH[t]["train"]:
        gs += [p["input"], p["output"]]
    return gs


def parse_pred(content):
    sys.path.insert(0, os.path.join(ROOT, "experiments/exp019"))
    return None


def colab_run(rd, keys):
    res = {}
    for k in keys:
        t, j = k.rsplit("#", 1)
        j = int(j)
        tf = os.path.join(ROOT, rd, "tasks", f"{t}.json")
        rf = os.path.join(ROOT, rd, "raw", f"{t}.json.gz")
        if not (os.path.exists(tf) and os.path.exists(rf)):
            continue
        d = json.load(open(tf))
        s0 = sorted(d["samples"], key=lambda s: s["k"])[0]
        a = next((x for x in s0.get("attempts") or [] if x.get("j") == j), None)
        raw = json.load(gzip.open(rf))
        r0 = next(x for x in raw if x["k"] == s0["k"])
        ra = next((x for x in r0["attempts"] if x.get("j") == j), None)
        if a is None or ra is None:
            continue
        rlist = [e.get("reasoning") for e in ra.get("earlier", [])] + [ra.get("reasoning")]
        sol = SOL[t][j]
        rec = analyze(rlist, ra.get("content"), sol, a.get("pred"), CH[t]["test"][j]["input"], train_grids_of(t))
        rec.update(key=k, a1_correct=bool(a.get("correct")), first_try_correct=bool(a.get("first_correct")),
                   pred2_correct=bool(a.get("correct2")), pred2_given=a.get("pred2") is not None,
                   think_cut=(a.get("try_reasoning") or [0])[-1] >= 0.99 * 61440, finish=a.get("finish"),
                   pred_parsed=a.get("pred") is not None, sol_shape=[len(sol), len(sol[0])])
        res[k] = rec
    return res


def commit_run(rd):
    L = json.load(open(os.path.join(ROOT, rd, "direct_l4_log.json")))
    tries = {r["key"]: r for r in L["tries"]["rows"]}
    res = {}
    for fn in sorted(os.listdir(os.path.join(ROOT, rd, "raw"))):
        m = re.match(r"(\w+)_(\d+)_(\d+)\.json\.gz$", fn)
        if not m:
            continue
        t, j, kk = m.group(1), int(m.group(2)), int(m.group(3))
        key = f"{t}#{j}"
        raw = json.load(gzip.open(os.path.join(ROOT, rd, "raw", fn)))
        row = (L.get("rows") or {}).get(key)
        tc = None
        if row:
            tc = bool(row[0]["test_correct"][0]) if row[0].get("test_correct") else None
        tr = tries.get(key, {})
        sol = SOL[t][j]
        rlist = [e.get("reasoning") for e in raw.get("earlier", [])] + [raw.get("reasoning")]
        # pred: parse content with official order (boxed -> backscan) approximated by last candidate in content
        cc = candidates(raw.get("content") or "")
        pred = cc[-1][2] if cc else None
        rec = analyze(rlist, raw.get("content"), sol, pred, CH[t]["test"][j]["input"], train_grids_of(t))
        rec.update(key=key, a1_correct=tc, first_try_correct=tr.get("correct"), think_cut=(tr.get("reasoning_tokens") or 0) >= 0.99 * 61440,
                   finish=tr.get("finish"), pred_parsed=tr.get("parsed"), sol_shape=[len(sol), len(sol[0])],
                   content_pred_correct=pred == sol if pred is not None else None)
        res[key] = rec
    return res


RUNS = {
    "exp055_a2": ("colab", "experiments/exp055/runs/colab/rest88hit_q27b_direct_xhigh_t61k_lbl_a2_v1"),
    "exp044_ctl": ("colab", "experiments/exp044/runs/colab/rest88hit_q27b_direct_xhigh_t61k_lbl_v1"),
    "exp044_obj": ("colab", "experiments/exp044/runs/colab/rest88hit_q27b_direct_xhigh_t61k_lbl_obj_v1"),
    "exp127_commit": ("commit", "experiments/exp127/runs/commit_v1"),
    "exp155_commit": ("commit", "experiments/exp155/runs/commit_v1"),
    "exp140_commit": ("commit", "experiments/exp140/runs/commit_v1"),
}

ALL = {}
for name, (kind, rd) in RUNS.items():
    ALL[name] = colab_run(rd, KEYS44) if kind == "colab" else commit_run(rd)
json.dump(ALL, open(OUT, "w"), ensure_ascii=False, indent=1)

for name, R in ALL.items():
    n = len(R)
    a1 = sum(bool(r["a1_correct"]) for r in R.values())
    miss = [r for r in R.values() if not r["a1_correct"]]
    hs = [r for r in miss if r["hit_strict"]]
    hl = [r for r in miss if r["hit_loose"]]
    hs_notlast = [r for r in hs if not r["last_cand_correct"]]
    hit_any = sum(r["hit_strict"] for r in R.values())
    print(f"{name}: n={n} a1={a1} miss={len(miss)} | miss&hit_strict={len(hs)} (last cand not correct {len(hs_notlast)}) | miss&hit_loose={len(hl)} | hit_strict_all={hit_any}")
    for r in hs + [x for x in hl if x not in hs]:
        print("   ", r["key"], "strict" if r["hit_strict"] else "loose", "lastc_ok", r["last_cand_correct"], "pos", r.get("last_hit_pos_frac"),
              "after", r.get("distinct_after"), "cut", r["think_cut"], "sol=test_in", r["sol_eq_test_input"], "sol=train", r["sol_eq_train_grid"],
              "pred2", r.get("pred2_given"), r.get("pred2_correct"), "shape", r["sol_shape"])
