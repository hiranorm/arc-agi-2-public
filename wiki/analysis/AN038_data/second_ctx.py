import gzip, json, os, re, sys
ROOT, rd, outp = sys.argv[1:4]
A = json.load(open(sys.argv[4]))[sys.argv[5]]
out = []
for k, r in A.items():
    if r["a1_correct"]:
        continue
    t, j = k.split("#"); j = int(j)
    raw = json.load(gzip.open(os.path.join(ROOT, rd, "raw", f"{t}.json.gz")))
    a = [x for x in raw[0]["attempts"] if x["j"] == j][0]
    s = a["reasoning"] or ""
    ms = [m.start() for m in re.finditer(r"(?i)second answer", s)]
    alt = len(re.findall(r"(?i)alternative|interpretation", s))
    out.append(f"##### {k} len={len(s)} second_mentions={len(ms)} alt_words={alt} cut={r['think_cut']} pred2_given={r.get('pred2_given')} pred2_ok={r.get('pred2_correct')} wrong_cells={r.get('wrong_cells')} shape_ok={r.get('pred_shape_ok')}")
    if ms:
        p = ms[-1]
        out.append("  [last 'second answer' ctx @%.2f] " % (p / len(s)) + s[max(0, p - 900):p + 500].replace("\n", " / "))
    out.append("  [CONTENT tail] " + (a.get("content") or "")[-300:].replace("\n", " / "))
open(outp, "w").write("\n".join(out))
