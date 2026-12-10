#!/usr/bin/env python3
"""exp157: 焼き込みの出力を検算し、dataset の manifest と metadata を書く（実施前レビュー 🟡1）。

    python3 experiments/exp157/make_manifest.py [~/exp157_merge_tmp/out]

- report.json の 64 層・400 tensor が揃い、g1_exact ≥ 0.998・scale_eq = 1・retention ∈ [0.99, 1.01] を満たすことを assert
- out に layers-N.safetensors 64 本 ＋ report.json ＋ exp157_manifest.json ＋ dataset-metadata.json 以外が無いこと（adapter のファイルが
  入ると LoRA の節の `assert len(_cand) == 1` で cell 13 が落ちる）
- manifest: adapter_sha・fp8 / bf16 の rev・files {名前: 大きさ}・sha1 {名前: sha1}・modified（焼き込んだ 400 tensor の名前）
- report.json を experiments/exp157/runs/merge_v1/ に写す
"""
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "hiranorm/arc2-exp157-q27b-sft126-merged-fp8"


def main(out=os.path.expanduser("~/exp157_merge_tmp/out")):
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["adapter_sha"] == "59b22adf0ecc" and rep["scale"] == 2.0, (rep["adapter_sha"], rep["scale"])
    L = rep["layers"]
    assert sorted(map(int, L)) == list(range(64)), sorted(map(int, L))
    T = {k: v for x in L.values() for k, v in x["tensors"].items()}
    assert len(T) == 400, len(T)
    bad = {k: v for k, v in T.items() if not (v["g1_exact"] >= 0.998 and v["scale_eq"] == 1.0 and 0.99 <= v["retention"] <= 1.01)}
    assert not bad, list(bad.items())[:3]
    names = sorted(os.listdir(out))
    files = [f"layers-{i}.safetensors" for i in range(64)]
    extra = set(names) - set(files) - {"report.json", "exp157_manifest.json", "dataset-metadata.json"}
    assert not extra, extra
    assert all(f in names for f in files)
    sha = {}
    for f in files:
        h = hashlib.sha1()
        with open(os.path.join(out, f), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        sha[f] = h.hexdigest()
    man = {"adapter_sha": rep["adapter_sha"], "scale": rep["scale"], "fp8": rep["fp8"], "bf16": rep["bf16"],
           "files": {f: os.path.getsize(os.path.join(out, f)) for f in files}, "sha1": sha, "modified": sorted(T),
           "summary": {"g1_min": min(v["g1_exact"] for v in T.values()), "retention_min": min(v["retention"] for v in T.values()),
                       "retention_max": max(v["retention"] for v in T.values()), "flip_max": max(v["flip"] for v in T.values()),
                       "bytes": sum(os.path.getsize(os.path.join(out, f)) for f in files)}}
    json.dump(man, open(os.path.join(out, "exp157_manifest.json"), "w"), indent=1)
    json.dump({"title": DATASET.split("/")[1], "id": DATASET, "licenses": [{"name": "apache-2.0"}]},
              open(os.path.join(out, "dataset-metadata.json"), "w"), indent=1)
    dst = os.path.join(HERE, "runs", "merge_v1")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(out, "report.json"), dst)
    shutil.copy(os.path.join(out, "exp157_manifest.json"), dst)
    print(json.dumps(man["summary"]), len(files), "files")


if __name__ == "__main__":
    main(*sys.argv[1:])
