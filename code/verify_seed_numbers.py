"""Verify the training-seed numbers quoted in the manuscript.

    python -B code/verify_seed_numbers.py
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
PAPER = os.path.join(STUDY_DIR, "paper")
RES = os.path.join(STUDY_DIR, "results", "review_round4")

checks: list[tuple[str, bool, str]] = []


def chk(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def norm(s):
    return s.replace("$-$", "-").replace("$", "").replace("\\%", "%").replace("{,}", ",")


prose = ""
for f in ("results.tex", "abstract.tex", "discussion.tex", "methods.tex"):
    prose += open(os.path.join(PAPER, "sections", f), encoding="utf-8").read()
prose = norm(prose)
tab13 = norm(open(os.path.join(PAPER, "tables", "table_13_seed_variance.tex"), encoding="utf-8").read())
s23 = norm(open(os.path.join(PAPER, "tables", "table_s23_seed_contrasts.tex"), encoding="utf-8").read())
all_tex = prose + tab13 + s23

d = json.load(open(os.path.join(RES, "seed_variance.json"), encoding="utf-8"))
sv = d["arms"]
ct = d["contrasts"]

chk("seed table exists", len(tab13) > 500 and len(s23) > 400)

for arm in ("B5", "B5_noCL", "B_Shared_eq", "A4", "A_Simple"):
    for suite in ("v1", "v2"):
        e = sv[suite].get(arm)
        if not e:
            continue
        chk(f"{arm} {suite} mean in table", f"{e['wis_mean']:.4f}" in tab13,
            f"{e['wis_mean']:.4f}")
chk("B5 v1 mean in prose", f"{sv['v1']['B5']['wis_mean']:.4f}" in prose)
chk("B5 v2 mean in prose", f"{sv['v2']['B5']['wis_mean']:.4f}" in prose)

key = "v2:B5_minus_B2"
if key in ct:
    v = ct[key]
    chk("B5-B2 contrast in prose", f"{abs(v['mean']):.4f}" in prose, f"{abs(v['mean']):.4f}")
    chk("B5-B2 seed sd in prose", f"{v['seed_sd']:.4f}" in prose, f"{v['seed_sd']:.4f}")
    chk("B5-B2 per-seed values in S23", all(f"{x:+.4f}" in s23 for x in v["per_seed"]))

n_v2_rows = s23.count("&")
chk("S23 has one row per seed", n_v2_rows >= 5 * 4, str(n_v2_rows))

failed = [c for c in checks if not c[1]]
for n, ok, det in checks:
    print(f"[{'OK' if ok else 'FAIL'}] {n} :: {det}")
print(f"\n{len(checks)-len(failed)}/{len(checks)} seed checks passed.")
if failed:
    sys.exit(1)
