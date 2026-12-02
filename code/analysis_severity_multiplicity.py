"""BH correction over the six severity-interaction contrasts (table_10_v2_severity, last column)."""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "results", "review_round3", "per_outbreak")
OUT = os.path.join(ROOT, "results", "review_round3", "severity_multiplicity.json")
REGIMES = ["P1_Step3", "P2_Step6", "P3_Step9", "P4_Freeze3", "P5_Freeze5", "P6_Freeze7"]


def load(m):
    return {k: v for k, v in np.load(os.path.join(P, m + ".npz"), allow_pickle=True).items()}


def bh(p):
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]
        prev = min(prev, p[i] * n / (r + 1))
        q[i] = prev
    return q


def main() -> None:
    b5, b2 = load("B5_Structured_Surveillance_NPE_Tri"), load("B2_Triangle_Likelihood")
    reg = b5["regime"]
    rng = np.random.default_rng(77)
    rows = []
    for r in REGIMES:
        a, b = reg == r, reg == "P0_Base"
        d = (b5["wis14"][a] - b5["wis14"][b]) - (b2["wis14"][a] - b2["wis14"][b])
        n = len(d)
        bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(5000)])
        p = 2 * min(float((bs <= 0).mean()), float((bs >= 0).mean()))
        rows.append({"regime": r, "interaction": float(d.mean()), "p": p})
    q = bh(np.array([x["p"] for x in rows]))
    for x, qq in zip(rows, q):
        x["q"] = float(qq)
    out = {"family": "six severity interactions (three delay-step, three freeze levels)",
           "n_boot": 5000, "seed": 77, "rows": rows}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
