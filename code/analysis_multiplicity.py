"""
Multiplicity control for the exploratory model contrasts.

The manuscript declares two post-hoc headline endpoints; every other contrast is
secondary. This script builds the full family of pairwise model contrasts on
recent-14-day $R_t$ WIS (all pairs among the nine headline estimators), gives
each a paired bootstrap two-sided p-value, and applies Benjamini-Hochberg to the
family. The same resamples are reused across pairs (common random numbers).

    python code/analysis_multiplicity.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
OUT = os.path.join(STUDY_DIR, "results", "review_round4")
NBOOT = 5000
SEED = 20270101

SUITES = {
    "v1": {
        "dir": os.path.join(STUDY_DIR, "results", "review_round2_analysis", "per_outbreak"),
        "names": {
            "A1": "A1_Likelihood_Spline", "A2": "A2_Naive_NPE", "A3": "A3_Generic_Robust_NPE",
            "A4": "A4_Calibrated", "B1": "B1_ChainLadder_Baseline", "B2": "B2_Triangle_Likelihood",
            "B3": "B3_Naive_NPE_Tri", "B4": "B4_Generic_Robust_NPE_Tri", "B5": "B5_Calibrated",
        },
    },
    "v2": {
        "dir": os.path.join(STUDY_DIR, "results", "review_round3", "per_outbreak"),
        "names": {
            "A1": "A1_Likelihood_Spline", "A2": "A2_Naive_NPE", "A3": "A3_Generic_Robust_NPE",
            "A4": "A4_Structured_Surveillance_NPE", "B1": "B1_ChainLadder_Baseline",
            "B2": "B2_Triangle_Likelihood", "B3": "B3_Naive_NPE_Tri",
            "B4": "B4_Generic_Robust_NPE_Tri", "B5": "B5_Structured_Surveillance_NPE_Tri",
        },
    },
}
ABBR = ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "B5"]


def load(d, name):
    return {k: v for k, v in np.load(os.path.join(d, name + ".npz"), allow_pickle=True).items()}


def build_resamples(regimes, boot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    blocks = []
    for r in dict.fromkeys(regimes):
        ix = np.where(regimes == r)[0]
        blocks.append((ix, rng.integers(0, len(ix), size=(boot, len(ix)))))
    return blocks


def boot_means(diff, blocks):
    out = np.zeros(len(blocks[0][1]))
    total = 0
    for ix, draws in blocks:
        out += diff[ix][draws].sum(axis=1)
        total += len(ix)
    return out / total


def bh(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, pvals[i] * n / (rank + 1))
        q[i] = prev
    return q


def run(suite: str):
    cfg = SUITES[suite]
    data = {a: load(cfg["dir"], cfg["names"][a]) for a in ABBR}
    regimes = data["A1"]["regime"]
    blocks = build_resamples(regimes)
    rows = []
    for a, b in itertools.combinations(ABBR, 2):
        diff = data[a]["wis14"] - data[b]["wis14"]
        means = boot_means(diff, blocks)
        p = 2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0))
        rows.append({
            "a": a, "b": b, "mean": float(diff.mean()),
            "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "p": float(min(p, 1.0)),
        })
    q = bh(np.array([r["p"] for r in rows]))
    for r, qq in zip(rows, q):
        r["q"] = float(qq)
    rows.sort(key=lambda r: r["p"])
    return {"suite": suite, "family_size": len(rows), "n_boot": NBOOT, "contrasts": rows}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    result = {s: run(s) for s in SUITES}
    with open(os.path.join(OUT, "multiplicity.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for s, r in result.items():
        sig = [x for x in r["contrasts"] if x["q"] < 0.05]
        print(f"{s}: {len(sig)}/{r['family_size']} pairwise contrasts survive BH at q<0.05")
        for x in r["contrasts"][:4]:
            print(f"   {x['a']}-{x['b']}: {x['mean']:+.4f} p={x['p']:.1e} q={x['q']:.1e}")


if __name__ == "__main__":
    main()
