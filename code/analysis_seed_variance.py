"""
Training-seed variability of the headline contrasts.

Reads the per-seed per-outbreak scores written by `code/eval_seed_sweep.py` and
the fixed-baseline per-outbreak scores under `results/review_round3` (v2) and
`results/review_round2_analysis` (v1), then reports

  * per-arm mean, seed SD and range of the recent-14-day WIS and 90% coverage;
  * per-seed paired contrasts against the fixed baselines (B2, the shipped B5,
    and the shipped A4), summarised across seeds;
  * the sign-stability of each contrast across the five training seeds.

    python code/analysis_seed_variance.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
R3 = os.path.join(STUDY_DIR, "results", "review_round3", "per_outbreak")
R2 = os.path.join(STUDY_DIR, "results", "review_round2_analysis", "per_outbreak")
SEED_DIR = os.path.join(STUDY_DIR, "results", "review_round4", "per_outbreak_seed")
OUT = os.path.join(STUDY_DIR, "results", "review_round4")

ARMS = ["B5", "B5_noCL", "B_Shared_eq", "A4", "A_Simple"]
SEEDS = [1, 2, 3, 4, 5]
SUITES = ["v1", "v2"]
BASELINES = {
    "v1": {
        "B2": os.path.join(R2, "B2_Triangle_Likelihood.npz"),
        "B5": os.path.join(R2, "B5_Uncalibrated.npz"),
        "A4": os.path.join(R2, "A4_Uncalibrated.npz"),
    },
    "v2": {
        "B2": os.path.join(R3, "B2_Triangle_Likelihood.npz"),
        "B5": os.path.join(R3, "B5_Structured_Surveillance_NPE_Tri.npz"),
        "A4": os.path.join(R3, "A4_Structured_Surveillance_NPE.npz"),
    },
}


def load(path):
    return {k: v for k, v in np.load(path, allow_pickle=True).items()}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    result: dict = {"arms": {}, "contrasts": {}}

    base = {s: {k: load(p) for k, p in BASELINES[s].items()} for s in SUITES}

    for suite in SUITES:
        result["arms"][suite] = {}
        for arm in ARMS:
            rows = []
            for seed in SEEDS:
                p = os.path.join(SEED_DIR, f"{arm}_s{seed}_{suite}.npz")
                if not os.path.exists(p):
                    continue
                d = load(p)
                rows.append({"seed": seed, "wis14": float(np.mean(d["wis14"])),
                             "cov90_14": float(np.mean(d["cov90_14"])),
                             "nc_logwis": float(np.mean(d["nc_logwis"])) if "nc_logwis" in d else None})
            if not rows:
                continue
            wis = np.array([r["wis14"] for r in rows])
            cov = np.array([r["cov90_14"] for r in rows])
            result["arms"][suite][arm] = {
                "n_seeds": len(rows),
                "wis_mean": float(wis.mean()), "wis_seed_sd": float(wis.std(ddof=1)),
                "wis_min": float(wis.min()), "wis_max": float(wis.max()),
                "cov_mean": float(cov.mean()), "cov_seed_sd": float(cov.std(ddof=1)),
                "per_seed": rows,
            }

        # Per-seed paired contrasts against the fixed baselines.
        for arm in ARMS:
            for bname in ("B2",):
                key = f"{arm}_minus_{bname}"
                per_seed = []
                for seed in SEEDS:
                    p = os.path.join(SEED_DIR, f"{arm}_s{seed}_{suite}.npz")
                    if not os.path.exists(p):
                        continue
                    d = load(p)
                    b = base[suite][bname]
                    if len(d["wis14"]) != len(b["wis14"]):
                        continue
                    per_seed.append(float(np.mean(d["wis14"] - b["wis14"])))
                if not per_seed:
                    continue
                arr = np.array(per_seed)
                result["contrasts"][f"{suite}:{key}"] = {
                    "n_seeds": len(arr),
                    "mean": float(arr.mean()), "seed_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "min": float(arr.min()), "max": float(arr.max()),
                    "sign_stable": bool(np.all(arr > 0) or np.all(arr < 0)),
                    "per_seed": into_list(arr),
                }

    # Arm-versus-arm contrasts: same data, same seeds, paired by outbreak.
        for a_name, b_name in (("B5", "B_Shared_eq"), ("B5", "B5_noCL"), ("A_Simple", "A4")):
            per_seed = []
            for seed in SEEDS:
                pa = os.path.join(SEED_DIR, f"{a_name}_s{seed}_{suite}.npz")
                pb = os.path.join(SEED_DIR, f"{b_name}_s{seed}_{suite}.npz")
                if not (os.path.exists(pa) and os.path.exists(pb)):
                    continue
                da, db = load(pa), load(pb)
                per_seed.append(float(np.mean(da["wis14"] - db["wis14"])))
            if not per_seed:
                continue
            arr = np.array(per_seed)
            result["contrasts"][f"{suite}:pair_{a_name}_minus_{b_name}"] = {
                "n_seeds": len(arr),
                "mean": float(arr.mean()),
                "seed_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()), "max": float(arr.max()),
                "sign_stable": bool(np.all(arr > 0) or np.all(arr < 0)),
                "per_seed": into_list(arr),
            }

    with open(os.path.join(OUT, "seed_variance.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({s: {a: {k: round(v, 4) for k, v in x.items() if isinstance(v, float)}
                          for a, x in result["arms"][s].items()} for s in SUITES}, indent=2))
    print("\ncontrasts:")
    for k, v in result["contrasts"].items():
        print(f"  {k:28s} mean={v['mean']:+.4f} seed_sd={v['seed_sd']:.4f} "
              f"range=[{v['min']:+.4f},{v['max']:+.4f}] stable={v['sign_stable']}")


def into_list(a):
    return [float(x) for x in a]


if __name__ == "__main__":
    main()
