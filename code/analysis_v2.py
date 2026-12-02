"""
Paired analysis of the version-2 suite.

Because every reporting regime is applied to the same latent epidemic with the
same random stream, the difference between two regimes for one model is a
within-outbreak contrast, and the difference between two models within a
regime is also within-outbreak. Both get stratified bootstrap intervals.

Writes results/review_round3/v2_analysis.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(STUDY_DIR, "benchmark"))

IN_DIR = os.path.join(STUDY_DIR, "results", "review_round3")
PER_DIR = os.path.join(IN_DIR, "per_outbreak")

BASE = "P0_Base"
DELAY_GRID = ["P1_Step3", "P2_Step6", "P3_Step9"]
FREEZE_GRID = ["P4_Freeze3", "P5_Freeze5", "P6_Freeze7"]
SINGLE_FACTORS = ["P1_Step3", "P5_Freeze5", "P8_Drift", "P9_Ascertain", "P10_Weekday", "P11_Overdisp"]
COMBINED = ["P7_Step6Freeze5", "P12_All"]
OUT_FAMILY = ["S1_PiecewiseRt", "S2_LogLinearRt"]
CRN_REGIMES = {
    "P0_Base", "P1_Step3", "P2_Step6", "P3_Step9",
    "P4_Freeze3", "P5_Freeze5", "P6_Freeze7", "P7_Step6Freeze5",
    "P8_Drift", "P9_Ascertain", "P10_Weekday", "P11_Overdisp", "P12_All",
}
MODELS = [
    "A1_Likelihood_Spline", "A2_Naive_NPE", "A3_Generic_Robust_NPE",
    "A4_Structured_Surveillance_NPE", "B1_ChainLadder_Baseline",
    "B2_Triangle_Likelihood", "B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri",
    "B5_Structured_Surveillance_NPE_Tri",
]

METRICS = ["wis14", "cov90_14", "wis84", "nc_logwis", "nc_cov90"]


def load_models(models=MODELS):
    out = {}
    for m in models:
        p = os.path.join(PER_DIR, m + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        out[m] = {k: d[k] for k in d.files}
    return out


def boot_mean_ci(x: np.ndarray, B: int, rng: np.random.Generator) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_within_regime(a: dict, b: dict, metric: str, B: int, rng: np.random.Generator):
    """Mean of a-b over all outbreaks, using CRN epidemic-cluster bootstrap.

    The 13 reporting regimes share one batch of 100 latent epidemics in identical
    order, so each bootstrap replicate draws ONE shared resample over those 100
    epidemics across all 13 CRN regimes plus independent resamples for S1, S2, G1.
    """
    reg = a["regime"].astype(str)
    d = a[metric] - b[metric]
    regimes = list(dict.fromkeys(reg))
    crn_regs = [r for r in regimes if r in CRN_REGIMES]
    indep_regs = [r for r in regimes if r not in CRN_REGIMES]
    crn_mat = np.stack([d[reg == r] for r in crn_regs], axis=1)  # (100, n_crn)
    indep_vecs = [d[reg == r] for r in indep_regs]
    n_crn_ep = crn_mat.shape[0]
    total_n = len(d)

    c_draws = rng.integers(0, n_crn_ep, size=(B, n_crn_ep))
    boot_sum = crn_mat.sum(axis=1)[c_draws].sum(axis=1)
    for vec in indep_vecs:
        n_v = len(vec)
        i_draws = rng.integers(0, n_v, size=(B, n_v))
        boot_sum = boot_sum + vec[i_draws].sum(axis=1)
    boot = boot_sum / total_n
    return {
        "mean": float(d.mean()),
        "ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }


def crn_group_boot_ci(
    d_full: np.ndarray, reg_full: np.ndarray, grp_mask: np.ndarray, B: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Paired bootstrap CI within a group, clustering across CRN regimes."""
    reg_sub = reg_full[grp_mask]
    d_sub = d_full[grp_mask]
    regs_in_grp = list(dict.fromkeys(reg_sub.astype(str)))
    crn_regs = [r for r in regs_in_grp if r in CRN_REGIMES]
    indep_regs = [r for r in regs_in_grp if r not in CRN_REGIMES]
    total_n = len(d_sub)
    boot_sum = np.zeros(B, dtype=np.float64)
    if crn_regs:
        crn_mat = np.stack([d_sub[reg_sub == r] for r in crn_regs], axis=1)
        n_c = crn_mat.shape[0]
        c_draws = rng.integers(0, n_c, size=(B, n_c))
        boot_sum = boot_sum + crn_mat.sum(axis=1)[c_draws].sum(axis=1)
    for r in indep_regs:
        vec = d_sub[reg_sub == r]
        n_v = len(vec)
        i_draws = rng.integers(0, n_v, size=(B, n_v))
        boot_sum = boot_sum + vec[i_draws].sum(axis=1)
    boot = boot_sum / total_n
    return float(d_sub.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def regime_effect(model: dict, regime: str, base: str, metric: str, B: int, rng):
    reg = model["regime"]
    m1 = reg == regime
    m0 = reg == base
    d = model[metric][m1] - model[metric][m0]
    mean, lo, hi = boot_mean_ci(d, B, rng)
    return {"mean": mean, "ci": [lo, hi], "n": int(m1.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--out", default=os.path.join(IN_DIR, "v2_analysis.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    M = load_models()
    print("loaded:", ", ".join(M))

    res: dict = {
        "boot": args.boot,
        "seed": args.seed,
        "bootstrap_design": (
            "CRN epidemic-cluster bootstrap (shared latent epidemic resample across 13 "
            "reporting regimes; independent within S1, S2, G1)"
        ),
        "models": {},
        "scoreboard": {},
    }

    # Rebuild the regime/group scoreboard from the per-outbreak files so that the
    # scoreboard and the paired analysis can never drift apart.
    for name, d in M.items():
        row = {}
        for reg in dict.fromkeys(d["regime"]):
            m = d["regime"] == reg
            row[reg] = {k: float(np.mean(d[k][m])) for k in METRICS if k in d}
        if "group" in d:
            for grp in dict.fromkeys(d["group"]):
                m = d["group"] == grp
                row["grp_" + grp] = {k: float(np.mean(d[k][m])) for k in METRICS if k in d}
        res["scoreboard"][name] = row
    with open(os.path.join(IN_DIR, "v2_scoreboard.json"), "w", encoding="utf-8") as f:
        json.dump(res["scoreboard"], f, indent=2)

    for name, d in M.items():
        entry = {}
        # 1. Level by regime.
        entry["by_regime"] = {}
        for reg in dict.fromkeys(d["regime"]):
            m = d["regime"] == reg
            entry["by_regime"][reg] = {
                k: float(np.mean(d[k][m])) for k in METRICS if k in d
            }

        # 2. Severity curves: paired difference versus the base regime.
        entry["severity"] = {"delay_step": {}, "freeze": {}}
        for reg in DELAY_GRID:
            entry["severity"]["delay_step"][reg] = {
                k: regime_effect(d, reg, BASE, k, args.boot, rng)
                for k in ("wis14", "cov90_14", "nc_logwis") if k in d
            }
        for reg in FREEZE_GRID:
            entry["severity"]["freeze"][reg] = {
                k: regime_effect(d, reg, BASE, k, args.boot, rng)
                for k in ("wis14", "cov90_14", "nc_logwis") if k in d
            }

        # 3. Single-factor and combined regimes.
        entry["single_factor"] = {
            reg: {k: regime_effect(d, reg, BASE, k, args.boot, rng)
                  for k in ("wis14", "cov90_14", "nc_logwis") if k in d}
            for reg in SINGLE_FACTORS + COMBINED
        }

        # 4. Out-of-family truth families.
        entry["out_of_family"] = {
            reg: {k: float(np.mean(d[k][d["regime"] == reg]))
                  for k in ("wis14", "cov90_14", "wis84")}
            for reg in OUT_FAMILY
        }
        entry["out_of_family"]["base_level"] = {
            k: float(np.mean(d[k][d["regime"] == BASE])) for k in ("wis14", "cov90_14", "wis84")
        }

        res["models"][name] = entry
        print(f"  {name}: base wis14={entry['by_regime'][BASE]['wis14']:.4f} "
              f"cov14={entry['by_regime'][BASE]['cov90_14']:.3f}", flush=True)

    # 5. Model contrasts within the base regime and overall.
    res["contrasts"] = {}
    for a, b in (("B5_Structured_Surveillance_NPE_Tri", "B2_Triangle_Likelihood"),
                 ("B5_Structured_Surveillance_NPE_Tri", "B1_ChainLadder_Baseline"),
                 ("B5_Structured_Surveillance_NPE_Tri", "B3_Naive_NPE_Tri"),
                 ("A4_Structured_Surveillance_NPE", "A2_Naive_NPE"),
                 ("B5_Structured_Surveillance_NPE_Tri", "B4_Generic_Robust_NPE_Tri")):
        if a not in M or b not in M:
            continue
        res["contrasts"][f"{a}_minus_{b}"] = {
            k: paired_within_regime(M[a], M[b], k, args.boot, rng)
            for k in ("wis14", "cov90_14", "nc_logwis") if k in M[a] and k in M[b]
        }
        entry = {}
        groups = M[a].get("group")
        reg_a = M[a]["regime"].astype(str)
        if groups is not None:
            for grp in dict.fromkeys(groups):
                ma = groups == grp
                entry[grp] = {}
                for k in ("wis14", "cov90_14", "nc_logwis"):
                    if k in M[a] and k in M[b]:
                        d_full = M[a][k] - M[b][k]
                        mean, lo, hi = crn_group_boot_ci(d_full, reg_a, ma, args.boot, rng)
                        entry[grp][k] = {"mean": mean, "ci": [lo, hi], "n": int(ma.sum())}
        res.setdefault("contrasts_by_group", {})[f"{a}_minus_{b}"] = entry

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
