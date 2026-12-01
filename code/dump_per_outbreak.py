"""
Dump per-outbreak scores for every estimator on any frozen suite.

This is the script that produces the per-outbreak inputs used by the paired
contrasts. It re-evaluates the shipped checkpoints; it does not retrain.

    python code/dump_per_outbreak.py --suite benchmark/frozen_suite_700.npz \
        --out results/review_round2_analysis/per_outbreak

    python code/dump_per_outbreak.py --suite benchmark/frozen_suite_v2.npz \
        --out results/review_round3/per_outbreak
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, THIS_DIR)

from eval_v2_suite import (  # noqa: E402
    MODEL_CODES,
    N_SAMPLES,
    eval_track_a,
    eval_track_b,
    per_outbreak_scores,
)

DEFAULT_SUITE = os.path.join(STUDY_DIR, "benchmark", "frozen_suite_700.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=DEFAULT_SUITE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="A1,A2,A3,A4,B1,B2,B3,B4,B5")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wanted = {MODEL_CODES[c.strip()] if c.strip() in MODEL_CODES else c.strip()
              for c in args.models.split(",")}
    os.makedirs(args.out, exist_ok=True)

    d = np.load(args.suite, allow_pickle=True)
    y_obs = d["y_obs"].astype(np.float32)
    T_obs = d["T_obs"].astype(np.float32)
    rt_true = d["Rt_true"].astype(np.float64)
    y_final = d["y_final"].astype(np.float64)
    regimes = d["regime_names"].astype(str)
    yf14_true = y_final[:, -14:]
    limit = args.limit or len(y_obs)

    print(f"{args.suite}: {limit} outbreaks", flush=True)
    runs = {}

    if "A1_Likelihood_Spline" in wanted:
        from track_a_likelihood import fit_outbreak
        t0 = time.perf_counter()
        rt_s = np.empty((limit, N_SAMPLES, 84), dtype=np.float64)
        rng = np.random.default_rng(20261201)
        for i in range(limit):
            _, rt_p, _, _ = fit_outbreak(y_obs[i], rng)
            rt_s[i] = rt_p
            if (i + 1) % 200 == 0:
                print(f"  A1 {i+1}/{limit} ({time.perf_counter()-t0:.0f}s)", flush=True)
        runs["A1_Likelihood_Spline"] = dict(rt_samples=rt_s, yf14=None, ood=None,
                                            seconds=time.perf_counter() - t0)

    if wanted & {"A2_Naive_NPE", "A3_Generic_Robust_NPE", "A4_Structured_Surveillance_NPE"}:
        runs.update(eval_track_a(wanted, y_obs, rt_true, limit))

    if "B1_ChainLadder_Baseline" in wanted:
        from track_b_chainladder import run_b1_chainladder
        t0 = time.perf_counter()
        rt_s, yf_s, _ = run_b1_chainladder(y_obs[:limit], T_obs[:limit], n_samples=N_SAMPLES, seed=20261202)
        runs["B1_ChainLadder_Baseline"] = dict(rt_samples=np.asarray(rt_s, dtype=np.float64),
                                               yf14=yf_s, ood=None,
                                               seconds=time.perf_counter() - t0)

    if "B2_Triangle_Likelihood" in wanted:
        from track_b_likelihood import run_b2_likelihood
        t0 = time.perf_counter()
        rt_s, yf_s, _ = run_b2_likelihood(y_obs[:limit], T_obs[:limit], n_samples=N_SAMPLES, seed=20261203)
        runs["B2_Triangle_Likelihood"] = dict(rt_samples=np.asarray(rt_s, dtype=np.float64),
                                              yf14=yf_s, ood=None,
                                              seconds=time.perf_counter() - t0)

    if wanted & {"B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"}:
        runs.update(eval_track_b(wanted, y_obs, T_obs, rt_true, limit))

    for name, r in runs.items():
        ood_thr = None
        if r["ood"] is not None:
            base = regimes[:limit] == "P0_Base" if "P0_Base" in regimes else regimes[:limit] == "R0_WellSpecified"
            ood_thr = float(np.quantile(r["ood"][base], 0.95))
        sc = per_outbreak_scores(r["rt_samples"], rt_true[:limit], r["yf14"],
                                 yf14_true[:limit], r["ood"], ood_thr)
        payload = dict(regime=regimes[:limit], **sc)
        if "group_names" in d.files:
            payload["group"] = d["group_names"][:limit]
        np.savez_compressed(os.path.join(args.out, name + ".npz"), **payload)
        msg = f"[{name}] wis14={np.mean(sc['wis14']):.4f} cov14={np.mean(sc['cov90_14']):.3f}"
        if "nc_logwis" in sc:
            msg += f" nc_logwis={np.mean(sc['nc_logwis']):.4f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
