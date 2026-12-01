"""
Evaluate the nine headline estimators on the version-2 suite.

The v2 suite (`benchmark/frozen_suite_v2.npz`) shares one latent epidemic
across its reporting regimes and adds severity grids and out-of-family truth
families. No model is retrained: every model is the checkpoint shipped with
the release, so the comparison isolates the evaluation design.

Writes per-outbreak scores for paired analysis and a regime-level scoreboard:

    results/review_round3/per_outbreak/<model>.npz
    results/review_round3/v2_scoreboard.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, STUDY_DIR)
sys.path.insert(0, os.path.join(STUDY_DIR, "benchmark"))
sys.path.insert(0, os.path.join(STUDY_DIR, "baselines"))
sys.path.insert(0, os.path.join(STUDY_DIR, "sbi"))

from metrics import compute_wis_11, empirical_coverage  # noqa: E402
from simulator import theta_to_Rt  # noqa: E402

SUITE = os.path.join(STUDY_DIR, "benchmark", "frozen_suite_v2.npz")
OUT_DIR = os.path.join(STUDY_DIR, "results", "review_round3")
PER_DIR = os.path.join(OUT_DIR, "per_outbreak")
N_SAMPLES = 300

MODEL_CODES = {
    "A1": "A1_Likelihood_Spline",
    "A2": "A2_Naive_NPE",
    "A3": "A3_Generic_Robust_NPE",
    "A4": "A4_Structured_Surveillance_NPE",
    "B1": "B1_ChainLadder_Baseline",
    "B2": "B2_Triangle_Likelihood",
    "B3": "B3_Naive_NPE_Tri",
    "B4": "B4_Generic_Robust_NPE_Tri",
    "B5": "B5_Structured_Surveillance_NPE_Tri",
}


def per_outbreak_scores(rt_samples, rt_true, yf14_samples=None, yf14_true=None,
                        ood=None, ood_thr=None) -> dict:
    """The same quantities `metrics._score_subset` averages, kept per outbreak."""
    rt_sw = np.swapaxes(rt_samples, 1, 2)  # (N, 84, S)
    med = np.median(rt_samples, axis=1)
    err = med - rt_true

    out = {
        "wis84": np.mean(compute_wis_11(rt_sw, rt_true), axis=1),
        "wis14": np.mean(compute_wis_11(rt_sw[:, -14:], rt_true[:, -14:]), axis=1),
        "cov90_84": np.mean(empirical_coverage(rt_sw, rt_true, 0.90), axis=1),
        "cov90_14": np.mean(empirical_coverage(rt_sw[:, -14:], rt_true[:, -14:], 0.90), axis=1),
        "cov50_14": np.mean(empirical_coverage(rt_sw[:, -14:], rt_true[:, -14:], 0.50), axis=1),
        "rt_err14": np.mean(np.abs(err[:, -14:]), axis=1),
        "p_gt1": np.mean(np.mean(rt_samples[:, :, -7:], axis=2) > 1.0, axis=1),
        "event_gt1": (np.mean(rt_true[:, -7:], axis=1) > 1.0).astype(np.float64),
    }
    out["brier_i"] = (out["p_gt1"] - out["event_gt1"]) ** 2

    if yf14_samples is not None and yf14_true is not None:
        yf_sw = np.swapaxes(yf14_samples, 1, 2)
        out["nc_cov90"] = np.mean(empirical_coverage(yf_sw, yf14_true, 0.90), axis=1)
        out["nc_logwis"] = np.mean(
            compute_wis_11(np.log1p(np.maximum(yf_sw, 0.0)),
                           np.log1p(np.maximum(yf14_true, 0.0))), axis=1)
    if ood is not None:
        out["ood_score"] = ood
    if ood_thr is not None:
        out["ood_thr"] = np.float64(ood_thr)
    return {k: np.asarray(v) for k, v in out.items()}


def _batched(fn, y, tri, n_samples, batch=100):
    rts, ths, yfs, oods = [], [], [], []
    for i in range(0, len(y), batch):
        sl = slice(i, min(i + batch, len(y)))
        # sample_joint returns (theta, completion-ratio draws, y_final14 draws, OOD).
        th_b, _, yf_b, ood_b = fn(y[sl], tri[sl], n_samples)
        ths.append(th_b)
        rts.append(theta_to_Rt(th_b))
        yfs.append(yf_b)
        oods.append(ood_b)
    return (np.concatenate(ths), np.concatenate(rts),
            np.concatenate(yfs), np.concatenate(oods))


def eval_track_a(models, y_obs, y_true, limit):
    import torch
    from track_a_models import A2NaiveNPE, A3GenericRobustNPE, A4StructuredSurveillanceNPE

    ck_dir = os.path.join(STUDY_DIR, "sbi", "checkpoints_a")
    results = {}
    for name, dim, cls, is_a4, seed in (
        ("A2_Naive_NPE", 48, A2NaiveNPE, False, 20270101),
        ("A3_Generic_Robust_NPE", 32, A3GenericRobustNPE, False, 20270102),
        ("A4_Structured_Surveillance_NPE", 64, A4StructuredSurveillanceNPE, True, 20270103),
    ):
        if name not in models:
            continue
        t0 = time.perf_counter()
        ck = torch.load(os.path.join(ck_dir, name + ".pt"), map_location="cpu", weights_only=False)
        if cls is A4StructuredSurveillanceNPE:
            model = cls(ck["theta_low"], ck["theta_high"], log_rt_min=np.log(0.35),
                        log_rt_max=np.log(3.0), summary_dim=dim)
        else:
            model = cls(ck["theta_low"], ck["theta_high"], summary_dim=dim)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        torch.manual_seed(seed)
        rts, oods = [], []
        with torch.no_grad():
            yt = torch.from_numpy(y_obs[:limit].astype(np.float32))
            for i in range(0, len(yt), 100):
                yb = yt[i:i + 100]
                if is_a4:
                    _, rt_b, ood_b = model.sample_posterior_with_ood(yb, theta_to_Rt, num_samples=N_SAMPLES)
                    rts.append(rt_b)
                    oods.append(ood_b)
                else:
                    th = model.sample_posterior(yb, num_samples=N_SAMPLES).cpu().numpy()
                    rts.append(theta_to_Rt(th).astype(np.float32))
        rt_samples = np.asarray(np.concatenate(rts, axis=0), dtype=np.float64)
        ood = np.concatenate(oods, axis=0) if is_a4 else None
        results[name] = dict(rt_samples=rt_samples, yf14=None, ood=ood,
                             seconds=time.perf_counter() - t0)
        print(f"  {name}: {len(rt_samples)} outbreaks in {results[name]['seconds']:.1f}s", flush=True)
    return results


def eval_track_b(models, y_obs, T_obs, y_true, limit):
    import torch
    from track_b_models import JointTriangleNPE, StructuredSurveillanceJointNPE, WardRNPEJoint
    from simulator import extract_triangle_features

    ck_dir = os.path.join(STUDY_DIR, "sbi", "checkpoints_b")
    tri = extract_triangle_features(y_obs[:limit], T_obs[:limit])
    results = {}

    if "B3_Naive_NPE_Tri" in models or "B4_Generic_Robust_NPE_Tri" in models:
        b3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
        b3.load_state_dict(torch.load(os.path.join(ck_dir, "B3_Naive_NPE_Tri.pt"), weights_only=True))
        b3.eval()
        b4 = WardRNPEJoint(frozen_encoder=copy.deepcopy(b3.encoder))
        missing, unexpected = b4.load_state_dict(
            torch.load(os.path.join(ck_dir, "B4_Generic_Robust_NPE_Tri.pt"), weights_only=True),
            strict=False)
        if missing or unexpected:
            print(f"  [B4] missing={list(missing)} unexpected={list(unexpected)}", flush=True)
        b4.eval()
        for name, model, seed in (("B3_Naive_NPE_Tri", b3, 20261283),
                                  ("B4_Generic_Robust_NPE_Tri", b4, 20261284)):
            if name not in models:
                continue
            t0 = time.perf_counter()
            torch.manual_seed(seed)
            with torch.no_grad():
                _, rt, yf, ood = _batched(model.sample_joint, y_obs[:limit], tri, N_SAMPLES)
            results[name] = dict(rt_samples=np.asarray(rt, dtype=np.float64), yf14=yf, ood=ood,
                                 seconds=time.perf_counter() - t0)
            print(f"  {name}: {len(rt)} outbreaks in {results[name]['seconds']:.1f}s", flush=True)

    if "B5_Structured_Surveillance_NPE_Tri" in models:
        t0 = time.perf_counter()
        b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
        missing, unexpected = b5.load_state_dict(
            torch.load(os.path.join(ck_dir, "B5_Structured_Surveillance_NPE_Tri.pt"), weights_only=True),
            strict=False)
        if missing or unexpected:
            print(f"  [B5] missing={list(missing)} unexpected={list(unexpected)}", flush=True)
        b5.eval()
        torch.manual_seed(20261291)
        with torch.no_grad():
            _, rt, yf, ood = _batched(b5.sample_joint, y_obs[:limit], tri, N_SAMPLES)
        results["B5_Structured_Surveillance_NPE_Tri"] = dict(
            rt_samples=np.asarray(rt, dtype=np.float64), yf14=yf, ood=ood,
            seconds=time.perf_counter() - t0)
        print(f"  B5: {len(rt)} outbreaks in {results['B5_Structured_Surveillance_NPE_Tri']['seconds']:.1f}s", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="A1,A2,A3,A4,B1,B2,B3,B4,B5")
    ap.add_argument("--limit", type=int, default=0, help="subset of outbreaks (smoke test)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--merge", action="store_true", help="merge into an existing scoreboard")
    args = ap.parse_args()
    wanted = {MODEL_CODES[c.strip()] if c.strip() in MODEL_CODES else c.strip()
              for c in args.models.split(",")}

    os.makedirs(PER_DIR, exist_ok=True)
    d = np.load(SUITE, allow_pickle=True)
    y_obs = d["y_obs"].astype(np.float32)
    T_obs = d["T_obs"].astype(np.float32)
    rt_true = d["Rt_true"].astype(np.float64)
    y_final = d["y_final"].astype(np.float64)
    regimes = d["regime_names"].astype(str)
    groups = d["group_names"].astype(str)
    yf14_true = y_final[:, -14:]
    limit = args.limit or len(y_obs)

    print(f"Suite v2: {len(y_obs)} outbreaks, {len(np.unique(regimes))} regimes", flush=True)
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
                                               yf14=yf_s, ood=None, seconds=time.perf_counter() - t0)
        print(f"  B1 in {runs['B1_ChainLadder_Baseline']['seconds']:.1f}s", flush=True)

    if "B2_Triangle_Likelihood" in wanted:
        from track_b_likelihood import run_b2_likelihood
        t0 = time.perf_counter()
        rt_s, yf_s, _ = run_b2_likelihood(y_obs[:limit], T_obs[:limit], n_samples=N_SAMPLES, seed=20261203)
        runs["B2_Triangle_Likelihood"] = dict(rt_samples=np.asarray(rt_s, dtype=np.float64),
                                              yf14=yf_s, ood=None, seconds=time.perf_counter() - t0)
        print(f"  B2 in {runs['B2_Triangle_Likelihood']['seconds']:.1f}s", flush=True)

    if wanted & {"B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"}:
        runs.update(eval_track_b(wanted, y_obs, T_obs, rt_true, limit))

    scoreboard = {}
    per_regime = {}
    for name, r in runs.items():
        ood_thr = None
        if r["ood"] is not None:
            base = regimes[:limit] == "P0_Base"
            ood_thr = float(np.quantile(r["ood"][base], 0.95))
        sc = per_outbreak_scores(r["rt_samples"], rt_true[:limit],
                                 r["yf14"], yf14_true[:limit], r["ood"], ood_thr)
        np.savez_compressed(os.path.join(PER_DIR, name + ".npz"),
                            regime=regimes[:limit], group=groups[:limit], **sc)
        row = {"n": int(limit), "seconds": float(r["seconds"])}
        for reg in dict.fromkeys(regimes[:limit]):
            m = regimes[:limit] == reg
            row[reg] = {k: float(np.mean(v[m])) for k, v in sc.items() if v.ndim == 1}
        for grp in dict.fromkeys(groups[:limit]):
            m = groups[:limit] == grp
            row["grp_" + grp] = {k: float(np.mean(v[m])) for k, v in sc.items() if v.ndim == 1}
        scoreboard[name] = row
        per_regime[name] = row
        nc = f"nc_logwis={np.mean(sc['nc_logwis']):.4f}" if "nc_logwis" in sc else "nc_logwis=n/a"
        print(f"[{name}] rt14_wis={np.mean(sc['wis14']):.4f} cov14={np.mean(sc['cov90_14']):.3f} "
              f"{nc} wis84={np.mean(sc['wis84']):.4f}", flush=True)

    out_json = os.path.join(OUT_DIR, "v2_scoreboard.json")
    if args.merge and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            merged = json.load(f)
        merged.update(scoreboard)
        scoreboard = merged
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(scoreboard, f, indent=2)
    print("Saved", os.path.join(OUT_DIR, "v2_scoreboard.json"), flush=True)


if __name__ == "__main__":
    main()
