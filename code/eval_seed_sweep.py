"""
Evaluate the training-seed sweep checkpoints on the v1 and v2 suites.

Every arm is evaluated with its own checkpoint; the B5 arms are evaluated
without conformal calibration, so that the seed distribution is measured on the
raw flow. Calibration is a deterministic post-hoc step whose effect on WIS is
about 1e-4 (1.2 percentage points on coverage), an order of magnitude below the
seed spread this script is measuring; the shipped calibrated scores are
reported separately in the manuscript.

    python code/eval_seed_sweep.py --arms B5 B5_noCL B_Shared_eq A4 A_Simple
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
sys.path.insert(0, os.path.join(STUDY_DIR, "benchmark"))
sys.path.insert(0, os.path.join(STUDY_DIR, "sbi"))

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("T2_THREADS", "2")))

from eval_v2_suite import per_outbreak_scores, N_SAMPLES, MODEL_CODES  # noqa: E402
from simulator import extract_triangle_features, theta_to_Rt  # noqa: E402

SWEEP_DIR = os.path.join(STUDY_DIR, "sbi", "checkpoints_sweep")
OUT_DIR = os.path.join(STUDY_DIR, "results", "review_round4", "per_outbreak_seed")
SUITES = {
    "v1": os.path.join(STUDY_DIR, "benchmark", "frozen_suite_700.npz"),
    "v2": os.path.join(STUDY_DIR, "benchmark", "frozen_suite_v2.npz"),
}


def load_arm(arm: str, seed: int):
    from track_b_models import JointTriangleNPE, StructuredSurveillanceJointNPE
    from track_a_models import A2NaiveNPE
    from track_a_train_eval import A4StructuredSurveillanceNPE, get_theta_bounds, LOG_RT_MIN, LOG_RT_MAX

    ck = os.path.join(SWEEP_DIR, f"{arm}_s{seed}.pt")
    sd = torch.load(ck, map_location="cpu", weights_only=True)
    if arm in ("B5", "B5_noCL"):
        model = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176,
                                              ablate_cl=(arm == "B5_noCL"))
    elif arm == "B_Shared_eq":
        model = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=176)
    elif arm == "A4":
        lo, hi = get_theta_bounds()
        model = A4StructuredSurveillanceNPE(lo, hi, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX,
                                            summary_dim=64)
    elif arm == "A_Simple":
        lo, hi = get_theta_bounds()
        model = A2NaiveNPE(lo, hi, summary_dim=48)
    else:
        raise SystemExit(f"unknown arm {arm}")
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def infer(model, arm: str, y_obs, T_obs, seed: int):
    torch.manual_seed(seed)
    if arm.startswith("A"):
        ys, rts = [], []
        with torch.no_grad():
            yt = torch.from_numpy(y_obs.astype(np.float32))
            for i in range(0, len(yt), 100):
                yb = yt[i:i + 100]
                if arm == "A4":
                    _, rt_b, _ = model.sample_posterior_with_ood(yb, theta_to_Rt, num_samples=N_SAMPLES)
                    rts.append(rt_b)
                else:
                    th = model.sample_posterior(yb, num_samples=N_SAMPLES).cpu().numpy()
                    rts.append(theta_to_Rt(th).astype(np.float32))
        return np.asarray(np.concatenate(rts, axis=0), dtype=np.float64), None, None

    tri = extract_triangle_features(y_obs, T_obs)
    rts, yfs, oods = [], [], []
    with torch.no_grad():
        for i in range(0, len(y_obs), 100):
            sl = slice(i, min(i + 100, len(y_obs)))
            th, _, yf, ood = model.sample_joint(y_obs[sl], tri[sl], N_SAMPLES)
            rts.append(theta_to_Rt(th))
            yfs.append(yf)
            oods.append(ood)
    return (np.asarray(np.concatenate(rts), dtype=np.float64),
            np.concatenate(yfs), np.concatenate(oods))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=["B5", "B5_noCL", "B_Shared_eq", "A4", "A_Simple"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--suites", nargs="*", default=["v1", "v2"])
    ap.add_argument("--force", action="store_true", help="re-evaluate even if the output exists")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for suite_name in args.suites:
        d = np.load(SUITES[suite_name], allow_pickle=True)
        y_obs = d["y_obs"].astype(np.float32)
        T_obs = d["T_obs"].astype(np.float32)
        rt_true = d["Rt_true"].astype(np.float64)
        yf14_true = d["y_final"].astype(np.float64)[:, -14:]
        regimes = d["regime_names"].astype(str)
        for arm in args.arms:
            for seed in args.seeds:
                out = os.path.join(OUT_DIR, f"{arm}_s{seed}_{suite_name}.npz")
                if os.path.exists(out) and not args.force:
                    print(f"[skip] {out}", flush=True)
                    continue
                if not os.path.exists(os.path.join(SWEEP_DIR, f"{arm}_s{seed}.pt")):
                    print(f"[wait] checkpoint missing for {arm} s{seed}", flush=True)
                    continue
                t0 = time.perf_counter()
                model = load_arm(arm, seed)
                rt_s, yf_s, ood = infer(model, arm, y_obs, T_obs, seed)
                sc = per_outbreak_scores(rt_s, rt_true, yf_s, yf14_true, ood, None)
                payload = dict(regime=regimes, **sc)
                if "group_names" in d.files:
                    payload["group"] = d["group_names"]
                np.savez_compressed(out, **payload)
                msg = f"[{arm} s{seed} {suite_name}] wis14={np.mean(sc['wis14']):.4f} cov14={np.mean(sc['cov90_14']):.3f}"
                if "nc_logwis" in sc:
                    msg += f" nc={np.mean(sc['nc_logwis']):.4f}"
                print(msg + f" ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
