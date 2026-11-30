"""
Post-hoc Split-Conformal Ablation on existing trained A4 & B5 checkpoints
(pre-conformal raw flow vs calibrated flow on frozen_suite_700.npz).
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
SBI_DIR = os.path.join(STUDY_DIR, "sbi")

for p in (BENCH_DIR, SBI_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import evaluate_predictions
from simulator import (
    LOG_I0_HIGH,
    LOG_I0_LOW,
    LOG_PHI_HIGH,
    LOG_PHI_LOW,
    LOG_RT_MAX,
    LOG_RT_MIN,
    extract_triangle_features,
    theta_to_Rt,
)
from track_a_models import A4StructuredSurveillanceNPE
from track_b_models import StructuredSurveillanceJointNPE, clamp_theta_np, reconstruct_y_final14


def main() -> None:
    suite = np.load(os.path.join(BENCH_DIR, "frozen_suite_700.npz"), allow_pickle=True)
    y_obs = suite["y_obs"].astype(np.float32)
    T_obs = suite["T_obs"].astype(np.float32)
    Rt_true = suite["Rt_true"].astype(np.float64)
    yf14_true = suite["y_final"][:, -14:].astype(np.float64)
    regime_names = suite["regime_names"].astype(str)
    tri_feats = extract_triangle_features(y_obs, T_obs).astype(np.float32)

    th_low = np.array([LOG_RT_MIN] * 6 + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float32)
    th_high = np.array([LOG_RT_MAX] * 6 + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float32)

    a4 = A4StructuredSurveillanceNPE(th_low, th_high, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX, summary_dim=64)
    a4.load_state_dict(torch.load(os.path.join(SBI_DIR, "checkpoints_a", "A4_Structured_Surveillance_NPE.pt"), map_location="cpu", weights_only=False)["state_dict"])
    a4.eval()

    torch.manual_seed(20261290)
    with torch.no_grad():
        th_a4, _ = a4.sample_posterior_raw(torch.from_numpy(y_obs), num_samples=300)
    rt_a4_raw = theta_to_Rt(th_a4.cpu().numpy())
    rt_a4_cal = a4.apply_conformal_to_rt(rt_a4_raw)

    res_a4_raw = evaluate_predictions(Rt_true, regime_names, rt_samples=rt_a4_raw, method_name="A4_Uncalibrated")
    res_a4_cal = evaluate_predictions(Rt_true, regime_names, rt_samples=rt_a4_cal, method_name="A4_Calibrated")

    b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
    b5.load_state_dict(torch.load(os.path.join(SBI_DIR, "checkpoints_b", "B5_Structured_Surveillance_NPE_Tri.pt"), map_location="cpu", weights_only=True))
    b5.eval()

    torch.manual_seed(20261291)
    th_raw_b5, z_raw_b5, _ = b5.sample_raw(y_obs, tri_feats, num_samples=300)
    rt_b5_raw = theta_to_Rt(clamp_theta_np(th_raw_b5))
    yf_b5_raw = reconstruct_y_final14(y_obs[:, -14:], np.clip(z_raw_b5, 0.0, 15.5))

    # Apply conformal transforms directly to the EXACT SAME raw draws (paired ablation, zero MC variance)
    alpha_th = b5.alpha_theta.cpu().numpy()[None, None, :]
    alpha_z = b5.alpha_z.cpu().numpy()[None, None, :]
    delta_z = b5.delta_z.cpu().numpy()[None, None, :]

    th_med = np.median(th_raw_b5, axis=1, keepdims=True)
    th_cal_b5 = clamp_theta_np(th_med + alpha_th * (th_raw_b5 - th_med))
    rt_b5_cal = theta_to_Rt(th_cal_b5)

    z_med = np.median(z_raw_b5, axis=1, keepdims=True)
    z_dev = z_raw_b5 - z_med
    z_sc = z_med + alpha_z * z_dev
    z_cal_b5 = np.clip(np.where(z_dev < 0.0, z_sc - delta_z, z_sc), 0.0, 15.5)
    yf_b5_cal = reconstruct_y_final14(y_obs[:, -14:], z_cal_b5)

    res_b5_raw = evaluate_predictions(Rt_true, regime_names, rt_samples=rt_b5_raw, yfinal14_samples=yf_b5_raw, yfinal14_true=yf14_true, method_name="B5_Uncalibrated")
    res_b5_cal = evaluate_predictions(Rt_true, regime_names, rt_samples=rt_b5_cal, yfinal14_samples=yf_b5_cal, yfinal14_true=yf14_true, method_name="B5_Calibrated")

    out = {
        "A4_Uncalibrated": res_a4_raw,
        "A4_Calibrated": res_a4_cal,
        "B5_Uncalibrated": res_b5_raw,
        "B5_Calibrated": res_b5_cal,
    }
    with open(os.path.join(THIS_DIR, "conformal_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for k in ("A4_Uncalibrated", "A4_Calibrated", "B5_Uncalibrated", "B5_Calibrated"):
        ov = out[k]["OVERALL"]
        la = out[k]["by_layer"]["LayerA_InFamily"]
        lb = out[k]["by_layer"]["LayerB_HeldOut"]
        nc = f" | NC_lWIS={ov['nowcast_log_wis']:.4f} NC_C90={ov['nowcast_cov90']*100:.1f}%" if "nowcast_log_wis" in ov else ""
        print(f"{k:16s} | Rt84_C90={ov['rt_full84_cov90']*100:.1f}% Rt14_WIS={ov['rt_recent14_wis']:.4f} Rt14_C90={ov['rt_recent14_cov90']*100:.1f}% (LA={la['rt_recent14_cov90']*100:.1f}%, LB={lb['rt_recent14_cov90']*100:.1f}%){nc}")


if __name__ == "__main__":
    main()
