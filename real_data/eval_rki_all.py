"""
Step 3: Evaluate ALL 9 Frozen Models (A1..A4, B1..B5) on Real German RKI Panels
(National DE 14 non-overlapping windows + 16 Federal States x 8 waves = 128 triangles).

Strictly enforces:
  - ZERO retraining or tuning on RKI data;
  - Dual hard ground-truth nowcast scoring: Y_final_21d (0-21d horizon) & Y_final_all (all lags >=112d follow-up);
  - Independent classical retrospective EpiEstim smoother labeled STRICTLY as Revision Stability;
  - Wave-clustered & Two-Way (Wave + State) Block Bootstrap 95% CIs (B = 2,000) on the 128 state-wave triangles;
  - Modular Chain-Ladder baseline (B1) included directly alongside B2..B5.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
BASE_DIR = os.path.join(STUDY_DIR, "baselines")
SBI_DIR = os.path.join(STUDY_DIR, "sbi")
RES_DIR = os.path.join(STUDY_DIR, "results")
FIG_DIR = os.path.join(STUDY_DIR, "paper", "figures")

for p in (BENCH_DIR, BASE_DIR, SBI_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import compute_brier_and_ece, compute_wis_11, empirical_coverage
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
import track_a_likelihood as mod_a1
from track_b_chainladder import run_b1_chainladder
from track_b_likelihood import run_b2_likelihood
from track_a_models import A2NaiveNPE, A3GenericRobustNPE, A4StructuredSurveillanceNPE
from track_b_models import JointTriangleNPE, StructuredSurveillanceJointNPE, WardRNPEJoint

S_SAMPLES = 300


def _score_rki_windows(
    rt_samples: np.ndarray,                 # (N, S, 84)
    rt_retro_med: np.ndarray,               # (N, 84)
    yf14_samples: np.ndarray | None = None, # (N, S, 14)
    yf14_21d: np.ndarray | None = None,     # (N, 14)
    yf14_all: np.ndarray | None = None,     # (N, 14)
    ood_scores: np.ndarray | None = None,
    ood_q95_thr: float | None = None,
    runtimes_ms: np.ndarray | None = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute per-window vectors and aggregate means for RKI evaluation."""
    rt_med = np.median(rt_samples, axis=1)
    rt_sw = np.swapaxes(rt_samples, 1, 2)  # (N, 84, S)

    # Revision stability vs independent finalized EpiEstim Rt_retro_med
    rev_err84 = rt_med - rt_retro_med
    rev_err14 = rev_err84[:, -14:]
    rev_mae84_win = np.mean(np.abs(rev_err84), axis=1)
    rev_mae14_win = np.mean(np.abs(rev_err14), axis=1)
    rev_bias14_win = np.mean(rev_err14, axis=1)
    rev_wis84_win = np.mean(compute_wis_11(rt_sw, rt_retro_med), axis=1)
    rev_wis14_win = np.mean(compute_wis_11(rt_sw[:, -14:, :], rt_retro_med[:, -14:]), axis=1)
    rev_cov90_84_win = np.mean(empirical_coverage(rt_sw, rt_retro_med, 0.90), axis=1)
    rev_cov90_14_win = np.mean(empirical_coverage(rt_sw[:, -14:, :], rt_retro_med[:, -14:], 0.90), axis=1)

    p_gt1 = np.mean(np.mean(rt_samples[:, :, -7:], axis=2) > 1.0, axis=1)
    ev_gt1 = (np.mean(rt_retro_med[:, -7:], axis=1) > 1.0).astype(np.float64)
    brier_retro, ece_retro = compute_brier_and_ece(p_gt1, ev_gt1, n_bins=5)
    agree_gt1_win = ((p_gt1 >= 0.5) == (ev_gt1 >= 0.5)).astype(np.float64)

    summary: Dict[str, Any] = {
        "n_windows": int(rt_samples.shape[0]),
        "rev_rt84_mae": float(np.mean(rev_mae84_win)),
        "rev_rt84_wis": float(np.mean(rev_wis84_win)),
        "rev_rt84_cov90": float(np.mean(rev_cov90_84_win)),
        "rev_rt14_mae": float(np.mean(rev_mae14_win)),
        "rev_rt14_bias": float(np.mean(rev_bias14_win)),
        "rev_rt14_wis": float(np.mean(rev_wis14_win)),
        "rev_rt14_cov90": float(np.mean(rev_cov90_14_win)),
        "rev_p_gt1_agree": float(np.mean(agree_gt1_win)),
        "rev_p_gt1_brier": float(brier_retro),
        "rev_p_gt1_ece": float(ece_retro),
    }
    per_win: Dict[str, np.ndarray] = {
        "rev_rt14_mae": rev_mae14_win,
        "rev_rt14_wis": rev_wis14_win,
        "rev_rt14_cov90": rev_cov90_14_win,
        "rev_p_gt1_agree": agree_gt1_win,
    }

    if yf14_samples is not None and yf14_21d is not None and yf14_all is not None:
        yf_med = np.median(yf14_samples, axis=1)
        yf_sw = np.swapaxes(yf14_samples, 1, 2)  # (N, 14, S)
        log_sw = np.log1p(np.maximum(yf_sw, 0.0))
        log_med = np.log1p(np.maximum(yf_med, 0.0))

        for tag, truth in [("21d", yf14_21d), ("all", yf14_all)]:
            rel_mae_w = np.mean(np.abs(yf_med - truth), axis=1) / np.maximum(np.mean(truth, axis=1), 1.0)
            log_tr = np.log1p(np.maximum(truth, 0.0))
            log_bias_w = np.mean(log_med - log_tr, axis=1)
            log_wis_w = np.mean(compute_wis_11(log_sw, log_tr), axis=1)
            cov90_w = np.mean(empirical_coverage(yf_sw, truth, 0.90), axis=1)
            cov50_w = np.mean(empirical_coverage(yf_sw, truth, 0.50), axis=1)

            summary[f"nowcast_{tag}_rel_mae"] = float(np.mean(rel_mae_w))
            summary[f"nowcast_{tag}_log_bias"] = float(np.mean(log_bias_w))
            summary[f"nowcast_{tag}_log_wis"] = float(np.mean(log_wis_w))
            summary[f"nowcast_{tag}_cov90"] = float(np.mean(cov90_w))
            summary[f"nowcast_{tag}_cov50"] = float(np.mean(cov50_w))

            per_win[f"nowcast_{tag}_rel_mae"] = rel_mae_w
            per_win[f"nowcast_{tag}_log_wis"] = log_wis_w
            per_win[f"nowcast_{tag}_cov90"] = cov90_w

    if ood_scores is not None:
        summary["ood_score_median"] = float(np.median(ood_scores))
        summary["ood_score_mean"] = float(np.mean(ood_scores))
        if ood_q95_thr is not None:
            summary["ood_flag_rate_at_q95"] = float(np.mean(ood_scores > ood_q95_thr))
            summary["ood_q95_thr"] = float(ood_q95_thr)

    if runtimes_ms is not None:
        summary["runtime_ms_per_window"] = float(np.mean(runtimes_ms))

    return summary, per_win


def cluster_bootstrap_ci(
    vals: np.ndarray,
    waves: np.ndarray,
    states: np.ndarray,
    B: int = 2000,
    seed: int = 20261240,
) -> Dict[str, Any]:
    """
    Compute wave-clustered bootstrap (resampling the 8 waves with all 16 states
    retained per wave) AND two-way (wave x state) block bootstrap 95% CIs.
    """
    rng = np.random.default_rng(seed)
    uniq_w = np.unique(waves)
    uniq_s = np.unique(states)
    W = len(uniq_w)
    S = len(uniq_s)

    # Reshape into (W, S) matrix matching (uniq_w, uniq_s)
    mat = np.empty((W, S), dtype=np.float64)
    for wi, wv in enumerate(uniq_w):
        for si, sv in enumerate(uniq_s):
            m = (waves == wv) & (states == sv)
            assert np.sum(m) == 1
            mat[wi, si] = float(vals[m][0])

    est = float(np.mean(mat))
    wave_means = np.mean(mat, axis=1)  # (W,)
    idx_w = rng.integers(0, W, size=(B, W))
    boot_wave = np.mean(wave_means[idx_w], axis=1)

    idx_w2 = rng.integers(0, W, size=(B, W))
    idx_s2 = rng.integers(0, S, size=(B, S))
    boot_2way = np.mean(mat[idx_w2[:, :, None], idx_s2[:, None, :]], axis=(1, 2))

    return {
        "mean": est,
        "wave_cluster_ci95": [float(np.quantile(boot_wave, 0.025)), float(np.quantile(boot_wave, 0.975))],
        "wave_cluster_se": float(np.std(boot_wave, ddof=1)),
        "twoway_cluster_ci95": [float(np.quantile(boot_2way, 0.025)), float(np.quantile(boot_2way, 0.975))],
        "twoway_cluster_se": float(np.std(boot_2way, ddof=1)),
    }


def load_sbi_models() -> Dict[str, Any]:
    th_low = np.array([LOG_RT_MIN] * 6 + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float32)
    th_high = np.array([LOG_RT_MAX] * 6 + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float32)

    ckpt_a = os.path.join(SBI_DIR, "checkpoints_a")
    a2 = A2NaiveNPE(th_low, th_high, summary_dim=48)
    a2.load_state_dict(torch.load(os.path.join(ckpt_a, "A2_Naive_NPE.pt"), map_location="cpu", weights_only=False)["state_dict"])
    a2.eval()

    a3 = A3GenericRobustNPE(th_low, th_high, summary_dim=32)
    a3.load_state_dict(torch.load(os.path.join(ckpt_a, "A3_Generic_Robust_NPE.pt"), map_location="cpu", weights_only=False)["state_dict"])
    a3.eval()

    a4 = A4StructuredSurveillanceNPE(th_low, th_high, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX, summary_dim=64)
    a4.load_state_dict(torch.load(os.path.join(ckpt_a, "A4_Structured_Surveillance_NPE.pt"), map_location="cpu", weights_only=False)["state_dict"])
    a4.eval()

    ckpt_b = os.path.join(SBI_DIR, "checkpoints_b")
    b3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
    b3.load_state_dict(torch.load(os.path.join(ckpt_b, "B3_Naive_NPE_Tri.pt"), map_location="cpu", weights_only=True))
    b3.eval()

    b4 = WardRNPEJoint(frozen_encoder=JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160).encoder)
    b4.load_state_dict(torch.load(os.path.join(ckpt_b, "B4_Generic_Robust_NPE_Tri.pt"), map_location="cpu", weights_only=True))
    b4.eval()

    b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
    b5.load_state_dict(torch.load(os.path.join(ckpt_b, "B5_Structured_Surveillance_NPE_Tri.pt"), map_location="cpu", weights_only=True))
    b5.eval()

    return {
        "A2_Naive_NPE": a2,
        "A3_Generic_Robust_NPE": a3,
        "A4_Structured_Surveillance_NPE": a4,
        "B3_Naive_NPE_Tri": b3,
        "B4_Generic_Robust_NPE_Tri": b4,
        "B5_Structured_Surveillance_NPE_Tri": b5,
    }


def evaluate_panel(
    panel_name: str,
    y_obs: np.ndarray,
    T_obs: np.ndarray,
    yf_21d: np.ndarray,
    yf_all: np.ndarray,
    rt_retro_med: np.ndarray,
    sbi_models: Dict[str, Any],
    seed_offset: int,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    N = y_obs.shape[0]
    tri_feats = extract_triangle_features(y_obs, T_obs).astype(np.float32)
    yo_f32 = y_obs.astype(np.float32)

    summaries: Dict[str, Any] = {}
    per_win_all: Dict[str, Dict[str, np.ndarray]] = {}
    raw_preds: Dict[str, np.ndarray] = {}

    # A1 Likelihood
    rng_a1 = np.random.default_rng(20261250 + seed_offset)
    rt_a1 = np.empty((N, S_SAMPLES, 84), dtype=np.float64)
    ms_a1 = np.empty(N, dtype=np.float64)
    for i in range(N):
        _, rp, _, dt_ms = mod_a1.fit_outbreak(y_obs[i].astype(np.float64), rng_a1)
        rt_a1[i] = rp
        ms_a1[i] = dt_ms
    summaries["A1_Likelihood_Spline"], per_win_all["A1_Likelihood_Spline"] = _score_rki_windows(
        rt_a1, rt_retro_med, runtimes_ms=ms_a1
    )
    raw_preds["A1_rt_med"] = np.median(rt_a1, axis=1)
    raw_preds["A1_Likelihood_Spline_rt_draws"] = rt_a1

    # A2, A3, A4
    torch.manual_seed(20261251 + seed_offset)
    yo_t = torch.from_numpy(yo_f32)
    for name in ("A2_Naive_NPE", "A3_Generic_Robust_NPE", "A4_Structured_Surveillance_NPE"):
        m = sbi_models[name]
        t0 = time.perf_counter()
        with torch.no_grad():
            if name == "A4_Structured_Surveillance_NPE":
                _, rt_s, ood_s = m.sample_posterior_with_ood(yo_t, theta_to_Rt, num_samples=S_SAMPLES)
                ood_thr = float(m.cal_q95.item())
            else:
                th_s = m.sample_posterior(yo_t, num_samples=S_SAMPLES).cpu().numpy()
                rt_s = theta_to_Rt(th_s)
                ood_s, ood_thr = None, None
        dt_ms = np.full(N, (time.perf_counter() - t0) * 1000.0 / N, dtype=np.float64)
        summaries[name], per_win_all[name] = _score_rki_windows(
            rt_s, rt_retro_med, ood_scores=ood_s, ood_q95_thr=ood_thr, runtimes_ms=dt_ms
        )
        raw_preds[f"{name}_rt_med"] = np.median(rt_s, axis=1)
        raw_preds[f"{name}_rt_draws"] = rt_s
        if ood_s is not None:
            raw_preds[f"{name}_ood"] = (ood_s, ood_thr)

    # B1 Chain-Ladder & B2 Triangle-Likelihood
    rt_b1, yf_b1, ms_b1 = run_b1_chainladder(y_obs, T_obs, n_samples=S_SAMPLES, seed=20261252 + seed_offset)
    summaries["B1_ChainLadder_Baseline"], per_win_all["B1_ChainLadder_Baseline"] = _score_rki_windows(
        rt_b1, rt_retro_med, yf14_samples=yf_b1, yf14_21d=yf_21d[:, -14:], yf14_all=yf_all[:, -14:], runtimes_ms=ms_b1
    )
    raw_preds["B1_yf14_draws"] = yf_b1
    raw_preds["B1_rt_draws"] = rt_b1

    rt_b2, yf_b2, ms_b2 = run_b2_likelihood(y_obs, T_obs, n_samples=S_SAMPLES, seed=20261253 + seed_offset)
    summaries["B2_Triangle_Likelihood"], per_win_all["B2_Triangle_Likelihood"] = _score_rki_windows(
        rt_b2, rt_retro_med, yf14_samples=yf_b2, yf14_21d=yf_21d[:, -14:], yf14_all=yf_all[:, -14:], runtimes_ms=ms_b2
    )
    raw_preds["B2_yf14_draws"] = yf_b2
    raw_preds["B2_rt_draws"] = rt_b2

    # B3, B4, B5
    for name in ("B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"):
        m = sbi_models[name]
        if name == "B5_Structured_Surveillance_NPE_Tri":
            torch.manual_seed(20261251 + seed_offset)
        t0 = time.perf_counter()
        th_s, _, yf_s, ood_s = m.sample_joint(yo_f32, tri_feats, num_samples=S_SAMPLES)
        rt_s = theta_to_Rt(th_s)
        dt_ms = np.full(N, (time.perf_counter() - t0) * 1000.0 / N, dtype=np.float64)
        ood_thr = float(m.ood.q95.item())
        summaries[name], per_win_all[name] = _score_rki_windows(
            rt_s,
            rt_retro_med,
            yf14_samples=yf_s,
            yf14_21d=yf_21d[:, -14:],
            yf14_all=yf_all[:, -14:],
            ood_scores=ood_s,
            ood_q95_thr=ood_thr,
            runtimes_ms=dt_ms,
        )
        raw_preds[f"{name}_yf14_draws"] = yf_s
        raw_preds[f"{name}_rt_draws"] = rt_s
        raw_preds[f"{name}_ood"] = (ood_s, ood_thr)

    print(f"\n=== RKI PANEL: {panel_name} (N={N}) ===")
    for k, s in summaries.items():
        if "nowcast_21d_log_wis" in s:
            print(
                f"  {k:34s} | NC21_lWIS={s['nowcast_21d_log_wis']:.4f} C90={s['nowcast_21d_cov90']*100:4.1f}% | "
                f"NCall_lWIS={s['nowcast_all_log_wis']:.4f} C90={s['nowcast_all_cov90']*100:4.1f}% | "
                f"RevRt14_WIS={s['rev_rt14_wis']:.4f} Agree={s['rev_p_gt1_agree']*100:4.1f}%"
                + (f" | OOD={s['ood_flag_rate_at_q95']*100:4.1f}%" if "ood_flag_rate_at_q95" in s else "")
            )
        else:
            print(
                f"  {k:34s} | RevRt84_WIS={s['rev_rt84_wis']:.4f} C90={s['rev_rt84_cov90']*100:4.1f}% | "
                f"RevRt14_WIS={s['rev_rt14_wis']:.4f} C90={s['rev_rt14_cov90']*100:4.1f}% Agree={s['rev_p_gt1_agree']*100:4.1f}%"
            )

    return summaries, per_win_all, raw_preds


def make_rki_figures(
    vintage: dict,
    panels: dict,
    nat_res: dict,
    nat_raw: dict,
    st_res: dict,
    st_boot: dict,
) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 4: Vintage Audit + National DE Nowcast Examples & Scores
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=220)
    plt.subplots_adjust(hspace=0.36, wspace=0.25, top=0.89, bottom=0.10, left=0.07, right=0.97)

    # (a) Vintage completeness curve DE vs States
    ax = axes[0, 0]
    hs = [7, 14, 21, 30, 40, 45, 60, 70, 80]
    for scope, lbl, col in [
        ("National_DE", "National DE (00+)", "#0072B2"),
        ("States_16", "16 Federal States (00+)", "#D55E00"),
    ]:
        bh = vintage["horizons"][scope]["by_horizon"]
        med = [100.0 * bh[str(h)]["completeness_median"] for h in hs]
        p10 = [100.0 * bh[str(h)]["completeness_p10"] for h in hs]
        ax.plot(hs, med, marker="o", lw=1.8, color=col, label=f"{lbl} median")
        ax.plot(hs, p10, marker="s", ls="--", lw=1.3, color=col, alpha=0.8, label=f"{lbl} p10")
    ax.axvline(21, color="#555555", ls=":", lw=1.1, label="21d triangle cutoff")
    ax.axvline(45, color="#888888", ls="-.", lw=1.0, label="45d nominal check")
    ax.set_title("(a) Empirical RKI Vintage Completeness vs. Horizon")
    ax.set_xlabel("Follow-up days since reference date")
    ax.set_ylabel("Cumulative share of finalized count (%)")
    ax.set_ylim(50, 102)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # (b) National DE Track B Nowcast Log-WIS & Cov90
    ax = axes[0, 1]
    order_b = [
        "B1_ChainLadder_Baseline",
        "B2_Triangle_Likelihood",
        "B3_Naive_NPE_Tri",
        "B4_Generic_Robust_NPE_Tri",
        "B5_Structured_Surveillance_NPE_Tri",
    ]
    short_b = ["B1\nChain-Ladder", "B2\nTri-Lik.", "B3\nNaive-Tri", "B4\nGen.-Tri", "B5\nStruct.-Tri"]
    x = np.arange(len(order_b))
    w = 0.34
    v21 = [nat_res[m]["nowcast_21d_log_wis"] for m in order_b]
    vall = [nat_res[m]["nowcast_all_log_wis"] for m in order_b]
    ax.bar(x - w / 2, v21, width=w, color="#0072B2", label="vs. $Y_{\\mathrm{final,21d}}$")
    ax.bar(x + w / 2, vall, width=w, color="#E69F00", label="vs. $Y_{\\mathrm{final,all}}$")
    ax.set_xticks(x)
    ax.set_xticklabels(short_b, fontsize=8.3)
    ax.set_ylabel("Nowcast Log-WIS (lower better)")
    ax.set_title("(b) National DE (14 Disjoint Windows): Nowcast Accuracy")
    ax.legend(frameon=False, fontsize=8.2)

    # (c) Representative National DE nowcast (Win 1: Omicron BA.1 2022-02-18 or Win 0/2)
    for p_idx, ax_c, title_c in [
        (1, axes[1, 0], "(c) National DE Wave Example (Window 2)"),
        (5, axes[1, 1], "(d) National DE Wave Example (Window 6)"),
    ]:
        days = np.arange(70, 84)
        y_obs_w = panels["nat_y_obs"][p_idx, 70:84]
        y_f21_w = panels["nat_y_fin_21d"][p_idx, 70:84]
        y_fall_w = panels["nat_y_fin_all"][p_idx, 70:84]
        b5_d = nat_raw["B5_Structured_Surveillance_NPE_Tri_yf14_draws"][p_idx]
        b1_d = nat_raw["B1_yf14_draws"][p_idx]

        ax_c.plot(days, y_obs_w, color="#7F8C8D", ls=":", lw=1.4, label="Truncated as-of $y_{\\mathrm{obs}}$")
        ax_c.plot(days, y_f21_w, color="#111111", lw=1.7, label="Finalized $Y_{\\mathrm{final,21d}}$")
        ax_c.plot(days, y_fall_w, color="#333333", ls="--", lw=1.3, label="Finalized $Y_{\\mathrm{final,all}}$")
        ax_c.plot(days, np.median(b1_d, axis=0), color="#009E73", lw=1.5, label="B1 Chain-Ladder med.")
        b5_med = np.median(b5_d, axis=0)
        b5_lo = np.quantile(b5_d, 0.05, axis=0)
        b5_hi = np.quantile(b5_d, 0.95, axis=0)
        ax_c.fill_between(days, b5_lo, b5_hi, color="#0072B2", alpha=0.20, label="B5 90% interval")
        ax_c.plot(days, b5_med, color="#0072B2", lw=1.9, label="B5 Struct.-Tri med.")
        ax_c.set_title(f"{title_c} [as-of {panels['nat_as_of_dates'][p_idx]}]")
        ax_c.set_xlabel("Window day $t$ (last 14 days)")
        ax_c.set_ylabel("Daily hospitalizations")
        y_top = float(max(np.max(y_fall_w), np.max(b5_hi)))
        ax_c.set_ylim(0.0, 1.34 * y_top)
        ax_c.legend(frameon=False, fontsize=7.0, ncol=2, loc="upper left")

    fig.suptitle("Real-World German RKI Hospitalization Evaluation: Vintage Completeness & National DE Nowcasting", fontsize=11.3, fontweight="bold")
    for ext in ("png",):
        fig.savefig(os.path.join(FIG_DIR, f"fig_05_rki_vintage_and_nowcast.{ext}"))
    plt.close(fig)

    # Fig 5: 16 Federal States (128 Triangles) with Cluster-Bootstrap 95% CIs + Revision Stability
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.4), dpi=220)
    plt.subplots_adjust(hspace=0.40, wspace=0.42, top=0.89, bottom=0.11, left=0.07, right=0.98)

    # (a) 16 States Nowcast 21d Log-WIS with Wave-Cluster & Two-Way CIs
    ax = axes[0, 0]
    means = [st_boot["by_model"][m]["nowcast_21d_log_wis"]["mean"] for m in order_b]
    ci_lo = [m_v - st_boot["by_model"][m]["nowcast_21d_log_wis"]["twoway_cluster_ci95"][0] for m, m_v in zip(order_b, means)]
    ci_hi = [st_boot["by_model"][m]["nowcast_21d_log_wis"]["twoway_cluster_ci95"][1] - m_v for m, m_v in zip(order_b, means)]
    cols_b = ["#009E73", "#4D4D4D", "#D55E00", "#E69F00", "#0072B2"]
    ax.bar(x, means, yerr=[ci_lo, ci_hi], capsize=4, color=cols_b, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(short_b, fontsize=8.3)
    ax.set_ylabel("Nowcast Log-WIS (95% two-way cluster CI)")
    ax.set_title("(a) 16 States (128 Triangles): $Y_{\\mathrm{final,21d}}$ Nowcast Log-WIS")

    # (b) 16 States Nowcast Cov90 (21d and all) with two-way cluster 95% CIs
    ax = axes[0, 1]
    c21 = [100.0 * st_res[m]["nowcast_21d_cov90"] for m in order_b]
    call = [100.0 * st_res[m]["nowcast_all_cov90"] for m in order_b]
    c21_lo = [c - 100.0 * st_boot["by_model"][m]["nowcast_21d_cov90"]["twoway_cluster_ci95"][0] for m, c in zip(order_b, c21)]
    c21_hi = [100.0 * st_boot["by_model"][m]["nowcast_21d_cov90"]["twoway_cluster_ci95"][1] - c for m, c in zip(order_b, c21)]
    call_lo = [c - 100.0 * st_boot["by_model"][m]["nowcast_all_cov90"]["twoway_cluster_ci95"][0] for m, c in zip(order_b, call)]
    call_hi = [100.0 * st_boot["by_model"][m]["nowcast_all_cov90"]["twoway_cluster_ci95"][1] - c for m, c in zip(order_b, call)]
    w = 0.34
    ax.bar(x - w / 2, c21, yerr=[c21_lo, c21_hi], capsize=3, width=w, color="#0072B2", label="vs. $Y_{\\mathrm{final,21d}}$")
    ax.bar(x + w / 2, call, yerr=[call_lo, call_hi], capsize=3, width=w, color="#E69F00", label="vs. $Y_{\\mathrm{final,all}}$")
    ax.axhline(90.0, color="#111111", ls="--", lw=1.1, label="90% nominal")
    ax.set_xticks(x)
    ax.set_xticklabels(short_b, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Empirical 90% coverage (%)")
    ax.set_title("(b) 16 States: Nowcast 90% Interval Coverage (with 95% CIs)")
    ax.legend(frameon=False, fontsize=7.8, ncol=3, loc="upper center")

    # (c) Revision Stability vs Independent Retrospective EpiEstim (Track A & Track B Rt14 WIS, matching Fig 3d palette)
    ax = axes[1, 0]
    order_all = [
        "A1_Likelihood_Spline", "A2_Naive_NPE", "A3_Generic_Robust_NPE", "A4_Structured_Surveillance_NPE",
        "B1_ChainLadder_Baseline", "B2_Triangle_Likelihood", "B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"
    ]
    short_all = ["A1\nLik.", "A2\nNaive", "A3\nGen.", "A4\nStruct.", "B1\nCL", "B2\nTriLik", "B3\nN-Tri", "B4\nG-Tri", "B5\nS-Tri"]
    xa = np.arange(len(order_all))
    rwis = [st_boot["by_model"][m]["rev_rt14_wis"]["mean"] for m in order_all]
    rlo = [mv - st_boot["by_model"][m]["rev_rt14_wis"]["twoway_cluster_ci95"][0] for m, mv in zip(order_all, rwis)]
    rhi = [st_boot["by_model"][m]["rev_rt14_wis"]["twoway_cluster_ci95"][1] - mv for m, mv in zip(order_all, rwis)]
    ca = ["#7F8C8D", "#C0392B", "#E69F00", "#56B4E9", "#009E73", "#333333", "#8E44AD", "#D55E00", "#0072B2"]
    hatches = ["//", "//", "//", "//", "", "", "", "", ""]
    bars = ax.bar(xa, rwis, yerr=[rlo, rhi], capsize=3, color=ca, edgecolor="white", alpha=0.90)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)
    ax.axvline(3.5, color="#333333", ls=":", lw=1.1)
    ax.set_xticks(xa)
    ax.set_xticklabels(short_all, fontsize=7.6)
    ax.set_ylabel("$R_{t}$ Revision-Stability WIS (lower better)")
    ax.set_title("(c) 16 States: Recent-14d $R_t$ Revision Stability vs. Retro. Smoother")

    # (d) Paired Contrast Forest Plot on 16 States (B5 minus Comparators on Nowcast 21d Log-WIS)
    ax = axes[1, 1]
    comp_labels = ["B5 - B1 (Chain-Ladder)", "B5 - B2 (Tri-Likelihood)", "B5 - B3 (Naive NPE-Tri)", "B5 - B4 (Generic RNPE-Tri)"]
    comp_keys = ["B5_minus_B1_nc21_wis", "B5_minus_B2_nc21_wis", "B5_minus_B3_nc21_wis", "B5_minus_B4_nc21_wis"]
    yc = np.arange(len(comp_keys))
    for i, (ck, clbl) in enumerate(zip(comp_keys, comp_labels)):
        c_d = st_boot["contrasts"][ck]
        m_d = c_d["mean"]
        w_lo, w_hi = c_d["twoway_cluster_ci95"]
        wv_lo, wv_hi = c_d["wave_cluster_ci95"]
        ax.errorbar(m_d, i + 0.12, xerr=[[m_d - wv_lo], [wv_hi - m_d]], fmt="o", color="#0072B2", capsize=4, label="Wave-cluster CI" if i == 0 else "")
        ax.errorbar(m_d, i - 0.12, xerr=[[m_d - w_lo], [w_hi - m_d]], fmt="s", color="#D55E00", capsize=4, label="Two-way cluster CI" if i == 0 else "")
    ax.axvline(0.0, color="#111111", ls="--", lw=1.1)
    ax.set_yticks(yc)
    ax.set_yticklabels(comp_labels, fontsize=8.5)
    ax.set_xlabel("Paired difference in Nowcast Log-WIS (< 0 favors B5)")
    ax.set_title("(d) Cluster-Robust Paired Contrasts Across 16 States (B=2,000)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower left")

    fig.suptitle("16 German Federal States (128 State-Wave Triangles): Cluster-Robust Nowcasting & Revision Stability", fontsize=11.3, fontweight="bold")
    for ext in ("png",):
        fig.savefig(os.path.join(FIG_DIR, f"fig_06_rki_states_stability.{ext}"))
    plt.close(fig)


def main() -> None:
    panels = np.load(os.path.join(THIS_DIR, "rki_panels.npz"), allow_pickle=True)
    vintage = json.loads(open(os.path.join(THIS_DIR, "rki_vintage_audit.json"), encoding="utf-8").read())
    sbi_models = load_sbi_models()

    nat_res, nat_pw, nat_raw = evaluate_panel(
        "National DE (00+)",
        panels["nat_y_obs"],
        panels["nat_T_obs"],
        panels["nat_y_fin_21d"],
        panels["nat_y_fin_all"],
        panels["nat_rt_retro_med"],
        sbi_models,
        seed_offset=0,
    )

    st_res, st_pw, st_raw = evaluate_panel(
        "16 Federal States (00+)",
        panels["st_y_obs"],
        panels["st_T_obs"],
        panels["st_y_fin_21d"],
        panels["st_y_fin_all"],
        panels["st_rt_retro_med"],
        sbi_models,
        seed_offset=100,
    )

    # Wave-clustered & Two-Way Block Bootstrap CIs on the 128 state-wave triangles
    waves = panels["st_wave_dates"].astype(str)
    states = panels["st_locations"].astype(str)

    boot_by_model: Dict[str, Any] = {}
    for m, pw in st_pw.items():
        boot_by_model[m] = {
            "rev_rt14_wis": cluster_bootstrap_ci(pw["rev_rt14_wis"], waves, states, B=2000, seed=20261240),
            "rev_rt14_mae": cluster_bootstrap_ci(pw["rev_rt14_mae"], waves, states, B=2000, seed=20261241),
            "rev_p_gt1_agree": cluster_bootstrap_ci(pw["rev_p_gt1_agree"], waves, states, B=2000, seed=20261242),
        }
        if "nowcast_21d_log_wis" in pw:
            boot_by_model[m]["nowcast_21d_log_wis"] = cluster_bootstrap_ci(pw["nowcast_21d_log_wis"], waves, states, B=2000, seed=20261243)
            boot_by_model[m]["nowcast_all_log_wis"] = cluster_bootstrap_ci(pw["nowcast_all_log_wis"], waves, states, B=2000, seed=20261244)
            boot_by_model[m]["nowcast_21d_cov90"] = cluster_bootstrap_ci(pw["nowcast_21d_cov90"], waves, states, B=2000, seed=20261245)
            boot_by_model[m]["nowcast_all_cov90"] = cluster_bootstrap_ci(pw["nowcast_all_cov90"], waves, states, B=2000, seed=20261246)

    # Window-level bootstrap 95% CIs for N=14 disjoint National DE windows (B=2,000)
    def _nat_boot_ci(vals: np.ndarray, seed: int = 20261270) -> Dict[str, Any]:
        rng_n = np.random.default_rng(seed)
        idx = rng_n.integers(0, len(vals), size=(2000, len(vals)))
        bmeans = np.mean(vals[idx], axis=1)
        return {
            "mean": float(np.mean(vals)),
            "se": float(np.std(bmeans, ddof=1)),
            "ci95": [float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))],
        }

    nat_boot: Dict[str, Any] = {}
    for m, pw in nat_pw.items():
        nat_boot[m] = {
            "rev_rt14_wis": _nat_boot_ci(pw["rev_rt14_wis"], seed=20261270),
            "rev_rt14_mae": _nat_boot_ci(pw["rev_rt14_mae"], seed=20261271),
        }
        if "nowcast_21d_log_wis" in pw:
            nat_boot[m]["nowcast_21d_log_wis"] = _nat_boot_ci(pw["nowcast_21d_log_wis"], seed=20261272)
            nat_boot[m]["nowcast_all_log_wis"] = _nat_boot_ci(pw["nowcast_all_log_wis"], seed=20261273)
            nat_boot[m]["nowcast_21d_cov90"] = _nat_boot_ci(pw["nowcast_21d_cov90"], seed=20261274)

    def _subset_cluster_bootstrap(
        vals: np.ndarray, mask: np.ndarray, B: int = 2000, seed: int = 20261279
    ) -> Dict[str, Any]:
        """Wave-cluster & two-way (wave x state) block bootstrap on an unbalanced subset."""
        rng_s = np.random.default_rng(seed)
        uniq_w = np.unique(waves)
        uniq_s = np.unique(states)
        W, S = len(uniq_w), len(uniq_s)
        mat = np.full((W, S), np.nan, dtype=np.float64)
        for wi, wv in enumerate(uniq_w):
            for si, sv in enumerate(uniq_s):
                m = (waves == wv) & (states == sv) & mask
                if np.any(m):
                    mat[wi, si] = float(vals[m][0])
        valid = ~np.isnan(mat)
        mat_z = np.where(valid, mat, 0.0)
        wt = valid.astype(np.float64)

        idx_w = rng_s.integers(0, W, size=(B, W))
        num_w = np.sum(mat_z[idx_w], axis=(1, 2))
        den_w = np.maximum(np.sum(wt[idx_w], axis=(1, 2)), 1.0)
        boot_w = num_w / den_w

        idx_w2 = rng_s.integers(0, W, size=(B, W))
        idx_s2 = rng_s.integers(0, S, size=(B, S))
        num_2 = np.sum(mat_z[idx_w2[:, :, None], idx_s2[:, None, :]], axis=(1, 2))
        den_2 = np.maximum(np.sum(wt[idx_w2[:, :, None], idx_s2[:, None, :]], axis=(1, 2)), 1.0)
        boot_2 = num_2 / den_2

        return {
            "mean": float(np.mean(vals[mask])),
            "wave_cluster_ci95": [float(np.quantile(boot_w, 0.025)), float(np.quantile(boot_w, 0.975))],
            "twoway_cluster_ci95": [float(np.quantile(boot_2, 0.025)), float(np.quantile(boot_2, 0.975))],
        }

    # Sensitivity check on 16-state subset strictly inside I0 >= 15 (y_obs[:,0] >= 4.5, AND 7d initial mean >= 4.5)
    in_supp = panels["st_y_obs"][:, 0] >= 4.5
    in_supp_init7 = panels["st_y_obs"][:, :7].mean(axis=1) >= 4.5
    st_in_support: Dict[str, Any] = {
        "n_windows_in_support": int(np.sum(in_supp)),
        "n_windows_excluded": int(np.sum(~in_supp)),
        "y_obs_day0_threshold": 4.5,
        "n_windows_init7_in_support": int(np.sum(in_supp_init7)),
        "n_windows_init7_excluded": int(np.sum(~in_supp_init7)),
        "by_model": {},
        "by_model_init7": {},
        "paired_contrasts": {},
        "paired_contrasts_init7": {},
    }
    rt_retro_supp = panels["st_rt_retro_med"][in_supp]
    yf21_supp = panels["st_y_fin_21d"][in_supp, -14:]
    yfall_supp = panels["st_y_fin_all"][in_supp, -14:]
    rt_retro_i7 = panels["st_rt_retro_med"][in_supp_init7]
    yf21_i7 = panels["st_y_fin_21d"][in_supp_init7, -14:]
    yfall_i7 = panels["st_y_fin_all"][in_supp_init7, -14:]

    for m_k in list(st_res.keys()):
        is_tb = m_k.startswith("B")
        if m_k in ("B1_ChainLadder_Baseline", "B2_Triangle_Likelihood"):
            pref = "B1" if m_k.startswith("B1") else "B2"
            rt_raw_m = st_raw[f"{pref}_rt_draws"]
            yf_raw_m = st_raw[f"{pref}_yf14_draws"]
            ood_raw, ood_thr_m = None, None
        elif is_tb:
            rt_raw_m = st_raw[f"{m_k}_rt_draws"]
            yf_raw_m = st_raw[f"{m_k}_yf14_draws"]
            ood_raw, ood_thr_m = st_raw[f"{m_k}_ood"]
        else:
            rt_raw_m = st_raw[f"{m_k}_rt_draws"]
            yf_raw_m = None
            ood_raw, ood_thr_m = st_raw[f"{m_k}_ood"] if f"{m_k}_ood" in st_raw else (None, None)

        s_sub, _ = _score_rki_windows(
            rt_raw_m[in_supp],
            rt_retro_supp,
            yf14_samples=yf_raw_m[in_supp] if is_tb else None,
            yf14_21d=yf21_supp if is_tb else None,
            yf14_all=yfall_supp if is_tb else None,
            ood_scores=ood_raw[in_supp] if ood_raw is not None else None,
            ood_q95_thr=ood_thr_m,
        )
        st_in_support["by_model"][m_k] = s_sub

        s_i7, _ = _score_rki_windows(
            rt_raw_m[in_supp_init7],
            rt_retro_i7,
            yf14_samples=yf_raw_m[in_supp_init7] if is_tb else None,
            yf14_21d=yf21_i7 if is_tb else None,
            yf14_all=yfall_i7 if is_tb else None,
            ood_scores=ood_raw[in_supp_init7] if ood_raw is not None else None,
            ood_q95_thr=ood_thr_m,
        )
        st_in_support["by_model_init7"][m_k] = s_i7

    for off, (cmp_k, diff_full) in enumerate([
        ("B5_minus_B1_nc21_wis", st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"]),
        ("B5_minus_B2_nc21_wis", st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B2_Triangle_Likelihood"]["nowcast_21d_log_wis"]),
        ("B5_minus_B3_nc21_wis", st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B3_Naive_NPE_Tri"]["nowcast_21d_log_wis"]),
        ("B5_minus_B4_nc21_wis", st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B4_Generic_Robust_NPE_Tri"]["nowcast_21d_log_wis"]),
    ]):
        st_in_support["paired_contrasts"][cmp_k] = _subset_cluster_bootstrap(diff_full, in_supp, B=2000, seed=20261279 + off)
        st_in_support["paired_contrasts_init7"][cmp_k] = _subset_cluster_bootstrap(diff_full, in_supp_init7, B=2000, seed=20261379 + off)

    # Empirical RKI OOD severity-ranking validation (Spearman correlation with errors)
    from scipy.stats import spearmanr
    ood_rki_corr: Dict[str, Any] = {}
    for m_k in ("A4_Structured_Surveillance_NPE", "B3_Naive_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"):
        ood_s, ood_thr_v = st_raw[f"{m_k}_ood"]
        rev14_v = st_pw[m_k]["rev_rt14_wis"]
        rho_r, p_r = spearmanr(ood_s, rev14_v)
        flg = ood_s > ood_thr_v
        entry: Dict[str, Any] = {
            "spearman_ood_vs_rev14_wis": float(rho_r),
            "pvalue_rev14": float(p_r),
            "n_flagged": int(np.sum(flg)),
            "flagged_mean_rev14_wis": float(np.mean(rev14_v[flg])) if np.any(flg) else None,
            "unflagged_mean_rev14_wis": float(np.mean(rev14_v[~flg])) if np.any(~flg) else None,
        }
        if "nowcast_21d_log_wis" in st_pw[m_k]:
            nc21_v = st_pw[m_k]["nowcast_21d_log_wis"]
            rho_n, p_n = spearmanr(ood_s, nc21_v)
            entry["spearman_ood_vs_nc21_wis"] = float(rho_n)
            entry["pvalue_nc21"] = float(p_n)
            entry["flagged_mean_nc21_wis"] = float(np.mean(nc21_v[flg])) if np.any(flg) else None
            entry["unflagged_mean_nc21_wis"] = float(np.mean(nc21_v[~flg])) if np.any(~flg) else None
        ood_rki_corr[m_k] = entry

    contrasts = {
        "B5_minus_B1_nc21_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"],
            waves, states, B=2000, seed=20261260,
        ),
        "B5_minus_B2_nc21_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B2_Triangle_Likelihood"]["nowcast_21d_log_wis"],
            waves, states, B=2000, seed=20261261,
        ),
        "B5_minus_B3_nc21_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B3_Naive_NPE_Tri"]["nowcast_21d_log_wis"],
            waves, states, B=2000, seed=20261262,
        ),
        "B5_minus_B4_nc21_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - st_pw["B4_Generic_Robust_NPE_Tri"]["nowcast_21d_log_wis"],
            waves, states, B=2000, seed=20261263,
        ),
        "B5_minus_B1_rev14_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["rev_rt14_wis"] - st_pw["B1_ChainLadder_Baseline"]["rev_rt14_wis"],
            waves, states, B=2000, seed=20261264,
        ),
        "B5_minus_B2_rev14_wis": cluster_bootstrap_ci(
            st_pw["B5_Structured_Surveillance_NPE_Tri"]["rev_rt14_wis"] - st_pw["B2_Triangle_Likelihood"]["rev_rt14_wis"],
            waves, states, B=2000, seed=20261267,
        ),
        "A4_minus_A1_rev14_wis": cluster_bootstrap_ci(
            st_pw["A4_Structured_Surveillance_NPE"]["rev_rt14_wis"] - st_pw["A1_Likelihood_Spline"]["rev_rt14_wis"],
            waves, states, B=2000, seed=20261265,
        ),
        "A4_minus_A3_rev14_wis": cluster_bootstrap_ci(
            st_pw["A4_Structured_Surveillance_NPE"]["rev_rt14_wis"] - st_pw["A3_Generic_Robust_NPE"]["rev_rt14_wis"],
            waves, states, B=2000, seed=20261266,
        ),
    }

    print("\n=== 16-STATE CLUSTER-BOOTSTRAP PAIRED CONTRASTS (< 0 favors Proposed) ===")
    for ck, cd in contrasts.items():
        print(
            f"  {ck:24s} | mean={cd['mean']:+.4f} | waveCI={cd['wave_cluster_ci95']} | twowayCI={cd['twoway_cluster_ci95']}"
        )

    # Controlled Adversarial Real-RKI Perturbation Replay on 128 state triangles (zero-shot)
    from simulator import TRUNC_MASK
    st_T_base = panels["st_T_obs"].astype(np.float64)
    st_yf21_14 = panels["st_y_fin_21d"][:, -14:].astype(np.float64)
    st_retro = panels["st_rt_retro_med"].astype(np.float64)

    # Perturbation family: a holiday freeze at three retention levels and an
    # abrupt delay shift at three magnitudes. The reference levels keep the
    # original names and seeds, so the reported reference recovery is unchanged.
    t_idx_g, d_idx_g = np.meshgrid(np.arange(84), np.arange(22), indexing="ij")
    r_idx_g = t_idx_g + d_idx_g
    freeze_mask = (r_idx_g >= 80) & (r_idx_g <= 82) & TRUNC_MASK

    replays = []
    for tag, retention, adv_seed in (
        ("HolidayFreeze_AtEval", 0.15, 20261400),
        ("HolidayFreeze_AtEval_r30", 0.30, 20261430),
        ("HolidayFreeze_AtEval_r05", 0.05, 20261405),
    ):
        T_freeze = st_T_base.copy()
        T_freeze[:, freeze_mask] = np.floor(retention * T_freeze[:, freeze_mask])
        replays.append((tag, T_freeze.sum(axis=-1), T_freeze, adv_seed))

    for tag, shift, adv_seed in (
        ("AbruptDelayShift_3d", 3, 20261450),
        ("AbruptDelayShift_2d", 2, 20261420),
        ("AbruptDelayShift_5d", 5, 20261470),
    ):
        T_shift = st_T_base.copy()
        T_rec_shifted = np.zeros((st_T_base.shape[0], 14, 22), dtype=np.float64)
        for d_orig in range(22):
            d_new = min(d_orig + shift, 21)
            T_rec_shifted[:, :, d_new] += st_T_base[:, 70:84, d_orig]
        T_shift[:, 70:84, :] = T_rec_shifted * TRUNC_MASK[70:84, :]
        replays.append((tag, T_shift.sum(axis=-1), T_shift, adv_seed))

    adversarial_rki_replay: Dict[str, Any] = {}
    for adv_name, y_adv, T_adv, adv_seed in replays:
        adv_res: Dict[str, Any] = {}
        adv_pw: Dict[str, Dict[str, np.ndarray]] = {}
        rt_b1_a, yf_b1_a, _ = run_b1_chainladder(y_adv, T_adv, n_samples=S_SAMPLES, seed=adv_seed + 1)
        adv_res["B1_ChainLadder_Baseline"], adv_pw["B1_ChainLadder_Baseline"] = _score_rki_windows(
            rt_b1_a, st_retro, yf14_samples=yf_b1_a, yf14_21d=st_yf21_14, yf14_all=st_yf21_14
        )
        rt_b2_a, yf_b2_a, _ = run_b2_likelihood(y_adv, T_adv, n_samples=S_SAMPLES, seed=adv_seed + 2)
        adv_res["B2_Triangle_Likelihood"], adv_pw["B2_Triangle_Likelihood"] = _score_rki_windows(
            rt_b2_a, st_retro, yf14_samples=yf_b2_a, yf14_21d=st_yf21_14, yf14_all=st_yf21_14
        )
        tri_adv = extract_triangle_features(y_adv.astype(np.float32), T_adv.astype(np.float32)).astype(np.float32)
        for idx_m, m_k in enumerate(("B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri")):
            torch.manual_seed(adv_seed + 10 + idx_m)
            th_a, _, yf_a, _ = sbi_models[m_k].sample_joint(y_adv.astype(np.float32), tri_adv, num_samples=S_SAMPLES)
            adv_res[m_k], adv_pw[m_k] = _score_rki_windows(
                theta_to_Rt(th_a), st_retro, yf14_samples=yf_a, yf14_21d=st_yf21_14, yf14_all=st_yf21_14
            )
        adv_contrasts = {
            "B5_minus_B1_nc21_wis": cluster_bootstrap_ci(
                adv_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - adv_pw["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"],
                waves, states, B=2000, seed=adv_seed + 21,
            ),
            "B5_minus_B2_nc21_wis": cluster_bootstrap_ci(
                adv_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - adv_pw["B2_Triangle_Likelihood"]["nowcast_21d_log_wis"],
                waves, states, B=2000, seed=adv_seed + 22,
            ),
            "B5_minus_B3_nc21_wis": cluster_bootstrap_ci(
                adv_pw["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"] - adv_pw["B3_Naive_NPE_Tri"]["nowcast_21d_log_wis"],
                waves, states, B=2000, seed=adv_seed + 23,
            ),
        }
        adversarial_rki_replay[adv_name] = {"by_model": adv_res, "contrasts": adv_contrasts}
        print(f"\n=== ADVERSARIAL RKI REPLAY: {adv_name} (128 States) ===")
        for m_k in ("B1_ChainLadder_Baseline", "B2_Triangle_Likelihood", "B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"):
            s_a = adv_res[m_k]
            print(f"  {m_k:34s} | NC21_lWIS={s_a['nowcast_21d_log_wis']:.4f} | NC21_C90={s_a['nowcast_21d_cov90']*100:.1f}% | NC21_rMAE={s_a['nowcast_21d_rel_mae']:.3f}")

    st_boot = {"by_model": boot_by_model, "contrasts": contrasts}
    out = {
        "national_DE": nat_res,
        "national_bootstrap": nat_boot,
        "states_16": st_res,
        "states_in_support": st_in_support,
        "states_cluster_bootstrap": st_boot,
        "ood_error_correlation_states": ood_rki_corr,
        "adversarial_rki_replay": adversarial_rki_replay,
    }
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, "step3_rki_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    make_rki_figures(vintage, panels, nat_res, nat_raw, st_res, st_boot)
    print("\nSaved results/step3_rki_results.json and fig_05 / fig_06 cleanly.")


if __name__ == "__main__":
    main()
