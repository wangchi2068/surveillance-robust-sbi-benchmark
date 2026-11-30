"""
Track A Likelihood Baseline: A1_Likelihood_Spline (Count-Only y_obs).

Uses ONLY the 1D observed count vector y_obs (NO T_obs).
Combines:
  - Stationary delay completeness F_stat = compute_stationary_truncation(3.5, 1.9)
    with constant rho = 0.30 and phi_obs = 60.0 (exact aggregated-lag dispersion),
  - A fast vectorized 1-step-ahead Linear-Bayes NegBin renewal filter,
  - Spline RW prior: c0 ~ N(0.02, 0.34^2), c_k - 0.85*c_{k-1} ~ N(0, 0.30^2),
    uniform box priors on log_I0 and log_phi_proc,
  - Multi-start L-BFGS-B MAP optimization (3 starts from empirical smoothed log-growth),
  - Regularized Hessian + M=800 multivariate Student-t_5 importance sampling,
  - Systematic resampling to S=300 posterior draws per outbreak.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
RESULTS_DIR = os.path.join(STUDY_DIR, "results")

if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from metrics import evaluate_predictions
from simulator import (
    B_SPLINE,
    DELAY_MAX,
    GI_MAX,
    LOG_I0_HIGH,
    LOG_I0_LOW,
    LOG_PHI_HIGH,
    LOG_PHI_LOW,
    LOG_RT_MAX,
    LOG_RT_MIN,
    N_SPLINE,
    REGIMES,
    T_HORIZON,
    W_GI,
    compute_stationary_truncation,
    discretized_gamma_delay,
    theta_to_Rt,
)

METHOD_NAME: str = "A1_Likelihood_Spline"
SEED: int = 20261211
M_PROPOSALS: int = 800
S_SAMPLES: int = 300
STUDENT_DF: float = 5.0

RHO_CONST: float = 0.30
PHI_OBS_CONST: float = 60.0
DELAY_MEAN_CONST: float = 3.5
DELAY_SD_CONST: float = 1.9

F_STAT: np.ndarray = compute_stationary_truncation(DELAY_MEAN_CONST, DELAY_SD_CONST)
P_STAT: np.ndarray = discretized_gamma_delay(DELAY_MEAN_CONST, DELAY_SD_CONST, max_d=DELAY_MAX)

# Exact aggregated-lag observation dispersion for sum_{d <= 83 - t} Y[t, d]
PHI_OBS_EFF: np.ndarray = np.empty(T_HORIZON, dtype=np.float64)
for _t in range(T_HORIZON):
    _max_lag = min(DELAY_MAX, T_HORIZON - 1 - _t)
    _p_sub = P_STAT[: _max_lag + 1]
    _sum_p = float(np.sum(_p_sub))
    _sum_p2 = float(np.sum(_p_sub ** 2))
    PHI_OBS_EFF[_t] = PHI_OBS_CONST * (_sum_p ** 2) / max(_sum_p2, 1e-12)

C_OBS: np.ndarray = RHO_CONST * F_STAT
W_REV: np.ndarray = W_GI[::-1].copy()
W_REV2: np.ndarray = W_REV ** 2
K_PRE: np.ndarray = np.arange(-GI_MAX, 0, dtype=np.float64)

LOWS: np.ndarray = np.array([LOG_RT_MIN] * N_SPLINE + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float64)
HIGHS: np.ndarray = np.array([LOG_RT_MAX] * N_SPLINE + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float64)
BOUNDS: list[tuple[float, float]] = list(zip(LOWS, HIGHS))


def log_prior_batch(theta: np.ndarray) -> np.ndarray:
    """Evaluate spline RW + uniform box log-prior (up to constant) for batch (B, 8)."""
    th = np.atleast_2d(theta)
    in_bounds = np.all((th >= LOWS[None, :]) & (th <= HIGHS[None, :]), axis=1)
    c = th[:, :N_SPLINE]
    lp = -0.5 * ((c[:, 0] - 0.02) / 0.34) ** 2
    diffs = c[:, 1:] - 0.85 * c[:, :-1]
    lp -= 0.5 * np.sum((diffs / 0.30) ** 2, axis=1)
    return np.where(in_bounds, lp, -np.inf)


def log_lik_batch(theta: np.ndarray, y_obs: np.ndarray, ll_const: float) -> np.ndarray:
    """
    Vectorized 1-step-ahead Linear-Bayes NegBin renewal filter log-likelihood.
    theta: (B, 8), y_obs: (84,)
    """
    th = np.atleast_2d(theta)
    B = th.shape[0]
    c = np.clip(th[:, :N_SPLINE], LOG_RT_MIN, LOG_RT_MAX)
    Rt = np.exp(c @ B_SPLINE.T)
    i0 = np.exp(np.clip(th[:, 6], LOG_I0_LOW - 1.0, LOG_I0_HIGH + 1.0))
    phi_proc = np.exp(np.clip(th[:, 7], LOG_PHI_LOW - 1.0, LOG_PHI_HIGH + 1.0))
    inv_phi_proc = 1.0 / phi_proc

    i_hist = np.empty((B, GI_MAX + T_HORIZON), dtype=np.float64)
    p_hist = np.zeros((B, GI_MAX + T_HORIZON), dtype=np.float64)
    i_hist[:, :GI_MAX] = np.maximum(1.0, i0[:, None] * (Rt[:, 0:1] ** (K_PRE[None, :] / 4.8)))

    ll = np.full(B, ll_const, dtype=np.float64)

    for t in range(T_HORIZON):
        idx = GI_MAX + t
        i_win = i_hist[:, idx - GI_MAX : idx]
        p_win = p_hist[:, idx - GI_MAX : idx]
        lam_t = i_win @ W_REV
        var_lam_t = p_win @ W_REV2

        r_t = Rt[:, t]
        m_t = np.maximum(r_t * lam_t, 1e-8)
        v_t = m_t + (m_t ** 2) * inv_phi_proc + (r_t ** 2) * (1.0 + inv_phi_proc) * var_lam_t

        c_t = C_OBS[t]
        inv_phi_o = 1.0 / PHI_OBS_EFF[t]
        y_hat = c_t * m_t
        s_t = y_hat + (y_hat ** 2) * inv_phi_o + (c_t ** 2) * v_t * (1.0 + inv_phi_o)
        kappa_t = (y_hat ** 2) / np.maximum(s_t - y_hat, 1e-12)
        kappa_t = np.clip(kappa_t, 1e-4, 1e8)

        yt = float(y_obs[t])
        denom = kappa_t + y_hat
        ll += (
            gammaln(yt + kappa_t)
            - gammaln(kappa_t)
            + kappa_t * np.log(kappa_t / denom)
            + yt * np.log(np.maximum(y_hat, 1e-12) / denom)
        )

        k_gain = (c_t * v_t) / np.maximum(s_t, 1e-12)
        ck = np.clip(c_t * k_gain, 0.0, 1.0)
        i_upd = (1.0 - ck) * m_t + k_gain * yt
        p_upd = (1.0 - ck) * v_t
        i_hist[:, idx] = np.maximum(i_upd, 1e-6)
        p_hist[:, idx] = np.maximum(p_upd, 0.0)

    return ll


def make_starts(y_obs: np.ndarray) -> list[np.ndarray]:
    """Build 3 empirical smoothed log-growth initializations from y_obs alone."""
    y_adj = y_obs.astype(np.float64) / np.maximum(C_OBS, 0.05)
    kernel = np.ones(7, dtype=np.float64) / 7.0
    y_sm = np.convolve(np.pad(y_adj, 3, mode="edge"), kernel, mode="valid")
    y_sm = np.maximum(y_sm, 1.0)

    log_y = np.log(y_sm)
    log_rt_emp = np.zeros(T_HORIZON, dtype=np.float64)
    log_rt_emp[:-5] = (log_y[5:] - log_y[:-5]) * (4.8 / 5.0)
    log_rt_emp[-5:] = log_rt_emp[-6]
    log_rt_emp = np.clip(log_rt_emp, LOG_RT_MIN * 0.8, LOG_RT_MAX * 0.8)

    btb = B_SPLINE.T @ B_SPLINE + 0.5 * np.eye(N_SPLINE)
    c_emp = np.linalg.solve(btb, B_SPLINE.T @ log_rt_emp)
    c_emp = np.clip(c_emp, LOG_RT_MIN + 0.05, LOG_RT_MAX - 0.05)

    log_i0_est = float(
        np.clip(
            np.log(np.maximum(np.mean(y_adj[:5]), 15.0)),
            LOG_I0_LOW + 0.1,
            LOG_I0_HIGH - 0.1,
        )
    )

    s0 = np.concatenate([c_emp, [log_i0_est, np.log(25.0)]])
    s1 = np.concatenate([0.5 * c_emp, [log_i0_est, np.log(12.0)]])
    s2 = np.concatenate([np.zeros(N_SPLINE), [log_i0_est, np.log(50.0)]])
    return [np.clip(s, LOWS + 1e-4, HIGHS - 1e-4) for s in (s0, s1, s2)]


def neg_log_post_and_grad(
    theta: np.ndarray, y_obs: np.ndarray, ll_const: float
) -> tuple[float, np.ndarray]:
    """Bounded central finite-difference value and gradient in a single vectorized call."""
    eps = 1e-4
    dim = 8
    th_batch = np.repeat(theta[None, :], 1 + 2 * dim, axis=0)
    steps = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        tp = min(HIGHS[d], theta[d] + eps)
        tm = max(LOWS[d], theta[d] - eps)
        th_batch[1 + 2 * d, d] = tp
        th_batch[2 + 2 * d, d] = tm
        steps[d] = max(tp - tm, 1e-12)

    c = th_batch[:, :N_SPLINE]
    lp = -0.5 * ((c[:, 0] - 0.02) / 0.34) ** 2 - 0.5 * np.sum(
        ((c[:, 1:] - 0.85 * c[:, :-1]) / 0.30) ** 2, axis=1
    )
    ll = log_lik_batch(th_batch, y_obs, ll_const)
    val = -(lp + ll)
    f0 = float(val[0])
    grad = (val[1::2] - val[2::2]) / steps
    return f0, grad


def hessian_fd(theta: np.ndarray, y_obs: np.ndarray, ll_const: float) -> np.ndarray:
    """Central finite-difference Hessian of negative log-posterior at MAP."""
    dim = 8
    eps = 2e-3
    h_mat = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] = min(HIGHS[j], theta[j] + eps)
        tm[j] = max(LOWS[j], theta[j] - eps)
        step = tp[j] - tm[j]
        _, gp = neg_log_post_and_grad(tp, y_obs, ll_const)
        _, gm = neg_log_post_and_grad(tm, y_obs, ll_const)
        h_mat[:, j] = (gp - gm) / max(step, 1e-8)
    return 0.5 * (h_mat + h_mat.T)


def fit_outbreak(
    y_obs: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit A1_Likelihood_Spline to a single 84-day count series y_obs."""
    t0 = time.perf_counter()
    y_f = y_obs.astype(np.float64)
    ll_const = float(-np.sum(gammaln(y_f + 1.0)))

    starts = make_starts(y_obs)
    best_x = starts[0].copy()
    best_fun = np.inf
    for s in starts:
        res = minimize(
            neg_log_post_and_grad,
            s,
            args=(y_obs, ll_const),
            method="L-BFGS-B",
            jac=True,
            bounds=BOUNDS,
            options={"maxiter": 100, "ftol": 1e-11, "gtol": 1e-5},
        )
        if np.isfinite(res.fun) and res.fun < best_fun:
            best_fun = float(res.fun)
            best_x = np.clip(res.x, LOWS, HIGHS)

    th_map = best_x
    h_mat = hessian_fd(th_map, y_obs, ll_const)
    if not np.all(np.isfinite(h_mat)):
        h_mat = np.eye(8, dtype=np.float64) * 4.0

    # Regularized PSD inverse Hessian (eigenvalue floor ensures bounded proposal variance)
    eigvals, eigvecs = np.linalg.eigh(h_mat)
    eigvals_reg = np.maximum(eigvals, 0.25)
    cov = (eigvecs / eigvals_reg[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T) + 1e-5 * np.eye(8, dtype=np.float64)

    # Draw M=800 multivariate Student-t5 proposals around MAP
    dim = 8
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((M_PROPOSALS, dim))
    chi2 = rng.chisquare(STUDENT_DF, size=M_PROPOSALS)
    scale_t = np.sqrt(STUDENT_DF / chi2)[:, None]
    th_prop = th_map[None, :] + (z @ chol.T) * scale_t

    diff = th_prop - th_map[None, :]
    solved = np.linalg.solve(chol, diff.T).T
    maha = np.sum(solved ** 2, axis=1)
    log_det_l = float(np.sum(np.log(np.diag(chol))))
    log_q = (
        gammaln(0.5 * (STUDENT_DF + dim))
        - gammaln(0.5 * STUDENT_DF)
        - 0.5 * dim * np.log(STUDENT_DF * np.pi)
        - log_det_l
        - 0.5 * (STUDENT_DF + dim) * np.log1p(maha / STUDENT_DF)
    )

    lp = log_prior_batch(th_prop)
    valid = np.isfinite(lp)
    ll = np.full(M_PROPOSALS, -np.inf, dtype=np.float64)
    if np.any(valid):
        ll[valid] = log_lik_batch(th_prop[valid], y_obs, ll_const)

    log_w = lp + ll - log_q
    finite_w = np.isfinite(log_w)
    if np.any(finite_w):
        max_lw = float(np.max(log_w[finite_w]))
        w = np.where(finite_w, np.exp(log_w - max_lw), 0.0)
        w_sum = float(np.sum(w))
    else:
        w = np.zeros(M_PROPOSALS, dtype=np.float64)
        w_sum = 0.0

    if w_sum <= 0.0 or not np.isfinite(w_sum):
        th_post = np.repeat(th_map[None, :], S_SAMPLES, axis=0)
        ess = 1.0
    else:
        w /= w_sum
        ess = float(1.0 / np.sum(w ** 2))
        u0 = rng.uniform(0.0, 1.0 / S_SAMPLES)
        u = u0 + np.arange(S_SAMPLES, dtype=np.float64) / S_SAMPLES
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx = np.clip(np.searchsorted(cdf, u), 0, M_PROPOSALS - 1)
        th_post = th_prop[idx]

    rt_post = theta_to_Rt(th_post)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return th_post, rt_post, ess, dt_ms


def run_benchmark() -> Dict[str, Any]:
    npz_path = os.path.join(BENCH_DIR, "frozen_suite_700.npz")
    data = np.load(npz_path, allow_pickle=True)
    y_obs_all = data["y_obs"]           # (700, 84) - ONLY y_obs is used!
    rt_true_all = data["Rt_true"]       # (700, 84)
    regime_names = data["regime_names"].astype(str)

    n_total = y_obs_all.shape[0]
    theta_samples = np.empty((n_total, S_SAMPLES, 8), dtype=np.float64)
    rt_samples = np.empty((n_total, S_SAMPLES, T_HORIZON), dtype=np.float64)
    runtimes_ms = np.empty(n_total, dtype=np.float64)
    ess_all = np.empty(n_total, dtype=np.float64)

    rng = np.random.default_rng(SEED)
    t_wall_start = time.perf_counter()
    for i in range(n_total):
        th_post, rt_post, ess, dt_ms = fit_outbreak(y_obs_all[i], rng)
        theta_samples[i] = th_post
        rt_samples[i] = rt_post
        ess_all[i] = ess
        runtimes_ms[i] = dt_ms
        if (i + 1) % 100 == 0:
            reg_cur = regime_names[i]
            sl = slice(i - 99, i + 1)
            print(
                f"[{i + 1:3d}/{n_total}] {reg_cur:24s} | "
                f"ESS med={np.median(ess_all[sl]):5.1f} p10={np.percentile(ess_all[sl], 10):5.1f} | "
                f"time={np.mean(runtimes_ms[sl]):5.1f} ms/outbreak",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t_wall_start
    assert np.all(np.isfinite(theta_samples)), "Non-finite theta_samples!"
    assert np.all(np.isfinite(rt_samples)), "Non-finite rt_samples!"

    results = evaluate_predictions(
        rt_true=rt_true_all,
        regime_names=regime_names,
        rt_samples=rt_samples,
        runtimes_ms=runtimes_ms,
        method_name=METHOD_NAME,
    )

    ess_by_regime: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        m = regime_names == reg
        if np.any(m):
            ess_by_regime[reg] = {
                "ess_median": float(np.median(ess_all[m])),
                "ess_p10": float(np.percentile(ess_all[m], 10)),
                "ess_min": float(np.min(ess_all[m])),
                "ess_mean": float(np.mean(ess_all[m])),
            }

    results["ess_diagnostics"] = {
        "overall": {
            "ess_median": float(np.median(ess_all)),
            "ess_p10": float(np.percentile(ess_all, 10)),
            "ess_min": float(np.min(ess_all)),
            "ess_mean": float(np.mean(ess_all)),
        },
        "by_regime": ess_by_regime,
    }
    results["config"] = {
        "seed": SEED,
        "m_proposals": M_PROPOSALS,
        "s_samples": S_SAMPLES,
        "student_df": STUDENT_DF,
        "rho": RHO_CONST,
        "phi_obs": PHI_OBS_CONST,
        "delay_mean": DELAY_MEAN_CONST,
        "delay_sd": DELAY_SD_CONST,
        "total_wall_seconds": float(total_wall_s),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(RESULTS_DIR, "track_a_likelihood.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved results to {out_json} (total wall time: {total_wall_s:.2f} s)")
    return results


if __name__ == "__main__":
    run_benchmark()
