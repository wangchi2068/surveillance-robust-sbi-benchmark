"""
Track B Baseline 1: B1_ChainLadder_Baseline (baselinenowcast / Mack Chain-Ladder + EpiEstim).

Receives BOTH `y_obs` (N, 84) and reporting triangle `T_obs` (N, 84, 22).
1. Estimates lag-by-lag multiplicative development factors f_d, factor SEs,
   and empirical NB cell overdispersion from trailing rows of `T_obs` (recent 35d
   with exponential recency weighting and mild shrinkage toward unity).
2. Projects incomplete counts forward step-by-step via chain-ladder + Negative-Binomial
   predictive sampling for incomplete dates (producing `yfinal14_samples` on t=70..83).
3. Applies weekday-deseasonalized 7-day sliding-window Gamma-Poisson EpiEstim renewal
   estimation (prior Gamma(shape=1.0, scale=5.0), exact `W_GI`, empirical dispersion
   calibration, and smooth 0-count edge handling) to produce `rt_samples` (N, S, 84).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Tuple

sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import numpy as np

from metrics import evaluate_predictions
from simulator import DELAY_MAX, GI_MAX, T_HORIZON, W_GI


def _negbin_draws(
    mu: np.ndarray, phi: np.ndarray | float, rng: np.random.Generator
) -> np.ndarray:
    """Vectorized Negative-Binomial draws parameterized by mean `mu` and size `phi`."""
    mu_arr = np.asarray(mu, dtype=np.float64)
    out = np.zeros_like(mu_arr, dtype=np.float64)
    pos = mu_arr > 1e-12
    if not np.any(pos):
        return out
    mu_p = mu_arr[pos]
    phi_arr = np.broadcast_to(np.asarray(phi, dtype=np.float64), mu_arr.shape)[pos]
    p_nb = np.clip(phi_arr / (phi_arr + mu_p), 1e-9, 1.0 - 1e-9)
    out[pos] = rng.negative_binomial(n=phi_arr, p=p_nb)
    return out


def _estimate_chainladder_params(
    T_obs: np.ndarray, window: int = 35, tau: float = 14.0
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Estimate lag-by-lag chain-ladder development factors f_d, standard errors SE(f_d),
    and empirical cell Negative-Binomial dispersion phi_cell from trailing rows of T_obs.
    """
    T_mat = np.asarray(T_obs, dtype=np.float64)
    cum = np.cumsum(T_mat, axis=-1)

    f_hat = np.ones(DELAY_MAX, dtype=np.float64)
    f_se = np.zeros(DELAY_MAX, dtype=np.float64)
    resid_num = 0.0
    resid_den = 0.0
    c_prior = 2.0

    for d in range(DELAY_MAX):
        t_end = (T_HORIZON - 1) - (d + 1)
        t_start = max(0, t_end - window + 1)
        idx = np.arange(t_start, t_end + 1)
        w = np.exp(-(t_end - idx) / tau)

        c_d = cum[idx, d]
        c_next = cum[idx, d + 1]
        inc = c_next - c_d

        A_d = float(np.sum(w * c_d))
        B_d = float(np.sum(w * c_next))
        f_d = max((B_d + c_prior) / (A_d + c_prior), 1.0)
        f_hat[d] = f_d

        mu_inc = (f_d - 1.0) * c_d
        diff = inc - mu_inc
        n_eff = (np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12)
        dof = max(n_eff / max(n_eff - 1.0, 1.0), 1.0)
        var_f = float(np.sum((w ** 2) * (diff ** 2))) / ((A_d + c_prior) ** 2) * dof
        f_se[d] = np.sqrt(max(var_f, 0.0))

        resid_num += float(np.sum(w * (diff ** 2 - mu_inc)))
        resid_den += float(np.sum(w * (mu_inc ** 2)))

    kappa_0 = 1.0 / 30.0
    lam_k = 100.0
    kappa = float(
        np.clip((resid_num + lam_k * kappa_0) / (resid_den + lam_k), 1.0 / 150.0, 1.0 / 2.0)
    )
    phi_cell = 1.0 / kappa
    return f_hat, f_se, phi_cell


def _factors_to_pmf(f_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert lag-by-lag development factors f (..., 21) to completeness F and delay PMF p."""
    inv_f = 1.0 / np.maximum(f_vals, 1.0)
    rev_cum = np.cumprod(inv_f[..., ::-1], axis=-1)[..., ::-1]
    ones = np.ones(f_vals.shape[:-1] + (1,), dtype=np.float64)
    F = np.clip(np.concatenate([rev_cum, ones], axis=-1), 1e-4, 1.0)
    p = np.empty_like(F)
    p[..., 0] = F[..., 0]
    p[..., 1:] = np.maximum(np.diff(F, axis=-1), 0.0)
    p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
    return F, p


def _epiestim_rt_draws(
    y_completed: np.ndarray,
    rng: np.random.Generator,
    prior_shape: float = 1.0,
    prior_scale: float = 5.0,
) -> np.ndarray:
    """
    7-day sliding-window Gamma-Poisson EpiEstim renewal estimation on completed trajectories
    with empirical weekday deseasonalization, NB dispersion calibration, and 0-count handling.
    """
    S, T = y_completed.shape
    w_rev = W_GI[::-1]

    y_med = np.median(y_completed, axis=0)
    smooth7 = np.convolve(np.pad(y_med, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    wd_y = np.ones(7, dtype=np.float64)
    for m in range(7):
        idx_m = np.arange(7, 70)
        idx_m = idx_m[idx_m % 7 == m]
        wd_y[m] = (np.sum(y_med[idx_m]) + 2.0) / (np.sum(smooth7[idx_m]) + 2.0)
    wd_y /= np.mean(wd_y)
    wd_y = np.clip(wd_y, 0.25, 2.5)

    y_des = y_completed / wd_y[np.arange(T) % 7][None, :]
    y_des_med = np.median(y_des, axis=0)

    # Damped log-linear pre-period padding for t < 0
    y0_sm = max(float(np.mean(y_des_med[:4])), 0.25)
    y1_sm = max(float(np.mean(y_des_med[3:7])), 0.25)
    r_init = float(np.clip(np.log(y1_sm / y0_sm) / 3.0, -0.15, 0.15))
    k_pre = np.arange(-GI_MAX, 0, dtype=np.float64)
    y_pre = np.maximum(y0_sm * np.exp(r_init * k_pre), 0.1)[None, :]

    y_full = np.concatenate([np.broadcast_to(y_pre, (S, GI_MAX)), y_des], axis=1)
    Lam = np.empty((S, T), dtype=np.float64)
    for t in range(T):
        Lam[:, t] = np.maximum(y_full[:, t : t + GI_MAX] @ w_rev, 1e-4)

    sum_y = np.empty((S, T), dtype=np.float64)
    sum_lam = np.empty((S, T), dtype=np.float64)
    win_len = np.empty(T, dtype=np.float64)
    for t in range(T):
        a = max(0, t - 3)
        b = min(T, t + 4)
        win_len[t] = float(b - a)
        sum_y[:, t] = np.sum(y_des[:, a:b], axis=1)
        sum_lam[:, t] = np.sum(Lam[:, a:b], axis=1)

    rate_prior = 1.0 / prior_scale
    m_rt = (prior_shape + sum_y) / (rate_prior + sum_lam)

    # Empirical quadratic overdispersion from trimmed daily residuals on t=7..69
    Lam_med = np.median(Lam, axis=0)
    m_med = np.median(m_rt, axis=0)
    mu_hat = np.maximum(m_med[7:70] * Lam_med[7:70], 1.0)
    excess = ((y_des_med[7:70] - mu_hat) ** 2 - mu_hat) / (mu_hat ** 2)
    lo_q, hi_q = np.quantile(excess, [0.15, 0.85])
    trimmed = excess[(excess >= lo_q) & (excess <= hi_q)]
    kappa_eff = float(
        np.clip(np.mean(trimmed) if len(trimmed) > 0 else np.median(excess), 1.0 / 120.0, 0.35)
    )
    phi_eff = 1.0 / kappa_eff

    # Smooth 0-count / near-extinct edge handling so Gamma(1.0, 5.0) doesn't pull extinct tails to 5.0
    sum_lam_med = np.median(sum_lam, axis=0)
    active = sum_lam_med >= 5.0
    if np.any(active):
        active_idx = np.where(active)[0]
        for t in range(T):
            if not active[t]:
                j = active_idx[np.argmin(np.abs(active_idx - t))]
                dt = abs(t - j)
                w_act = float(np.clip(sum_lam_med[t] / 5.0, 0.0, 1.0))
                r_ref = float(
                    np.clip(m_med[j] * (0.98 ** dt) + 0.85 * (1.0 - 0.98 ** dt), 0.25, 3.0)
                )
                a_p = prior_shape * w_act + 3.0 * (1.0 - w_act)
                b_p = rate_prior * w_act + (3.0 / r_ref) * (1.0 - w_act)
                m_rt[:, t] = (a_p + sum_y[:, t]) / (b_p + sum_lam[:, t])
    else:
        m_rt = (1.5 + sum_y) / (1.5 + sum_lam)

    scale_nb = sum_y / (sum_y + 1.0)
    v_rt = (
        m_rt / (rate_prior + sum_lam)
        + scale_nb * (2.0 * (m_rt ** 2)) / (win_len[None, :] * phi_eff)
        + (0.04 * m_rt) ** 2
    )
    low_mask = sum_lam_med < 5.0
    if np.any(low_mask) and np.any(active):
        active_idx = np.where(active)[0]
        for t in np.where(low_mask)[0]:
            dt = float(np.min(np.abs(active_idx - t)))
            w_act = float(np.clip(sum_lam_med[t] / 5.0, 0.0, 1.0))
            v_rt[:, t] += (1.0 - w_act) * (0.04 * dt + 0.04) * (m_rt[:, t] ** 2)

    shape_post = np.clip((m_rt ** 2) / np.maximum(v_rt, 1e-8), 0.2, 1e6)
    scale_post = v_rt / np.maximum(m_rt, 1e-8)
    rt_draws = rng.gamma(shape=shape_post, scale=scale_post)
    return np.clip(rt_draws, 0.05, 10.0)


def run_b1_single(
    y_obs: np.ndarray, T_obs: np.ndarray, n_samples: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Run B1 Chain-Ladder nowcast + EpiEstim renewal R_t on one outbreak."""
    f_hat, f_se, phi_cell = _estimate_chainladder_params(T_obs)
    F_hat, _ = _factors_to_pmf(f_hat)

    f_draws = np.ones((n_samples, DELAY_MAX), dtype=np.float64)
    for d in range(DELAY_MAX):
        g_hat = f_hat[d] - 1.0
        if g_hat > 1e-4 and f_se[d] > 1e-6:
            sig_log = float(
                np.clip(np.sqrt(np.log(1.0 + (f_se[d] ** 2) / (g_hat ** 2 + 1e-4))), 0.0, 0.6)
            )
            z = rng.normal(0.0, sig_log, size=n_samples)
            f_draws[:, d] = 1.0 + g_hat * np.exp(z - 0.5 * sig_log ** 2)
        else:
            f_draws[:, d] = f_hat[d]

    F_draws, p_draws = _factors_to_pmf(f_draws)

    lags_all = np.minimum((T_HORIZON - 1) - np.arange(T_HORIZON), DELAY_MAX)
    y_pt = (y_obs.astype(np.float64) + 0.5) / (F_hat[lags_all] + 0.05)
    mu_ref = float(np.clip(np.median(y_pt[56:77]), 1.0, 1e7))

    y_completed = np.broadcast_to(y_obs.astype(np.float64)[None, :], (n_samples, T_HORIZON)).copy()

    for t in range(63, T_HORIZON):
        d_obs = (T_HORIZON - 1) - t
        y_t = float(y_obs[t])
        F_t = F_draws[:, d_obs]

        mu_loc = max(float(np.mean(y_pt[max(0, t - 7) : t])), 0.5) if t >= 1 else mu_ref
        alpha_0 = 1.0
        beta_0 = alpha_0 / max(mu_loc, 1.0)

        p_obs = p_draws[:, : d_obs + 1]
        hhi_obs = np.sum(p_obs ** 2, axis=1) / np.maximum(F_t ** 2, 1e-8)
        phi_obs_t = phi_cell / np.clip(hhi_obs, 0.05, 1.0)

        m_t = (y_t + alpha_0) / (F_t + beta_0)
        v_t = m_t / (F_t + beta_0) + (m_t ** 2) / phi_obs_t
        shape_mu = np.clip((m_t ** 2) / np.maximum(v_t, 1e-8), 0.2, 1e6)
        scale_mu = v_t / np.maximum(m_t, 1e-8)
        mu_t = rng.gamma(shape=shape_mu, scale=scale_mu)

        rem_mean = mu_t[:, None] * p_draws[:, d_obs + 1 :]
        rem_draws = _negbin_draws(rem_mean, phi_cell, rng)
        y_completed[:, t] = y_t + np.sum(rem_draws, axis=1)

    rt_draws = _epiestim_rt_draws(y_completed, rng)
    yfinal14_draws = y_completed[:, -14:]
    return rt_draws, yfinal14_draws


def run_b1_chainladder(
    y_obs: np.ndarray,
    T_obs: np.ndarray,
    n_samples: int = 300,
    seed: int = 20261202,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run B1_ChainLadder_Baseline over a batch of N outbreaks."""
    N = y_obs.shape[0]
    rt_samples = np.empty((N, n_samples, T_HORIZON), dtype=np.float32)
    yfinal14_samples = np.empty((N, n_samples, 14), dtype=np.float32)
    runtimes_ms = np.empty(N, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for i in range(N):
        t0 = time.perf_counter()
        r_s, y_s = run_b1_single(y_obs[i], T_obs[i], n_samples, rng)
        rt_samples[i] = r_s.astype(np.float32)
        yfinal14_samples[i] = y_s.astype(np.float32)
        runtimes_ms[i] = (time.perf_counter() - t0) * 1000.0

    return rt_samples, yfinal14_samples, runtimes_ms


def _update_results_json(out_path: str, key: str, metrics_dict: dict) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    data = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[key] = metrics_dict
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    npz_path = os.path.join(BENCH_DIR, "frozen_suite_700.npz")
    d = np.load(npz_path, allow_pickle=True)
    y_obs = d["y_obs"]
    T_obs = d["T_obs"]
    y_final = d["y_final"]
    Rt_true = d["Rt_true"]
    regime_names = d["regime_names"].astype(str)

    t0 = time.perf_counter()
    rt_samples, yfinal14_samples, runtimes_ms = run_b1_chainladder(
        y_obs, T_obs, n_samples=300, seed=20261202
    )
    elapsed = time.perf_counter() - t0

    res = evaluate_predictions(
        rt_true=Rt_true,
        regime_names=regime_names,
        rt_samples=rt_samples,
        yfinal14_samples=yfinal14_samples,
        yfinal14_true=y_final[:, -14:],
        runtimes_ms=runtimes_ms,
        method_name="B1_ChainLadder_Baseline",
    )
    out_json = os.path.join(STUDY_DIR, "results", "track_b_baselines.json")
    _update_results_json(out_json, "B1_ChainLadder_Baseline", res)

    ov = res["OVERALL"]
    print(
        f"[B1_ChainLadder_Baseline] 700 outbreaks in {elapsed:.2f}s "
        f"({ov['runtime_ms_per_outbreak']:.2f} ms/outbreak)"
    )
    print(
        f"  OVERALL: Rt84_WIS={ov['rt_full84_wis']:.4f} Rt84_Cov90={ov['rt_full84_cov90']:.3f} "
        f"| Rt14_WIS={ov['rt_recent14_wis']:.4f} Rt14_Cov90={ov['rt_recent14_cov90']:.3f} "
        f"| Brier={ov['p_rt_gt1_brier']:.4f} | NowLogWIS={ov['nowcast_log_wis']:.4f} NowCov90={ov['nowcast_cov90']:.3f}"
    )


if __name__ == "__main__":
    main()
