"""
Track B Baseline 2: B2_Triangle_Likelihood (Triangle-Calibrated Renewal MAP + Laplace + Student-t5 IS).

Receives BOTH `y_obs` (N, 84) and reporting triangle `T_obs` (N, 84, 22).
1. Empirically calibrates the delay PMF p_hat, completeness F_hat(83-t), weekday profile
   wd_hat, and cell-level Negative-Binomial overdispersion phi_cell directly from `T_obs`
   (without hardcoding any regime formulas).
2. Runs fast cubic B-spline filtered renewal MAP + central-difference Laplace Hessian +
   defensive Student-t_5 Importance Sampling (S = 300 resampled draws) over theta -> `rt_samples` (N, 300, 84).
3. Uses each posterior draw theta_s + filtered incidence I_hat[70..83] (and filtering variance)
   + empirical remaining completeness to simulate Negative-Binomial remaining reports
   (Y_final - y_obs) for t = 70..83, producing `yfinal14_samples` (N, 300, 14).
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
from scipy.optimize import minimize
from scipy.special import gammaln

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
    T_HORIZON,
    W_GI,
)

RHO_NOM: float = 0.30
LOG_I0_LO: float = LOG_I0_LOW
LOG_I0_HI: float = LOG_I0_HIGH

THETA_LO: np.ndarray = np.array(
    [LOG_RT_MIN] * N_SPLINE + [LOG_I0_LO, LOG_PHI_LOW], dtype=np.float64
)
THETA_HI: np.ndarray = np.array(
    [LOG_RT_MAX] * N_SPLINE + [LOG_I0_HI, LOG_PHI_HIGH], dtype=np.float64
)
THETA_SPAN: np.ndarray = THETA_HI - THETA_LO

_BTB_REG: np.ndarray = B_SPLINE.T @ B_SPLINE + 0.5 * np.eye(N_SPLINE)
_SPLINE_PROJ: np.ndarray = np.linalg.solve(_BTB_REG, B_SPLINE.T)
_W_REV: np.ndarray = W_GI[::-1].copy()
_W_REV_SQ: np.ndarray = _W_REV ** 2
_K_PRE: np.ndarray = np.arange(-GI_MAX, 0, dtype=np.float64)[None, :]


def _logit_to_theta(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Transform unconstrained z (..., 8) to bounded theta (..., 8) and log|det J|."""
    zc = np.clip(z, -20.0, 20.0)
    sig = 1.0 / (1.0 + np.exp(-zc))
    th = THETA_LO + THETA_SPAN * sig
    log_jac = np.sum(
        np.log(THETA_SPAN) + np.log(np.maximum(sig * (1.0 - sig), 1e-12)), axis=-1
    )
    return th, log_jac


def _theta_to_logit(th: np.ndarray) -> np.ndarray:
    u = np.clip((th - THETA_LO) / THETA_SPAN, 1e-5, 1.0 - 1e-5)
    return np.log(u / (1.0 - u))


def _calibrate_triangle(
    y_obs: np.ndarray, T_obs: np.ndarray, window: int = 35, tau: float = 14.0
):
    """
    Estimate empirical delay PMF p_hat, completeness F_t, weekday profile wd_hat,
    chain-ladder factor SEs, and observation dispersion phi_obs_t / phi_rem_t from T_obs.
    """
    T_mat = np.asarray(T_obs, dtype=np.float64)
    y_vec = np.asarray(y_obs, dtype=np.float64)
    cum = np.cumsum(T_mat, axis=-1)

    f_hat = np.ones(DELAY_MAX, dtype=np.float64)
    f_se = np.zeros(DELAY_MAX, dtype=np.float64)
    c_prior = 2.0
    resid_num = 0.0
    resid_den = 0.0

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

    inv_f = 1.0 / f_hat
    F_cl = np.empty(DELAY_MAX + 1, dtype=np.float64)
    F_cl[DELAY_MAX] = 1.0
    for d in range(DELAY_MAX - 1, -1, -1):
        F_cl[d] = F_cl[d + 1] * inv_f[d]
    F_cl = np.clip(F_cl, 1e-4, 1.0)
    p_hat = np.empty(DELAY_MAX + 1, dtype=np.float64)
    p_hat[0] = F_cl[0]
    p_hat[1:] = np.maximum(np.diff(F_cl), 0.0)
    p_hat /= np.maximum(p_hat.sum(), 1e-12)

    # Report-date weekday profile from completely observed diagonals r in 21..83
    rep_totals = np.zeros(T_HORIZON, dtype=np.float64)
    for d in range(DELAY_MAX + 1):
        rep_totals[d:] += T_mat[: T_HORIZON - d, d]
    idx_r = np.arange(21, T_HORIZON)
    wd_means = np.array(
        [np.mean(rep_totals[idx_r[idx_r % 7 == m]]) for m in range(7)], dtype=np.float64
    )
    grand = float(np.mean(wd_means))
    wd_hat = (wd_means + 2.0) / (grand + 2.0)
    wd_hat /= np.mean(wd_hat)
    wd_hat = np.clip(wd_hat, 0.25, 2.5)

    t_arr = np.arange(T_HORIZON)
    d_arr = np.arange(DELAY_MAX + 1)
    rep_mod = (t_arr[:, None] + d_arr[None, :]) % 7
    cell_w = p_hat[None, :] * wd_hat[rep_mod]
    w_bar = np.sum(cell_w, axis=1)
    obs_mask = (t_arr[:, None] + d_arr[None, :]) <= (T_HORIZON - 1)
    obs_mass = np.sum(cell_w * obs_mask, axis=1)
    F_t = np.clip(obs_mass / np.maximum(w_bar, 1e-8), 1e-3, 1.0)

    hhi_obs = np.sum((cell_w * obs_mask) ** 2, axis=1) / np.maximum(obs_mass ** 2, 1e-12)
    rem_mass = np.maximum(w_bar - obs_mass, 1e-12)
    hhi_rem = np.sum((cell_w * (~obs_mask)) ** 2, axis=1) / (rem_mass ** 2)

    y_des = y_vec / np.maximum(w_bar, 0.25)
    y_sm = np.convolve(np.pad(y_des, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
    mu_mat = y_sm[34:63, None] * cell_w[34:63, :]
    diff_mat = T_mat[34:63, :] - mu_mat
    num_mat = float(np.sum(diff_mat ** 2 - mu_mat))
    den_mat = float(np.sum(mu_mat ** 2))

    lam_k = 100.0
    kappa_0 = 1.0 / 30.0
    kappa_cell = float(
        np.clip(
            (0.5 * resid_num + 0.5 * num_mat + lam_k * kappa_0)
            / (0.5 * resid_den + 0.5 * den_mat + lam_k),
            1.0 / 120.0,
            1.0 / 3.0,
        )
    )
    phi_cell = 1.0 / kappa_cell

    phi_obs_t = phi_cell / np.clip(hhi_obs, 0.04, 1.0)
    phi_rem_t = phi_cell / np.clip(hhi_rem, 0.04, 1.0)
    return F_t, w_bar, f_hat, f_se, wd_hat, phi_obs_t, phi_rem_t


def _log_prior_theta(theta: np.ndarray) -> np.ndarray:
    c = theta[..., :N_SPLINE]
    lp = -0.5 * ((c[..., 0] - 0.02) / 0.34) ** 2
    for k in range(1, N_SPLINE):
        lp = lp - 0.5 * ((c[..., k] - 0.85 * c[..., k - 1]) / 0.30) ** 2
    return lp


def _eval_batch_logpost(
    z_batch: np.ndarray,
    y_obs: np.ndarray,
    c_obs: np.ndarray,
    phi_obs_t: np.ndarray,
    return_filter: bool = False,
):
    """Vectorized filtered NB renewal log-posterior over batch z (B, 8)."""
    z_b = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
    B = z_b.shape[0]
    th, log_jac = _logit_to_theta(z_b)
    log_post = _log_prior_theta(th) + log_jac

    c_sp = th[:, :N_SPLINE]
    Rt = np.exp(c_sp @ B_SPLINE.T)
    i0 = np.exp(th[:, 6])
    phi_proc = np.exp(th[:, 7])
    inv_phi_proc = 1.0 / phi_proc

    i_hist = np.empty((B, GI_MAX + T_HORIZON), dtype=np.float64)
    i_hist[:, :GI_MAX] = np.maximum(1.0, i0[:, None] * (Rt[:, 0:1] ** (_K_PRE / 4.8)))
    v_hist = np.zeros((B, GI_MAX + T_HORIZON), dtype=np.float64)

    if return_filter:
        v_post = np.empty((B, T_HORIZON), dtype=np.float64)

    for t in range(T_HORIZON):
        idx = GI_MAX + t
        lam_t = i_hist[:, t:idx] @ _W_REV
        var_lam_t = v_hist[:, t:idx] @ _W_REV_SQ
        mu_I = np.maximum(Rt[:, t] * lam_t, 1e-6)
        var_mu_I = (Rt[:, t] ** 2) * (1.0 + inv_phi_proc) * var_lam_t + mu_I + (mu_I ** 2) * inv_phi_proc

        ct = float(c_obs[t])
        yt = float(y_obs[t])
        inv_phi_ot = 1.0 / float(phi_obs_t[t])

        y_hat = np.maximum(ct * mu_I, 1e-8)
        V_t = (ct ** 2) * (1.0 + inv_phi_ot) * var_mu_I + y_hat + (y_hat ** 2) * inv_phi_ot
        r_t = np.clip((y_hat ** 2) / np.maximum(V_t - y_hat, 1e-8), 0.2, 1e6)

        log_post += gammaln(yt + r_t) - gammaln(r_t) + r_t * np.log(r_t / (r_t + y_hat))
        if yt > 0.0:
            log_post += yt * np.log(y_hat / (r_t + y_hat))

        w_obs = np.clip(((ct ** 2) * var_mu_I) / np.maximum(V_t, 1e-12), 0.0, 1.0)
        i_hat_t = np.maximum((1.0 - w_obs) * mu_I + w_obs * (yt / ct), 1e-3)
        v_post_t = (1.0 - w_obs) * var_mu_I
        i_hist[:, idx] = i_hat_t
        v_hist[:, idx] = v_post_t
        if return_filter:
            v_post[:, t] = v_post_t

    if return_filter:
        return log_post, th, Rt, i_hist[:, GI_MAX:], v_post
    return log_post


def _warm_start_theta(y_obs: np.ndarray, c_obs: np.ndarray) -> np.ndarray:
    y_adj = np.maximum(y_obs / np.maximum(c_obs, 1e-3), 0.5)
    y_sm = np.convolve(np.pad(y_adj, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    y_pad = np.concatenate([np.full(GI_MAX, y_sm[0]), y_sm])
    lam = np.array([max(float(y_pad[t : t + GI_MAX] @ _W_REV), 0.5) for t in range(T_HORIZON)])
    rt_rough = np.empty(T_HORIZON, dtype=np.float64)
    for t in range(T_HORIZON):
        a, b = max(0, t - 3), min(T_HORIZON, t + 4)
        rt_rough[t] = (np.sum(y_sm[a:b]) + 1.0) / (np.sum(lam[a:b]) + 1.0)
    log_rt = np.clip(np.log(np.maximum(rt_rough, 0.2)), LOG_RT_MIN, LOG_RT_MAX)
    c_init = np.clip(_SPLINE_PROJ @ log_rt, LOG_RT_MIN + 0.05, LOG_RT_MAX - 0.05)
    log_i0_init = float(
        np.clip(np.log(max(np.mean(y_sm[:4]), 15.0)), LOG_I0_LO + 0.1, LOG_I0_HI - 0.1)
    )
    log_phi_init = float(np.log(22.0))
    return np.concatenate([c_init, [log_i0_init, log_phi_init]])


def run_b2_single(
    y_obs: np.ndarray, T_obs: np.ndarray, n_samples: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Run B2 Triangle-Calibrated Renewal MAP + Laplace + Student-t5 IS on one outbreak."""
    F_t, w_bar, f_hat, f_se, wd_hat, phi_obs_t, phi_rem_t = _calibrate_triangle(y_obs, T_obs)
    c_obs = np.maximum(RHO_NOM * w_bar * F_t, 1e-4)

    th0 = _warm_start_theta(y_obs, c_obs)
    z0 = _theta_to_logit(th0)
    eps_fd = 1e-4
    eye8 = np.eye(8, dtype=np.float64)

    def obj_and_grad(z: np.ndarray):
        Z = np.empty((17, 8), dtype=np.float64)
        Z[0] = z
        Z[1:9] = z[None, :] + eps_fd * eye8
        Z[9:17] = z[None, :] - eps_fd * eye8
        lp = _eval_batch_logpost(Z, y_obs, c_obs, phi_obs_t, return_filter=False)
        f0 = -lp[0]
        grad = -(lp[1:9] - lp[9:17]) / (2.0 * eps_fd)
        return float(f0), grad

    res = minimize(
        obj_and_grad,
        z0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "ftol": 1e-9, "gtol": 1e-4},
    )
    z_map = np.clip(res.x, -12.0, 12.0)

    # Vectorized 129-point central-difference Hessian at z_map
    h_hess = 5e-3
    pts = [z_map]
    for i in range(8):
        e_i = eye8[i] * h_hess
        pts.append(z_map + e_i)
        pts.append(z_map - e_i)
    for i in range(8):
        for j in range(i + 1, 8):
            e_i = eye8[i] * h_hess
            e_j = eye8[j] * h_hess
            pts.append(z_map + e_i + e_j)
            pts.append(z_map + e_i - e_j)
            pts.append(z_map - e_i + e_j)
            pts.append(z_map - e_i - e_j)
    pts_arr = np.stack(pts, axis=0)
    lp_hess = _eval_batch_logpost(pts_arr, y_obs, c_obs, phi_obs_t, return_filter=False)

    f0 = -lp_hess[0]
    H = np.zeros((8, 8), dtype=np.float64)
    idx_p = 1
    for i in range(8):
        fp = -lp_hess[idx_p]
        fm = -lp_hess[idx_p + 1]
        H[i, i] = (fp - 2.0 * f0 + fm) / (h_hess ** 2)
        idx_p += 2
    for i in range(8):
        for j in range(i + 1, 8):
            fpp, fpm, fmp, fmm = -lp_hess[idx_p : idx_p + 4]
            hij = (fpp - fpm - fmp + fmm) / (4.0 * (h_hess ** 2))
            H[i, j] = hij
            H[j, i] = hij
            idx_p += 4

    eigvals, eigvecs = np.linalg.eigh(0.5 * (H + H.T))
    eigvals_safe = np.clip(eigvals, 0.25, 1e5)
    cov = (eigvecs / eigvals_safe[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    L_cov = np.linalg.cholesky(cov + 1e-6 * np.eye(8))

    # Defensive Student-t_5 Importance Sampling (80% main + 20% 2x scale)
    M_is = 1024
    df = 5.0
    n_main = int(0.8 * M_is)
    scales = np.ones(M_is, dtype=np.float64)
    scales[n_main:] = 2.0

    g_draws = rng.normal(0.0, 1.0, size=(M_is, 8))
    chi_draws = rng.chisquare(df, size=M_is)
    t_std = g_draws / np.sqrt(chi_draws[:, None] / df)
    z_prop = z_map[None, :] + (t_std @ L_cov.T) * scales[:, None]

    L_inv = np.linalg.inv(L_cov)
    log_det_L = float(np.sum(np.log(np.diag(L_cov))))
    d_dim = 8.0
    c_t5 = (
        gammaln(0.5 * (df + d_dim))
        - gammaln(0.5 * df)
        - 0.5 * d_dim * np.log(df * np.pi)
        - log_det_L
    )

    whitened = (z_prop - z_map[None, :]) @ L_inv.T
    maha_sq = np.sum(whitened ** 2, axis=1)
    lq1 = c_t5 - 0.5 * (df + d_dim) * np.log1p(maha_sq / df)
    lq2 = c_t5 - d_dim * np.log(2.0) - 0.5 * (df + d_dim) * np.log1p(maha_sq / (4.0 * df))
    log_q = np.logaddexp(np.log(0.8) + lq1, np.log(0.2) + lq2)

    lp_prop, _, Rt_prop, I_hat_prop, v_post_prop = _eval_batch_logpost(
        z_prop, y_obs, c_obs, phi_obs_t, return_filter=True
    )

    log_w = lp_prop - log_q
    log_w = np.where(np.isfinite(log_w), log_w, -1e12)
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w_sum = np.sum(w)
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        w = np.full(M_is, 1.0 / M_is)
    else:
        w /= w_sum

    # Systematic resampling to S draws
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n_samples)
    u = u0 + np.arange(n_samples) / n_samples
    idx_res = np.searchsorted(cdf, u)

    rt_draws = Rt_prop[idx_res]
    I_14 = I_hat_prop[idx_res, -14:]
    v_14 = v_post_prop[idx_res, -14:]

    shape_I = np.clip((I_14 ** 2) / np.maximum(v_14, 1e-8), 0.3, 1e6)
    scale_I = np.maximum(v_14, 1e-8) / np.maximum(I_14, 1e-8)
    I_14_draw = rng.gamma(shape=shape_I, scale=scale_I)

    # Propagate chain-ladder completeness estimation uncertainty for remaining reports t=70..83
    f_draws = np.ones((n_samples, DELAY_MAX), dtype=np.float64)
    for d in range(DELAY_MAX):
        g_hat = f_hat[d] - 1.0
        if g_hat > 1e-4 and f_se[d] > 1e-6:
            sig_log = float(
                np.clip(np.sqrt(np.log(1.0 + (f_se[d] ** 2) / (g_hat ** 2 + 1e-4))), 0.0, 0.6)
            )
            z_f = rng.normal(0.0, sig_log, size=n_samples)
            f_draws[:, d] = 1.0 + g_hat * np.exp(z_f - 0.5 * sig_log ** 2)
        else:
            f_draws[:, d] = f_hat[d]
    inv_fd = 1.0 / np.maximum(f_draws, 1.0)
    rev_cum = np.cumprod(inv_fd[:, ::-1], axis=-1)[:, ::-1]
    F_cl_draws = np.clip(np.concatenate([rev_cum, np.ones((n_samples, 1))], axis=1), 1e-4, 1.0)
    p_draws = np.empty_like(F_cl_draws)
    p_draws[:, 0] = F_cl_draws[:, 0]
    p_draws[:, 1:] = np.maximum(np.diff(F_cl_draws, axis=1), 0.0)
    p_draws /= np.maximum(p_draws.sum(axis=1, keepdims=True), 1e-12)

    t14 = np.arange(70, T_HORIZON)
    d_arr = np.arange(DELAY_MAX + 1)
    rep_mod14 = (t14[:, None] + d_arr[None, :]) % 7
    obs_mask14 = (t14[:, None] + d_arr[None, :]) <= (T_HORIZON - 1)
    cell_w14 = p_draws[:, None, :] * wd_hat[rep_mod14][None, :, :]
    rem_mass14 = np.sum(cell_w14 * (~obs_mask14)[None, :, :], axis=-1)

    mu_rem = np.maximum(RHO_NOM * rem_mass14 * I_14_draw, 0.0)
    phi_rem_14 = phi_rem_t[-14:][None, :]

    rem_sim = np.zeros_like(mu_rem)
    pos = mu_rem > 1e-12
    if np.any(pos):
        mu_p = mu_rem[pos]
        phi_p = np.broadcast_to(phi_rem_14, mu_rem.shape)[pos]
        p_nb = np.clip(phi_p / (phi_p + mu_p), 1e-9, 1.0 - 1e-9)
        rem_sim[pos] = rng.negative_binomial(n=phi_p, p=p_nb)

    yfinal14_draws = y_obs[-14:][None, :] + rem_sim
    return rt_draws, yfinal14_draws


def run_b2_likelihood(
    y_obs: np.ndarray,
    T_obs: np.ndarray,
    n_samples: int = 300,
    seed: int = 20261203,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run B2_Triangle_Likelihood over a batch of N outbreaks."""
    N = y_obs.shape[0]
    rt_samples = np.empty((N, n_samples, T_HORIZON), dtype=np.float32)
    yfinal14_samples = np.empty((N, n_samples, 14), dtype=np.float32)
    runtimes_ms = np.empty(N, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for i in range(N):
        t0 = time.perf_counter()
        r_s, y_s = run_b2_single(y_obs[i], T_obs[i], n_samples, rng)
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
    rt_samples, yfinal14_samples, runtimes_ms = run_b2_likelihood(
        y_obs, T_obs, n_samples=300, seed=20261203
    )
    elapsed = time.perf_counter() - t0

    res = evaluate_predictions(
        rt_true=Rt_true,
        regime_names=regime_names,
        rt_samples=rt_samples,
        yfinal14_samples=yfinal14_samples,
        yfinal14_true=y_final[:, -14:],
        runtimes_ms=runtimes_ms,
        method_name="B2_Triangle_Likelihood",
    )
    out_json = os.path.join(STUDY_DIR, "results", "track_b_baselines.json")
    _update_results_json(out_json, "B2_Triangle_Likelihood", res)

    ov = res["OVERALL"]
    print(
        f"[B2_Triangle_Likelihood] 700 outbreaks in {elapsed:.2f}s "
        f"({ov['runtime_ms_per_outbreak']:.2f} ms/outbreak)"
    )
    print(
        f"  OVERALL: Rt84_WIS={ov['rt_full84_wis']:.4f} Rt84_Cov90={ov['rt_full84_cov90']:.3f} "
        f"| Rt14_WIS={ov['rt_recent14_wis']:.4f} Rt14_Cov90={ov['rt_recent14_cov90']:.3f} "
        f"| Brier={ov['p_rt_gt1_brier']:.4f} | NowLogWIS={ov['nowcast_log_wis']:.4f} NowCov90={ov['nowcast_cov90']:.3f}"
    )


if __name__ == "__main__":
    main()
