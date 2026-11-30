"""
Full Bayesian Joint MCMC Gold Baseline (MCMC_Joint_Gold).

Genuine 4-chain Preconditioned Hamiltonian Monte Carlo (HMC) with dual-averaging
step-size adaptation and staged diagonal mass-matrix adaptation over the joint
104-dimensional unconstrained posterior:
  - theta (8D): spline log-Rt coefficients c0..c5, log_I0, log_phi_proc
  - delay/reporting nuisance psi (12D): 4 time-varying delay mean knots (t=0,28,56,83),
    log_sd_rel, 6 symmetric zero-sum Helmert weekday log-contrasts, log_phi_obs
  - latent daily incidence log_I[0..83] (84D): exact renewal NegBin process

Uses exact renewal Negative-Binomial log-likelihood + exact cell-by-cell
right-truncated reporting-triangle Negative-Binomial log-likelihood (NO Laplace
approximation, NO chain-ladder plug-in shortcut), with exact PyTorch autograd
including custom differentiable incomplete gamma (`DiffGammainc`).

Posterior predictive samples of Y_final14 are drawn jointly from the exact
Negative-Binomial predictive distribution over unobserved lags d > 83 - t.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import norm, rankdata
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
SBI_DIR = os.path.join(STUDY_DIR, "sbi")
REAL_DIR = os.path.join(STUDY_DIR, "real_data")
RES_DIR = os.path.join(STUDY_DIR, "results")

for p in (BENCH_DIR, THIS_DIR, SBI_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import compute_brier_and_ece, compute_wis_11, empirical_coverage, evaluate_predictions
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
    extract_triangle_features,
    theta_to_Rt,
)

DTYPE = torch.float64
RHO_NOM: float = 0.30

# Bounds for unconstrained -> constrained transforms
THETA_LO_NP = np.array([LOG_RT_MIN] * N_SPLINE + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float64)
THETA_HI_NP = np.array([LOG_RT_MAX] * N_SPLINE + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float64)
THETA_SPAN_NP = THETA_HI_NP - THETA_LO_NP

LOG_M_LO, LOG_M_HI = math.log(0.8), math.log(14.0)
LOG_SDREL_LO, LOG_SDREL_HI = math.log(0.25), math.log(1.20)
LOG_PHIO_LO, LOG_PHIO_HI = math.log(3.0), math.log(120.0)

# Precomputed basis & geometry
B_T = torch.tensor(B_SPLINE, dtype=DTYPE)
W_REV_T = torch.tensor(W_GI[::-1].copy(), dtype=DTYPE)
K_PRE_T = torch.arange(-GI_MAX, 0, dtype=DTYPE)
EDGES_T = torch.arange(0, DELAY_MAX + 2, dtype=DTYPE)

# Orthonormal 7x6 zero-sum Helmert basis for weekday log-effects
_H7 = np.zeros((7, 6), dtype=np.float64)
for _j in range(6):
    _H7[: _j + 1, _j] = 1.0
    _H7[_j + 1, _j] = -(_j + 1.0)
    _H7[:, _j] /= np.linalg.norm(_H7[:, _j])
H7_NP = _H7
H7_T = torch.tensor(H7_NP, dtype=DTYPE)

# 4-knot linear interpolation weights for time-varying delay distribution on t=0..83
_DELAY_KNOTS = np.array([0.0, 28.0, 56.0, 83.0], dtype=np.float64)
W_KNOT_NP = np.zeros((T_HORIZON, 4), dtype=np.float64)
for _t in range(T_HORIZON):
    for _k in range(3):
        if _DELAY_KNOTS[_k] <= _t <= _DELAY_KNOTS[_k + 1]:
            _alpha = (_t - _DELAY_KNOTS[_k]) / (_DELAY_KNOTS[_k + 1] - _DELAY_KNOTS[_k])
            W_KNOT_NP[_t, _k] = 1.0 - _alpha
            W_KNOT_NP[_t, _k + 1] = _alpha
            break
W_KNOT_T = torch.tensor(W_KNOT_NP, dtype=DTYPE)

_T_GRID, _D_GRID = np.meshgrid(np.arange(T_HORIZON), np.arange(DELAY_MAX + 1), indexing="ij")
MASK_OBS_NP = (_T_GRID + _D_GRID) <= (T_HORIZON - 1)
OBS_T = torch.tensor(_T_GRID[MASK_OBS_NP], dtype=torch.long)
OBS_D = torch.tensor(_D_GRID[MASK_OBS_NP], dtype=torch.long)
OBS_WD = torch.tensor((_T_GRID[MASK_OBS_NP] + _D_GRID[MASK_OBS_NP]) % 7, dtype=torch.long)

DIM_TOTAL: int = 104  # 8 theta + 4 delay_knots + 1 sd_rel + 6 weekday + 1 phi_obs + 84 log_I
PARAM_LABELS: Tuple[str, ...] = (
    "c0", "c1", "c2", "c3", "c4", "c5", "log_I0", "log_phi_proc",
    "log_m0", "log_m1", "log_m2", "log_m3", "log_sd_rel",
    "u_wd0", "u_wd1", "u_wd2", "u_wd3", "u_wd4", "u_wd5", "log_phi_obs",
)

THETA_LO_T = torch.tensor(THETA_LO_NP, dtype=DTYPE)
THETA_HI_T = torch.tensor(THETA_HI_NP, dtype=DTYPE)
THETA_SPAN_T = THETA_HI_T - THETA_LO_T


class DiffGammainc(torch.autograd.Function):
    """Differentiable regularized lower incomplete gamma P(a, x)."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, x)
        return torch.igamma(a, x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        a, x = ctx.saved_tensors
        grad_a = grad_x = None
        if ctx.needs_input_grad[0]:
            eps = 1e-6
            a_lo = torch.clamp(a - eps, min=1e-4)
            da = (torch.igamma(a + eps, x) - torch.igamma(a_lo, x)) / (a + eps - a_lo)
            raw_ga = grad_out * da
            grad_a = raw_ga.sum(dim=-1, keepdim=True) if da.shape != a.shape else raw_ga
        if ctx.needs_input_grad[1]:
            x_safe = torch.clamp(x, min=1e-12)
            log_dx = (a - 1.0) * torch.log(x_safe) - x_safe - torch.lgamma(a)
            dx = torch.where(x > 0, torch.exp(log_dx), torch.zeros_like(x))
            grad_x = grad_out * dx
        return grad_a, grad_x


def _make_logpost_grad_fn(T_obs_np: np.ndarray):
    """Create vectorized 104D log-posterior + exact gradient evaluator for one triangle."""
    y_all = T_obs_np[MASK_OBS_NP].astype(np.float64)
    nz = y_all > 0.0
    y_all_t = torch.tensor(y_all, dtype=DTYPE)
    y_nz_t = torch.tensor(y_all[nz], dtype=DTYPE)
    has_nz = bool(np.any(nz))

    def eval_fn(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_req = q.detach().requires_grad_(True)

        # 1. Structural epidemic parameters theta (8D)
        z_th = torch.clamp(q_req[:, :8], -18.0, 18.0)
        sig_th = torch.sigmoid(z_th)
        th = THETA_LO_T + THETA_SPAN_T * sig_th
        lp = torch.sum(
            torch.log(THETA_SPAN_T) + torch.log(torch.clamp(sig_th * (1.0 - sig_th), min=1e-12)),
            dim=-1,
        )
        c_sp = th[:, :N_SPLINE]
        lp = lp - 0.5 * ((c_sp[:, 0] - 0.02) / 0.34) ** 2
        lp = lp - 0.5 * torch.sum(((c_sp[:, 1:] - 0.85 * c_sp[:, :-1]) / 0.30) ** 2, dim=-1)

        Rt = torch.exp(c_sp @ B_T.T)
        i0 = torch.exp(th[:, 6])
        phi_proc = torch.exp(th[:, 7])

        # 2. Latent daily incidence I[0..83] (84D) & exact renewal NegBin likelihood
        u_I = torch.clamp(q_req[:, 20:104], -5.0, 16.0)
        I_lat = torch.exp(u_I)
        i_pre = torch.clamp(i0[:, None] * (Rt[:, 0:1] ** (K_PRE_T[None, :] / 4.8)), min=1.0)
        i_full = torch.cat([i_pre, I_lat], dim=1)
        windows = i_full[:, :-1].unfold(1, GI_MAX, 1)  # (C, 84, 14)
        lam = torch.einsum("ctg,g->ct", windows, W_REV_T)
        mu_I = torch.clamp(Rt * lam, min=1e-6)

        phi_p = phi_proc[:, None]
        lp_proc = (
            torch.lgamma(I_lat + phi_p)
            - torch.lgamma(phi_p)
            - torch.lgamma(I_lat + 1.0)
            + phi_p * torch.log(phi_p / (phi_p + mu_I))
            + I_lat * torch.log(mu_I / (phi_p + mu_I))
            + u_I
        )
        lp = lp + lp_proc.sum(dim=-1)

        # 3. Time-varying discretized Gamma delay knots (4D) + sd_rel (1D)
        z_m = torch.clamp(q_req[:, 8:12], -15.0, 15.0)
        sig_m = torch.sigmoid(z_m)
        log_m = LOG_M_LO + (LOG_M_HI - LOG_M_LO) * sig_m
        lp = lp + torch.sum(
            math.log(LOG_M_HI - LOG_M_LO) + torch.log(torch.clamp(sig_m * (1.0 - sig_m), min=1e-12)),
            dim=-1,
        )
        lp = lp - 0.5 * ((log_m[:, 0] - math.log(3.5)) / 0.70) ** 2
        lp = lp - 0.5 * torch.sum(((log_m[:, 1:] - log_m[:, :-1]) / 0.45) ** 2, dim=-1)
        m_k = torch.exp(log_m)

        z_sd = torch.clamp(q_req[:, 12], -15.0, 15.0)
        sig_sd = torch.sigmoid(z_sd)
        log_sdrel = LOG_SDREL_LO + (LOG_SDREL_HI - LOG_SDREL_LO) * sig_sd
        lp = lp + math.log(LOG_SDREL_HI - LOG_SDREL_LO) + torch.log(
            torch.clamp(sig_sd * (1.0 - sig_sd), min=1e-12)
        )
        lp = lp - 0.5 * ((log_sdrel - math.log(0.55)) / 0.35) ** 2
        sd_k = torch.exp(log_sdrel)[:, None] * m_k

        shape_k = torch.clamp((m_k / torch.clamp(sd_k, min=1e-3)) ** 2, min=0.2)
        scale_k = (torch.clamp(sd_k, min=1e-3) ** 2) / torch.clamp(m_k, min=1e-3)
        x_k = torch.clamp(EDGES_T[None, None, :] / scale_k[:, :, None], 0.0, 1e6)
        cdf_k = DiffGammainc.apply(shape_k[:, :, None], x_k)
        p_k = torch.clamp(cdf_k[:, :, 1:] - cdf_k[:, :, :-1], min=1e-12)
        p_k = p_k / p_k.sum(dim=-1, keepdim=True)
        p_td = torch.einsum("tk,ckd->ctd", W_KNOT_T, p_k)  # (C, 84, 22)

        # 4. Symmetric zero-sum weekday reporting multipliers (6D)
        u_wd = q_req[:, 13:19]
        lp = lp - 0.5 * torch.sum((u_wd / 0.40) ** 2, dim=-1)
        v_wd = u_wd @ H7_T.T
        w_wd = 7.0 * torch.softmax(v_wd, dim=-1)

        # 5. Cell-level NegBin observation overdispersion phi_obs (1D)
        z_po = torch.clamp(q_req[:, 19], -15.0, 15.0)
        sig_po = torch.sigmoid(z_po)
        log_po = LOG_PHIO_LO + (LOG_PHIO_HI - LOG_PHIO_LO) * sig_po
        lp = lp + math.log(LOG_PHIO_HI - LOG_PHIO_LO) + torch.log(
            torch.clamp(sig_po * (1.0 - sig_po), min=1e-12)
        )
        phi_obs = torch.exp(log_po)[:, None]

        # 6. Exact cell-by-cell right-truncated triangle NegBin log-likelihood
        mu_cells = torch.clamp(
            RHO_NOM * I_lat[:, OBS_T] * p_td[:, OBS_T, OBS_D] * w_wd[:, OBS_WD], min=1e-8
        )
        lp_obs = (
            phi_obs * torch.log(phi_obs / (phi_obs + mu_cells))
            + y_all_t[None, :] * torch.log(mu_cells / (phi_obs + mu_cells))
        ).sum(dim=-1)
        if has_nz:
            lp_obs = lp_obs + (torch.lgamma(y_nz_t[None, :] + phi_obs) - torch.lgamma(phi_obs)).sum(
                dim=-1
            )
        lp = lp + lp_obs

        grad = torch.autograd.grad(lp.sum(), q_req)[0]
        return lp.detach(), grad.detach()

    return eval_fn


def decode_unconstrained(q_np: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode unconstrained MCMC draws (..., 104) into constrained parameters."""
    z_th = np.clip(q_np[..., :8], -18.0, 18.0)
    sig_th = 1.0 / (1.0 + np.exp(-z_th))
    th = THETA_LO_NP + THETA_SPAN_NP * sig_th
    Rt = np.exp(th[..., :N_SPLINE] @ B_SPLINE.T)

    z_m = np.clip(q_np[..., 8:12], -15.0, 15.0)
    log_m = LOG_M_LO + (LOG_M_HI - LOG_M_LO) / (1.0 + np.exp(-z_m))
    m_k = np.exp(log_m)

    z_sd = np.clip(q_np[..., 12], -15.0, 15.0)
    log_sdrel = LOG_SDREL_LO + (LOG_SDREL_HI - LOG_SDREL_LO) / (1.0 + np.exp(-z_sd))
    sdrel = np.exp(log_sdrel)

    u_wd = q_np[..., 13:19]
    v_wd = u_wd @ H7_NP.T
    v_wd = v_wd - np.max(v_wd, axis=-1, keepdims=True)
    w_wd = 7.0 * np.exp(v_wd) / np.sum(np.exp(v_wd), axis=-1, keepdims=True)

    z_po = np.clip(q_np[..., 19], -15.0, 15.0)
    log_po = LOG_PHIO_LO + (LOG_PHIO_HI - LOG_PHIO_LO) / (1.0 + np.exp(-z_po))
    phi_obs = np.exp(log_po)

    I_lat = np.exp(np.clip(q_np[..., 20:104], -5.0, 16.0))
    return {
        "theta": th,
        "Rt": Rt,
        "m_k": m_k,
        "sdrel": sdrel,
        "w_wd": w_wd,
        "phi_obs": phi_obs,
        "I_lat": I_lat,
    }


def vehtari_split_rhat_ess(chains: np.ndarray) -> Tuple[float, float, float]:
    """
    Vehtari et al. (2021) rank-normalized split-Rhat (max of bulk and folded),
    Bulk ESS, and Tail ESS for a 2D array `chains` of shape (n_chains, n_draws).
    """
    M, N = chains.shape
    half = N // 2
    sp = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    Ms, S = sp.shape

    def _raw_rhat_ess(arr: np.ndarray) -> Tuple[float, float]:
        m_means = arr.mean(axis=1)
        B = S * float(np.var(m_means, ddof=1))
        W = float(np.mean(np.var(arr, axis=1, ddof=1)))
        if W <= 1e-18:
            return 1.0, float(Ms * S)
        var_plus = ((S - 1.0) / S) * W + B / S
        rhat = math.sqrt(max(var_plus / W, 1.0))

        acov = np.zeros((Ms, S), dtype=np.float64)
        nfft = 1 << (2 * S - 1).bit_length()
        for m in range(Ms):
            x = arr[m] - m_means[m]
            f = np.fft.rfft(x, n=nfft)
            acov[m] = np.fft.irfft(f * np.conj(f), n=nfft)[:S] / S
        rho = 1.0 - (W - acov.mean(axis=0)) / max(var_plus, 1e-18)
        rho[0] = 1.0

        tau = -1.0
        prev_p = np.inf
        for k in range(0, S - 1, 2):
            p_k = float(rho[k] + rho[k + 1])
            if p_k <= 0.0:
                break
            p_k = min(p_k, prev_p)
            prev_p = p_k
            tau += 2.0 * p_k
        return rhat, float((Ms * S) / max(tau, 1.0))

    flat = sp.reshape(-1)
    ranks = rankdata(flat, method="average")
    z = norm.ppf((ranks - 0.375) / (len(flat) + 0.25)).reshape(Ms, S)
    rh_bulk, ess_bulk = _raw_rhat_ess(z)

    med = float(np.median(flat))
    ranks_f = rankdata(np.abs(sp - med).reshape(-1), method="average")
    zf = norm.ppf((ranks_f - 0.375) / (len(flat) + 0.25)).reshape(Ms, S)
    rh_fold, _ = _raw_rhat_ess(zf)

    q05, q95 = np.quantile(flat, [0.05, 0.95])
    _, ess_05 = _raw_rhat_ess((sp <= q05).astype(np.float64))
    _, ess_95 = _raw_rhat_ess((sp >= q95).astype(np.float64))
    return max(rh_bulk, rh_fold), float(ess_bulk), float(min(ess_05, ess_95))


def _sample_nowcast_predictive(
    T_obs_np: np.ndarray,
    dec_sub: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Draw joint posterior predictive Y_final14 samples (S, 14) from exact
    NegBin predictive distributions over unobserved cells (t=70..83, d > 83-t).
    """
    from simulator import discretized_gamma_delay

    m_k = dec_sub["m_k"]       # (S, 4)
    sdrel = dec_sub["sdrel"]   # (S,)
    w_wd = dec_sub["w_wd"]     # (S, 7)
    phi_obs = dec_sub["phi_obs"]  # (S,)
    I_lat = dec_sub["I_lat"]   # (S, 84)
    S = I_lat.shape[0]

    sd_k = sdrel[:, None] * m_k
    p_k = discretized_gamma_delay(m_k, sd_k, max_d=DELAY_MAX)  # (S, 4, 22)
    p_14 = np.einsum("tk,skd->std", W_KNOT_NP[70:84], p_k)     # (S, 14, 22)

    t14 = np.arange(70, T_HORIZON)
    d_arr = np.arange(DELAY_MAX + 1)
    unobs_mask = (t14[:, None] + d_arr[None, :]) > (T_HORIZON - 1)  # (14, 22)
    rep_mod14 = (t14[:, None] + d_arr[None, :]) % 7

    mu_14 = RHO_NOM * I_lat[:, 70:84, None] * p_14 * w_wd[:, rep_mod14]
    mu_unobs = mu_14 * unobs_mask[None, :, :]

    rem_cells = np.zeros_like(mu_unobs)
    pos = mu_unobs > 1e-12
    if np.any(pos):
        mu_p = mu_unobs[pos]
        phi_p = np.broadcast_to(phi_obs[:, None, None], mu_unobs.shape)[pos]
        p_nb = np.clip(phi_p / (phi_p + mu_p), 1e-9, 1.0 - 1e-9)
        rem_cells[pos] = rng.negative_binomial(n=phi_p, p=p_nb)

    y_obs_14 = T_obs_np[70:84].sum(axis=-1)
    return y_obs_14[None, :] + rem_cells.sum(axis=-1)


def run_mcmc_single(
    T_obs_np: np.ndarray,
    n_chains: int = 4,
    n_warmup: int = 400,
    n_draws: int = 400,
    n_out_samples: int = 400,
    leapfrog_steps: int = 12,
    seed: int = 20261299,
) -> Dict[str, Any]:
    """Run 4-chain Preconditioned Joint HMC on one outbreak triangle."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    eval_fn = _make_logpost_grad_fn(T_obs_np)

    # Warm-start via 80-step Adam from smoothed empirical incidence
    y_row = T_obs_np.sum(axis=1).astype(np.float64)
    est_I = np.maximum(y_row / RHO_NOM, 5.0)
    est_I_sm = np.convolve(np.pad(est_I, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    q_init = torch.zeros((1, DIM_TOTAL), dtype=DTYPE)
    q_init[0, 20:104] = torch.tensor(np.log(est_I_sm), dtype=DTYPE)

    opt_q = q_init.clone().detach()
    m_adam = torch.zeros_like(q_init)
    v_adam = torch.zeros_like(q_init)
    for step in range(1, 81):
        _, gr = eval_fn(opt_q)
        g = -gr
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9 ** step)
        v_hat = v_adam / (1.0 - 0.999 ** step)
        opt_q = (opt_q - 0.08 * m_hat / (torch.sqrt(v_hat) + 1e-8)).detach()

    # Overdispersed 4-chain starting positions around warm-start
    q = opt_q.repeat(n_chains, 1) + 0.25 * torch.randn((n_chains, DIM_TOTAL), dtype=DTYPE)
    inv_mass = torch.ones(DIM_TOTAL, dtype=DTYPE)
    sqrt_mass = 1.0 / torch.sqrt(inv_mass)

    eps = 0.05
    log_eps = math.log(eps)
    log_eps_bar = log_eps
    mu_da = math.log(10.0 * eps)
    h_da = 0.0
    target_acc = 0.75

    w_count = 0
    w_mean = torch.zeros(DIM_TOTAL, dtype=DTYPE)
    w_m2 = torch.zeros(DIM_TOTAL, dtype=DTYPE)

    lp, grad = eval_fn(q)
    draws = np.empty((n_chains, n_draws, DIM_TOTAL), dtype=np.float64)
    acc_sum = 0.0
    n_divergent = 0

    for it in range(n_warmup + n_draws):
        p0 = torch.randn((n_chains, DIM_TOTAL), dtype=DTYPE) * sqrt_mass
        q_cur, p_cur, lp_cur, grad_cur = q, p0, lp, grad

        L_cur = leapfrog_steps if it < n_warmup else int(rng.integers(leapfrog_steps - 2, leapfrog_steps + 3))
        q_new = q_cur.clone()
        p_new = p_cur + 0.5 * eps * grad_cur
        g_new = grad_cur
        for l_idx in range(L_cur):
            q_new = q_new + eps * (p_new * inv_mass)
            lp_new, g_new = eval_fn(q_new)
            if l_idx < L_cur - 1:
                p_new = p_new + eps * g_new
        p_new = p_new + 0.5 * eps * g_new

        H_cur = -lp_cur + 0.5 * torch.sum((p_cur ** 2) * inv_mass, dim=-1)
        H_new = -lp_new + 0.5 * torch.sum((p_new ** 2) * inv_mass, dim=-1)
        dH = H_new - H_cur
        log_acc = torch.clamp(-dH, max=0.0)
        acc_prob = torch.where(torch.isfinite(log_acc), torch.exp(log_acc), torch.zeros_like(log_acc))
        accept = torch.rand(n_chains, dtype=DTYPE) < acc_prob

        q = torch.where(accept[:, None], q_new, q_cur)
        lp = torch.where(accept, lp_new, lp_cur)
        grad = torch.where(accept[:, None], g_new, grad_cur)

        if it < n_warmup:
            mean_acc = float(acc_prob.mean())
            w_t = 1.0 / (it + 11.0)
            h_da = (1.0 - w_t) * h_da + w_t * (target_acc - mean_acc)
            log_eps = mu_da - math.sqrt(it + 1.0) / 0.05 * h_da
            eta_da = (it + 1.0) ** (-0.75)
            log_eps_bar = eta_da * log_eps + (1.0 - eta_da) * log_eps_bar
            eps = float(np.clip(math.exp(log_eps), 1e-4, 0.5))

            if (75 <= it < 175) or (175 <= it < 325):
                for c_i in range(n_chains):
                    w_count += 1
                    delta = q[c_i] - w_mean
                    w_mean = w_mean + delta / w_count
                    w_m2 = w_m2 + delta * (q[c_i] - w_mean)
            if it in (175, 325) and w_count > 20:
                var_est = w_m2 / max(w_count - 1, 1)
                inv_mass = torch.clamp(var_est, min=1e-4, max=10.0)
                inv_mass = inv_mass / torch.mean(inv_mass)
                sqrt_mass = 1.0 / torch.sqrt(inv_mass)
                w_count = 0
                w_mean.zero_()
                w_m2.zero_()
                mu_da = math.log(10.0 * eps)
                h_da = 0.0
            if it == n_warmup - 1:
                eps = float(np.clip(math.exp(log_eps_bar), 1e-4, 0.5))
        else:
            draws[:, it - n_warmup, :] = q.numpy()
            acc_sum += float(acc_prob.mean())
            n_divergent += int(torch.sum((~torch.isfinite(dH)) | (dH > 500.0)).item())

    # Decode full chains for diagnostics
    dec_full = decode_unconstrained(draws)  # fields shape (C, n_draws, ...)
    rhats: List[float] = []
    bess: List[float] = []
    tess: List[float] = []
    per_param: Dict[str, Dict[str, float]] = {}

    for j, pname in enumerate(PARAM_LABELS):
        arr = dec_full["theta"][:, :, j] if j < 8 else draws[:, :, j]
        rh, be, te = vehtari_split_rhat_ess(arr)
        rhats.append(rh)
        bess.append(be)
        tess.append(te)
        per_param[pname] = {"split_rhat": rh, "bulk_ess": be, "tail_ess": te}

    # Also check R_recent14 mean diagnostic
    r_rec14 = np.mean(dec_full["Rt"][:, :, -14:], axis=-1)
    rh_r14, be_r14, te_r14 = vehtari_split_rhat_ess(r_rec14)
    per_param["R_recent14_mean"] = {"split_rhat": rh_r14, "bulk_ess": be_r14, "tail_ess": te_r14}

    # Strided posterior subsample (n_out_samples across the 4 chains)
    total_draws = n_chains * n_draws
    stride = max(1, total_draws // n_out_samples)
    flat_draws = np.swapaxes(draws, 0, 1).reshape(total_draws, DIM_TOTAL)
    sub_draws = flat_draws[::stride][:n_out_samples]
    dec_sub = decode_unconstrained(sub_draws)

    yf14_draws = _sample_nowcast_predictive(T_obs_np, dec_sub, rng)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    #Diagnostics across the 8 structural theta + 12 reporting/delay nuisance params
    diag = {
        "n_chains": n_chains,
        "n_warmup": n_warmup,
        "n_draws_per_chain": n_draws,
        "total_posterior_draws": total_draws,
        "step_size_final": float(eps),
        "acceptance_rate": float(acc_sum / n_draws),
        "n_divergent_transitions": int(n_divergent),
        "max_split_rhat_all20": float(max(rhats)),
        "max_split_rhat_theta8": float(max(rhats[:8])),
        "median_split_rhat_all20": float(np.median(rhats)),
        "min_bulk_ess_all20": float(min(bess)),
        "median_bulk_ess_all20": float(np.median(bess)),
        "min_tail_ess_all20": float(min(tess)),
        "median_tail_ess_all20": float(np.median(tess)),
        "r_recent14_split_rhat": float(rh_r14),
        "r_recent14_bulk_ess": float(be_r14),
        "r_recent14_tail_ess": float(te_r14),
        "per_param": per_param,
    }

    return {
        "rt_samples": dec_sub["Rt"].astype(np.float32),
        "theta_samples": dec_sub["theta"].astype(np.float32),
        "yfinal14_samples": yf14_draws.astype(np.float32),
        "diagnostics": diag,
        "runtime_ms": float(runtime_ms),
    }


def _worker_run(task: Tuple[int, np.ndarray, int]) -> Tuple[int, Dict[str, Any]]:
    idx, T_obs_np, seed = task
    out = run_mcmc_single(T_obs_np, seed=seed)
    return idx, out


def run_mcmc_batch(
    T_obs_batch: np.ndarray,
    n_workers: int = 12,
    base_seed: int = 20261299,
    label: str = "batch",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]], np.ndarray]:
    """Run MCMC_Joint_Gold over a batch of N outbreaks using ProcessPoolExecutor."""
    N = T_obs_batch.shape[0]
    tasks = [(i, T_obs_batch[i], base_seed + i * 17) for i in range(N)]
    results: List[Optional[Dict[str, Any]]] = [None] * N

    t_start = time.perf_counter()
    if n_workers <= 1 or N == 1:
        for i, T_mat, sd in tasks:
            _, out = _worker_run((i, T_mat, sd))
            results[i] = out
            print(
                f"  [{label}] {i+1:02d}/{N:02d} | {out['runtime_ms']/1000:.1f}s "
                f"| maxRhat={out['diagnostics']['max_split_rhat_all20']:.3f} "
                f"| minESS={out['diagnostics']['min_bulk_ess_all20']:.0f} "
                f"| acc={out['diagnostics']['acceptance_rate']:.3f}",
                flush=True,
            )
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx, out in ex.map(_worker_run, tasks):
                results[idx] = out
                done += 1
                if done % 10 == 0 or done == N:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{label}] completed {done}/{N} in {elapsed:.1f}s "
                        f"| last maxRhat={out['diagnostics']['max_split_rhat_all20']:.3f} "
                        f"| minESS={out['diagnostics']['min_bulk_ess_all20']:.0f}",
                        flush=True,
                    )

    rt_samples = np.stack([r["rt_samples"] for r in results], axis=0)
    yf14_samples = np.stack([r["yfinal14_samples"] for r in results], axis=0)
    theta_samples = np.stack([r["theta_samples"] for r in results], axis=0)
    runtimes_ms = np.array([r["runtime_ms"] for r in results], dtype=np.float64)
    diags = [r["diagnostics"] for r in results]
    return rt_samples, yf14_samples, theta_samples, diags, runtimes_ms


def summarize_diagnostics(diags: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize split-Rhat, ESS, and acceptance rates across outbreaks."""
    max_rhat_all = np.array([d["max_split_rhat_all20"] for d in diags])
    max_rhat_th8 = np.array([d["max_split_rhat_theta8"] for d in diags])
    med_rhat = np.array([d["median_split_rhat_all20"] for d in diags])
    min_bess = np.array([d["min_bulk_ess_all20"] for d in diags])
    med_bess = np.array([d["median_bulk_ess_all20"] for d in diags])
    min_tess = np.array([d["min_tail_ess_all20"] for d in diags])
    med_tess = np.array([d["median_tail_ess_all20"] for d in diags])
    acc = np.array([d["acceptance_rate"] for d in diags])
    divs = np.array([d["n_divergent_transitions"] for d in diags])
    r14_rh = np.array([d["r_recent14_split_rhat"] for d in diags])
    r14_be = np.array([d["r_recent14_bulk_ess"] for d in diags])

    return {
        "n_outbreaks": len(diags),
        "n_chains": int(diags[0]["n_chains"]),
        "n_warmup": int(diags[0]["n_warmup"]),
        "n_draws_per_chain": int(diags[0]["n_draws_per_chain"]),
        "total_posterior_draws_per_outbreak": int(diags[0]["total_posterior_draws"]),
        "acceptance_rate_mean": float(np.mean(acc)),
        "acceptance_rate_median": float(np.median(acc)),
        "max_split_rhat_all20_median": float(np.median(max_rhat_all)),
        "max_split_rhat_all20_p95": float(np.quantile(max_rhat_all, 0.95)),
        "max_split_rhat_all20_max": float(np.max(max_rhat_all)),
        "frac_max_rhat_all20_le_1_05": float(np.mean(max_rhat_all <= 1.05)),
        "max_split_rhat_theta8_median": float(np.median(max_rhat_th8)),
        "max_split_rhat_theta8_p95": float(np.quantile(max_rhat_th8, 0.95)),
        "frac_max_rhat_theta8_le_1_05": float(np.mean(max_rhat_th8 <= 1.05)),
        "median_split_rhat_median": float(np.median(med_rhat)),
        "min_bulk_ess_median": float(np.median(min_bess)),
        "min_bulk_ess_min": float(np.min(min_bess)),
        "median_bulk_ess_median": float(np.median(med_bess)),
        "min_tail_ess_median": float(np.median(min_tess)),
        "min_tail_ess_min": float(np.min(min_tess)),
        "median_tail_ess_median": float(np.median(med_tess)),
        "r_recent14_split_rhat_median": float(np.median(r14_rh)),
        "r_recent14_split_rhat_p95": float(np.quantile(r14_rh, 0.95)),
        "r_recent14_bulk_ess_median": float(np.median(r14_be)),
        "total_divergent_transitions": int(np.sum(divs)),
    }


def _score_rki_nat(
    rt_samples: np.ndarray,
    rt_retro_med: np.ndarray,
    yf14_samples: np.ndarray,
    yf14_21d: np.ndarray,
    yf14_all: np.ndarray,
    runtimes_ms: np.ndarray,
) -> Dict[str, Any]:
    rt_med = np.median(rt_samples, axis=1)
    rt_sw = np.swapaxes(rt_samples, 1, 2)
    rev_err84 = rt_med - rt_retro_med
    rev_err14 = rev_err84[:, -14:]
    p_gt1 = np.mean(np.mean(rt_samples[:, :, -7:], axis=2) > 1.0, axis=1)
    ev_gt1 = (np.mean(rt_retro_med[:, -7:], axis=1) > 1.0).astype(np.float64)
    brier_retro, ece_retro = compute_brier_and_ece(p_gt1, ev_gt1, n_bins=5)

    out: Dict[str, Any] = {
        "n_windows": int(rt_samples.shape[0]),
        "rev_rt84_mae": float(np.mean(np.abs(rev_err84))),
        "rev_rt84_wis": float(np.mean(compute_wis_11(rt_sw, rt_retro_med))),
        "rev_rt84_cov90": float(np.mean(empirical_coverage(rt_sw, rt_retro_med, 0.90))),
        "rev_rt14_mae": float(np.mean(np.abs(rev_err14))),
        "rev_rt14_bias": float(np.mean(rev_err14)),
        "rev_rt14_wis": float(np.mean(compute_wis_11(rt_sw[:, -14:, :], rt_retro_med[:, -14:]))),
        "rev_rt14_cov90": float(np.mean(empirical_coverage(rt_sw[:, -14:, :], rt_retro_med[:, -14:], 0.90))),
        "rev_p_gt1_agree": float(np.mean((p_gt1 >= 0.5) == (ev_gt1 >= 0.5))),
        "rev_p_gt1_brier": float(brier_retro),
        "rev_p_gt1_ece": float(ece_retro),
        "runtime_ms_per_window": float(np.mean(runtimes_ms)),
        "runtime_sec_per_window": float(np.mean(runtimes_ms) / 1000.0),
    }

    yf_med = np.median(yf14_samples, axis=1)
    yf_sw = np.swapaxes(yf14_samples, 1, 2)
    log_sw = np.log1p(np.maximum(yf_sw, 0.0))
    log_med = np.log1p(np.maximum(yf_med, 0.0))
    for tag, truth in (("21d", yf14_21d), ("all", yf14_all)):
        rel_mae = np.mean(np.abs(yf_med - truth), axis=1) / np.maximum(np.mean(truth, axis=1), 1.0)
        log_tr = np.log1p(np.maximum(truth, 0.0))
        out[f"nowcast_{tag}_rel_mae"] = float(np.mean(rel_mae))
        out[f"nowcast_{tag}_log_bias"] = float(np.mean(log_med - log_tr))
        out[f"nowcast_{tag}_log_wis"] = float(np.mean(compute_wis_11(log_sw, log_tr)))
        out[f"nowcast_{tag}_cov90"] = float(np.mean(empirical_coverage(yf_sw, truth, 0.90)))
        out[f"nowcast_{tag}_cov50"] = float(np.mean(empirical_coverage(yf_sw, truth, 0.50)))
    return out


def _run_matched_comparators_syn(
    y_sub: np.ndarray,
    T_sub: np.ndarray,
    rt_true_sub: np.ndarray,
    yf14_true_sub: np.ndarray,
    reg_sub: np.ndarray,
) -> Dict[str, Any]:
    from track_b_chainladder import run_b1_chainladder
    from track_b_likelihood import run_b2_likelihood
    from track_b_models import StructuredSurveillanceJointNPE

    out: Dict[str, Any] = {}
    rt_b1, yf_b1, ms_b1 = run_b1_chainladder(y_sub, T_sub, n_samples=300, seed=20261202)
    out["B1_ChainLadder_Baseline"] = evaluate_predictions(
        rt_true=rt_true_sub, regime_names=reg_sub, rt_samples=rt_b1,
        yfinal14_samples=yf_b1, yfinal14_true=yf14_true_sub, runtimes_ms=ms_b1,
        method_name="B1_ChainLadder_Baseline",
    )

    rt_b2, yf_b2, ms_b2 = run_b2_likelihood(y_sub, T_sub, n_samples=300, seed=20261203)
    out["B2_Triangle_Likelihood"] = evaluate_predictions(
        rt_true=rt_true_sub, regime_names=reg_sub, rt_samples=rt_b2,
        yfinal14_samples=yf_b2, yfinal14_true=yf14_true_sub, runtimes_ms=ms_b2,
        method_name="B2_Triangle_Likelihood",
    )

    b5_ckpt = os.path.join(SBI_DIR, "checkpoints_b", "B5_Structured_Surveillance_NPE_Tri.pt")
    if os.path.exists(b5_ckpt):
        b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
        b5.load_state_dict(torch.load(b5_ckpt, map_location="cpu", weights_only=True))
        b5.eval()
        tri_f = extract_triangle_features(y_sub, T_sub)
        # Warmup
        _ = b5.sample_joint(y_sub[:2].astype(np.float32), tri_f[:2], num_samples=300)
        torch.manual_seed(20261291)
        ms_b5 = np.empty(len(y_sub), dtype=np.float64)
        rt_l, yf_l = [], []
        for i in range(len(y_sub)):
            t0 = time.perf_counter()
            fi = extract_triangle_features(y_sub[i], T_sub[i])[None, :]
            th_i, _, yf_i, _ = b5.sample_joint(y_sub[i : i + 1].astype(np.float32), fi, num_samples=300)
            rt_i = theta_to_Rt(th_i)
            ms_b5[i] = (time.perf_counter() - t0) * 1000.0
            rt_l.append(rt_i)
            yf_l.append(yf_i)
        out["B5_Structured_Surveillance_NPE_Tri"] = evaluate_predictions(
            rt_true=rt_true_sub, regime_names=reg_sub,
            rt_samples=np.concatenate(rt_l, axis=0),
            yfinal14_samples=np.concatenate(yf_l, axis=0),
            yfinal14_true=yf14_true_sub, runtimes_ms=ms_b5,
            method_name="B5_Structured_Surveillance_NPE_Tri",
        )
    return out


def _run_matched_comparators_rki(
    y_nat: np.ndarray,
    T_nat: np.ndarray,
    rt_retro: np.ndarray,
    yf21: np.ndarray,
    yfall: np.ndarray,
) -> Dict[str, Any]:
    from track_b_chainladder import run_b1_chainladder
    from track_b_likelihood import run_b2_likelihood
    from track_b_models import StructuredSurveillanceJointNPE

    out: Dict[str, Any] = {}
    rt_b1, yf_b1, ms_b1 = run_b1_chainladder(y_nat, T_nat, n_samples=300, seed=20261252)
    out["B1_ChainLadder_Baseline"] = _score_rki_nat(rt_b1, rt_retro, yf_b1, yf21, yfall, ms_b1)

    rt_b2, yf_b2, ms_b2 = run_b2_likelihood(y_nat, T_nat, n_samples=300, seed=20261253)
    out["B2_Triangle_Likelihood"] = _score_rki_nat(rt_b2, rt_retro, yf_b2, yf21, yfall, ms_b2)

    b5_ckpt = os.path.join(SBI_DIR, "checkpoints_b", "B5_Structured_Surveillance_NPE_Tri.pt")
    if os.path.exists(b5_ckpt):
        b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
        b5.load_state_dict(torch.load(b5_ckpt, map_location="cpu", weights_only=True))
        b5.eval()
        tri_f = extract_triangle_features(y_nat, T_nat)
        _ = b5.sample_joint(y_nat[:2].astype(np.float32), tri_f[:2], num_samples=300)
        # Use identical batched call + seed 20261251 as real_data/eval_rki_all.py so Table 5 == Table 6
        torch.manual_seed(20261251)
        t0_bat = time.perf_counter()
        th_bat, _, yf_bat, _ = b5.sample_joint(y_nat.astype(np.float32), tri_f.astype(np.float32), num_samples=300)
        rt_bat = theta_to_Rt(th_bat)
        dt_bat_ms = np.full(len(y_nat), (time.perf_counter() - t0_bat) * 1000.0 / len(y_nat), dtype=np.float64)
        out["B5_Structured_Surveillance_NPE_Tri"] = _score_rki_nat(
            rt_bat, rt_retro, yf_bat, yf21, yfall, dt_bat_ms
        )
    return out


def run_uncontended_timing_audit(
    y_sub: np.ndarray, T_sub: np.ndarray, y_nat: np.ndarray, T_nat: np.ndarray
) -> Dict[str, Any]:
    """Apples-to-apples isolated single-thread (1-thread HMC vs 1-thread B5) & 6-thread B5 timing audit."""
    from track_b_models import StructuredSurveillanceJointNPE

    b5_ckpt = os.path.join(SBI_DIR, "checkpoints_b", "B5_Structured_Surveillance_NPE_Tri.pt")
    b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
    b5.load_state_dict(torch.load(b5_ckpt, map_location="cpu", weights_only=True))
    b5.eval()

    cases = [
        ("R0_idx0", y_sub[0], T_sub[0], 20261300),
        ("R1_idx10", y_sub[10], T_sub[10], 20261310),
        ("RKI_win0", y_nat[0], T_nat[0], 20261400),
    ]
    prev_nt = torch.get_num_threads()

    # 1-thread isolated serial MCMC + B5
    torch.set_num_threads(1)
    hmc_ms_list, b5_1t_list = [], []
    # Warmup B5 1-thread
    _ = theta_to_Rt(b5.sample_joint(y_sub[:1].astype(np.float32), extract_triangle_features(y_sub[0], T_sub[0])[None, :], num_samples=300)[0])
    for _, y_c, T_c, sd_c in cases:
        t0 = time.perf_counter()
        fi = extract_triangle_features(y_c, T_c)[None, :]
        _ = theta_to_Rt(b5.sample_joint(y_c[None, :].astype(np.float32), fi, num_samples=300)[0])
        b5_1t_list.append((time.perf_counter() - t0) * 1000.0)
        res_m = run_mcmc_single(T_c, n_chains=4, n_warmup=400, n_draws=400, n_out_samples=300, seed=sd_c)
        hmc_ms_list.append(res_m["runtime_ms"])

    # 6-thread isolated B5
    torch.set_num_threads(6)
    b5_6t_list = []
    _ = theta_to_Rt(b5.sample_joint(y_sub[:1].astype(np.float32), extract_triangle_features(y_sub[0], T_sub[0])[None, :], num_samples=300)[0])
    for _, y_c, T_c, _ in cases:
        t0 = time.perf_counter()
        fi = extract_triangle_features(y_c, T_c)[None, :]
        _ = theta_to_Rt(b5.sample_joint(y_c[None, :].astype(np.float32), fi, num_samples=300)[0])
        b5_6t_list.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_nt)

    hmc_mean = float(np.mean(hmc_ms_list))
    b5_1t_mean = float(np.mean(b5_1t_list))
    b5_6t_mean = float(np.mean(b5_6t_list))
    return {
        "n_cases": len(cases),
        "cases": [c[0] for c in cases],
        "hmc_1thread_ms_per_case": hmc_ms_list,
        "hmc_1thread_mean_ms": hmc_mean,
        "b5_1thread_ms_per_case": b5_1t_list,
        "b5_1thread_mean_ms": b5_1t_mean,
        "b5_6thread_ms_per_case": b5_6t_list,
        "b5_6thread_mean_ms": b5_6t_mean,
        "speedup_1t_vs_1t": float(hmc_mean / b5_1t_mean),
        "speedup_6t_vs_1t": float(hmc_mean / b5_6t_mean),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCMC_Joint_Gold baseline")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes")
    parser.add_argument("--n-per-regime", type=int, default=10, help="Stratified outbreaks per regime")
    parser.add_argument("--pilot-one", action="store_true", help="Benchmark 1 outbreak only")
    parser.add_argument("--refresh-comparators-and-timing", action="store_true", help="Refresh B5 matched comparators + isolated 1-thread timing audit on existing MCMC JSON")
    args = parser.parse_args()

    bench = np.load(os.path.join(BENCH_DIR, "frozen_suite_700.npz"), allow_pickle=True)
    if args.refresh_comparators_and_timing:
        out_path = os.path.join(RES_DIR, "mcmc_gold_results.json")
        payload = json.load(open(out_path, "r", encoding="utf-8"))
        sub_indices = payload["synthetic_70_subset"]["indices"]
        y_sub = bench["y_obs"][sub_indices]
        T_sub = bench["T_obs"][sub_indices]
        rt_true_sub = bench["Rt_true"][sub_indices]
        yf14_true_sub = bench["y_final"][sub_indices, -14:]
        reg_sub = bench["regime_names"][sub_indices].astype(str)

        rki = np.load(os.path.join(REAL_DIR, "rki_panels.npz"), allow_pickle=True)
        T_nat = rki["nat_T_obs"]
        y_nat = rki["nat_y_obs"]
        yf21_nat = rki["nat_y_fin_21d"][:, -14:]
        yfall_nat = rki["nat_y_fin_all"][:, -14:]
        rt_retro_nat = rki["nat_rt_retro_med"]

        payload["synthetic_70_subset"]["matched_comparators"] = _run_matched_comparators_syn(
            y_sub, T_sub, rt_true_sub, yf14_true_sub, reg_sub
        )
        payload["rki_national_14"]["matched_comparators"] = _run_matched_comparators_rki(
            y_nat, T_nat, rt_retro_nat, yf21_nat, yfall_nat
        )
        payload["uncontended_timing_audit"] = run_uncontended_timing_audit(y_sub, T_sub, y_nat, T_nat)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("Refreshed B5 matched comparators and uncontended timing audit:", payload["uncontended_timing_audit"])
        return
    if args.pilot_one:
        out = run_mcmc_single(bench["T_obs"][0], seed=20261299)
        print("Pilot 1 outbreak diagnostics:", json.dumps(out["diagnostics"], indent=2))
        print(f"Runtime: {out['runtime_ms']/1000.0:.2f}s")
        return

    # Deterministic stratified indices: first `n_per_regime` outbreaks per regime R0..R6
    reg_all = bench["regime_names"].astype(str)
    sub_indices: List[int] = []
    for reg in REGIMES:
        idx_r = np.where(reg_all == reg)[0][: args.n_per_regime]
        sub_indices.extend([int(x) for x in idx_r])
    sub_idx_arr = np.array(sub_indices, dtype=np.int64)

    T_sub = bench["T_obs"][sub_idx_arr]
    y_sub = bench["y_obs"][sub_idx_arr]
    rt_true_sub = bench["Rt_true"][sub_idx_arr]
    yf14_true_sub = bench["y_final"][sub_idx_arr, -14:]
    reg_sub = reg_all[sub_idx_arr]

    print(f"[MCMC_Joint_Gold] Running {len(sub_idx_arr)} stratified benchmark outbreaks (workers={args.workers})...", flush=True)
    t0_syn = time.perf_counter()
    rt_syn, yf14_syn, th_syn, diags_syn, ms_syn = run_mcmc_batch(
        T_sub, n_workers=args.workers, base_seed=20261299, label="SYN70"
    )
    elapsed_syn = time.perf_counter() - t0_syn

    mcmc_syn_eval = evaluate_predictions(
        rt_true=rt_true_sub,
        regime_names=reg_sub,
        rt_samples=rt_syn,
        yfinal14_samples=yf14_syn,
        yfinal14_true=yf14_true_sub,
        runtimes_ms=ms_syn,
        method_name="MCMC_Joint_Gold",
    )
    mcmc_syn_diag = summarize_diagnostics(diags_syn)
    matched_syn = _run_matched_comparators_syn(y_sub, T_sub, rt_true_sub, yf14_true_sub, reg_sub)

    # National DE RKI 14 windows
    rki = np.load(os.path.join(REAL_DIR, "rki_panels.npz"), allow_pickle=True)
    T_nat = rki["nat_T_obs"]
    y_nat = rki["nat_y_obs"]
    rt_retro_nat = rki["nat_rt_retro_med"]
    yf21_nat = rki["nat_y_fin_21d"][:, -14:]
    yfall_nat = rki["nat_y_fin_all"][:, -14:]
    nat_dates = [str(x) for x in rki["nat_as_of_dates"]]

    print(f"[MCMC_Joint_Gold] Running {len(T_nat)} National DE RKI windows (workers={args.workers})...", flush=True)
    t0_rki = time.perf_counter()
    rt_nat, yf14_nat, th_nat, diags_nat, ms_nat = run_mcmc_batch(
        T_nat, n_workers=args.workers, base_seed=20269901, label="RKI14"
    )
    elapsed_rki = time.perf_counter() - t0_rki

    mcmc_nat_eval = _score_rki_nat(rt_nat, rt_retro_nat, yf14_nat, yf21_nat, yfall_nat, ms_nat)
    mcmc_nat_diag = summarize_diagnostics(diags_nat)
    matched_rki = _run_matched_comparators_rki(y_nat, T_nat, rt_retro_nat, yf21_nat, yfall_nat)

    # Per-outbreak compact records for downstream matched tables
    per_outbreak_syn = []
    for k, orig_idx in enumerate(sub_indices):
        rt_med_k = np.median(rt_syn[k], axis=0)
        yf_med_k = np.median(yf14_syn[k], axis=0)
        rt_sw_k = rt_syn[k].T
        yf_sw_k = yf14_syn[k].T
        per_outbreak_syn.append({
            "suite_index": int(orig_idx),
            "regime": str(reg_sub[k]),
            "runtime_ms": float(ms_syn[k]),
            "runtime_sec": float(ms_syn[k] / 1000.0),
            "rt84_mae": float(np.mean(np.abs(rt_med_k - rt_true_sub[k]))),
            "rt84_wis": float(np.mean(compute_wis_11(rt_sw_k, rt_true_sub[k]))),
            "rt84_cov90": float(np.mean(empirical_coverage(rt_sw_k, rt_true_sub[k], 0.90))),
            "rt14_mae": float(np.mean(np.abs(rt_med_k[-14:] - rt_true_sub[k, -14:]))),
            "rt14_wis": float(np.mean(compute_wis_11(rt_sw_k[-14:], rt_true_sub[k, -14:]))),
            "rt14_cov90": float(np.mean(empirical_coverage(rt_sw_k[-14:], rt_true_sub[k, -14:], 0.90))),
            "nowcast_rel_mae": float(np.mean(np.abs(yf_med_k - yf14_true_sub[k])) / max(float(np.mean(yf14_true_sub[k])), 1.0)),
            "nowcast_log_wis": float(np.mean(compute_wis_11(np.log1p(np.maximum(yf_sw_k, 0.0)), np.log1p(np.maximum(yf14_true_sub[k], 0.0))))),
            "nowcast_cov90": float(np.mean(empirical_coverage(yf_sw_k, yf14_true_sub[k], 0.90))),
            "diagnostics": diags_syn[k],
        })

    per_window_rki = []
    for k in range(len(T_nat)):
        rt_med_k = np.median(rt_nat[k], axis=0)
        yf_med_k = np.median(yf14_nat[k], axis=0)
        rt_sw_k = rt_nat[k].T
        yf_sw_k = yf14_nat[k].T
        per_window_rki.append({
            "window_index": int(k),
            "as_of_date": nat_dates[k],
            "runtime_ms": float(ms_nat[k]),
            "runtime_sec": float(ms_nat[k] / 1000.0),
            "rev_rt84_mae": float(np.mean(np.abs(rt_med_k - rt_retro_nat[k]))),
            "rev_rt14_wis": float(np.mean(compute_wis_11(rt_sw_k[-14:], rt_retro_nat[k, -14:]))),
            "nowcast_21d_log_wis": float(np.mean(compute_wis_11(np.log1p(np.maximum(yf_sw_k, 0.0)), np.log1p(np.maximum(yf21_nat[k], 0.0))))),
            "nowcast_all_log_wis": float(np.mean(compute_wis_11(np.log1p(np.maximum(yf_sw_k, 0.0)), np.log1p(np.maximum(yfall_nat[k], 0.0))))),
            "nowcast_21d_cov90": float(np.mean(empirical_coverage(yf_sw_k, yf21_nat[k], 0.90))),
            "nowcast_all_cov90": float(np.mean(empirical_coverage(yf_sw_k, yfall_nat[k], 0.90))),
            "diagnostics": diags_nat[k],
        })

    payload = {
        "method": "MCMC_Joint_Gold",
        "sampler_spec": {
            "algorithm": "4-chain Preconditioned Joint HMC (Dual-Averaging + 2-Stage Diagonal Mass Matrix)",
            "dim_total": DIM_TOTAL,
            "dim_structural_theta": 8,
            "dim_nuisance_psi": 12,
            "dim_latent_incidence": 84,
            "n_chains": 4,
            "n_warmup": 400,
            "n_draws_per_chain": 400,
            "leapfrog_steps": 12,
            "n_posterior_samples_evaluated": 400,
            "parallel_workers": args.workers,
        },
        "synthetic_70_subset": {
            "n_outbreaks": len(sub_indices),
            "n_per_regime": args.n_per_regime,
            "indices": sub_indices,
            "wall_clock_sec": float(elapsed_syn),
            "per_outbreak_runtime_ms_mean": float(np.mean(ms_syn)),
            "per_outbreak_runtime_ms_median": float(np.median(ms_syn)),
            "per_outbreak_runtime_sec_mean": float(np.mean(ms_syn) / 1000.0),
            "mcmc_diagnostics": mcmc_syn_diag,
            "MCMC_Joint_Gold": mcmc_syn_eval,
            "matched_comparators": matched_syn,
            "per_outbreak": per_outbreak_syn,
        },
        "rki_national_14": {
            "n_windows": len(T_nat),
            "as_of_dates": nat_dates,
            "wall_clock_sec": float(elapsed_rki),
            "per_window_runtime_ms_mean": float(np.mean(ms_nat)),
            "per_window_runtime_ms_median": float(np.median(ms_nat)),
            "per_window_runtime_sec_mean": float(np.mean(ms_nat) / 1000.0),
            "mcmc_diagnostics": mcmc_nat_diag,
            "MCMC_Joint_Gold": mcmc_nat_eval,
            "matched_comparators": matched_rki,
            "per_window": per_window_rki,
        },
        "combined_diagnostics": summarize_diagnostics(diags_syn + diags_nat),
    }

    os.makedirs(RES_DIR, exist_ok=True)
    out_path = os.path.join(RES_DIR, "mcmc_gold_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full MCMC Gold results to {out_path}", flush=True)

    ov = mcmc_syn_eval["OVERALL"]
    print(
        f"[SYN70 MCMC_Joint_Gold] Rt84_MAE={ov['rt_full84_mae']:.4f} Rt84_WIS={ov['rt_full84_wis']:.4f} Rt84_C90={ov['rt_full84_cov90']:.3f} | "
        f"Rt14_MAE={ov['rt_recent14_mae']:.4f} Rt14_WIS={ov['rt_recent14_wis']:.4f} Rt14_C90={ov['rt_recent14_cov90']:.3f} | "
        f"Brier={ov['p_rt_gt1_brier']:.4f} | NC_rMAE={ov['nowcast_rel_mae']:.4f} NC_lWIS={ov['nowcast_log_wis']:.4f} NC_C90={ov['nowcast_cov90']:.3f} | "
        f"t={ov['runtime_ms_per_outbreak']/1000:.1f}s/outbreak"
    )
    for cname, cres in matched_syn.items():
        cov = cres["OVERALL"]
        print(
            f"[SYN70 {cname:<34s}] Rt84_WIS={cov['rt_full84_wis']:.4f} Rt14_WIS={cov['rt_recent14_wis']:.4f} "
            f"NC_lWIS={cov['nowcast_log_wis']:.4f} NC_C90={cov['nowcast_cov90']:.3f} | t={cov['runtime_ms_per_outbreak']:.1f}ms"
        )
    print(
        f"[RKI14 MCMC_Joint_Gold] RevRt84_WIS={mcmc_nat_eval['rev_rt84_wis']:.4f} RevRt14_WIS={mcmc_nat_eval['rev_rt14_wis']:.4f} | "
        f"NC21_rMAE={mcmc_nat_eval['nowcast_21d_rel_mae']:.4f} NC21_lWIS={mcmc_nat_eval['nowcast_21d_log_wis']:.4f} NC21_C90={mcmc_nat_eval['nowcast_21d_cov90']:.3f} | "
        f"NCall_lWIS={mcmc_nat_eval['nowcast_all_log_wis']:.4f} NCall_C90={mcmc_nat_eval['nowcast_all_cov90']:.3f} | "
        f"t={mcmc_nat_eval['runtime_sec_per_window']:.1f}s/win"
    )


if __name__ == "__main__":
    main()
