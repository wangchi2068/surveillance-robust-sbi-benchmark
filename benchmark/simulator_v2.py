"""
Version-2 benchmark suite: common-random-number regime design.

Differences from `simulator.py` (which defines the frozen v1 suite and is left
byte-identical so that v1 results stay reproducible):

1. Common random numbers (CRN). One batch of latent epidemics is generated and
   every reporting regime is applied to the same I_t. The weekday phase and the
   freeze positions are drawn from one shared stream as well, so they coincide
   across regimes. The negative-binomial count noise is drawn independently per
   regime, because rejection sampling consumes a regime-dependent number of
   variates and cannot be coupled exactly; regime contrasts are therefore
   paired on the latent epidemic and on the systematic mechanism, not on the
   count noise.
2. Single-factor regimes. Delay step, holiday freeze, delay drift,
   ascertainment shift, weekday pattern and observation overdispersion enter
   separately, so that a combined regime is the sum of measured parts rather
   than an unidentifiable bundle.
3. Severity grids. The delay step and the freeze duration each have three
   levels, which gives a response curve instead of a single point.
4. Truth families outside the estimator hypothesis class. Two R_t families
   (piecewise-constant with one intervention, and log-linear with seasonal
   modulation) are not in the span of the 6-function cubic B-spline basis used
   by every spline estimator, so the cost of that assumption is measurable.

The v1 suite remains the archived benchmark; this module generates a separate
file and never modifies `frozen_suite_700.npz`.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from simulator import (  # noqa: E402
    B_SPLINE,
    DELAY_MAX,
    GI_MAX,
    LOG_I0_HIGH,
    LOG_I0_LOW,
    LOG_PHI_HIGH,
    LOG_PHI_LOW,
    LOG_RT_MAX,
    LOG_RT_MIN,
    MAX_DAILY_I,
    MIN_TOTAL_I,
    T_HORIZON,
    TRUNC_MASK,
    W_GI,
    W_GI_MISSPEC,
    WEEKDAY_BASE,
    discretized_gamma_delay,
)

N_PER_REGIME_V2: int = 100
SEED_V2: int = 20270101


@dataclass(frozen=True)
class TriangleSpec:
    """Reporting-mechanism parameters for one regime."""

    delay: str = "stationary"          # stationary | drift | step
    delay_base: float = 3.5
    delay_sd_ratio: float = 1.9 / 3.5
    step_delta: float = 0.0            # added mean delay after step_day
    step_day: int = 42
    drift_from: float = 2.5
    drift_to: float = 7.5
    drift_day: float = 42.0
    drift_width: float = 8.0
    rho_shift: bool = False
    rho_pre: float = 0.42
    rho_post: float = 0.15
    weekday: bool = False
    phi_obs: float = 60.0
    freeze_len: int = 0                # 0 disables the freeze
    freeze_retention: float = 0.12     # fraction of frozen counts that stay


@dataclass(frozen=True)
class TruthSpec:
    """Latent-truth generator."""

    family: str = "spline"             # spline | piecewise | loglinear
    gi: str = "correct"                # correct | misspecified


# Regime catalog. Reporting regimes share one latent epidemic (CRN); truth
# regimes generate their own latent epidemics because their R_t path is the
# treatment.
REGIME_V2: tuple[str, ...] = (
    "P0_Base",
    "P1_Step3",
    "P2_Step6",
    "P3_Step9",
    "P4_Freeze3",
    "P5_Freeze5",
    "P6_Freeze7",
    "P7_Step6Freeze5",
    "P8_Drift",
    "P9_Ascertain",
    "P10_Weekday",
    "P11_Overdisp",
    "P12_All",
    "S1_PiecewiseRt",
    "S2_LogLinearRt",
    "G1_GIMisspec",
)

REPORTING_REGIMES: tuple[str, ...] = REGIME_V2[:13]

REGIME_V2_SPEC: dict[str, TriangleSpec] = {
    "P0_Base": TriangleSpec(),
    "P1_Step3": TriangleSpec(delay="step", delay_base=3.0, step_delta=3.0),
    "P2_Step6": TriangleSpec(delay="step", delay_base=3.0, step_delta=6.0),
    "P3_Step9": TriangleSpec(delay="step", delay_base=3.0, step_delta=9.0),
    "P4_Freeze3": TriangleSpec(freeze_len=3),
    "P5_Freeze5": TriangleSpec(freeze_len=5),
    "P6_Freeze7": TriangleSpec(freeze_len=7),
    "P7_Step6Freeze5": TriangleSpec(delay="step", delay_base=3.0, step_delta=6.0, freeze_len=5),
    "P8_Drift": TriangleSpec(delay="drift"),
    "P9_Ascertain": TriangleSpec(rho_shift=True),
    "P10_Weekday": TriangleSpec(weekday=True),
    "P11_Overdisp": TriangleSpec(phi_obs=10.0),
    "P12_All": TriangleSpec(delay="drift", rho_shift=True, weekday=True, phi_obs=10.0),
    "S1_PiecewiseRt": TriangleSpec(),
    "S2_LogLinearRt": TriangleSpec(),
    "G1_GIMisspec": TriangleSpec(),
}

REGIME_V2_TRUTH: dict[str, TruthSpec] = {
    "S1_PiecewiseRt": TruthSpec(family="piecewise"),
    "S2_LogLinearRt": TruthSpec(family="loglinear"),
    "G1_GIMisspec": TruthSpec(family="spline", gi="misspecified"),
}

REGIME_V2_GROUP: dict[str, str] = {
    "P0_Base": "WellSpecified",
    "P1_Step3": "DelayStep",
    "P2_Step6": "DelayStep",
    "P3_Step9": "DelayStep",
    "P4_Freeze3": "Freeze",
    "P5_Freeze5": "Freeze",
    "P6_Freeze7": "Freeze",
    "P7_Step6Freeze5": "CombinedShock",
    "P8_Drift": "Drift",
    "P9_Ascertain": "Ascertainment",
    "P10_Weekday": "Weekday",
    "P11_Overdisp": "Overdispersion",
    "P12_All": "CombinedRoutine",
    "S1_PiecewiseRt": "OutOfFamilyTruth",
    "S2_LogLinearRt": "OutOfFamilyTruth",
    "G1_GIMisspec": "TransmissionMisspec",
}

REPORTING_GROUP: tuple[str, ...] = (
    "DelayStep",
    "Freeze",
    "CombinedShock",
    "Drift",
    "Ascertainment",
    "Weekday",
    "Overdispersion",
    "CombinedRoutine",
)


def _negbin_full(mu: np.ndarray, phi, rng: np.random.Generator) -> np.ndarray:
    """Negative-binomial draw over the full array.

    Unlike the v1 helper, which slices to `mu > 0`, this draws for every cell,
    so the shape of the draw does not depend on the regime. Rejection sampling
    inside `numpy.random.Generator.negative_binomial` still consumes a
    regime-dependent number of uniforms, so the draws are not coupled exactly.
    """
    p = np.clip(np.asarray(phi, dtype=np.float64) / (phi + mu), 1e-9, 1.0 - 1e-9)
    n = np.broadcast_to(np.asarray(phi, dtype=np.float64), mu.shape)
    return rng.negative_binomial(n=n, p=p).astype(np.float64)


def simulate_triangle_crn(
    I_lat: np.ndarray,
    spec: TriangleSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reporting triangle under `spec`.

    The first three draws (weekday phase, freeze positions) and the count-noise
    draw always happen, in this order, with the same shapes, so that two calls
    with the same `rng` seed share the same random stream.
    """
    I_b = np.atleast_2d(np.asarray(I_lat, dtype=np.float64))
    B = I_b.shape[0]
    t_arr = np.arange(T_HORIZON, dtype=np.float64)[None, :]

    phases = rng.integers(0, 7, size=B)
    h1 = rng.integers(20, 46, size=(B, 1))
    h2 = rng.integers(64, 79, size=(B, 1))

    if spec.delay == "stationary":
        mean_d = np.full((B, T_HORIZON), spec.delay_base)
        sd_d = mean_d * spec.delay_sd_ratio
    elif spec.delay == "drift":
        sig = 1.0 / (1.0 + np.exp(-(t_arr - spec.drift_day) / spec.drift_width))
        mean_d = np.broadcast_to(
            spec.drift_from + (spec.drift_to - spec.drift_from) * sig, (B, T_HORIZON)
        )
        sd_d = 0.55 * mean_d
    elif spec.delay == "step":
        mean_d = np.where(t_arr < spec.step_day, spec.delay_base,
                          spec.delay_base + spec.step_delta)
        mean_d = np.broadcast_to(mean_d, (B, T_HORIZON))
        sd_d = 0.55 * mean_d
    else:
        raise ValueError(f"unknown delay spec: {spec.delay}")

    if spec.rho_shift:
        sig = 1.0 / (1.0 + np.exp(-(t_arr - 42.0) / 8.0))
        rho = np.broadcast_to(spec.rho_pre + (spec.rho_post - spec.rho_pre) * sig, (B, T_HORIZON))
    else:
        rho = np.full((B, T_HORIZON), 0.30)

    if spec.weekday:
        rep_day = (np.arange(T_HORIZON)[None, :, None]
                   + np.arange(DELAY_MAX + 1)[None, None, :]
                   + phases[:, None, None]) % 7
        wd_mult = WEEKDAY_BASE[rep_day]
    else:
        wd_mult = np.ones((B, T_HORIZON, DELAY_MAX + 1), dtype=np.float64)

    p_d = discretized_gamma_delay(mean_d, sd_d, DELAY_MAX)
    mu = rho[:, :, None] * I_b[:, :, None] * p_d * wd_mult
    Y = _negbin_full(mu, spec.phi_obs, rng)

    if spec.freeze_len > 0:
        L = spec.freeze_len
        Y_adj = Y.copy()
        y_overflow = np.zeros((B, T_HORIZON), dtype=np.float64)
        for b in range(B):
            for h in (int(h1[b, 0]), int(h2[b, 0])):
                dump_day = h + L
                for t in range(T_HORIZON):
                    for r_freeze in range(h, dump_day):
                        d_orig = r_freeze - t
                        if 0 <= d_orig <= DELAY_MAX:
                            cnt = Y_adj[b, t, d_orig]
                            if cnt > 0:
                                kept = float(np.floor(cnt * spec.freeze_retention))
                                moved = cnt - kept
                                Y_adj[b, t, d_orig] = kept
                                d_new = dump_day - t
                                if 0 <= d_new <= DELAY_MAX:
                                    Y_adj[b, t, d_new] += moved
                                else:
                                    y_overflow[b, t] += moved
        Y = Y_adj
        y_final = Y.sum(axis=-1) + y_overflow
    else:
        y_final = Y.sum(axis=-1)

    T_obs = Y * TRUNC_MASK[None, :, :]
    y_obs = T_obs.sum(axis=-1)
    return T_obs.astype(np.float32), y_obs.astype(np.float32), y_final.astype(np.float32)


def simulate_latent_from_rt(
    Rt: np.ndarray,
    i0: np.ndarray,
    phi_proc: np.ndarray,
    rng: np.random.Generator,
    w_gi: np.ndarray = W_GI,
) -> tuple[np.ndarray, np.ndarray]:
    """Renewal simulator for an explicitly supplied R_t path."""
    Rt = np.atleast_2d(np.asarray(Rt, dtype=np.float64))
    B = Rt.shape[0]
    i0 = np.asarray(i0, dtype=np.float64).reshape(B)
    phi_proc = np.asarray(phi_proc, dtype=np.float64).reshape(B)

    k_pre = np.arange(-GI_MAX, 0, dtype=np.float64)[None, :]
    i_pre = np.maximum(1.0, i0[:, None] * (Rt[:, 0:1] ** (k_pre / 4.8)))
    i_hist = np.empty((B, GI_MAX + T_HORIZON), dtype=np.float64)
    i_hist[:, :GI_MAX] = i_pre
    w_rev = w_gi[::-1]
    alive = np.ones(B, dtype=bool)

    for t in range(T_HORIZON):
        idx = GI_MAX + t
        lam = i_hist[:, idx - GI_MAX : idx] @ w_rev
        mu = np.maximum(Rt[:, t] * lam, 1e-8)
        over = mu > MAX_DAILY_I
        alive &= ~over
        mu_safe = np.where(over, 1.0, mu)
        p_nb = np.clip(phi_proc / (phi_proc + mu_safe), 1e-9, 1.0 - 1e-9)
        i_t = rng.negative_binomial(n=phi_proc, p=p_nb).astype(np.float64)
        i_t = np.where(alive, i_t, 0.0)
        i_hist[:, idx] = i_t
        alive &= i_t <= MAX_DAILY_I

    I_lat = i_hist[:, GI_MAX:]
    valid = alive & (I_lat.sum(axis=1) >= MIN_TOTAL_I) & (I_lat.max(axis=1) <= MAX_DAILY_I)
    return I_lat, valid


def sample_piecewise_rt(B: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(T_HORIZON)[None, :]
    r_pre = rng.uniform(1.05, 2.30, size=(B, 1))
    ratio = rng.uniform(0.30, 0.70, size=(B, 1))
    t_star = rng.integers(30, 61, size=(B, 1))
    return np.where(t < t_star, r_pre, r_pre * ratio)


def sample_loglinear_rt(B: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(T_HORIZON, dtype=np.float64)[None, :]
    r_start = rng.uniform(1.20, 2.60, size=(B, 1))
    slope = rng.uniform(-2.40, -0.60, size=(B, 1))
    amp = rng.uniform(0.10, 0.40, size=(B, 1))
    freq = rng.uniform(1.0, 2.0, size=(B, 1))
    ph = rng.uniform(0.0, 2.0 * np.pi, size=(B, 1))
    log_rt = (np.log(r_start)
              + slope * (t / (T_HORIZON - 1))
              + amp * np.sin(2.0 * np.pi * freq * t / T_HORIZON + ph))
    return np.exp(np.clip(log_rt, LOG_RT_MIN, LOG_RT_MAX))


def spline_projection_residual(log_rt: np.ndarray) -> dict[str, float]:
    """How far a truth path lies outside the estimators' 6-function spline span."""
    y = np.asarray(log_rt, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(B_SPLINE, y.T, rcond=None)
    fit = (B_SPLINE @ coef).T
    resid = y - fit
    return {
        "max_abs_log": float(np.max(np.abs(resid))),
        "rms_log": float(np.sqrt(np.mean(resid ** 2))),
    }


def sample_truth_batch(
    family: str,
    n: int,
    rng: np.random.Generator,
    w_gi: np.ndarray = W_GI,
    batch: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rejection-sample n valid outbreaks from a truth family.

    Returns (I_lat, Rt, theta_like_placeholder, acceptance_rate) where the
    placeholder carries [log_I0, log_phi_proc] for bookkeeping only.
    """
    i_list, rt_list, aux_list = [], [], []
    n_kept, n_prop = 0, 0
    while n_kept < n:
        need = max(int(np.ceil((n - n_kept) * 1.25)), 64)
        B = min(need, batch)
        if family == "spline":
            from simulator import sample_prior, simulate_latent_batch

            th = sample_prior(B, rng)
            I, Rt, valid = simulate_latent_batch(th, rng, w_gi=w_gi)
            aux = th
        elif family in ("piecewise", "loglinear"):
            Rt = sample_piecewise_rt(B, rng) if family == "piecewise" else sample_loglinear_rt(B, rng)
            log_i0 = rng.uniform(LOG_I0_LOW, LOG_I0_HIGH, size=B)
            log_phi = rng.uniform(LOG_PHI_LOW, LOG_PHI_HIGH, size=B)
            I, valid = simulate_latent_from_rt(
                Rt, np.exp(log_i0), np.exp(log_phi), rng, w_gi=w_gi
            )
            aux = np.full((B, 8), np.nan, dtype=np.float64)
            aux[:, 6] = log_i0
            aux[:, 7] = log_phi
        else:
            raise ValueError(f"unknown family: {family}")
        n_prop += B
        if np.any(valid):
            i_list.append(I[valid])
            rt_list.append(Rt[valid])
            aux_list.append(aux[valid])
            n_kept += int(valid.sum())
    return (
        np.concatenate(i_list, axis=0)[:n],
        np.concatenate(rt_list, axis=0)[:n],
        np.concatenate(aux_list, axis=0)[:n],
        float(n_kept / max(n_prop, 1)),
    )
