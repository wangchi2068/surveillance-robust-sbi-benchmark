"""
Canonical Single-Source-of-Truth Simulator for T2 Formal Study.

Imported identically by Track A/B baselines, Track A/B SBI engines,
and benchmark generation (zero duplicated contracts).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import gammainc
from scipy.stats import gamma as scipy_gamma

T_HORIZON: int = 84
GI_MAX: int = 14
DELAY_MAX: int = 21  # lags d = 0..21
N_SPLINE: int = 6

PARAM_NAMES: tuple[str, ...] = (
    "c0",
    "c1",
    "c2",
    "c3",
    "c4",
    "c5",
    "log_I0",
    "log_phi_proc",
)

REGIMES: tuple[str, ...] = (
    "R0_WellSpecified",
    "R1_DelayDrift",
    "R2_AscertainmentShift",
    "R3_WeekdayOverdisp",
    "R4_CombinedStress",
    "R5_ShockBacklog",
    "R6_TransmissionMisspec",
)

REGIME_TO_LAYER: dict[str, str] = {
    "R0_WellSpecified": "WellSpecified",
    "R1_DelayDrift": "LayerA_InFamily",
    "R2_AscertainmentShift": "LayerA_InFamily",
    "R3_WeekdayOverdisp": "LayerA_InFamily",
    "R4_CombinedStress": "LayerA_InFamily",
    "R5_ShockBacklog": "LayerB_HeldOut",
    "R6_TransmissionMisspec": "LayerB_HeldOut",
}

WEEKDAY_BASE: np.ndarray = np.array(
    [1.28, 1.24, 1.12, 1.06, 1.00, 0.68, 0.62], dtype=np.float64
)

LOG_RT_MIN: float = float(np.log(0.35))
LOG_RT_MAX: float = float(np.log(3.00))
LOG_I0_LOW: float = float(np.log(15.0))
LOG_I0_HIGH: float = float(np.log(15000.0))
LOG_PHI_LOW: float = float(np.log(6.0))
LOG_PHI_HIGH: float = float(np.log(80.0))
MAX_DAILY_I: float = 5_000_000.0
MIN_TOTAL_I: float = 200.0


def build_spline_basis(T: int = T_HORIZON) -> np.ndarray:
    """Clamped cubic B-spline basis on [0, T-1] with 6 basis functions."""
    knots = np.array(
        [0.0, 0.0, 0.0, 0.0, 27.6667, 55.3333, 83.0, 83.0, 83.0, 83.0],
        dtype=np.float64,
    )
    t = np.arange(T, dtype=np.float64)
    return BSpline.design_matrix(t, knots, 3).toarray().astype(np.float64)


B_SPLINE: np.ndarray = build_spline_basis(T_HORIZON)  # (84, 6)


def compute_generation_interval(
    mean_gi: float = 4.8, sd_gi: float = 2.3, gi_max: int = GI_MAX
) -> np.ndarray:
    """Normalized discrete Gamma generation-interval PMF on g = 1..gi_max."""
    g = np.arange(1, gi_max + 1, dtype=np.float64)
    shape = (mean_gi / sd_gi) ** 2
    scale = (sd_gi ** 2) / mean_gi
    w = scipy_gamma.pdf(g, a=shape, scale=scale)
    w = np.maximum(w, 1e-12)
    w /= w.sum()
    return w


W_GI: np.ndarray = compute_generation_interval(4.8, 2.3, GI_MAX)
W_GI_MISSPEC: np.ndarray = compute_generation_interval(6.8, 3.6, GI_MAX)


def discretized_gamma_delay(
    mean: float | np.ndarray, sd: float | np.ndarray, max_d: int = DELAY_MAX
) -> np.ndarray:
    """Vectorized discretized Gamma delay PMF on d=0..max_d via CDF differences."""
    mean_arr = np.asarray(mean, dtype=np.float64)
    sd_arr = np.asarray(sd, dtype=np.float64)
    shape = np.maximum((mean_arr / np.maximum(sd_arr, 1e-3)) ** 2, 0.2)
    scale = (np.maximum(sd_arr, 1e-3) ** 2) / np.maximum(mean_arr, 1e-3)
    edges = np.arange(0, max_d + 2, dtype=np.float64)
    x = np.clip(edges / scale[..., None], 0.0, 1e6)
    cdf = gammainc(shape[..., None], x)
    probs = np.maximum(np.diff(cdf, axis=-1), 1e-12)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs


def compute_stationary_truncation(
    mean_d: float = 3.5,
    sd_d: float = 1.9,
    T: int = T_HORIZON,
    max_d: int = DELAY_MAX,
) -> np.ndarray:
    """Stationary completeness F_stat(T - 1 - t) for t=0..T-1."""
    p_stat = discretized_gamma_delay(mean_d, sd_d, max_d=max_d)
    cdf = np.cumsum(p_stat)
    lags = np.minimum((T - 1) - np.arange(T, dtype=np.int64), max_d)
    return cdf[lags]


def _right_truncate_mask(T: int = T_HORIZON, max_d: int = DELAY_MAX) -> np.ndarray:
    t = np.arange(T)[:, None]
    d = np.arange(max_d + 1)[None, :]
    return (t + d) <= (T - 1)


TRUNC_MASK: np.ndarray = _right_truncate_mask(T_HORIZON, DELAY_MAX)


def theta_to_Rt(theta: np.ndarray) -> np.ndarray:
    """Map theta (..., 8) to R_t trajectory (..., 84) via cubic B-spline."""
    th = np.asarray(theta, dtype=np.float64)
    c = np.clip(th[..., :N_SPLINE], LOG_RT_MIN, LOG_RT_MAX)
    log_rt = c @ B_SPLINE.T
    return np.exp(log_rt)


def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample 8D parameter vectors theta = [c0..c5, log_I0, log_phi_proc].
    Uses stationary mean-reverting RW on spline coefficients so R_t covers
    sub-threshold starts, peaks, multi-wave humps, and declines smoothly.
    """
    c = np.empty((n, N_SPLINE), dtype=np.float64)
    c[:, 0] = rng.normal(0.02, 0.34, size=n)
    for k in range(1, N_SPLINE):
        c[:, k] = 0.85 * c[:, k - 1] + rng.normal(0.0, 0.30, size=n)
    c = np.clip(c, LOG_RT_MIN, LOG_RT_MAX)
    log_i0 = rng.uniform(LOG_I0_LOW, LOG_I0_HIGH, size=(n, 1))
    log_phi = rng.uniform(LOG_PHI_LOW, LOG_PHI_HIGH, size=(n, 1))
    return np.concatenate([c, log_i0, log_phi], axis=1)


def simulate_latent_batch(
    theta: np.ndarray,
    rng: np.random.Generator,
    w_gi: np.ndarray = W_GI,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized renewal simulator for batch theta (B, 8).
    Returns (I_lat (B, 84), Rt (B, 84), valid_mask (B,)).
    """
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    B = th.shape[0]
    Rt = theta_to_Rt(th)
    i0 = np.exp(th[:, 6])
    phi_proc = np.exp(th[:, 7])

    k_pre = np.arange(-GI_MAX, 0, dtype=np.float64)[None, :]
    i_pre = np.maximum(1.0, i0[:, None] * (Rt[:, 0:1] ** (k_pre / 4.8)))

    i_hist = np.empty((B, GI_MAX + T_HORIZON), dtype=np.float64)
    i_hist[:, :GI_MAX] = i_pre
    w_rev = w_gi[::-1]
    alive = np.ones(B, dtype=bool)

    for t in range(T_HORIZON):
        idx = GI_MAX + t
        lam_t = i_hist[:, idx - GI_MAX : idx] @ w_rev
        mu_t = np.maximum(Rt[:, t] * lam_t, 1e-8)
        over = mu_t > MAX_DAILY_I
        alive &= ~over
        mu_safe = np.where(over, 1.0, mu_t)
        p_nb = np.clip(phi_proc / (phi_proc + mu_safe), 1e-9, 1.0 - 1e-9)
        i_t = rng.negative_binomial(n=phi_proc, p=p_nb).astype(np.float64)
        i_t = np.where(alive, i_t, 0.0)
        i_hist[:, idx] = i_t
        alive &= i_t <= MAX_DAILY_I

    I_lat = i_hist[:, GI_MAX:]
    valid = alive & (I_lat.sum(axis=1) >= MIN_TOTAL_I) & (I_lat.max(axis=1) <= MAX_DAILY_I)
    return I_lat, Rt, valid


def sample_valid_latent(
    n: int,
    rng: np.random.Generator,
    w_gi: np.ndarray = W_GI,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rejection-sample exactly n valid outbreaks matching the shared filter."""
    th_list, i_list, rt_list = [], [], []
    n_kept = 0
    n_proposed = 0
    while n_kept < n:
        need = max(int(np.ceil((n - n_kept) * 1.25)), 64)
        prop = min(need, batch_size)
        th_p = sample_prior(prop, rng)
        i_p, rt_p, valid = simulate_latent_batch(th_p, rng, w_gi=w_gi)
        n_proposed += prop
        if np.any(valid):
            th_list.append(th_p[valid])
            i_list.append(i_p[valid])
            rt_list.append(rt_p[valid])
            n_kept += int(valid.sum())
    th_all = np.concatenate(th_list, axis=0)[:n]
    i_all = np.concatenate(i_list, axis=0)[:n]
    rt_all = np.concatenate(rt_list, axis=0)[:n]
    acc_rate = float(n_kept / max(n_proposed, 1))
    return th_all, i_all, rt_all, acc_rate


def _negbin_sample(mu: np.ndarray, phi: float | np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros_like(mu, dtype=np.float64)
    pos = mu > 0.0
    if not np.any(pos):
        return out
    mu_p = mu[pos]
    phi_arr = np.broadcast_to(np.asarray(phi, dtype=np.float64), mu.shape)[pos]
    p_nb = np.clip(phi_arr / (phi_arr + mu_p), 1e-9, 1.0 - 1e-9)
    out[pos] = rng.negative_binomial(n=phi_arr, p=p_nb)
    return out


def simulate_triangle(
    I_lat: np.ndarray,
    regime: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate reporting triangle(s) for a single regime.
    Accepts I_lat of shape (84,) or (B, 84).
    Returns:
        T_obs: right-truncated reporting triangle as of day 83, shape (..., 84, 22)
        y_obs: observed counts by reference date as of day 83, shape (..., 84)
        y_final: delay-complete reference-date counts, shape (..., 84)
    """
    single = I_lat.ndim == 1
    I_b = np.atleast_2d(np.asarray(I_lat, dtype=np.float64))
    B = I_b.shape[0]
    t_arr = np.arange(T_HORIZON, dtype=np.float64)[None, :]

    if regime in ("R0_WellSpecified", "R2_AscertainmentShift", "R3_WeekdayOverdisp"):
        mean_d = np.full((B, T_HORIZON), 3.5)
        sd_d = np.full((B, T_HORIZON), 1.9)
    elif regime in ("R1_DelayDrift", "R4_CombinedStress"):
        sig_d = 1.0 / (1.0 + np.exp(-(t_arr - 42.0) / 8.0))
        mean_d = np.broadcast_to(2.5 + 5.0 * sig_d, (B, T_HORIZON))
        sd_d = 0.55 * mean_d
    elif regime == "R6_TransmissionMisspec":
        sig_d = 1.0 / (1.0 + np.exp(-(t_arr - 42.0) / 9.0))
        mean_d = np.broadcast_to(3.0 + 3.0 * sig_d, (B, T_HORIZON))
        sd_d = 0.55 * mean_d
    elif regime == "R5_ShockBacklog":
        t_shock = rng.integers(48, 73, size=(B, 1))
        mean_d = np.where(t_arr < t_shock, 3.0, 8.5)
        sd_d = 0.55 * mean_d
    else:
        raise ValueError(f"Unknown regime: {regime}")

    if regime in ("R2_AscertainmentShift", "R4_CombinedStress"):
        sig_r = 1.0 / (1.0 + np.exp(-(t_arr - 42.0) / 8.0))
        rho = np.broadcast_to(0.42 - 0.27 * sig_r, (B, T_HORIZON))
    else:
        rho = np.full((B, T_HORIZON), 0.30)

    if regime in ("R3_WeekdayOverdisp", "R4_CombinedStress", "R6_TransmissionMisspec"):
        phases = rng.integers(0, 7, size=B)
        rep_day = (np.arange(T_HORIZON)[None, :, None] + np.arange(DELAY_MAX + 1)[None, None, :] + phases[:, None, None]) % 7
        wd_mult = WEEKDAY_BASE[rep_day]
    else:
        wd_mult = np.ones((B, T_HORIZON, DELAY_MAX + 1), dtype=np.float64)

    if regime in ("R0_WellSpecified", "R1_DelayDrift", "R2_AscertainmentShift"):
        phi_obs = 60.0
    elif regime in ("R3_WeekdayOverdisp", "R4_CombinedStress"):
        phi_obs = 10.0
    elif regime == "R5_ShockBacklog":
        phi_obs = 12.0
    else:
        phi_obs = 15.0

    p_d = discretized_gamma_delay(mean_d, sd_d, DELAY_MAX)  # (B, 84, 22)
    mu_full = rho[:, :, None] * I_b[:, :, None] * p_d * wd_mult
    Y_full = _negbin_sample(mu_full, phi_obs, rng)  # (B, 84, 22)

    if regime == "R5_ShockBacklog":
        # Two 3-day holiday reporting freezes with batch dump on day h+3
        Y_adj = Y_full.copy()
        Y_overflow = np.zeros((B, T_HORIZON), dtype=np.float64)
        for b in range(B):
            h1 = int(rng.integers(20, 46))
            h2 = int(rng.integers(64, 79))
            for h in (h1, h2):
                freeze_days = (h, h + 1, h + 2)
                dump_day = h + 3
                for t in range(T_HORIZON):
                    for r_freeze in freeze_days:
                        d_orig = r_freeze - t
                        if 0 <= d_orig <= DELAY_MAX:
                            cnt = Y_adj[b, t, d_orig]
                            if cnt > 0:
                                kept = float(rng.binomial(int(cnt), 0.12))
                                moved = cnt - kept
                                Y_adj[b, t, d_orig] = kept
                                d_new = dump_day - t
                                if 0 <= d_new <= DELAY_MAX:
                                    Y_adj[b, t, d_new] += moved
                                else:
                                    Y_overflow[b, t] += moved
        Y_full = Y_adj
        y_final = Y_full.sum(axis=-1) + Y_overflow
    else:
        y_final = Y_full.sum(axis=-1)

    T_obs = Y_full * TRUNC_MASK[None, :, :]
    y_obs = T_obs.sum(axis=-1)

    if single:
        return T_obs[0].astype(np.float32), y_obs[0].astype(np.float32), y_final[0].astype(np.float32)
    return T_obs.astype(np.float32), y_obs.astype(np.float32), y_final.astype(np.float32)


def _sample_smooth_delays(B: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, T_HORIZON)[None, :]
    m0 = rng.uniform(1.8, 7.5, size=(B, 1))
    s0 = rng.uniform(1.0, 4.0, size=(B, 1))
    mode = rng.choice(4, size=B, p=[0.15, 0.45, 0.25, 0.15])
    m = np.broadcast_to(m0, (B, T_HORIZON)).copy()

    idx1 = mode == 1
    if np.any(idx1):
        n1 = int(idx1.sum())
        m1 = rng.uniform(1.5, 10.5, size=(n1, 1))
        tc = rng.uniform(0.15, 0.85, size=(n1, 1))
        w = rng.uniform(0.05, 0.25, size=(n1, 1))
        m[idx1] = m0[idx1] + (m1 - m0[idx1]) / (1.0 + np.exp(-np.clip((t - tc) / w, -40.0, 40.0)))

    idx2 = mode == 2
    if np.any(idx2):
        n2 = int(idx2.sum())
        d1 = rng.uniform(-4.0, 5.5, size=(n2, 1))
        d2 = rng.uniform(-3.0, 3.0, size=(n2, 1))
        m[idx2] = m0[idx2] + d1 * t + d2 * 4.0 * t * (1.0 - t)

    idx3 = mode == 3
    if np.any(idx3):
        n3 = int(idx3.sum())
        amp = rng.uniform(0.8, 3.0, size=(n3, 1))
        freq = rng.uniform(0.5, 2.0, size=(n3, 1))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(n3, 1))
        dr = rng.uniform(-2.0, 3.0, size=(n3, 1))
        m[idx3] = m0[idx3] + dr * t + amp * np.sin(2.0 * np.pi * freq * t + ph)

    m = np.clip(m, 1.0, 12.0)
    gs = rng.uniform(0.35, 1.05, size=(B, 1))
    s = np.clip(s0 * (m / np.maximum(m0, 1e-3)) ** gs, 0.7, 6.5)
    return m, s


def _sample_smooth_ascertainment(B: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, 1.0, T_HORIZON)[None, :]
    rho0 = np.exp(rng.uniform(np.log(0.10), np.log(0.60), size=(B, 1)))
    mode = rng.choice(4, size=B, p=[0.15, 0.40, 0.25, 0.20])
    rho = np.broadcast_to(rho0, (B, T_HORIZON)).copy()

    idx1 = mode == 1
    if np.any(idx1):
        n1 = int(idx1.sum())
        fac = np.exp(rng.uniform(np.log(0.32), np.log(2.6), size=(n1, 1)))
        tc = rng.uniform(0.15, 0.85, size=(n1, 1))
        w = rng.uniform(0.05, 0.28, size=(n1, 1))
        sig = 1.0 / (1.0 + np.exp(-np.clip((t - tc) / w, -40.0, 40.0)))
        rho[idx1] = rho0[idx1] * (1.0 + (fac - 1.0) * sig)

    idx2 = mode == 2
    if np.any(idx2):
        n2 = int(idx2.sum())
        cen = rng.uniform(0.25, 0.75, size=(n2, 1))
        wid = rng.uniform(0.10, 0.30, size=(n2, 1))
        la = rng.uniform(-1.1, 1.0, size=(n2, 1))
        rho[idx2] = rho0[idx2] * np.exp(la * np.exp(-0.5 * ((t - cen) / wid) ** 2))

    idx3 = mode == 3
    if np.any(idx3):
        n3 = int(idx3.sum())
        mod = (
            rng.uniform(-0.5, 0.5, size=(n3, 1)) * (t - 0.5)
            + rng.uniform(-0.7, 0.7, size=(n3, 1)) * np.sin(2.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi, size=(n3, 1)))
            + rng.uniform(-0.5, 0.5, size=(n3, 1)) * np.sin(4.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi, size=(n3, 1)))
        )
        rho[idx3] = rho0[idx3] * np.exp(np.clip(mod, -1.2, 1.2))

    return np.clip(rho, 0.04, 0.90)


def _sample_random_weekdays(B: int, rng: np.random.Generator) -> np.ndarray:
    w_day = np.ones((B, 7), dtype=np.float64)
    has_wd = rng.random(B) > 0.12
    n_wd = int(has_wd.sum())
    if n_wd > 0:
        sig = rng.uniform(0.12, 0.55, size=(n_wd, 1))
        raw = np.exp(rng.normal(0.0, 1.0, size=(n_wd, 7)) * sig)
        structured = rng.random(n_wd) < 0.60
        if np.any(structured):
            ns = int(structured.sum())
            dip = rng.uniform(0.30, 0.78, size=(ns, 1))
            base = np.ones((ns, 7), dtype=np.float64)
            base[:, 5:7] = dip
            base[:, 0] = 1.0 + 0.5 * (1.0 - dip[:, 0])
            shifts = rng.integers(0, 7, size=ns)
            for idx_s, sh in enumerate(shifts):
                base[idx_s] = np.roll(base[idx_s], sh)
            raw[structured] = base * np.exp(rng.normal(0.0, 0.08, size=(ns, 7)))
        raw /= np.mean(raw, axis=1, keepdims=True)
        w_day[has_wd] = np.clip(raw, 0.25, 2.5)
        w_day[has_wd] /= np.mean(w_day[has_wd], axis=1, keepdims=True)
    return w_day


def simulate_generalized_nuisance(
    I_lat: np.ndarray,
    rng: np.random.Generator,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized smooth surveillance nuisance generator for Structured NPE training.
    Strictly excludes R5 step shocks / holiday freeze-dumps and R6 transmission misspecification.
    """
    I_b = np.atleast_2d(np.asarray(I_lat, dtype=np.float64))
    B = I_b.shape[0]
    T_obs = np.zeros((B, T_HORIZON, DELAY_MAX + 1), dtype=np.float32)
    y_obs = np.zeros((B, T_HORIZON), dtype=np.float32)
    y_final = np.zeros((B, T_HORIZON), dtype=np.float32)

    mean_d, sd_d = _sample_smooth_delays(B, rng)
    rho = _sample_smooth_ascertainment(B, rng)
    w_day = _sample_random_weekdays(B, rng)
    phi_obs = np.exp(rng.uniform(np.log(5.0), np.log(100.0), size=B))

    t_grid = np.arange(T_HORIZON)[:, None]
    d_grid = np.arange(DELAY_MAX + 1)[None, :]
    rep_mod = (t_grid + d_grid) % 7

    for start in range(0, B, chunk_size):
        end = min(start + chunk_size, B)
        p_d = discretized_gamma_delay(mean_d[start:end], sd_d[start:end], DELAY_MAX)
        wd_chunk = w_day[start:end][:, rep_mod]
        mu = rho[start:end, :, None] * I_b[start:end, :, None] * p_d * wd_chunk
        phi_c = phi_obs[start:end, None, None]
        Y_c = _negbin_sample(mu, phi_c, rng)
        y_final[start:end] = Y_c.sum(axis=-1).astype(np.float32)
        T_c = Y_c * TRUNC_MASK[None, :, :]
        T_obs[start:end] = T_c.astype(np.float32)
        y_obs[start:end] = T_c.sum(axis=-1).astype(np.float32)

    return T_obs, y_obs, y_final


def extract_triangle_features(y_obs: np.ndarray, T_obs: np.ndarray) -> np.ndarray:
    """
    Shared deterministic scale-invariant reporting-triangle feature extractor.
    Accepts y_obs (84,) or (B, 84) and T_obs (84, 22) or (B, 84, 22).
    Returns array of shape (D_TRI,) or (B, D_TRI) with D_TRI = 26:
      - [0..13]: empirical completeness F_hat(lag=0..13) estimated from recent 28d fully/nearly observed rows
      - [14..17]: log-completeness ratios log(1 / clip(F_hat, 0.03, 1.0)) at lags 0, 1, 3, 7
      - [18]: recent-minus-early empirical mean delay shift (normalized by 5.0 days)
      - [19..25]: empirical 7-day report-date weekday profile centered around 1.0
    """
    single = T_obs.ndim == 2
    T_b = T_obs[None, :, :].astype(np.float64) if single else np.asarray(T_obs, dtype=np.float64)
    B = T_b.shape[0]

    # Trailing mature window t in 26..61 (rows where lags 0..21 are completely or >=22d observed as of t=83)
    # Use rows t=34..61 (28 days, lags 0..21 completely observed!) for clean recent delay profile
    T_rec = T_b[:, 34:62, :]  # (B, 28, 22)
    T_early = T_b[:, 0:28, :]  # (B, 28, 22)

    # Also incorporate partially observed rows t=62..83 via chain-ladder cumulative step factors
    step_ratios = np.ones((B, 14), dtype=np.float64)
    cum = np.cumsum(T_b, axis=-1)  # (B, 84, 22)
    for d in range(14):
        # Rows t where d+1 <= 83 - t, weighted toward recent 35 days t >= max(0, 48 - d)
        t_end = 83 - (d + 1)
        t_start = max(0, t_end - 34)
        num = np.sum(cum[:, t_start : t_end + 1, d + 1], axis=1)
        den = np.sum(cum[:, t_start : t_end + 1, d], axis=1)
        step_ratios[:, d] = np.clip((num + 1.0) / (den + 1.0), 1.0, 5.0)

    # Chain-ladder remaining completeness from d=14..21 using t=34..62
    rem_num = np.sum(cum[:, 34:63, 21], axis=1)
    rem_den = np.sum(cum[:, 34:63, 14], axis=1)
    f14 = np.clip((rem_den + 1.0) / (rem_num + 1.0), 0.05, 1.0)

    F_hat = np.empty((B, 14), dtype=np.float64)
    F_hat[:, 13] = f14 / np.maximum(step_ratios[:, 13], 1.0)
    for d in range(12, -1, -1):
        F_hat[:, d] = F_hat[:, d + 1] / np.maximum(step_ratios[:, d], 1.0)
    F_hat = np.clip(F_hat, 0.01, 1.0)

    log_infl = np.log(1.0 / np.clip(F_hat[:, [0, 1, 3, 7]], 0.03, 1.0))

    d_vals = np.arange(DELAY_MAX + 1, dtype=np.float64)[None, :]
    w_rec = np.sum(T_rec, axis=1) + 1e-3  # (B, 22)
    w_early = np.sum(T_early, axis=1) + 1e-3
    mean_rec = np.sum(w_rec * d_vals, axis=1) / np.sum(w_rec, axis=1)
    mean_early = np.sum(w_early * d_vals, axis=1) / np.sum(w_early, axis=1)
    delay_shift = ((mean_rec - mean_early) / 5.0)[:, None]

    # Report-date weekday profile computed from diagonal sums t+d = r for r in 14..76
    rep_totals = np.zeros((B, T_HORIZON), dtype=np.float64)
    for d in range(DELAY_MAX + 1):
        t_valid = T_HORIZON - d
        rep_totals[:, d:] += T_b[:, :t_valid, d]
    # Use r in 21..76 (all 22 lags contribute to rep_totals[:, 21..83])
    wd_sums = np.zeros((B, 7), dtype=np.float64)
    for m in range(7):
        idx_r = np.arange(21, 77)
        idx_m = idx_r[idx_r % 7 == m]
        wd_sums[:, m] = np.mean(rep_totals[:, idx_m], axis=1)
    wd_prof = (wd_sums + 1e-2) / (np.mean(wd_sums, axis=1, keepdims=True) + 1e-2) - 1.0

    feats = np.concatenate([F_hat, log_infl, delay_shift, wd_prof], axis=1).astype(np.float32)
    return feats[0] if single else feats


D_TRI_FEATURES: int = 26
