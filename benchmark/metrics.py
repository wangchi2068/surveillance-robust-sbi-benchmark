"""
Unified Evaluation Metrics for T2 Formal Study (Track A & Track B).

Uses Bracher et al. (2021) 11-interval proper Weighted Interval Score (WIS)
plus Brier Score and 10-bin ECE for P(R_recent > 1), and aggregates across
individual regimes (R0..R6), LayerA_InFamily (R1..R4), LayerB_HeldOut (R5..R6),
and OVERALL (R0..R6).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np

from simulator import REGIMES, REGIME_TO_LAYER, T_HORIZON, theta_to_Rt

WIS_ALPHAS = np.array(
    [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    dtype=np.float64,
)


def compute_wis_11(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Proper 11-interval WIS (Bracher et al., 2021) along last axis of `samples`.
    samples: (..., S), y_true: (...). Returns array of shape (...).
    """
    med = np.quantile(samples, 0.50, axis=-1)
    total = 0.5 * np.abs(y_true - med)
    for alpha in WIS_ALPHAS:
        lo = np.quantile(samples, alpha / 2.0, axis=-1)
        hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=-1)
        is_a = (
            (hi - lo)
            + (2.0 / alpha) * np.maximum(lo - y_true, 0.0)
            + (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
        )
        total = total + (alpha / 2.0) * is_a
    return total / (len(WIS_ALPHAS) + 0.5)


def empirical_coverage(samples: np.ndarray, y_true: np.ndarray, level: float) -> np.ndarray:
    alpha = 1.0 - level
    lo = np.quantile(samples, alpha / 2.0, axis=-1)
    hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=-1)
    return (y_true >= lo) & (y_true <= hi)


def compute_brier_and_ece(probs: np.ndarray, events: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    events = np.asarray(events, dtype=np.float64)
    brier = float(np.mean((probs - events) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(probs), 1)
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (probs >= edges[b]) & (probs < edges[b + 1])
        else:
            m = (probs >= edges[b]) & (probs <= edges[b + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(events[m])) - float(np.mean(probs[m])))
    return brier, float(ece)


def _score_subset(
    rt_samples: np.ndarray,     # (N, S, 84)
    rt_true: np.ndarray,        # (N, 84)
    yfinal14_samples: Optional[np.ndarray] = None,  # (N, S, 14)
    yfinal14_true: Optional[np.ndarray] = None,     # (N, 14)
    runtimes_ms: Optional[np.ndarray] = None,       # (N,)
    ood_scores: Optional[np.ndarray] = None,        # (N,)
    ood_q95_thr: Optional[float] = None,
) -> Dict[str, Any]:
    rt_med = np.median(rt_samples, axis=1)
    rt_err = rt_med - rt_true
    rt_sw = np.swapaxes(rt_samples, 1, 2)  # (N, 84, S)

    cov90_84 = empirical_coverage(rt_sw, rt_true, 0.90)
    cov50_84 = empirical_coverage(rt_sw, rt_true, 0.50)
    wis_84 = compute_wis_11(rt_sw, rt_true)

    rt_rec_err = rt_err[:, -14:]
    rt_rec_sw = rt_sw[:, -14:, :]
    rt_rec_true = rt_true[:, -14:]
    cov90_14 = empirical_coverage(rt_rec_sw, rt_rec_true, 0.90)
    cov50_14 = empirical_coverage(rt_rec_sw, rt_rec_true, 0.50)
    wis_14 = compute_wis_11(rt_rec_sw, rt_rec_true)

    # P(mean(Rt[77:84]) > 1.0)
    p_gt1 = np.mean(np.mean(rt_samples[:, :, -7:], axis=2) > 1.0, axis=1)
    ev_gt1 = (np.mean(rt_true[:, -7:], axis=1) > 1.0).astype(np.float64)
    brier, ece = compute_brier_and_ece(p_gt1, ev_gt1, n_bins=10)

    out: Dict[str, Any] = {
        "n_outbreaks": int(rt_true.shape[0]),
        "rt_full84_mae": float(np.mean(np.abs(rt_err))),
        "rt_full84_bias": float(np.mean(rt_err)),
        "rt_full84_cov90": float(np.mean(cov90_84)),
        "rt_full84_cov50": float(np.mean(cov50_84)),
        "rt_full84_wis": float(np.mean(wis_84)),
        "rt_recent14_mae": float(np.mean(np.abs(rt_rec_err))),
        "rt_recent14_bias": float(np.mean(rt_rec_err)),
        "rt_recent14_cov90": float(np.mean(cov90_14)),
        "rt_recent14_cov50": float(np.mean(cov50_14)),
        "rt_recent14_wis": float(np.mean(wis_14)),
        "p_rt_gt1_brier": brier,
        "p_rt_gt1_ece": ece,
    }

    if yfinal14_samples is not None and yfinal14_true is not None:
        yf_med = np.median(yfinal14_samples, axis=1)
        rel_mae = np.mean(np.abs(yf_med - yfinal14_true), axis=1) / np.maximum(np.mean(yfinal14_true, axis=1), 1.0)
        yf_sw = np.swapaxes(yfinal14_samples, 1, 2)  # (N, 14, S)
        cov90_y = empirical_coverage(yf_sw, yfinal14_true, 0.90)
        cov50_y = empirical_coverage(yf_sw, yfinal14_true, 0.50)
        log_sw = np.log1p(np.maximum(yf_sw, 0.0))
        log_tr = np.log1p(np.maximum(yfinal14_true, 0.0))
        log_med = np.log1p(np.maximum(yf_med, 0.0))
        log_wis = compute_wis_11(log_sw, log_tr)
        out["nowcast_rel_mae"] = float(np.mean(rel_mae))
        out["nowcast_log_bias"] = float(np.mean(log_med - log_tr))
        out["nowcast_log_wis"] = float(np.mean(log_wis))
        out["nowcast_cov90"] = float(np.mean(cov90_y))
        out["nowcast_cov50"] = float(np.mean(cov50_y))

    if runtimes_ms is not None:
        out["runtime_ms_per_outbreak"] = float(np.mean(runtimes_ms))
        out["runtime_ms_median"] = float(np.median(runtimes_ms))

    if ood_scores is not None:
        out["ood_score_median"] = float(np.median(ood_scores))
        out["ood_score_mean"] = float(np.mean(ood_scores))
        if ood_q95_thr is not None:
            out["ood_flag_rate_at_q95"] = float(np.mean(ood_scores > ood_q95_thr))

    return out


def evaluate_predictions(
    rt_true: np.ndarray,
    regime_names: Iterable[str],
    rt_samples: Optional[np.ndarray] = None,
    theta_samples: Optional[np.ndarray] = None,
    yfinal14_samples: Optional[np.ndarray] = None,
    yfinal14_true: Optional[np.ndarray] = None,
    runtimes_ms: Optional[np.ndarray] = None,
    ood_scores: Optional[np.ndarray] = None,
    ood_q95_thr: Optional[float] = None,
    method_name: str = "method",
) -> Dict[str, Any]:
    """Compute complete regime-by-regime, LayerA, LayerB, and OVERALL scoreboards."""
    if rt_samples is None:
        if theta_samples is None:
            raise ValueError("Must supply either rt_samples or theta_samples.")
        rt_samples = theta_to_Rt(theta_samples)

    reg_arr = np.asarray(list(regime_names), dtype=str)
    layer_arr = np.array([REGIME_TO_LAYER[r] for r in reg_arr], dtype=str)

    by_regime: Dict[str, Any] = {}
    for reg in REGIMES:
        m = reg_arr == reg
        if np.any(m):
            by_regime[reg] = _score_subset(
                rt_samples[m],
                rt_true[m],
                yfinal14_samples[m] if yfinal14_samples is not None else None,
                yfinal14_true[m] if yfinal14_true is not None else None,
                runtimes_ms[m] if runtimes_ms is not None else None,
                ood_scores[m] if ood_scores is not None else None,
                ood_q95_thr,
            )

    by_layer: Dict[str, Any] = {}
    for layer in ("WellSpecified", "LayerA_InFamily", "LayerB_HeldOut"):
        m = layer_arr == layer
        if np.any(m):
            by_layer[layer] = _score_subset(
                rt_samples[m],
                rt_true[m],
                yfinal14_samples[m] if yfinal14_samples is not None else None,
                yfinal14_true[m] if yfinal14_true is not None else None,
                runtimes_ms[m] if runtimes_ms is not None else None,
                ood_scores[m] if ood_scores is not None else None,
                ood_q95_thr,
            )

    overall = _score_subset(
        rt_samples,
        rt_true,
        yfinal14_samples,
        yfinal14_true,
        runtimes_ms,
        ood_scores,
        ood_q95_thr,
    )

    return {
        "method": method_name,
        "by_regime": by_regime,
        "by_layer": by_layer,
        "OVERALL": overall,
    }
