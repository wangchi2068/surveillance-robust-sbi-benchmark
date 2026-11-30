"""Unit and contract tests for T2 Formal Study core simulator, metrics, and baselines."""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(ROOT_DIR, "benchmark")
BASE_DIR = os.path.join(ROOT_DIR, "baselines")

for p in (BENCH_DIR, BASE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import compute_brier_and_ece, compute_wis_11
from simulator import (
    B_SPLINE,
    DELAY_MAX,
    D_TRI_FEATURES,
    T_HORIZON,
    TRUNC_MASK,
    W_GI,
    compute_stationary_truncation,
    discretized_gamma_delay,
    extract_triangle_features,
    sample_prior,
    simulate_latent_batch,
    simulate_triangle,
    theta_to_Rt,
)
from track_b_chainladder import run_b1_single


def test_spline_partition_and_gi_delay() -> None:
    assert B_SPLINE.shape == (T_HORIZON, 6)
    row_sums = B_SPLINE.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-10), "B-spline basis must partition unity"
    assert np.isclose(W_GI.sum(), 1.0, atol=1e-10)
    assert len(W_GI) == 14
    p_stat = discretized_gamma_delay(3.5, 1.9, DELAY_MAX)
    assert p_stat.shape == (DELAY_MAX + 1,)
    assert np.isclose(p_stat.sum(), 1.0, atol=1e-10)
    f_stat = compute_stationary_truncation(3.5, 1.9, T_HORIZON, DELAY_MAX)
    assert f_stat.shape == (T_HORIZON,)
    assert np.all(np.diff(f_stat) <= 1e-12), "Completeness must be non-increasing near t=83"
    assert np.isclose(f_stat[0], 1.0, atol=1e-8)


def test_reproducibility_and_truncation() -> None:
    rng1 = np.random.default_rng(777)
    rng2 = np.random.default_rng(777)
    th1 = sample_prior(16, rng1)
    th2 = sample_prior(16, rng2)
    assert np.allclose(th1, th2)

    i1, rt1, v1 = simulate_latent_batch(th1, rng1)
    i2, rt2, v2 = simulate_latent_batch(th2, rng2)
    assert np.allclose(i1, i2) and np.allclose(rt1, rt2) and np.array_equal(v1, v2)

    T_obs, y_obs, y_fin = simulate_triangle(i1[v1][:4], "R1_DelayDrift", rng1)
    assert np.all(T_obs[:, ~TRUNC_MASK] == 0.0)
    assert np.allclose(T_obs.sum(axis=-1), y_obs, atol=1e-4)
    assert np.all(y_obs <= y_fin + 1e-5)
    assert np.allclose(y_obs[:, :63], y_fin[:, :63], atol=1e-4)


def test_wis_properness_and_brier() -> None:
    rng = np.random.default_rng(42)
    truth = np.zeros((2000,))
    mu_hat = rng.normal(0.0, 1.0, size=2000)
    sharp_draws = mu_hat[:, None] + rng.normal(0.0, 1.0, size=(2000, 400))
    overconf_draws = mu_hat[:, None] + rng.normal(0.0, 0.3, size=(2000, 400))
    underconf_draws = mu_hat[:, None] + rng.normal(0.0, 2.5, size=(2000, 400))
    wis_true = float(np.mean(compute_wis_11(sharp_draws, truth)))
    wis_over = float(np.mean(compute_wis_11(overconf_draws, truth)))
    wis_under = float(np.mean(compute_wis_11(underconf_draws, truth)))
    assert wis_true < wis_over, f"Proper WIS violated: true={wis_true} vs overconf={wis_over}"
    assert wis_true < wis_under, f"Proper WIS violated: true={wis_true} vs underconf={wis_under}"

    brier_good, ece_good = compute_brier_and_ece(np.array([0.9, 0.1]), np.array([1.0, 0.0]))
    brier_bad, _ = compute_brier_and_ece(np.array([0.1, 0.9]), np.array([1.0, 0.0]))
    assert brier_good < brier_bad and np.isclose(ece_good, 0.1, atol=1e-8)

    # Constant theta with c_k = 0 must map to exactly Rt == 1.0 everywhere
    th_one = np.zeros((2, 8), dtype=np.float64)
    assert np.allclose(theta_to_Rt(th_one), 1.0, atol=1e-6)


def test_chain_ladder_noiseless_stationary_recovery() -> None:
    """On a noiseless stationary reporting triangle, Chain-Ladder must recover exact final counts."""
    p_d = discretized_gamma_delay(3.5, 1.9, DELAY_MAX)
    y_fin = np.full(T_HORIZON, 2000.0, dtype=np.float64)
    Y_full = y_fin[:, None] * p_d[None, :]
    T_obs = Y_full * TRUNC_MASK
    y_obs = T_obs.sum(axis=-1)
    rng = np.random.default_rng(11)
    rt_draws, y14_draws = run_b1_single(y_obs, T_obs, n_samples=200, rng=rng)
    med = np.median(y14_draws, axis=0)
    rel_err = np.mean(np.abs(med - y_fin[-14:]) / y_fin[-14:])
    assert rel_err < 0.03, f"Noiseless Chain-Ladder relative error too high: {rel_err:.4f}"
    assert rt_draws.shape == (200, T_HORIZON) and np.all(np.isfinite(rt_draws))


def test_triangle_features_and_frozen_manifest() -> None:
    npz_path = os.path.join(BENCH_DIR, "frozen_suite_700.npz")
    man_path = os.path.join(BENCH_DIR, "frozen_suite_manifest.json")
    manifest = json.loads(open(man_path, encoding="utf-8").read())
    sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
    assert sha == manifest["sha256"]
    d = np.load(npz_path, allow_pickle=True)
    feats = extract_triangle_features(d["y_obs"][:10], d["T_obs"][:10])
    assert feats.shape == (10, D_TRI_FEATURES) and np.all(np.isfinite(feats))


def main() -> None:
    tests = [
        test_spline_partition_and_gi_delay,
        test_reproducibility_and_truncation,
        test_wis_properness_and_brier,
        test_chain_ladder_noiseless_stationary_recovery,
        test_triangle_features_and_frozen_manifest,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)} core unit tests passed.")


if __name__ == "__main__":
    main()
