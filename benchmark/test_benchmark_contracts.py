"""Contract and calibration verification tests for benchmark/."""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from metrics import evaluate_predictions
from simulator import REGIMES, TRUNC_MASK, extract_triangle_features, theta_to_Rt


def main() -> None:
    npz_path = os.path.join(THIS_DIR, "frozen_suite_700.npz")
    man_path = os.path.join(THIS_DIR, "frozen_suite_manifest.json")
    assert os.path.exists(npz_path), "frozen_suite_700.npz missing"
    assert os.path.exists(man_path), "frozen_suite_manifest.json missing"

    with open(man_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(npz_path, "rb") as f:
        sha_actual = hashlib.sha256(f.read()).hexdigest()
    assert sha_actual == manifest["sha256"], "SHA-256 mismatch!"

    d = np.load(npz_path, allow_pickle=True)
    theta_true = d["theta_true"]
    Rt_true = d["Rt_true"]
    I_true = d["I_true"]
    T_obs = d["T_obs"]
    y_obs = d["y_obs"]
    y_final = d["y_final"]
    regime_names = d["regime_names"].astype(str)

    assert theta_true.shape == (700, 8)
    assert Rt_true.shape == (700, 84)
    assert I_true.shape == (700, 84)
    assert T_obs.shape == (700, 84, 22)
    assert y_obs.shape == (700, 84)
    assert y_final.shape == (700, 84)

    for arr in (theta_true, Rt_true, I_true, T_obs, y_obs, y_final):
        assert np.all(np.isfinite(arr)), "Non-finite entries detected"

    # Right-truncation mask invariant
    assert np.all(T_obs[:, ~TRUNC_MASK] == 0.0), "Non-zero right-truncated triangle cell"
    assert np.allclose(T_obs.sum(axis=-1), y_obs, atol=1e-4), "y_obs != sum(T_obs)"
    assert np.all(y_obs <= y_final + 1e-5), "y_obs > y_final detected"

    # Complete observation invariant for t <= 62 (62+21=83) on non-shock regimes
    non_shock = regime_names != "R5_ShockBacklog"
    assert np.allclose(y_obs[non_shock, :63], y_final[non_shock, :63], atol=1e-4), (
        "Early dates t<=62 should be 100% complete on non-shock regimes"
    )

    # Check spline reconstruction exactness
    Rt_rec = theta_to_Rt(theta_true)
    assert np.allclose(Rt_rec, Rt_true, atol=1e-4)

    # Check acceptance rates >= 0.50
    for reg, acc in manifest["acceptance_rates"].items():
        assert acc >= 0.50, f"Acceptance rate too low for {reg}: {acc}"

    # Check shared triangle extractor
    feats = extract_triangle_features(y_obs, T_obs)
    assert feats.shape == (700, 26)
    assert np.all(np.isfinite(feats))

    # Synthetic calibration sanity check for metrics.py (posterior draws around noisy MAP)
    rng = np.random.default_rng(123)
    mu_rt = Rt_true[:, None, :] + rng.normal(0.0, 0.10, size=(700, 1, 84))
    rt_samps = mu_rt + rng.normal(0.0, 0.10, size=(700, 400, 84))
    mu_y = y_final[:, None, -14:] + rng.normal(0.0, 5.0, size=(700, 1, 14))
    y_samps = np.maximum(mu_y + rng.normal(0.0, 5.0, size=(700, 400, 14)), 0.0)
    sc = evaluate_predictions(
        rt_true=Rt_true,
        regime_names=regime_names,
        rt_samples=rt_samps,
        yfinal14_samples=y_samps,
        yfinal14_true=y_final[:, -14:],
        method_name="SanityCheck",
    )
    ov = sc["OVERALL"]
    assert 0.88 <= ov["rt_full84_cov90"] <= 0.92, ov["rt_full84_cov90"]
    assert 0.48 <= ov["rt_full84_cov50"] <= 0.52, ov["rt_full84_cov50"]
    assert 0.88 <= ov["rt_recent14_cov90"] <= 0.92, ov["rt_recent14_cov90"]

    print("[PASS] All frozen_suite_700.npz & metrics.py contract checks passed.")
    print(f"       y_obs scale range: min={y_obs.min():.1f}, median={np.median(y_obs):.1f}, max={y_obs.max():.1f}")
    print(f"       Sanity Cov90={ov['rt_full84_cov90']:.3f}, Cov50={ov['rt_full84_cov50']:.3f}, WIS={ov['rt_full84_wis']:.4f}")


if __name__ == "__main__":
    main()
