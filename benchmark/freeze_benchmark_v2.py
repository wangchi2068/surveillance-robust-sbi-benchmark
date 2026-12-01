"""
Generate and freeze the version-2 benchmark suite (paired regimes, single
factors, severity grids, out-of-family truth families).

Writes `benchmark/frozen_suite_v2.npz` and `benchmark/frozen_suite_v2_manifest.json`.
The v1 suite (`frozen_suite_700.npz`) is not touched.
"""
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

from simulator import DELAY_MAX, T_HORIZON, W_GI_MISSPEC  # noqa: E402
from simulator_v2 import (  # noqa: E402
    N_PER_REGIME_V2,
    REGIME_V2,
    REGIME_V2_GROUP,
    REGIME_V2_SPEC,
    REGIME_V2_TRUTH,
    REPORTING_REGIMES,
    SEED_V2,
    sample_truth_batch,
    simulate_triangle_crn,
    spline_projection_residual,
)

SEED_BASE_LATENT: int = SEED_V2
SEED_CRN_STREAM: int = SEED_V2 + 1
SEED_PIECEWISE: int = SEED_V2 + 2
SEED_LOGLINEAR: int = SEED_V2 + 3
SEED_GI: int = SEED_V2 + 4


def main() -> None:
    n = N_PER_REGIME_V2
    acc = {}

    # One batch of latent epidemics, shared by every reporting regime.
    I_base, Rt_base, aux_base, acc["base"] = sample_truth_batch(
        "spline", n, np.random.default_rng(SEED_BASE_LATENT)
    )

    I_alt = {}
    for fam, seed in (("piecewise", SEED_PIECEWISE), ("loglinear", SEED_LOGLINEAR)):
        I_alt[fam], Rt_alt, aux_alt, acc[fam] = sample_truth_batch(
            fam, n, np.random.default_rng(seed)
        )
        I_alt[fam + "_Rt"] = Rt_alt
        I_alt[fam + "_aux"] = aux_alt

    I_gi, Rt_gi, aux_gi, acc["gi"] = sample_truth_batch(
        "spline", n, np.random.default_rng(SEED_GI), w_gi=W_GI_MISSPEC
    )

    blocks = []
    for reg in REGIME_V2:
        truth = REGIME_V2_TRUTH.get(reg)
        if truth is not None and truth.family != "spline":
            I = I_alt[truth.family]
            Rt = I_alt[truth.family + "_Rt"]
            aux = I_alt[truth.family + "_aux"]
        elif truth is not None and truth.gi == "misspecified":
            I, Rt, aux = I_gi, Rt_gi, aux_gi
        else:
            I, Rt, aux = I_base, Rt_base, aux_base

        # Common random numbers: every reporting regime draws from the same
        # seeded stream, so the reporting noise is coupled across regimes.
        rng_rep = np.random.default_rng(SEED_CRN_STREAM)
        T_obs, y_obs, y_final = simulate_triangle_crn(I, REGIME_V2_SPEC[reg], rng_rep)

        theta = np.full((n, 8), np.nan, dtype=np.float32)
        theta[:, :6] = aux[:, :6]
        theta[:, 6] = aux[:, 6]
        theta[:, 7] = aux[:, 7]

        blocks.append(dict(
            theta_true=theta,
            Rt_true=Rt.astype(np.float32),
            I_true=I.astype(np.float32),
            T_obs=T_obs.astype(np.float32),
            y_obs=y_obs.astype(np.float32),
            y_final=y_final.astype(np.float32),
            regime_names=np.array([reg] * n),
            group_names=np.array([REGIME_V2_GROUP[reg]] * n),
        ))

    out = {}
    for key in ("theta_true", "Rt_true", "I_true", "T_obs", "y_obs", "y_final", "regime_names", "group_names"):
        out[key] = np.concatenate([b[key] for b in blocks], axis=0)

    out_npz = os.path.join(THIS_DIR, "frozen_suite_v2.npz")
    np.savez_compressed(out_npz, **out)

    with open(out_npz, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    # CRN audit: the same outbreak index must carry the same latent epidemic
    # across the reporting regimes, and a different one across truth families.
    latent_by_regime = {}
    for reg in REGIME_V2:
        m = out["regime_names"] == reg
        latent_by_regime[reg] = out["I_true"][m]
    crn_same = all(
        np.array_equal(latent_by_regime[r], latent_by_regime["P0_Base"]) for r in REPORTING_REGIMES
    )
    max_cross_regime_diff = float(np.max(np.abs(
        np.concatenate([latent_by_regime[r] for r in REPORTING_REGIMES], axis=1)
        - np.tile(latent_by_regime["P0_Base"], (1, len(REPORTING_REGIMES)))
    )))

    residual = {}
    for fam in ("piecewise", "loglinear"):
        residual[fam] = spline_projection_residual(np.log(I_alt[fam + "_Rt"]))

    manifest = {
        "seed": SEED_V2,
        "seed_crn_stream": SEED_CRN_STREAM,
        "n_per_regime": n,
        "n_total": int(out["Rt_true"].shape[0]),
        "regimes": list(REGIME_V2),
        "n_reporting_regimes": len(REPORTING_REGIMES),
        "T_horizon": T_HORIZON,
        "delay_max": DELAY_MAX,
        "sha256": sha256,
        "acceptance_rates": acc,
        "crn_audit": {
            "reporting_latent_identical": bool(crn_same),
            "max_abs_cross_regime_diff": max_cross_regime_diff,
        },
        "out_of_family_projection_residual_log": residual,
        "summary_stats": {
            "Rt_true_quantiles": [float(x) for x in np.quantile(out["Rt_true"], [0.05, 0.5, 0.95])],
            "y_obs_max_quantiles": [float(x) for x in np.quantile(out["y_obs"].max(axis=1), [0.05, 0.5, 0.95])],
            "frac_Rt_start_below_1": float(np.mean(out["Rt_true"][:, 0] < 1.0)),
            "frac_Rt_recent_gt_1": float(np.mean(np.mean(out["Rt_true"][:, -7:], axis=1) > 1.0)),
        },
    }
    with open(os.path.join(THIS_DIR, "frozen_suite_v2_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Frozen v2 suite:", out_npz)
    print("SHA-256:", sha256)
    print("CRN identical across reporting regimes:", crn_same, "max diff:", max_cross_regime_diff)
    print("Acceptance rates:", acc)
    print("Out-of-family spline projection residual:", residual)


if __name__ == "__main__":
    main()
