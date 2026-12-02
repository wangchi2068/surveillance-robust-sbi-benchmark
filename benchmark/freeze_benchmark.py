"""
Generate and freeze the 700-outbreak known-truth benchmark suite (R0..R6)
with SHA-256 manifest in benchmark/frozen_suite_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Mapping

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from simulator import (
    DELAY_MAX,
    REGIMES,
    REGIME_TO_LAYER,
    T_HORIZON,
    W_GI,
    W_GI_MISSPEC,
    sample_valid_latent,
    simulate_triangle,
)

SEED: int = 20261201
N_PER_REGIME: int = 100


def digest_arrays(arrays: Mapping[str, np.ndarray]) -> str:
    """Content digest of a set of arrays (sorted names, dtype, shape, bytes).

    Each array contributes its name, dtype string, shape and C-order raw bytes,
    so the digest does not depend on how a ``.npz`` ZIP container is written.
    """
    h = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(arr.dtype.str.encode("ascii"))
        h.update(b"\x00")
        h.update(json.dumps([int(d) for d in arr.shape]).encode("ascii"))
        h.update(b"\x00")
        h.update(arr.tobytes(order="C"))
        h.update(b"\x01")
    return h.hexdigest()


def content_digest(path: str) -> str:
    """Content digest of an ``.npz`` file, independent of the ZIP container."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return digest_arrays(arrays)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate the 700-outbreak suite, or verify a committed copy by content digest.",
    )
    ap.add_argument(
        "--compare",
        metavar="PATH",
        default=None,
        help="compare the freshly generated suite against PATH and exit; writes no file",
    )
    args = ap.parse_args(argv)

    rng = np.random.default_rng(SEED)

    th_list, rt_list, i_list = [], [], []
    t_obs_list, y_obs_list, y_fin_list = [], [], []
    reg_list, layer_list = [], []
    acc_rates = {}

    for reg in REGIMES:
        w_gi = W_GI_MISSPEC if reg == "R6_TransmissionMisspec" else W_GI
        th, i_lat, rt, acc = sample_valid_latent(N_PER_REGIME, rng, w_gi=w_gi)
        acc_rates[reg] = acc
        T_obs, y_obs, y_fin = simulate_triangle(i_lat, reg, rng)

        th_list.append(th.astype(np.float32))
        rt_list.append(rt.astype(np.float32))
        i_list.append(i_lat.astype(np.float32))
        t_obs_list.append(T_obs.astype(np.float32))
        y_obs_list.append(y_obs.astype(np.float32))
        y_fin_list.append(y_fin.astype(np.float32))
        reg_list.extend([reg] * N_PER_REGIME)
        layer_list.extend([REGIME_TO_LAYER[reg]] * N_PER_REGIME)

    theta_true = np.concatenate(th_list, axis=0)
    Rt_true = np.concatenate(rt_list, axis=0)
    I_true = np.concatenate(i_list, axis=0)
    T_obs = np.concatenate(t_obs_list, axis=0)
    y_obs = np.concatenate(y_obs_list, axis=0)
    y_final = np.concatenate(y_fin_list, axis=0)
    regime_names = np.array(reg_list)
    layer_names = np.array(layer_list)

    out = {
        "theta_true": theta_true,
        "Rt_true": Rt_true,
        "I_true": I_true,
        "T_obs": T_obs,
        "y_obs": y_obs,
        "y_final": y_final,
        "regime_names": regime_names,
        "layer_names": layer_names,
    }
    sha256_content = digest_arrays(out)

    if args.compare is not None:
        if not os.path.exists(args.compare):
            print(f"[FAIL] comparison target not found: {args.compare}", file=sys.stderr)
            return 1
        sha256_ref = content_digest(args.compare)
        if sha256_ref == sha256_content:
            print(f"Content digest OK: {sha256_content}")
            print(f"  compared with: {args.compare}")
            return 0
        print(f"[FAIL] content digest mismatch: {args.compare}", file=sys.stderr)
        print(f"  committed content digest:   {sha256_ref}", file=sys.stderr)
        print(f"  regenerated content digest: {sha256_content}", file=sys.stderr)
        return 1

    out_npz = os.path.join(THIS_DIR, "frozen_suite_700.npz")
    np.savez_compressed(out_npz, **out)

    with open(out_npz, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    if content_digest(out_npz) != sha256_content:
        raise RuntimeError("written suite does not match the in-memory content digest")

    manifest = {
        "seed": SEED,
        "n_per_regime": N_PER_REGIME,
        "n_total": int(theta_true.shape[0]),
        "T_horizon": T_HORIZON,
        "delay_max": DELAY_MAX,
        "npz_path": "benchmark/frozen_suite_700.npz",
        "sha256": sha256,
        "sha256_content": sha256_content,
        "acceptance_rates": acc_rates,
        "summary_stats": {
            "y_obs_day0_quantiles": [float(x) for x in np.quantile(y_obs[:, 0], [0.05, 0.25, 0.50, 0.75, 0.95])],
            "y_obs_max_quantiles": [float(x) for x in np.quantile(y_obs.max(axis=1), [0.05, 0.25, 0.50, 0.75, 0.95])],
            "Rt_true_quantiles": [float(x) for x in np.quantile(Rt_true, [0.05, 0.25, 0.50, 0.75, 0.95])],
            "frac_Rt_start_below_1": float(np.mean(Rt_true[:, 0] < 1.0)),
            "frac_Rt_recent_gt_1": float(np.mean(np.mean(Rt_true[:, -7:], axis=1) > 1.0)),
            "I_total_quantiles": [float(x) for x in np.quantile(I_true.sum(axis=1), [0.05, 0.25, 0.50, 0.75, 0.95])],
        },
        "regime_counts": {reg: int(np.sum(regime_names == reg)) for reg in REGIMES},
    }
    out_manifest = os.path.join(THIS_DIR, "frozen_suite_manifest.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Frozen benchmark suite:", out_npz)
    print("SHA-256 (file):", sha256)
    print("SHA-256 (content):", sha256_content)
    print("Acceptance rates:", acc_rates)
    print("y_obs[:,0] quantiles [5,25,50,75,95]:", manifest["summary_stats"]["y_obs_day0_quantiles"])
    print("Rt_true quantiles [5,25,50,75,95]:", manifest["summary_stats"]["Rt_true_quantiles"])
    print("frac(Rt[0]<1):", manifest["summary_stats"]["frac_Rt_start_below_1"],
          "frac(R_recent>1):", manifest["summary_stats"]["frac_Rt_recent_gt_1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
