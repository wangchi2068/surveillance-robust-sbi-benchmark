"""
Generate and freeze the version-2 benchmark suite (paired regimes, single
factors, severity grids, out-of-family truth families).

By default this writes `benchmark/frozen_suite_v2.npz` and
`benchmark/frozen_suite_v2_manifest.json`. The v1 suite
(`frozen_suite_700.npz`) is not touched.

With `--compare PATH` nothing is written: the freshly generated suite is
compared with the committed file through its content digest, and the script
exits 0 on a match or 1 with a per-array mismatch report.

The manifest records two digests. `sha256` is the SHA-256 of the `.npz` file
itself, which depends on ZIP container metadata (the "version made by" byte is
0 on Windows and 3 on Unix, so the same arrays give a different file hash on
Linux). `sha256_content` hashes the arrays instead -- sorted names, dtype
strings, shapes and C-order bytes (NaN bit patterns included) -- and is
therefore identical on every platform that produces the same arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping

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

SUITE_NAME = "frozen_suite_v2.npz"
MANIFEST_NAME = "frozen_suite_v2_manifest.json"


def digest_arrays(arrays: Mapping[str, np.ndarray]) -> str:
    """Content digest of a set of arrays (sorted names, dtype, shape, bytes).

    Each array contributes its name, dtype string, shape and C-order raw bytes,
    so the digest does not depend on how a `.npz` ZIP container is written.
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
    """Content digest of an `.npz` file, independent of the ZIP container."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return digest_arrays(arrays)


def _describe_mismatch(ref: np.ndarray, fresh: np.ndarray) -> str:
    """Return an empty string for equal arrays, else a one-line difference."""
    if ref.dtype != fresh.dtype:
        return f"dtype {ref.dtype.str} != {fresh.dtype.str}"
    if ref.shape != fresh.shape:
        return f"shape {ref.shape} != {fresh.shape}"
    if ref.tobytes(order="C") == fresh.tobytes(order="C"):
        return ""
    if ref.dtype.kind == "f":
        same = (ref == fresh) | (np.isnan(ref) & np.isnan(fresh))
    else:
        same = ref == fresh
    n_diff = int(same.size - np.count_nonzero(same))
    if n_diff == 0:
        return "arrays differ only in NaN payload bytes"
    flat = int(np.argmax(~same))
    idx = tuple(int(i) for i in np.unravel_index(flat, ref.shape))
    return (
        f"{n_diff}/{same.size} entries differ; first at {idx}: "
        f"{ref[idx]!r} != {fresh[idx]!r}"
    )


def mismatch_report(ref_path: str, fresh: Mapping[str, np.ndarray]) -> list[str]:
    """Per-array differences between the committed file and `fresh`."""
    with np.load(ref_path, allow_pickle=False) as data:
        ref = {name: data[name] for name in data.files}
    lines = []
    for name in sorted(set(ref) | set(fresh)):
        if name not in fresh:
            lines.append(f"  {name}: only in {os.path.basename(ref_path)}")
            continue
        if name not in ref:
            lines.append(f"  {name}: only in regenerated suite")
            continue
        detail = _describe_mismatch(ref[name], fresh[name])
        if detail:
            lines.append(f"  {name}: {detail}")
    return lines


def generate() -> tuple[dict[str, np.ndarray], dict]:
    """Build the version-2 suite in memory; return (arrays, audit metadata)."""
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

    info = {
        "acceptance_rates": acc,
        "crn_same": bool(crn_same),
        "max_cross_regime_diff": max_cross_regime_diff,
        "residual": residual,
    }
    return out, info


def build_manifest(
    out: Mapping[str, np.ndarray],
    info: Mapping[str, object],
    sha256: str,
    sha256_content: str,
) -> dict:
    """Assemble the manifest; `sha256` hashes the file, `sha256_content` the arrays."""
    return {
        "seed": SEED_V2,
        "seed_crn_stream": SEED_CRN_STREAM,
        "n_per_regime": N_PER_REGIME_V2,
        "n_total": int(out["Rt_true"].shape[0]),
        "regimes": list(REGIME_V2),
        "n_reporting_regimes": len(REPORTING_REGIMES),
        "T_horizon": T_HORIZON,
        "delay_max": DELAY_MAX,
        "sha256": sha256,
        "sha256_content": sha256_content,
        "acceptance_rates": info["acceptance_rates"],
        "crn_audit": {
            "reporting_latent_identical": info["crn_same"],
            "max_abs_cross_regime_diff": info["max_cross_regime_diff"],
        },
        "out_of_family_projection_residual_log": info["residual"],
        "summary_stats": {
            "Rt_true_quantiles": [float(x) for x in np.quantile(out["Rt_true"], [0.05, 0.5, 0.95])],
            "y_obs_max_quantiles": [float(x) for x in np.quantile(out["y_obs"].max(axis=1), [0.05, 0.5, 0.95])],
            "frac_Rt_start_below_1": float(np.mean(out["Rt_true"][:, 0] < 1.0)),
            "frac_Rt_recent_gt_1": float(np.mean(np.mean(out["Rt_true"][:, -7:], axis=1) > 1.0)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate the version-2 suite, or verify a committed copy by content digest.",
    )
    ap.add_argument(
        "--compare",
        metavar="PATH",
        default=None,
        help="compare the freshly generated suite against PATH and exit; writes no file",
    )
    args = ap.parse_args(argv)

    out, info = generate()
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
        for line in mismatch_report(args.compare, out):
            print(line, file=sys.stderr)
        return 1

    out_npz = os.path.join(THIS_DIR, SUITE_NAME)
    np.savez_compressed(out_npz, **out)

    with open(out_npz, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    if content_digest(out_npz) != sha256_content:
        raise RuntimeError("written suite does not match the in-memory content digest")

    manifest = build_manifest(out, info, sha256, sha256_content)
    with open(os.path.join(THIS_DIR, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Frozen v2 suite:", out_npz)
    print("SHA-256 (file):", sha256)
    print("SHA-256 (content):", sha256_content)
    print("CRN identical across reporting regimes:", info["crn_same"],
          "max diff:", info["max_cross_regime_diff"])
    print("Acceptance rates:", info["acceptance_rates"])
    print("Out-of-family spline projection residual:", info["residual"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
