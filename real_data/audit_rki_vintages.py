"""
Step 3 (Rule 1): Copy pinned RKI reporting-triangle CSV, verify SHA-256,
and audit empirical vintage completion across delays 14..180+ days
for National DE (00+) and the 16 Federal States (DE-*, 00+).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
ROOT_PARENT = os.path.dirname(STUDY_DIR)
SRC_CSV = os.path.join(
    ROOT_PARENT, "t2-surveillance-robust-sbi", "data", "raw", "COVID-19_hospitalizations_preprocessed.csv"
)
RAW_DIR = os.path.join(THIS_DIR, "raw")
DST_CSV = os.path.join(RAW_DIR, "COVID-19_hospitalizations_preprocessed.csv")

EXPECTED_SHA = "c26b9fb2d97c06752b34a3296702e3ddae859c9152f8d0e0c2afcb7ae884d14b"
SOURCE_URL = (
    "https://raw.githubusercontent.com/KITmetricslab/hospitalization-nowcast-hub/"
    "main/data-truth/COVID-19/COVID-19_hospitalizations_preprocessed.csv"
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_panel(df_sub: pd.DataFrame, label: str) -> dict:
    """
    Reconstruct daily counts by (date, delay) for all dates having >= 180d follow-up
    and compute cumulative completeness relative to max observed horizon (>= 180d).
    """
    # Detect exact column names cleanly
    cols = list(df_sub.columns)
    # KIT hub format has date, location, age_group, value_0d, value_1d, ... OR long format
    delay_cols = [c for c in cols if c.startswith("value_")]
    if delay_cols:
        # Wide format! Inspect column suffixes
        return {"format": "wide", "cols": delay_cols[:15], "n_rows": int(len(df_sub))}

    return {"format": "long", "cols": cols, "n_rows": int(len(df_sub))}


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    if not os.path.exists(DST_CSV):
        shutil.copy2(SRC_CSV, DST_CSV)
    sha = sha256_file(DST_CSV)
    assert sha == EXPECTED_SHA, f"RKI SHA mismatch: {sha} != {EXPECTED_SHA}"

    manifest = {
        "source_url": SOURCE_URL,
        "local_path": "real_data/raw/COVID-19_hospitalizations_preprocessed.csv",
        "size_bytes": os.path.getsize(DST_CSV),
        "sha256": sha,
    }
    with open(os.path.join(THIS_DIR, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    df = pd.read_csv(DST_CSV)
    print("RKI shape:", df.shape)
    print("Columns:", list(df.columns)[:20], "... total cols:", len(df.columns))
    print("Sample head:\n", df.head(3).iloc[:, :10])
    print("Unique age_group:", sorted(df["age_group"].astype(str).unique().tolist()))
    locs = sorted(df["location"].astype(str).unique().tolist())
    print(f"Locations ({len(locs)}):", locs)

    # Compute wide value_Xd columns vs long format
    val_cols = [c for c in df.columns if c.startswith("value_")]
    assert val_cols, f"Expected wide value_Xd columns, got {df.columns}"

    # Parse lag integers from value_0d, value_1d, ..., value_>80d
    lag_map = {}
    for c in val_cols:
        suf = c[len("value_") :]
        if suf.endswith("d") and suf[:-1].isdigit():
            lag_map[c] = int(suf[:-1])
        elif suf == ">80d":
            lag_map[c] = 999
    print("Parsed lag columns:", sorted(lag_map.items(), key=lambda x: x[1])[-8:])

    df00 = df[df["age_group"].astype(str) == "00+"].copy()
    df00["date_dt"] = pd.to_datetime(df00["date"])
    max_date = df00["date_dt"].max()
    min_date = df00["date_dt"].min()
    print(f"00+ date span: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")

    # Check negative incremental values in wide columns
    neg_counts = {}
    for c in val_cols:
        n_neg = int((df00[c].fillna(0) < 0).sum())
        if n_neg > 0:
            neg_counts[c] = n_neg
    print(f"Columns with negative increments (00+): {len(neg_counts)} cols, total neg cells={sum(neg_counts.values())}")

    # For dates with >= 100d follow-up (date <= max_date - 100d), cumulative sum across value_Xd == final
    # Specifically evaluate cumulative sum up to lag H in [7, 14, 21, 30, 40, 45, 60, 70, 80] vs ALL lags incl >80d
    sorted_cols = [c for c, _ in sorted(lag_map.items(), key=lambda x: x[1])]
    horizons = [7, 14, 21, 30, 40, 45, 60, 70, 80]

    audit_res = {
        "date_min": min_date.strftime("%Y-%m-%d"),
        "date_max": max_date.strftime("%Y-%m-%d"),
        "n_locations": len(locs),
        "locations": locs,
        "neg_cell_count_00plus": int(sum(neg_counts.values())),
        "horizons": {},
    }

    mature = df00[df00["date_dt"] <= (max_date - pd.Timedelta(days=100))].copy()
    mat_vals = np.nan_to_num(mature[sorted_cols].to_numpy(dtype=np.float64), nan=0.0)
    # Clamp negative increments per cell only for completeness fraction reporting, AND track raw net final
    raw_final = np.sum(mat_vals, axis=1)
    valid_tot = raw_final >= 10.0

    for scope_name, mask_loc in [
        ("National_DE", (mature["location"] == "DE").to_numpy()),
        ("States_16", (mature["location"] != "DE").to_numpy()),
    ]:
        m = mask_loc & valid_tot
        sub_vals = mat_vals[m]
        tot = raw_final[m]
        sc_dict = {"n_mature_days": int(np.sum(m)), "by_horizon": {}}
        print(f"\n--- Vintage Audit: {scope_name} (n={int(np.sum(m))} mature days with final >= 10) ---")
        for h in horizons:
            cols_h = [i for i, c in enumerate(sorted_cols) if lag_map[c] <= h]
            cum_h = np.sum(sub_vals[:, cols_h], axis=1)
            comp = cum_h / np.maximum(tot, 1.0)
            res_rev = (tot - cum_h) / np.maximum(tot, 1.0)
            entry = {
                "completeness_mean": float(np.mean(comp)),
                "completeness_median": float(np.median(comp)),
                "completeness_p10": float(np.quantile(comp, 0.10)),
                "completeness_p05": float(np.quantile(comp, 0.05)),
                "residual_rev_median": float(np.median(res_rev)),
                "residual_rev_p90": float(np.quantile(res_rev, 0.90)),
                "residual_rev_p95": float(np.quantile(res_rev, 0.95)),
                "frac_rev_gt_2pct": float(np.mean(np.abs(res_rev) > 0.02)),
                "frac_rev_gt_5pct": float(np.mean(np.abs(res_rev) > 0.05)),
            }
            sc_dict["by_horizon"][str(h)] = entry
            print(
                f"  H={h:2d}d | med_comp={entry['completeness_median']*100:5.2f}% "
                f"(p10={entry['completeness_p10']*100:5.2f}%, p05={entry['completeness_p05']*100:5.2f}%) | "
                f"res_rev p90={entry['residual_rev_p90']*100:5.2f}%, p95={entry['residual_rev_p95']*100:5.2f}% | "
                f">2%: {entry['frac_rev_gt_2pct']*100:5.1f}%, >5%: {entry['frac_rev_gt_5pct']*100:5.1f}%"
            )
        audit_res["horizons"][scope_name] = sc_dict

    with open(os.path.join(THIS_DIR, "rki_vintage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_res, f, indent=2)


if __name__ == "__main__":
    main()
