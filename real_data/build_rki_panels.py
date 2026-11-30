"""
Step 3: Build Non-Overlapping National DE (00+) Panel and 16-State Wave Panel
with Independent Non-Circular Retrospective EpiEstim Reference Rt_retro.
"""
from __future__ import annotations

import json
import os
import sys
import zlib

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from simulator import DELAY_MAX, GI_MAX, T_HORIZON, TRUNC_MASK, W_GI

RAW_CSV = os.path.join(THIS_DIR, "raw", "COVID-19_hospitalizations_preprocessed.csv")


def compute_independent_retro_rt(
    y_ext: np.ndarray,  # finalized counts of length 84 + pad_post (e.g. +7) + pad_pre (e.g. 21)
    pad_pre: int = 21,
    n_draws: int = 300,
    seed: int = 20261231,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Completely independent classical retrospective EpiEstim smoother
    (7-day centered deseasonalized Gamma-Poisson renewal smoother with empirical
    overdispersion) evaluated on fully finalized counts y_final_all.
    NEVER uses NPE or spline optimization.
    Returns (rt_med (84,), rt_q05 (84,), rt_q95 (84,)).
    """
    y = np.maximum(np.asarray(y_ext, dtype=np.float64), 0.0)
    L = len(y)
    # 7-day centered moving average removes report/onset weekday artifacts cleanly
    y_sm = np.empty(L, dtype=np.float64)
    for t in range(L):
        lo = max(0, t - 3)
        hi = min(L, t + 4)
        y_sm[t] = float(np.mean(y[lo:hi]))

    w_rev = W_GI[::-1]
    lam = np.zeros(L, dtype=np.float64)
    for t in range(GI_MAX, L):
        lam[t] = float(np.dot(w_rev, y_sm[t - GI_MAX : t]))

    # 7-day trailing/centered window Gamma-Poisson posterior on [pad_pre .. pad_pre + 83]
    a0, b0 = 1.0, 0.2  # Gamma(shape=1, rate=0.2) -> mean 5
    rng = np.random.default_rng(seed)
    rt_med = np.empty(T_HORIZON, dtype=np.float64)
    rt_q05 = np.empty(T_HORIZON, dtype=np.float64)
    rt_q95 = np.empty(T_HORIZON, dtype=np.float64)

    for t_win in range(T_HORIZON):
        tc = pad_pre + t_win
        lo = max(GI_MAX, tc - 3)
        hi = min(L, tc + 4)
        sum_y = float(np.sum(y_sm[lo:hi]))
        sum_lam = float(np.sum(lam[lo:hi]))
        alpha_p = a0 + sum_y
        beta_p = b0 + max(sum_lam, 1e-6)
        mean_r = alpha_p / beta_p
        # Include empirical overdispersion inflation (modest 1.8x variance for smoothed counts)
        var_r = max(1.8 * alpha_p / (beta_p ** 2), (0.04 * mean_r) ** 2)
        shape = np.clip((mean_r ** 2) / var_r, 0.5, 1e5)
        scale = var_r / max(mean_r, 1e-6)
        draws = rng.gamma(shape=shape, scale=scale, size=n_draws)
        rt_med[t_win] = float(np.median(draws))
        rt_q05[t_win] = float(np.quantile(draws, 0.05))
        rt_q95[t_win] = float(np.quantile(draws, 0.95))

    return rt_med, rt_q05, rt_q95


def extract_location_panel(
    df00: pd.DataFrame,
    loc: str,
    as_of_dates: list[str],
    lag_cols_22: list[str],
    all_lag_cols: list[str],
) -> dict:
    sub = df00[df00["location"] == loc].sort_values("date").reset_index(drop=True)
    dates_str = sub["date"].astype(str).tolist()
    date_to_idx = {d: i for i, d in enumerate(dates_str)}

    mat_22 = np.nan_to_num(sub[lag_cols_22].to_numpy(dtype=np.float64), nan=0.0)
    mat_22 = np.maximum(mat_22, 0.0)
    mat_all = np.nan_to_num(sub[all_lag_cols].to_numpy(dtype=np.float64), nan=0.0)
    mat_all = np.maximum(mat_all, 0.0)
    y_fin_all_full = mat_all.sum(axis=1)

    W = len(as_of_dates)
    T_obs = np.zeros((W, T_HORIZON, DELAY_MAX + 1), dtype=np.float32)
    y_obs = np.zeros((W, T_HORIZON), dtype=np.float32)
    y_fin_21d = np.zeros((W, T_HORIZON), dtype=np.float32)
    y_fin_all = np.zeros((W, T_HORIZON), dtype=np.float32)
    rt_retro_med = np.zeros((W, T_HORIZON), dtype=np.float32)
    rt_retro_q05 = np.zeros((W, T_HORIZON), dtype=np.float32)
    rt_retro_q95 = np.zeros((W, T_HORIZON), dtype=np.float32)

    pad_pre = 21
    pad_post = 7
    for wi, a_date in enumerate(as_of_dates):
        idx_end = date_to_idx[a_date]
        idx_start = idx_end - (T_HORIZON - 1)
        assert idx_start >= pad_pre, f"{loc} {a_date} too early for pad_pre={pad_pre}"
        assert idx_end + pad_post < len(dates_str), f"{loc} {a_date} too late for pad_post"

        raw_22 = mat_22[idx_start : idx_end + 1]
        t_mat = raw_22 * TRUNC_MASK
        T_obs[wi] = t_mat.astype(np.float32)
        y_obs[wi] = t_mat.sum(axis=-1).astype(np.float32)
        y_fin_21d[wi] = raw_22.sum(axis=-1).astype(np.float32)
        y_fin_all[wi] = y_fin_all_full[idx_start : idx_end + 1].astype(np.float32)

        y_ext = y_fin_all_full[idx_start - pad_pre : idx_end + 1 + pad_post]
        loc_seed_off = int(zlib.crc32(loc.encode("utf-8")) % 10000)
        rm, r05, r95 = compute_independent_retro_rt(
            y_ext, pad_pre=pad_pre, n_draws=400, seed=20261231 + wi + loc_seed_off
        )
        rt_retro_med[wi] = rm.astype(np.float32)
        rt_retro_q05[wi] = r05.astype(np.float32)
        rt_retro_q95[wi] = r95.astype(np.float32)

    return {
        "T_obs": T_obs,
        "y_obs": y_obs,
        "y_fin_21d": y_fin_21d,
        "y_fin_all": y_fin_all,
        "rt_retro_med": rt_retro_med,
        "rt_retro_q05": rt_retro_q05,
        "rt_retro_q95": rt_retro_q95,
    }


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    df00 = df[df["age_group"].astype(str) == "00+"].copy()
    df00["date_dt"] = pd.to_datetime(df00["date"])
    max_date = df00["date_dt"].max()  # 2024-12-20

    val_cols = [c for c in df.columns if c.startswith("value_")]
    lag_map = {}
    for c in val_cols:
        suf = c[len("value_") :]
        if suf.endswith("d") and suf[:-1].isdigit():
            lag_map[c] = int(suf[:-1])
        elif suf == ">80d":
            lag_map[c] = 999
    all_lag_cols = [c for c, _ in sorted(lag_map.items(), key=lambda x: x[1])]
    lag_cols_22 = [f"value_{d}d" for d in range(DELAY_MAX + 1)]

    # Panel 1: National DE non-overlapping 84-day windows ending >= 110 days before 2024-12-20
    # Wait: 2024-08-30 has 112 days follow-up to 2024-12-20; working backwards by 84d gives 14 strictly disjoint windows!
    nat_end = pd.Timestamp("2024-08-30")
    nat_dates_dt = [nat_end - pd.Timedelta(days=84 * k) for k in range(13, -1, -1)]
    # Check earliest start: nat_dates_dt[0] - 83 - 21 = 2021-05-19 >= 2021-04-06!
    assert (nat_dates_dt[0] - pd.Timedelta(days=83 + 21)) >= df00["date_dt"].min()
    nat_as_of = [d.strftime("%Y-%m-%d") for d in nat_dates_dt]

    nat_data = extract_location_panel(df00, "DE", nat_as_of, lag_cols_22, all_lag_cols)

    # Panel 2: 16 Federal States across 8 distinct wave as-of dates (spaced >= 112d apart, covering major epidemic waves)
    wave_dates = [
        "2021-11-19",  # Delta peak
        "2022-03-11",  # Omicron BA.1/BA.2
        "2022-07-08",  # Omicron BA.5 summer
        "2022-10-28",  # Autumn 2022
        "2023-03-10",  # Spring 2023
        "2023-11-24",  # Autumn/Winter 2023
        "2024-03-22",  # Spring 2024 trough/transition
        "2024-08-30",  # Summer 2024 (>=112d follow-up)
    ]
    states = sorted([loc for loc in df00["location"].astype(str).unique() if loc != "DE"])
    assert len(states) == 16

    st_T, st_yo, st_yf21, st_yfall = [], [], [], []
    st_rm, st_r05, st_r95 = [], [], []
    st_locs, st_waves = [], []
    for st in states:
        sd = extract_location_panel(df00, st, wave_dates, lag_cols_22, all_lag_cols)
        st_T.append(sd["T_obs"])
        st_yo.append(sd["y_obs"])
        st_yf21.append(sd["y_fin_21d"])
        st_yfall.append(sd["y_fin_all"])
        st_rm.append(sd["rt_retro_med"])
        st_r05.append(sd["rt_retro_q05"])
        st_r95.append(sd["rt_retro_q95"])
        for wi, wd in enumerate(wave_dates):
            st_locs.append(st)
            st_waves.append(wd)

    out_npz = os.path.join(THIS_DIR, "rki_panels.npz")
    np.savez_compressed(
        out_npz,
        nat_T_obs=nat_data["T_obs"],
        nat_y_obs=nat_data["y_obs"],
        nat_y_fin_21d=nat_data["y_fin_21d"],
        nat_y_fin_all=nat_data["y_fin_all"],
        nat_rt_retro_med=nat_data["rt_retro_med"],
        nat_rt_retro_q05=nat_data["rt_retro_q05"],
        nat_rt_retro_q95=nat_data["rt_retro_q95"],
        nat_as_of_dates=np.array(nat_as_of),
        st_T_obs=np.concatenate(st_T, axis=0),
        st_y_obs=np.concatenate(st_yo, axis=0),
        st_y_fin_21d=np.concatenate(st_yf21, axis=0),
        st_y_fin_all=np.concatenate(st_yfall, axis=0),
        st_rt_retro_med=np.concatenate(st_rm, axis=0),
        st_rt_retro_q05=np.concatenate(st_r05, axis=0),
        st_rt_retro_q95=np.concatenate(st_r95, axis=0),
        st_locations=np.array(st_locs),
        st_wave_dates=np.array(st_waves),
    )

    # Compute descriptive audit for both panels
    nat_comp14_21 = nat_data["y_obs"][:, -14:].sum(axis=1) / np.maximum(nat_data["y_fin_21d"][:, -14:].sum(axis=1), 1.0)
    nat_comp14_all = nat_data["y_obs"][:, -14:].sum(axis=1) / np.maximum(nat_data["y_fin_all"][:, -14:].sum(axis=1), 1.0)
    st_yo_cat = np.concatenate(st_yo, axis=0)
    st_yf21_cat = np.concatenate(st_yf21, axis=0)
    st_yfall_cat = np.concatenate(st_yfall, axis=0)
    st_comp14_21 = st_yo_cat[:, -14:].sum(axis=1) / np.maximum(st_yf21_cat[:, -14:].sum(axis=1), 1.0)
    st_comp14_all = st_yo_cat[:, -14:].sum(axis=1) / np.maximum(st_yfall_cat[:, -14:].sum(axis=1), 1.0)

    st_day0 = st_yo_cat[:, 0]
    st_init7 = st_yo_cat[:, :7].mean(axis=1)
    st_mean = st_yo_cat.mean(axis=1)
    oos_windows = [
        {
            "location": str(st_locs[i]),
            "wave_date": str(st_waves[i]),
            "y_obs_day0": float(st_day0[i]),
            "y_obs_init7_mean": float(st_init7[i]),
            "y_obs_mean": float(st_mean[i]),
        }
        for i in range(len(st_locs))
        if float(st_day0[i]) < 4.5
    ]

    # Empirical lag completeness profile on mature DE 00+ days (day >= 50, final_21d >= 10)
    df_de_mat = df00[(df00["location"].astype(str) == "DE") & (df00["date_dt"] <= max_date - pd.Timedelta(days=112))].copy()
    de_22 = np.maximum(df_de_mat[lag_cols_22].to_numpy(dtype=np.float64), 0.0)
    de_cum21 = np.maximum(de_22.sum(axis=1), 1.0)
    m_de_valid = de_22.sum(axis=1) >= 10.0
    rki_lag_profile = {
        "n_mature_de_days": int(np.sum(m_de_valid)),
        "lag0_median": float(np.median(de_22[m_de_valid, 0] / de_cum21[m_de_valid])),
        "lag0_p90": float(np.quantile(de_22[m_de_valid, 0] / de_cum21[m_de_valid], 0.90)),
        "lag0_1_cum_median": float(np.median(de_22[m_de_valid, :2].sum(axis=1) / de_cum21[m_de_valid])),
        "lag0_3_cum_median": float(np.median(de_22[m_de_valid, :4].sum(axis=1) / de_cum21[m_de_valid])),
        "lag0_7_cum_median": float(np.median(de_22[m_de_valid, :8].sum(axis=1) / de_cum21[m_de_valid])),
    }

    audit = {
        "national_panel": {
            "n_windows": len(nat_as_of),
            "non_overlapping": True,
            "stride_days": 84,
            "min_followup_days": int((max_date - nat_end).days),
            "as_of_dates": nat_as_of,
            "y_obs_day0_range": [float(nat_data["y_obs"][:, 0].min()), float(nat_data["y_obs"][:, 0].max())],
            "recent14_comp_vs_21d_range": [float(nat_comp14_21.min()), float(nat_comp14_21.max())],
            "recent14_comp_vs_all_range": [float(nat_comp14_all.min()), float(nat_comp14_all.max())],
            "retro_rt_range": [float(nat_data["rt_retro_med"].min()), float(nat_data["rt_retro_med"].max())],
            "rki_empirical_delay_shape": rki_lag_profile,
        },
        "states_panel": {
            "n_windows": int(len(st_locs)),
            "n_states": len(states),
            "n_waves": len(wave_dates),
            "states": states,
            "wave_dates": wave_dates,
            "y_obs_day0_range": [float(st_yo_cat[:, 0].min()), float(st_yo_cat[:, 0].max())],
            "n_day0_lt_4_5": int(np.sum(st_day0 < 4.5)),
            "frac_day0_lt_4_5": float(np.mean(st_day0 < 4.5)),
            "n_init7_lt_4_5": int(np.sum(st_init7 < 4.5)),
            "frac_init7_lt_4_5": float(np.mean(st_init7 < 4.5)),
            "n_day0_lt_15": int(np.sum(st_day0 < 15.0)),
            "n_mean_lt_10": int(np.sum(st_mean < 10.0)),
            "out_of_support_windows": oos_windows,
            "recent14_comp_vs_21d_range": [float(st_comp14_21.min()), float(st_comp14_21.max())],
            "recent14_comp_vs_all_range": [float(st_comp14_all.min()), float(st_comp14_all.max())],
        },
    }
    with open(os.path.join(THIS_DIR, "rki_panel_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("National DE panel:", len(nat_as_of), "non-overlapping windows; min follow-up:", audit["national_panel"]["min_followup_days"], "days")
    print("  DE recent14 completeness vs 21d:", [round(x*100, 1) for x in audit["national_panel"]["recent14_comp_vs_21d_range"]],
          "| vs all-lags:", [round(x*100, 1) for x in audit["national_panel"]["recent14_comp_vs_all_range"]])
    print("16-State panel:", len(st_locs), "windows (16 states x 8 waves)")
    print("  States day-0 range:", audit["states_panel"]["y_obs_day0_range"],
          "| recent14 comp vs 21d:", [round(x*100, 1) for x in audit["states_panel"]["recent14_comp_vs_21d_range"]])


if __name__ == "__main__":
    main()
