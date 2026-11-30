"""
Stage 3 Synthesis: Verify frozen_suite_700.npz SHA-256, merge all 9 Track A & B
models into step2_master_scoreboard.json & step2_tables.csv, and generate
3 publication-quality Step-2 benchmark figures (zero RKI access).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
FIG_DIR = os.path.join(STUDY_DIR, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from simulator import REGIMES

TRACK_A_ORDER = [
    "A1_Likelihood_Spline",
    "A2_Naive_NPE",
    "A3_Generic_Robust_NPE",
    "A4_Structured_Surveillance_NPE",
]
TRACK_B_ORDER = [
    "B1_ChainLadder_Baseline",
    "B2_Triangle_Likelihood",
    "B3_Naive_NPE_Tri",
    "B4_Generic_Robust_NPE_Tri",
    "B5_Structured_Surveillance_NPE_Tri",
]
SHORT_LABELS = {
    "A1_Likelihood_Spline": "A1 Likelihood",
    "A2_Naive_NPE": "A2 Naive NPE",
    "A3_Generic_Robust_NPE": "A3 Generic RNPE",
    "A4_Structured_Surveillance_NPE": "A4 Struct. NPE",
    "B1_ChainLadder_Baseline": "B1 Chain-Ladder",
    "B2_Triangle_Likelihood": "B2 Tri-Likelihood",
    "B3_Naive_NPE_Tri": "B3 Naive NPE-Tri",
    "B4_Generic_Robust_NPE_Tri": "B4 Generic RNPE-Tri",
    "B5_Structured_Surveillance_NPE_Tri": "B5 Struct. NPE-Tri",
}
REG_SHORT = {
    "R0_WellSpecified": "R0\nWell-Spec.",
    "R1_DelayDrift": "R1\nDelay",
    "R2_AscertainmentShift": "R2\nAscert.",
    "R3_WeekdayOverdisp": "R3\nWeekday",
    "R4_CombinedStress": "R4\nCombined",
    "R5_ShockBacklog": "R5 (HO)\nShock",
    "R6_TransmissionMisspec": "R6 (HO)\nGI Shift",
}


def verify_frozen_sha() -> dict:
    npz_path = os.path.join(BENCH_DIR, "frozen_suite_700.npz")
    man_path = os.path.join(BENCH_DIR, "frozen_suite_manifest.json")
    manifest = json.loads(open(man_path, "r", encoding="utf-8").read())
    sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
    assert sha == manifest["sha256"], f"SHA mismatch: {sha} != {manifest['sha256']}"
    return manifest


def load_all_models() -> dict:
    a1 = json.loads(open(os.path.join(THIS_DIR, "track_a_likelihood.json"), encoding="utf-8").read())
    a_sbi = json.loads(open(os.path.join(THIS_DIR, "track_a_sbi.json"), encoding="utf-8").read())
    b_base = json.loads(open(os.path.join(THIS_DIR, "track_b_baselines.json"), encoding="utf-8").read())
    b_sbi = json.loads(open(os.path.join(THIS_DIR, "track_b_sbi.json"), encoding="utf-8").read())

    models = {"A1_Likelihood_Spline": a1}
    models.update(a_sbi)
    models.update(b_base)
    models.update(b_sbi)
    return models


def write_csv(models: dict, out_csv: str) -> None:
    cols = [
        "track", "method", "scope", "n_outbreaks",
        "rt_full84_mae", "rt_full84_bias", "rt_full84_cov90", "rt_full84_cov50", "rt_full84_wis",
        "rt_recent14_mae", "rt_recent14_bias", "rt_recent14_cov90", "rt_recent14_cov50", "rt_recent14_wis",
        "p_rt_gt1_brier", "p_rt_gt1_ece",
        "nowcast_rel_mae", "nowcast_log_bias", "nowcast_log_wis", "nowcast_cov90", "nowcast_cov50",
        "runtime_ms_per_outbreak", "ood_score_median", "ood_flag_rate_at_q95",
    ]
    rows = []
    for track, order in [("Track_A_CountOnly", TRACK_A_ORDER), ("Track_B_CountTriangle", TRACK_B_ORDER)]:
        for m in order:
            md = models[m]
            scopes = (
                [(r, md["by_regime"][r]) for r in REGIMES]
                + [(ly, md["by_layer"][ly]) for ly in ("WellSpecified", "LayerA_InFamily", "LayerB_HeldOut")]
                + [("OVERALL", md["OVERALL"])]
            )
            for sc_name, d in scopes:
                row = {"track": track, "method": m, "scope": sc_name}
                for c in cols[3:]:
                    row[c] = d.get(c, "")
                rows.append(row)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def make_fig1_benchmark_design(manifest: dict) -> None:
    d = np.load(os.path.join(BENCH_DIR, "frozen_suite_700.npz"), allow_pickle=True)
    y_obs = d["y_obs"]
    y_fin = d["y_final"]
    Rt_true = d["Rt_true"]
    regs = d["regime_names"].astype(str)

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=220)
    plt.subplots_adjust(hspace=0.35, wspace=0.25, top=0.90, bottom=0.09, left=0.07, right=0.97)

    # (a) Sample Rt trajectories
    ax = axes[0, 0]
    t = np.arange(84)
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i in range(6):
        ax.plot(t, Rt_true[i], color=cols[i], lw=1.6, alpha=0.88)
    ax.axhline(1.0, color="#333333", ls="--", lw=1.0)
    ax.axvspan(70, 83, color="#E69F00", alpha=0.10, label="Recent-14d nowcast")
    ax.set_title("(a) Flexible Cubic B-Spline $R_t$ Prior (6 Exemplars)")
    ax.set_xlabel("Day $t$")
    ax.set_ylabel("Reproduction number $R_t$")
    ax.legend(frameon=False, fontsize=8.5)

    # (b) Real-time right-truncation completeness across regimes
    ax = axes[0, 1]
    reg_cols = {
        "R0_WellSpecified": "#4D4D4D",
        "R1_DelayDrift": "#0072B2",
        "R2_AscertainmentShift": "#009E73",
        "R3_WeekdayOverdisp": "#E69F00",
        "R4_CombinedStress": "#CC79A7",
        "R5_ShockBacklog": "#D55E00",
        "R6_TransmissionMisspec": "#8E44AD",
    }
    for r in ("R0_WellSpecified", "R1_DelayDrift", "R4_CombinedStress", "R5_ShockBacklog", "R6_TransmissionMisspec"):
        m = regs == r
        comp = np.median(y_obs[m, 62:] / np.maximum(y_fin[m, 62:], 1.0), axis=0)
        ax.plot(np.arange(62, 84), 100.0 * comp, lw=1.9, color=reg_cols[r], label=r.replace("_", " "))
    ax.set_title("(b) As-of Day 83 Completeness ($y_{\\mathrm{obs}} / y_{\\mathrm{final}}$)")
    ax.set_xlabel("Reference day $t$")
    ax.set_ylabel("Median completeness (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    # (c) Wide 3-order-of-magnitude scale distribution
    ax = axes[1, 0]
    peak_y = np.log10(np.maximum(y_obs.max(axis=1), 1.0))
    ax.hist(peak_y, bins=28, color="#0072B2", alpha=0.80, edgecolor="white")
    ax.set_title("(c) Peak Daily Observed Counts Across 700 Outbreaks")
    ax.set_xlabel("$\\log_{10}(\\max_t y_{\\mathrm{obs},t})$")
    ax.set_ylabel("Outbreaks")

    # (d) Example R0 vs R5 shock-backlog trajectory
    ax = axes[1, 1]
    i0 = int(np.where(regs == "R0_WellSpecified")[0][2])
    i5 = int(np.where(regs == "R5_ShockBacklog")[0][4])
    ax.plot(t, y_fin[i5] / np.maximum(y_fin[i5].mean(), 1.0), color="#333333", lw=1.6, ls="--", label="R5 finalized ($y_{\\mathrm{final}}$)")
    ax.plot(t, y_obs[i5] / np.maximum(y_fin[i5].mean(), 1.0), color="#D55E00", lw=1.7, label="R5 as-of day 83 ($y_{\\mathrm{obs}}$)")
    ax.plot(t, y_obs[i0] / np.maximum(y_fin[i0].mean(), 1.0), color="#0072B2", lw=1.4, alpha=0.8, label="R0 as-of day 83 ($y_{\\mathrm{obs}}$)")
    ax.axvspan(70, 83, color="#D55E00", alpha=0.08, label="Nowcast truncation zone")
    ax.set_title("(d) Example Stationary R0 vs. Shock-Backlog R5 Profiles")
    ax.set_xlabel("Reference day $t$")
    ax.set_ylabel("Mean-normalized daily counts")
    ax.legend(frameon=False, fontsize=7.8)

    fig.suptitle("Frozen Two-Layer Surveillance Misspecification Benchmark (N = 700 Outbreaks)", fontsize=11.5, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_benchmark_design.{ext}"))
    plt.close(fig)


def make_fig2_track_a(models: dict) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=220)
    plt.subplots_adjust(hspace=0.38, wspace=0.23, top=0.88, bottom=0.14, left=0.07, right=0.98)

    colors = {
        "A1_Likelihood_Spline": "#4D4D4D",
        "A2_Naive_NPE": "#D55E00",
        "A3_Generic_Robust_NPE": "#E69F00",
        "A4_Structured_Surveillance_NPE": "#0072B2",
    }
    x = np.arange(len(REGIMES))
    w = 0.19

    panels = [
        (axes[0, 0], "rt_recent14_wis", "(a) Recent-14d $R_t$ WIS (lower better)", "wis"),
        (axes[0, 1], "rt_recent14_cov90", "(b) Recent-14d $R_t$ 90% Coverage", "cov"),
        (axes[1, 0], "rt_full84_wis", "(c) Full-84d $R_t$ WIS (lower better)", "wis"),
        (axes[1, 1], "p_rt_gt1_brier", "(d) $P(R_{\\mathrm{recent}} > 1)$ Brier Score (lower better)", "brier"),
    ]
    for ax, metric, title, kind in panels:
        is_cov = kind == "cov"
        for idx, m in enumerate(TRACK_A_ORDER):
            vals = [models[m]["by_regime"][r][metric] * (100.0 if is_cov else 1.0) for r in REGIMES]
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=colors[m], label=SHORT_LABELS[m])
        if is_cov:
            ax.axhline(90.0, color="#111111", ls="--", lw=1.1, label="90% nominal")
            ax.set_ylim(0, 108)
            ax.set_ylabel("Coverage (%)")
        elif kind == "wis":
            ax.set_ylabel("WIS")
        else:
            ax.set_ylabel("Brier score")
        ax.axvline(4.5, color="#888888", ls=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([REG_SHORT[r] for r in REGIMES], fontsize=8.0)
        ax.set_title(title)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=False, fontsize=8.8)
    fig.suptitle("Track A (Count-Only $y_{\\mathrm{obs}}$): Reproduction-Number Accuracy & Calibration Across Regimes", fontsize=11.5, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_track_a_benchmark.{ext}"))
    plt.close(fig)


def make_fig3_track_b_and_ablation(models: dict) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4), dpi=220)
    plt.subplots_adjust(hspace=0.40, wspace=0.23, top=0.87, bottom=0.14, left=0.07, right=0.98)

    colors_b = {
        "B1_ChainLadder_Baseline": "#009E73",
        "B2_Triangle_Likelihood": "#4D4D4D",
        "B3_Naive_NPE_Tri": "#D55E00",
        "B4_Generic_Robust_NPE_Tri": "#E69F00",
        "B5_Structured_Surveillance_NPE_Tri": "#0072B2",
    }
    x = np.arange(len(REGIMES))
    w = 0.16

    for ax, metric, title, kind in [
        (axes[0, 0], "nowcast_log_wis", "(a) Track B Nowcast $Y_{\\mathrm{final}}$ Log-WIS (lower better)", "lwis"),
        (axes[0, 1], "nowcast_cov90", "(b) Track B Nowcast 90% Coverage", "cov"),
        (axes[1, 0], "rt_recent14_wis", "(c) Track B Recent-14d $R_t$ WIS (lower better)", "wis"),
    ]:
        is_cov = kind == "cov"
        for idx, m in enumerate(TRACK_B_ORDER):
            vals = [models[m]["by_regime"][r][metric] * (100.0 if is_cov else 1.0) for r in REGIMES]
            ax.bar(x + (idx - 2.0) * w, vals, width=w, color=colors_b[m], label=SHORT_LABELS[m])
        if is_cov:
            ax.axhline(90.0, color="#111111", ls="--", lw=1.1, label="90% nominal")
            ax.set_ylim(0, 108)
            ax.set_ylabel("Coverage (%)")
        elif kind == "lwis":
            ax.set_ylabel("Log-WIS")
        else:
            ax.set_ylabel("WIS")
        ax.axvline(4.5, color="#888888", ls=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([REG_SHORT[r] for r in REGIMES], fontsize=7.8)
        ax.set_title(title)

    # Panel (d): All 9 Models 2x2 Input x Method Ablation across Layer A vs Layer B (Rt14 WIS)
    ax = axes[1, 1]
    layers = ["LayerA_InFamily", "LayerB_HeldOut"]
    xl = np.arange(2)
    ab_methods = [
        ("A1_Likelihood_Spline", "A1 Lik.", "#7F8C8D", "//"),
        ("A2_Naive_NPE", "A2 Naive", "#C0392B", "//"),
        ("A3_Generic_Robust_NPE", "A3 Generic", "#E69F00", "//"),
        ("A4_Structured_Surveillance_NPE", "A4 Struct.", "#56B4E9", "//"),
        ("B1_ChainLadder_Baseline", "B1 CL", "#009E73", ""),
        ("B2_Triangle_Likelihood", "B2 TriLik", "#333333", ""),
        ("B3_Naive_NPE_Tri", "B3 N-Tri", "#8E44AD", ""),
        ("B4_Generic_Robust_NPE_Tri", "B4 G-Tri", "#D55E00", ""),
        ("B5_Structured_Surveillance_NPE_Tri", "B5 S-Tri", "#0072B2", ""),
    ]
    wb = 0.092
    for idx, (m, lbl, col, hat) in enumerate(ab_methods):
        vals = [models[m]["by_layer"][ly]["rt_recent14_wis"] for ly in layers]
        ax.bar(xl + (idx - 4.0) * wb, vals, width=wb, color=col, hatch=hat, edgecolor="white", label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels(["Layer A: In-Family\n(R1–R4, n=400)", "Layer B: Strictly Held-Out\n(R5–R6, n=200)"], fontsize=9.0)
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("Recent-14d $R_t$ WIS")
    ax.set_title("(d) 2x2 Ablation Across All 9 Models (Hatched = Count-Only)")
    ax.legend(frameon=False, fontsize=6.9, ncol=3, loc="upper left")

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, frameon=False, fontsize=8.4)
    fig.suptitle("Track B (Count + Reporting Triangle) Performance and 2x2 Information–Method Ablation", fontsize=11.5, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_track_b_and_ablation.{ext}"))
    plt.close(fig)


def attach_mc_se(models: dict) -> None:
    """Attach conservative outbreak-level binomial MC SEs sqrt(p(1-p)/n) for coverage."""
    for md in models.values():
        blocks = [md["OVERALL"]] + list(md.get("by_regime", {}).values()) + list(md.get("by_layer", {}).values())
        for b in blocks:
            n = max(int(b.get("n_outbreaks", 100)), 1)
            for cov_k in ("rt_full84_cov90", "rt_recent14_cov90", "nowcast_cov90"):
                if cov_k in b:
                    p = float(np.clip(b[cov_k], 0.0, 1.0))
                    b[f"{cov_k}_mc_se"] = float(np.sqrt(p * (1.0 - p) / n))


def main() -> None:
    manifest = verify_frozen_sha()
    models = load_all_models()
    attach_mc_se(models)
    scoreboard = {
        "benchmark_sha256": manifest["sha256"],
        "n_total": manifest["n_total"],
        "mc_se_note": "Outbreak-level coverage MC SE sqrt(p(1-p)/n) <= 3.0 pp at n=100, <= 1.5 pp at n=400, <= 2.1 pp at n=200, <= 1.1 pp at n=700.",
        "track_a_order": TRACK_A_ORDER,
        "track_b_order": TRACK_B_ORDER,
        "models": models,
    }
    out_json = os.path.join(THIS_DIR, "step2_master_scoreboard.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(scoreboard, f, indent=2)

    out_csv = os.path.join(THIS_DIR, "step2_tables.csv")
    write_csv(models, out_csv)

    make_fig1_benchmark_design(manifest)
    make_fig2_track_a(models)
    make_fig3_track_b_and_ablation(models)

    print("=== STEP 2 MASTER SCOREBOARD SUMMARY (OVERALL / LayerA / LayerB) ===")
    for grp, order in [("TRACK A (Count-Only)", TRACK_A_ORDER), ("TRACK B (Count+Triangle)", TRACK_B_ORDER)]:
        print(f"\n[{grp}]")
        for m in order:
            ov = models[m]["OVERALL"]
            la = models[m]["by_layer"]["LayerA_InFamily"]
            lb = models[m]["by_layer"]["LayerB_HeldOut"]
            nc_str = ""
            if "nowcast_log_wis" in ov:
                nc_str = f" | NC_lWIS={ov['nowcast_log_wis']:.4f} (LA={la['nowcast_log_wis']:.4f}, LB={lb['nowcast_log_wis']:.4f}) NC_C90={ov['nowcast_cov90']*100:.1f}%"
            print(
                f"  {m:34s} | Rt84_WIS={ov['rt_full84_wis']:.4f} C90={ov['rt_full84_cov90']*100:.1f}% | "
                f"Rt14_WIS={ov['rt_recent14_wis']:.4f} (LA={la['rt_recent14_wis']:.4f}, LB={lb['rt_recent14_wis']:.4f}) C90={ov['rt_recent14_cov90']*100:.1f}% | "
                f"Brier={ov['p_rt_gt1_brier']:.4f}{nc_str}"
            )


if __name__ == "__main__":
    main()
