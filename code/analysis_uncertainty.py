#!/usr/bin/env python3
"""Uncertainty analysis for the synthetic benchmark, computed from per-outbreak scores.

Inputs
  --dump     directory of per-outbreak .npz files written by dump_per_outbreak.py (one file per
             model; every value is the per-outbreak quantity whose mean is the published score)
  --results  directory with the authors' shipped result JSON files (read only)
  --out      output directory for JSON, LaTeX tables and the figure source data

What it does (all numbers in the revised manuscript's new tables/figure come from here)
  1. consistency check: mean of per-outbreak scores == shipped aggregate JSON
  2. regime-stratified outbreak-level bootstrap (B = 10,000, seed 20261130) for model scores and
     paired contrasts; percentile 95% intervals.  This quantifies test-suite sampling noise only;
     training-run (seed) variability is NOT captured because each model was trained once.
  3. within-regime / regime-demeaned Spearman correlations of Mahalanobis OOD scores with errors
  4. paired comparison of the custom HMC with B5 on the 70-outbreak subset (n=10 per regime)
  5. LaTeX tables (tables/*.tex), data for the forest figure (forest_data.json)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr

sys.dont_write_bytecode = True

SEED = 20261130
NBOOT = 10_000
REGS = ["R0_WellSpecified", "R1_DelayDrift", "R2_AscertainmentShift", "R3_WeekdayOverdisp",
        "R4_CombinedStress", "R5_ShockBacklog", "R6_TransmissionMisspec"]
SUBSETS = {"Overall": list(range(7)), "R0": [0], "LayerA": [1, 2, 3, 4], "LayerB": [5, 6]}

MODEL_FILES = {
    "A1": "A1_Likelihood_Spline", "A2": "A2_Naive_NPE", "A3": "A3_Generic_Robust_NPE",
    "A4": "A4_Structured_Surveillance_NPE",
    "B1": "B1_ChainLadder_Baseline", "B2": "B2_Triangle_Likelihood", "B3": "B3_Naive_NPE_Tri",
    "B4": "B4_Generic_Robust_NPE_Tri", "B5": "B5_Structured_Surveillance_NPE_Tri",
    "A_Simple_Gen": "A_SimpleEnc_GenNuis", "A_Dual_R0": "A_DualBranchEnc_R0",
    "B_Shared_Gen": "B_SharedTriEnc_GenNuis", "B_Struct_R0": "B_StructTriEnc_R0",
    "A4_uncal": "A4_Uncalibrated", "A4_cal": "A4_Calibrated",
    "B5_uncal": "B5_Uncalibrated", "B5_cal": "B5_Calibrated",
}
# shipped JSON each model's aggregate can be checked against: (file, key)
JSON_REF = {
    "A1": ("track_a_likelihood.json", None), "A2": ("track_a_sbi.json", "A2_Naive_NPE"),
    "A3": ("track_a_sbi.json", "A3_Generic_Robust_NPE"), "A4": ("track_a_sbi.json", "A4_Structured_Surveillance_NPE"),
    "B1": ("track_b_baselines.json", "B1_ChainLadder_Baseline"), "B2": ("track_b_baselines.json", "B2_Triangle_Likelihood"),
    "B3": ("track_b_sbi.json", "B3_Naive_NPE_Tri"), "B4": ("track_b_sbi.json", "B4_Generic_Robust_NPE_Tri"),
    "B5": ("track_b_sbi.json", "B5_Structured_Surveillance_NPE_Tri"),
    "A_Simple_Gen": ("ablation_2x2_encoder_nuisance.json", "A_SimpleEnc_GenNuis"),
    "A_Dual_R0": ("ablation_2x2_encoder_nuisance.json", "A_DualBranchEnc_R0"),
    "B_Shared_Gen": ("ablation_2x2_encoder_nuisance.json", "B_SharedTriEnc_GenNuis"),
    "B_Struct_R0": ("ablation_2x2_encoder_nuisance.json", "B_StructTriEnc_R0"),
    "A4_uncal": ("conformal_ablation.json", "A4_Uncalibrated"), "A4_cal": ("conformal_ablation.json", "A4_Calibrated"),
    "B5_uncal": ("conformal_ablation.json", "B5_Uncalibrated"), "B5_cal": ("conformal_ablation.json", "B5_Calibrated"),
}
METRIC_JSON = {"wis14": "rt_recent14_wis", "wis84": "rt_full84_wis", "cov90_14": "rt_recent14_cov90",
               "cov90_84": "rt_full84_cov90", "brier_i": "p_rt_gt1_brier",
               "nc_logwis": "nowcast_log_wis", "nc_cov90": "nowcast_cov90"}
METRIC_LABEL = {"wis14": "R_t^14 WIS", "wis84": "R_t^84 WIS", "cov90_14": "R_t^14 90% coverage",
                "cov90_84": "R_t^84 90% coverage", "brier_i": "Brier P(R>1)", "nc_logwis": "Nowcast log-WIS",
                "nc_cov90": "Nowcast 90% coverage"}

# (id, label, model_a, model_b, metric, in_main_table)
CONTRASTS = [
    ("A4-A2", "A4 vs A2 (naive R0-trained NPE)", "A4", "A2", "wis14", True),
    ("A4-A3", "A4 vs A3 (generic RNPE)", "A4", "A3", "wis14", True),
    ("A4-A1", "A4 vs A1 (approximate likelihood)", "A4", "A1", "wis14", False),
    ("A4u-ASimple", "A4 uncal. vs A-Simple/GenNuis", "A4_uncal", "A_Simple_Gen", "wis14", True),
    ("B5-B2", "B5 vs B2 (triangle likelihood)", "B5", "B2", "wis14", True),
    ("B5-B1", "B5 vs B1 (chain-ladder)", "B5", "B1", "wis14", True),
    ("B5-B3", "B5 vs B3 (naive NPE-Tri)", "B5", "B3", "wis14", False),
    ("B5-B4", "B5 vs B4 (generic RNPE-Tri)", "B5", "B4", "wis14", False),
    ("B5u-BShared", "B5 uncal. vs B-Shared/GenNuis", "B5_uncal", "B_Shared_Gen", "wis14", True),
    ("B5-A4", "B5 vs A4 (value of triangle inputs)", "B5", "A4", "wis14", True),
    ("B5-B2-nc", "B5 vs B2 (triangle likelihood)", "B5", "B2", "nc_logwis", True),
    ("B5-B1-nc", "B5 vs B1 (chain-ladder)", "B5", "B1", "nc_logwis", True),
    ("B5-B3-nc", "B5 vs B3 (naive NPE-Tri)", "B5", "B3", "nc_logwis", True),
    ("B5u-BShared-nc", "B5 uncal. vs B-Shared/GenNuis", "B5_uncal", "B_Shared_Gen", "nc_logwis", True),
    ("A4cal", "A4 calibrated vs uncalibrated", "A4_cal", "A4_uncal", "cov90_14", True),
    ("B5cal", "B5 calibrated vs uncalibrated", "B5_cal", "B5_uncal", "cov90_14", True),
    ("A4cal-w", "A4 calibrated vs uncalibrated", "A4_cal", "A4_uncal", "wis14", False),
    ("B5cal-w", "B5 calibrated vs uncalibrated", "B5_cal", "B5_uncal", "wis14", False),
]


def fmt_val(x: float, metric: str, delta: bool = False) -> str:
    if metric.startswith("cov"):
        v = 100 * x
        return f"{v:+.1f}" if delta else f"{v:.1f}"
    return f"{x:+.4f}" if delta else f"{x:.4f}"


def texify(label: str) -> str:
    """A4 -> $A_4$, B5 -> $B_5$, R0 -> $R_0$ (used for table rows and figure labels)."""
    return re.sub(r"\b([ABR])([0-6])\b", r"$\1_\2$", label)


def tex_minus(s: str) -> str:
    return s.replace("-", "$-$")


def load_models(dump_dir: str):
    models = {}
    for key, fname in MODEL_FILES.items():
        p = os.path.join(dump_dir, fname + ".npz")
        if not os.path.exists(p):
            print(f"[warn] missing per-outbreak file for {key} ({fname})")
            continue
        d = np.load(p, allow_pickle=False)
        models[key] = {k: d[k] for k in d.files}
    return models


def regime_order(regimes: np.ndarray):
    order = []
    for r in REGS:
        idx = np.where(regimes == r)[0]
        assert len(idx) == 100, (r, len(idx))
        order.append(idx)
    return np.stack(order)  # (7,100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tab_dir = os.path.join(args.out, "tables")
    os.makedirs(tab_dir, exist_ok=True)

    models = load_models(args.dump)
    ref_regimes = models["B5"]["regime"]
    order = regime_order(ref_regimes)
    for k, m in models.items():
        assert (m["regime"] == ref_regimes).all(), f"regime order differs for {k}"

    # ------------------------------------------------------------------ 1. consistency
    consistency = {}
    for k, (fname, key) in JSON_REF.items():
        if k not in models:
            continue
        j = json.load(open(os.path.join(args.results, fname), encoding="utf-8"))
        ov = (j[key] if key else j)["OVERALL"]
        row = {}
        for m_key, j_key in METRIC_JSON.items():
            if m_key in models[k] and j_key in ov:
                row[m_key] = {"per_outbreak_mean": float(models[k][m_key].mean()), "shipped_json": float(ov[j_key]),
                              "abs_diff": float(abs(models[k][m_key].mean() - ov[j_key]))}
        consistency[k] = row
    worst = {k: max(v["abs_diff"] for v in r.values()) for k, r in consistency.items()}
    nondet = ["A1", "A2", "A3", "A4", "B1", "B2"]
    det = [k for k in consistency if k not in nondet]

    def _mx(keys, metrics):
        return max(consistency[k][m]["abs_diff"] for k in keys if k in consistency for m in consistency[k] if m in metrics)

    summary = {
        "nondeterministic_models": [k for k in nondet if k in consistency],
        "nondet_max_wis_diff": _mx(nondet, {"wis14", "wis84", "nc_logwis"}),
        "nondet_max_coverage_diff_pp": 100 * _mx(nondet, {"cov90_14", "cov90_84", "nc_cov90"}),
        "nondet_max_brier_diff": _mx(nondet, {"brier_i"}),
        "deterministic_models": det,
        "det_max_abs_diff_all_metrics": _mx(det, set(METRIC_JSON)),
    }
    json.dump({"summary": summary, "max_abs_diff_by_model": worst, "detail": consistency},
              open(os.path.join(args.out, "consistency_check.json"), "w"), indent=2)

    # ------------------------------------------------------------------ 2. bootstrap
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 100, size=(NBOOT, 7, 100))
    rows = np.arange(7)[None, :, None]
    boot_reg: dict[tuple[str, str], np.ndarray] = {}  # (model, metric) -> (B,7) regime means
    point_reg: dict[tuple[str, str], np.ndarray] = {}  # (model, metric) -> (7,)
    for k, m in models.items():
        for metric in METRIC_JSON:
            if metric not in m:
                continue
            v = m[metric][order]  # (7,100)
            point_reg[(k, metric)] = v.mean(axis=1)
            boot_reg[(k, metric)] = v[rows, idx].mean(axis=2)

    def subset_stat(kind: str, key, sub) -> dict:
        regs = SUBSETS[sub] if isinstance(sub, str) else [sub]
        if kind == "model":
            pt = point_reg[key][regs].mean()
            bs = boot_reg[key][:, regs].mean(axis=1)
        else:
            (a, b, metric) = key
            pt = (point_reg[(a, metric)][regs] - point_reg[(b, metric)][regs]).mean()
            bs = (boot_reg[(a, metric)][:, regs] - boot_reg[(b, metric)][:, regs]).mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"est": float(pt), "lo": float(lo), "hi": float(hi)}

    results: dict = {"seed": SEED, "n_boot": NBOOT, "design": "regime-stratified outbreak-level bootstrap, 100 outbreaks per regime",
                     "models": {}, "contrasts": {}, "regimes": {}}
    for k in models:
        results["models"][k] = {}
        for metric in METRIC_JSON:
            if (k, metric) in point_reg:
                results["models"][k][metric] = {s: subset_stat("model", (k, metric), s) for s in SUBSETS}
    for cid, label, a, b, metric, main_t in CONTRASTS:
        if a in models and b in models and (a, metric) in point_reg and (b, metric) in point_reg:
            results["contrasts"][cid] = {"label": label, "a": a, "b": b, "metric": metric, "main": main_t,
                                         **{s: subset_stat("contrast", (a, b, metric), s) for s in SUBSETS}}
    for k in ("A4", "B5", "B2", "B1"):
        results["regimes"][k] = {}
        for metric in METRIC_JSON:
            if (k, metric) in point_reg:
                results["regimes"][k][metric] = {REGS[r]: subset_stat("model", (k, metric), r) for r in range(7)}

    # ------------------------------------------------------------------ 3. OOD within regime
    rng2 = np.random.default_rng(SEED + 1)
    ood = {}
    for k in ("B3", "B5"):
        m = models[k]
        x = m["ood_score"]
        out_k = {"flag_rate": float((x > float(m["ood_thr"])).mean())}
        for tname, t in (("rt14_wis", m["wis14"]), ("nc_logwis", m["nc_logwis"])):
            rho, p = spearmanr(x, t)
            per = {}
            for r, reg in enumerate(REGS):
                ii = order[r]
                if np.ptp(x[ii]) == 0:
                    per[reg] = {"rho": None, "p": None}
                    continue
                rr, pp = spearmanr(x[ii], t[ii])
                per[reg] = {"rho": float(rr), "p": float(pp)}
            rx = np.argsort(np.argsort(x)).astype(float)
            ry = np.argsort(np.argsort(t)).astype(float)
            ex = np.empty(700)
            ey = np.empty(700)
            for ii in order:
                ex[ii] = rx[ii] - rx[ii].mean()
                ey[ii] = ry[ii] - ry[ii].mean()
            rd = float(np.corrcoef(ex, ey)[0, 1])
            cnt = 0
            nperm = 10_000
            for _ in range(nperm):
                ey2 = ey.copy()
                for ii in order:
                    ey2[ii] = ey[rng2.permutation(ii)]
                if abs(np.corrcoef(ex, ey2)[0, 1]) >= abs(rd):
                    cnt += 1
            out_k[tname] = {"pooled_rho": float(rho), "pooled_p": float(p), "per_regime": per,
                            "regime_demeaned_rank_corr": rd, "perm_p": float((cnt + 1) / (nperm + 1))}
        ood[k] = out_k
    results["ood_within_regime"] = ood

    # ------------------------------------------------------------------ 4. HMC vs B5 on SYN70
    hm = json.load(open(os.path.join(args.results, "mcmc_gold_results.json"), encoding="utf-8"))
    syn = hm["synthetic_70_subset"]
    po = syn["per_outbreak"]
    b5 = models["B5"]
    hmc = {"rt14_wis": [], "rt14_cov90": [], "nowcast_log_wis": [], "nowcast_cov90": [], "regime": [], "suite_index": []}
    for r in po:
        for kk in ("rt14_wis", "rt14_cov90", "nowcast_log_wis", "nowcast_cov90"):
            hmc[kk].append(r[kk])
        hmc["regime"].append(r["regime"])
        hmc["suite_index"].append(r["suite_index"])
    hmc = {kk: np.asarray(v) for kk, v in hmc.items()}
    si = hmc["suite_index"].astype(int)
    assert (ref_regimes[si] == hmc["regime"]).all()
    pair = {"rt14_wis": "wis14", "rt14_cov90": "cov90_14", "nowcast_log_wis": "nc_logwis", "nowcast_cov90": "nc_cov90"}
    rng3 = np.random.default_rng(SEED + 2)
    hres = {"by_regime": {}, "overall": {}}

    def paired_boot(h, b):
        n = len(h)
        bi = rng3.integers(0, n, size=(NBOOT, n))
        d = (h - b)[bi].mean(axis=1)
        return (float(np.percentile(h[bi].mean(axis=1), 2.5)), float(np.percentile(h[bi].mean(axis=1), 97.5)),
                float(np.percentile(b[bi].mean(axis=1), 2.5)), float(np.percentile(b[bi].mean(axis=1), 97.5)),
                float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))

    for reg in REGS:
        sel = hmc["regime"] == reg
        entry = {"n": int(sel.sum())}
        for kk, bk in pair.items():
            h = hmc[kk][sel]
            b = b5[bk][si[sel]]
            hl, hh, bl, bh, dl, dh = paired_boot(h, b)
            entry[kk] = {"hmc": float(h.mean()), "hmc_lo": hl, "hmc_hi": hh, "b5": float(b.mean()),
                         "b5_lo": bl, "b5_hi": bh, "diff": float((h - b).mean()), "diff_lo": dl, "diff_hi": dh}
        hres["by_regime"][reg] = entry
    # overall (stratified by regime: resample within each regime)
    ov = {"n": int(len(si))}
    for kk, bk in pair.items():
        hs, bs, ds = [], [], []
        for _ in range(1):
            pass
        h_all = hmc[kk]
        b_all = b5[bk][si]
        regs_arr = hmc["regime"]
        groups = [np.where(regs_arr == reg)[0] for reg in REGS]
        samp_h = np.zeros(NBOOT)
        samp_b = np.zeros(NBOOT)
        for g in groups:
            bi = rng3.integers(0, len(g), size=(NBOOT, len(g)))
            samp_h += h_all[g][bi].mean(axis=1) / len(groups)
            samp_b += b_all[g][bi].mean(axis=1) / len(groups)
        d = samp_h - samp_b
        ov[kk] = {"hmc": float(np.mean([h_all[g].mean() for g in groups])), "b5": float(np.mean([b_all[g].mean() for g in groups])),
                  "diff": float(np.mean([h_all[g].mean() - b_all[g].mean() for g in groups])),
                  "diff_lo": float(np.percentile(d, 2.5)), "diff_hi": float(np.percentile(d, 97.5)),
                  "hmc_lo": float(np.percentile(samp_h, 2.5)), "hmc_hi": float(np.percentile(samp_h, 97.5)),
                  "b5_lo": float(np.percentile(samp_b, 2.5)), "b5_hi": float(np.percentile(samp_b, 97.5))}
    hres["overall"] = ov
    ta = hm["uncontended_timing_audit"]
    per_case = [h / b for h, b in zip(ta["hmc_1thread_ms_per_case"], ta["b5_1thread_ms_per_case"])]
    hres["timing"] = {"n_cases": ta["n_cases"], "cases": ta["cases"],
                      "hmc_1thread_ms": ta["hmc_1thread_ms_per_case"], "b5_1thread_ms": ta["b5_1thread_ms_per_case"],
                      "ratio_per_case_min": float(min(per_case)), "ratio_per_case_max": float(max(per_case)),
                      "ratio_of_means": float(ta["speedup_1t_vs_1t"])}
    d_ess = syn["mcmc_diagnostics"]
    hres["diagnostics"] = {"min_bulk_ess_min": d_ess["min_bulk_ess_min"], "min_bulk_ess_median": d_ess["min_bulk_ess_median"],
                           "frac_all20_rhat_le_1p05": d_ess["frac_max_rhat_all20_le_1_05"],
                           "divergences": d_ess["total_divergent_transitions"]}
    results["hmc_vs_b5_syn70"] = hres

    json.dump(results, open(os.path.join(args.out, "uncertainty_results.json"), "w"), indent=2)

    # ------------------------------------------------------------------ 5. LaTeX tables
    def cell(st: dict, metric: str, delta: bool = True) -> str:
        return tex_minus(f"{fmt_val(st['est'], metric, delta)} [{fmt_val(st['lo'], metric, delta)}, {fmt_val(st['hi'], metric, delta)}]")

    def write(name: str, text: str) -> None:
        with open(os.path.join(tab_dir, name), "w", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")

    # --- main Table: paired contrasts
    def contrast_table(fname, label, caption, panels, only_main):
        ncol = len(panels[0])
        lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
                 f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                 "\\begin{tabular}{p{5.6cm}" + "r" * ncol + "}", "\\toprule"]
        groups = [("wis14", "Recent-14-day $R_t$ WIS, difference (lower is better for the first model)"),
                  ("nc_logwis", "Nowcast log-WIS, difference (lower is better for the first model)"),
                  ("cov90_14", "Recent-14-day $R_t$ 90\\% coverage, difference in percentage points")]
        for pi, cols in enumerate(panels):
            if pi:
                lines.append("\\midrule")
            lines.append(" & ".join(["Contrast"] + [c[1] for c in cols]) + " \\\\")
            lines.append("\\midrule")
            first = True
            for metric, title in groups:
                items = [(cid, c) for cid, c in results["contrasts"].items() if c["metric"] == metric and (c["main"] or not only_main)]
                if not items:
                    continue
                if not first:
                    lines.append("\\addlinespace")
                first = False
                lines.append(f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
                for cid, c in items:
                    lines.append(" & ".join([texify(c["label"]).replace("%", "\\%")] + [cell(c[sub], metric) for sub, _ in cols]) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        write(fname, "\n".join(lines))

    cap7 = ("Paired differences between estimators on the simulated benchmark, with 95\\% percentile intervals from "
            f"{NBOOT:,} regime-stratified outbreak-level bootstrap resamples (100 outbreaks per regime; single trained model per method). "
            "Intervals reflect test-suite sampling only, not training-run variability. "
            "Differences are the first model minus the second, in the units of the metric.")
    contrast_table("table_7_paired_contrasts.tex", "tab:paired", cap7,
                   [[("Overall", "Overall"), ("LayerB", "Layer~B")]], True)
    contrast_table("table_s13_paired_contrasts_full.tex", "tab:s13_paired_full",
                   "All paired contrasts with 95\\% bootstrap intervals for the overall suite, $R_0$, Layer~A and Layer~B (same procedure as Table~\\ref{tab:paired}).",
                   [[("Overall", "Overall"), ("R0", "$R_0$")], [("LayerA", "Layer~A"), ("LayerB", "Layer~B")]], False)

    # --- S14: per-model overall CIs for R_t metrics
    disp = [("A1", "$A_1$ approx.\\ likelihood"), ("A2", "$A_2$ naive NPE"), ("A3", "$A_3$ generic RNPE"),
            ("A4", "$A_4$ structured NPE"), ("B1", "$B_1$ chain-ladder"), ("B2", "$B_2$ triangle likelihood"),
            ("B3", "$B_3$ naive NPE-Tri"), ("B4", "$B_4$ generic RNPE-Tri"), ("B5", "$B_5$ structured NPE-Tri"),
            ("A_Simple_Gen", "$A_{\\mathrm{Simple,GenNuis}}$ (uncal.)"), ("A_Dual_R0", "$A_{\\mathrm{Dual},R_0}$ (uncal.)"),
            ("B_Shared_Gen", "$B_{\\mathrm{Shared,GenNuis}}$ (uncal.)"), ("B_Struct_R0", "$B_{\\mathrm{Struct},R_0}$ (uncal.)")]

    def model_table(fname, label, caption, metrics, subset, models_list):
        lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
                 f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\begin{tabular}{l" + "r" * len(metrics) + "}", "\\toprule",
                 " & ".join(["Model"] + [h for _, h in metrics]) + " \\\\", "\\midrule"]
        for k, name in models_list:
            if k not in models:
                continue
            row = [name]
            for metric, _ in metrics:
                st = results["models"][k].get(metric, {}).get(subset)
                row.append(cell(st, metric, delta=False) if st else "--")
            lines.append(" & ".join(row) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        write(fname, "\n".join(lines))

    cap_boot = ("point estimate [95\\% percentile interval] from {n:,} regime-stratified outbreak-level bootstrap resamples; "
                "the shipped checkpoints are single training runs, so the intervals do not include training-run variability").format(n=NBOOT)
    model_table("table_s14_model_ci_rt.tex", "tab:s14_ci_rt",
                f"Overall $R_t$ scores on the benchmark ($N=700$): {cap_boot}. Coverage in percent.",
                [("wis14", "$R_t^{14}$ WIS"), ("cov90_14", "$R_t^{14}$ cov.\\ (\\%)"), ("wis84", "$R_t^{84}$ WIS")],
                "Overall", disp)
    model_table("table_s15_model_ci_nowcast.tex", "tab:s15_ci_nc",
                f"Overall nowcast and probability scores on the benchmark ($N=700$): {cap_boot}. Nowcasts exist for Track~B models and ablation cells with a nowcast head only.",
                [("nc_logwis", "Nowcast log-WIS"), ("nc_cov90", "Nowcast cov.\\ (\\%)"), ("brier_i", "Brier $P(R>1)$")],
                "Overall", disp)

    # --- S16: per-regime CIs for A4 and B5
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Per-regime scores of $A_4$ and $B_5$ with 95\\% bootstrap intervals over the 100 outbreaks of each regime "
             "(coverage in percent; nominal level 90\\%).}", "\\label{tab:s16_regime_ci}",
             "\\begin{tabular}{llrrr}", "\\toprule",
             "Model & Regime & $R_t^{14}$ WIS & $R_t^{14}$ cov.\\ (\\%) & Nowcast cov.\\ (\\%) \\\\", "\\midrule"]
    for k, nm in (("A4", "$A_4$"), ("B5", "$B_5$")):
        for reg in REGS:
            r = results["regimes"][k]
            cells = [cell(r["wis14"][reg], "wis14", False), cell(r["cov90_14"][reg], "cov90_14", False),
                     cell(r["nc_cov90"][reg], "nc_cov90", False) if "nc_cov90" in r else "--"]
            lines.append(f"{nm} & \\texttt{{{reg.split('_')[0]}}} & " + " & ".join(cells) + " \\\\")
        if k == "A4":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_s16_regime_ci.tex", "\n".join(lines))

    # --- S17: OOD within-regime
    def rho_s(x):
        return "--" if x is None else tex_minus(f"{x:+.2f}")

    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Spearman correlation of the Mahalanobis OOD score with realized error on the benchmark: pooled over 700 outbreaks, "
             "within each regime ($n=100$), and after removing regime means from the ranks (permutation $p$-value, regimes held fixed).}",
             "\\label{tab:s17_ood_within}", "\\begin{tabular}{llrrrrrrrrr}", "\\toprule",
             "Model & Error & Pooled & $R_0$ & $R_1$ & $R_2$ & $R_3$ & $R_4$ & $R_5$ & $R_6$ & Demeaned ($p$) \\\\", "\\midrule"]
    for k, nm in (("B3", "$B_3$"), ("B5", "$B_5$")):
        for tname, tl in (("rt14_wis", "$R_t^{14}$ WIS"), ("nc_logwis", "Nowcast log-WIS")):
            e = ood[k][tname]
            per = [rho_s(e["per_regime"][reg]["rho"]) for reg in REGS]
            pm = e["perm_p"]
            ptxt = f"$<$0.001" if pm < 0.001 else f"{pm:.3f}"
            lines.append(f"{nm} & {tl} & {rho_s(e['pooled_rho'])} & " + " & ".join(per) +
                         f" & {rho_s(e['regime_demeaned_rank_corr'])} ({ptxt}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_s17_ood_within_regime.tex", "\n".join(lines))

    # --- S18: HMC vs B5
    def pctc(v):
        return f"{100 * v:.1f}"

    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Custom joint HMC versus $B_5$ on the same 70 benchmark outbreaks (10 per regime), paired by outbreak. "
             "Entries are means; the last column gives the paired difference (HMC minus $B_5$) with a 95\\% percentile interval from "
             f"{NBOOT:,} bootstrap resamples of the outbreaks within each regime. With $n=10$ the intervals are wide and are shown for orientation only. For $R_0$ coverage, matched $B_5$ draws give 85.7\\% (Table~S12), while the separate re-evaluation used for this paired table gives 80.0\\%; the reported interval uses the latter paired draws. This 5.7-point Monte Carlo difference makes the coverage contrast unstable.}}",
             "\\label{tab:s18_hmc_paired}", "\\begin{tabular}{llrrr}", "\\toprule",
             "Regime & Metric & HMC & $B_5$ & Difference [95\\% interval] \\\\", "\\midrule"]
    rows_spec = [("rt14_wis", "$R_t^{14}$ WIS", False), ("rt14_cov90", "$R_t^{14}$ cov.\\ (\\%)", True),
                 ("nowcast_log_wis", "Nowcast log-WIS", False)]
    for reg in REGS + ["Overall"]:
        e = hres["overall"] if reg == "Overall" else hres["by_regime"][reg]
        nm = "Stratified mean" if reg == "Overall" else f"\\texttt{{{reg.split('_')[0]}}}"
        for kk, lab, is_cov in rows_spec:
            x = e[kk]
            if is_cov:
                a, b, d, lo, hi = pctc(x["hmc"]), pctc(x["b5"]), f"{100 * x['diff']:+.1f}", f"{100 * x['diff_lo']:+.1f}", f"{100 * x['diff_hi']:+.1f}"
            else:
                a, b, d, lo, hi = f"{x['hmc']:.4f}", f"{x['b5']:.4f}", f"{x['diff']:+.4f}", f"{x['diff_lo']:+.4f}", f"{x['diff_hi']:+.4f}"
            lines.append(f"{nm} & {lab} & {a} & {b} & " + tex_minus(f"{d} [{lo}, {hi}]") + " \\\\")
        lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_s18_hmc_paired.tex", "\n".join(lines))

    # --- forest data
    forest = [dict(c, label=texify(c["label"])) for c in results["contrasts"].values() if c["main"] and c["metric"] in ("wis14", "nc_logwis")]
    json.dump(forest, open(os.path.join(args.out, "forest_data.json"), "w"), indent=2)
    print("worst per-model abs diff vs shipped JSON:", json.dumps(worst, indent=1))
    print("tables written:", sorted(os.listdir(tab_dir)))


if __name__ == "__main__":
    main()
