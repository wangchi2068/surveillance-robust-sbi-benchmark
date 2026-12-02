"""
Build the version-2 tables from results/review_round3/.

Outputs (paper/tables/):
    table_8_v2_design.tex        regime design and CRN audit
    table_9_v2_contrasts.tex     B5 vs B2 and B5 vs B1 by regime group
    table_10_v2_severity.tex     delay-step and freeze severity curves
    table_11_v2_outfamily.tex    truth families outside the spline basis
    table_12_official.tex        official baselinenowcast comparison
    table_s21_v2_wis.tex         per-regime R_t14 WIS, all nine models
    table_s22_v2_cov.tex         per-regime 90% coverage, all nine models
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
RES_DIR = os.path.join(STUDY_DIR, "results", "review_round3")
TAB_DIR = os.path.join(STUDY_DIR, "paper", "tables")

MODELS = [
    ("A1_Likelihood_Spline", "$A_1$"),
    ("A2_Naive_NPE", "$A_2$"),
    ("A3_Generic_Robust_NPE", "$A_3$"),
    ("A4_Structured_Surveillance_NPE", "$A_4$"),
    ("B1_ChainLadder_Baseline", "$B_1$"),
    ("B2_Triangle_Likelihood", "$B_2$"),
    ("B3_Naive_NPE_Tri", "$B_3$"),
    ("B4_Generic_Robust_NPE_Tri", "$B_4$"),
    ("B5_Structured_Surveillance_NPE_Tri", "$B_5$"),
]
SHORT = {m: s for m, s in MODELS}

REGIME_DESC = {
    "P0_Base": ("--", "stationary reference"),
    "P1_Step3": ("Delay step", "$+3$\\,d at day 42"),
    "P2_Step6": ("Delay step", "$+6$\\,d at day 42"),
    "P3_Step9": ("Delay step", "$+9$\\,d at day 42"),
    "P4_Freeze3": ("Freeze", "3-day freeze, 12\\% retained"),
    "P5_Freeze5": ("Freeze", "5-day freeze, 12\\% retained"),
    "P6_Freeze7": ("Freeze", "7-day freeze, 12\\% retained"),
    "P7_Step6Freeze5": ("Step + freeze", "$+6$\\,d and 5-day freeze"),
    "P8_Drift": ("Delay drift", "$2.5\\to7.5$\\,d logistic"),
    "P9_Ascertain": ("Ascertainment", "$0.42\\to0.15$ logistic"),
    "P10_Weekday": ("Weekday", "fixed weekday profile"),
    "P11_Overdisp": ("Overdispersion", "$\\phi=10$ vs $60$"),
    "P12_All": ("Combined", "drift $+$ ascertainment $+$ weekday $+$ overdispersion"),
    "S1_PiecewiseRt": ("Truth family", "piecewise-constant $R_t$, one intervention"),
    "S2_LogLinearRt": ("Truth family", "log-linear $R_t$ with seasonal modulation"),
    "G1_GIMisspec": ("Transmission", "data from $\\mathrm{GI}(6.8,3.6)$, models assume $\\mathrm{GI}(4.8,2.3)$"),
}

GROUP_LABEL = {
    "WellSpecified": "Well-specified reference",
    "DelayStep": "Delay step ($+3/+6/+9$\\,d)",
    "Freeze": "Freeze (3/5/7\\,d)",
    "CombinedShock": "Step $+$ freeze",
    "Drift": "Delay drift",
    "Ascertainment": "Ascertainment shift",
    "Weekday": "Weekday pattern",
    "Overdispersion": "Overdispersion",
    "CombinedRoutine": "All routine factors",
    "OutOfFamilyTruth": "Out-of-family $R_t$",
    "TransmissionMisspec": "Generation-interval misspecification",
}


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def signed(x, dp=4):
    s = f"{x:+.{dp}f}"
    return "$-$" + s[1:] if s.startswith("-") else "+" + s[1:]


def ci(e, dp=4):
    lo, hi = e["ci"]
    fmt = (lambda v: signed(v, dp))
    return f"{signed(e['mean'], dp)} [{fmt(lo)}, {fmt(hi)}]"


def write(name, lines):
    path = os.path.join(TAB_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name)


def load_per(name):
    return {k: v for k, v in np.load(os.path.join(RES_DIR, "per_outbreak", name + ".npz"),
                                     allow_pickle=True).items()}


def interaction(b5, b2, regime, base, metric="wis14", boot=5000, seed=20270101):
    """(B5 change vs base) minus (B2 change vs base), on the same outbreaks."""
    reg = b5["regime"]
    a, b = reg == regime, reg == base
    d = (b5[metric][a] - b5[metric][b]) - (b2[metric][a] - b2[metric][b])
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(boot)])
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main() -> None:
    ana = json.load(open(os.path.join(RES_DIR, "v2_analysis.json")))
    manifest = json.load(open(os.path.join(STUDY_DIR, "benchmark", "frozen_suite_v2_manifest.json")))
    official_rki = json.load(open(os.path.join(RES_DIR, "official_baseline_rki.json")))
    official_suite = json.load(open(os.path.join(RES_DIR, "official_baseline_suite.json")))
    sb = ana["scoreboard"]

    # ---------------- table_8_v2_design: design ----------------
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Version-2 suite design. One batch of "
             f"{manifest['n_per_regime']} latent epidemics is shared by the thirteen reporting "
             "regimes, so a regime contrast is a within-outbreak contrast; the three truth-family "
             "regimes generate their own latent epidemics because their $R_t$ path is the treatment. "
             "Reporting regimes share the weekday phase and the freeze positions. The negative-binomial "
             "count noise is drawn independently per regime, because rejection sampling cannot be "
             "coupled exactly. Seed "
             f"{manifest['seed']}; content SHA-256 \\nolinkurl{{{manifest['sha256_content'][:16]}}}$\\ldots$.}}",
             "\\label{tab:v2_design}", "\\begin{tabular}{llp{6.4cm}}", "\\toprule",
             "Regime & Factor & Level \\\\", "\\midrule"]
    for reg in manifest["regimes"]:
        factor, level = REGIME_DESC[reg]
        lines.append(f"\\texttt{{{reg.replace('_', chr(92) + '_')}}} & {factor} & {level} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_8_v2_design.tex", lines)

    # ---------------- table_9_v2_contrasts: group contrasts ----------------
    pairs = [("B5_Structured_Surveillance_NPE_Tri", "B2_Triangle_Likelihood", "$B_5-B_2$"),
             ("B5_Structured_Surveillance_NPE_Tri", "B1_ChainLadder_Baseline", "$B_5-B_1$")]
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3.5pt}",
             "\\caption{Paired regime contrasts on the version-2 suite, by mechanism. "
             "Differences are recent-14-day $R_t$ WIS (first model minus second) with 95\\% "
             "percentile intervals from 5{,}000 epidemic-cluster bootstrap resamples over outbreaks "
             "(sharing latent-epidemic draws across coupled reporting regimes and resampling "
             "independently within truth-family regimes). "
             "Negative values favour the first model. Each contrast is computed within regime and "
             "then averaged over the regimes of the block, so it is not affected by the "
             "composition of the suite.}",
             "\\label{tab:v2_contrasts}", "\\begin{tabular}{lrrr}", "\\toprule",
             "Mechanism & $B_5-B_2$ & 95\\% interval & $B_5-B_1$ \\\\", "\\midrule"]
    cg = ana["contrasts_by_group"]
    for grp, label in GROUP_LABEL.items():
        e2 = cg[f"{pairs[0][0]}_minus_{pairs[0][1]}"][grp]["wis14"]
        e1 = cg[f"{pairs[1][0]}_minus_{pairs[1][1]}"][grp]["wis14"]
        lines.append(f"{label} & {signed(e2['mean'])} & "
                     f"[{signed(e2['ci'][0])}, {signed(e2['ci'][1])}] & {signed(e1['mean'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_9_v2_contrasts.tex", lines)

    # ---------------- table_10_v2_severity: severity ----------------
    b5 = ana["models"]["B5_Structured_Surveillance_NPE_Tri"]
    b2 = ana["models"]["B2_Triangle_Likelihood"]
    pb5 = load_per("B5_Structured_Surveillance_NPE_Tri")
    pb2 = load_per("B2_Triangle_Likelihood")
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Severity response curves, as paired differences against the stationary "
             "reference regime on the same latent epidemics. Entries are $B_5$ and $B_2$ recent-14-day "
             "$R_t$ WIS and 90\\% coverage change (percentage points) at each severity level, with 95\\% "
             "bootstrap intervals over outbreaks. The last column is the difference-in-differences, "
             "the change in the $B_5-B_2$ gap relative to the base regime; a positive entry means "
             "$B_5$ degrades faster.}",
             "\\label{tab:v2_severity}", "\\resizebox{\\textwidth}{!}{%",
             "\\begin{tabular}{lrrrrr}", "\\toprule",
             "Severity & $B_5$ $\\Delta$WIS & $B_5$ $\\Delta$cov (pp) & $B_2$ $\\Delta$WIS & "
             "$B_2$ $\\Delta$cov (pp) & $B_5-B_2$ interaction \\\\",
             "\\midrule",
             "\\multicolumn{6}{l}{\\textit{Delay step (mean delay after day 42)}} \\\\"]
    for reg in ("P1_Step3", "P2_Step6", "P3_Step9"):
        e5 = b5["severity"]["delay_step"][reg]
        e2_ = b2["severity"]["delay_step"][reg]
        it = interaction(pb5, pb2, reg, "P0_Base")
        lines.append(f"{REGIME_DESC[reg][1]} & {ci(e5['wis14'])} & {signed(100*e5['cov90_14']['mean'],1)} & "
                     f"{ci(e2_['wis14'])} & {signed(100*e2_['cov90_14']['mean'],1)} & "
                     f"{signed(it[0])} [{signed(it[1])}, {signed(it[2])}] \\\\")
    lines.append("\\addlinespace")
    lines.append("\\multicolumn{6}{l}{\\textit{Reporting freeze duration (12\\% retained)}} \\\\")
    for reg in ("P4_Freeze3", "P5_Freeze5", "P6_Freeze7"):
        e5 = b5["severity"]["freeze"][reg]
        e2_ = b2["severity"]["freeze"][reg]
        it = interaction(pb5, pb2, reg, "P0_Base")
        lines.append(f"{REGIME_DESC[reg][1]} & {ci(e5['wis14'])} & {signed(100*e5['cov90_14']['mean'],1)} & "
                     f"{ci(e2_['wis14'])} & {signed(100*e2_['cov90_14']['mean'],1)} & "
                     f"{signed(it[0])} [{signed(it[1])}, {signed(it[2])}] \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("table_10_v2_severity.tex", lines)

    # ---------------- table_11_v2_outfamily: out-of-family ----------------
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3.5pt}",
             "\\caption{Truth families outside the six-function cubic B-spline basis that every "
             "spline estimator assumes. The best least-squares spline projection of the piecewise "
             f"truth has a maximum absolute log residual of {manifest['out_of_family_projection_residual_log']['piecewise']['max_abs_log']:.2f}, "
             f"and of the log-linear truth {manifest['out_of_family_projection_residual_log']['loglinear']['max_abs_log']:.2f}. "
             "Values are recent-14-day $R_t$ WIS with 90\\% coverage in brackets.}",
             "\\label{tab:v2_outfamily}", "\\begin{tabular}{lrrrr}", "\\toprule",
             "Model & $S_1$ WIS & $S_1$ cov & $S_2$ WIS & $S_2$ cov \\\\", "\\midrule"]
    for m, lab in MODELS:
        s1, s2 = sb[m]["S1_PiecewiseRt"], sb[m]["S2_LogLinearRt"]
        lines.append(f"{lab} & {f4(s1['wis14'])} & {f3(s1['cov90_14'])} & "
                     f"{f4(s2['wis14'])} & {f3(s2['cov90_14'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_11_v2_outfamily.tex", lines)

    # ---------------- table_12_official: official baseline ----------------
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Official \\texttt{baselinenowcast} implementation (R package 0.2.2, "
             f"{official_rki['national']['draws']:,} draws) on the same reporting triangles as the "
             "in-house comparators, with nowcast log-WIS and 90\\% coverage. National rows are the "
             "14 non-overlapping RKI windows and the state rows the 128 state--wave triangles. The "
             "synthetic rows are evaluated on the outbreaks where the official implementation "
             "converges, and the in-house numbers are recomputed on that same subset.}",
             "\\label{tab:official}", "\\begin{tabular}{lrrrrr}", "\\toprule",
             "Panel & Official & $B_1$ & $B_2$ & $B_5$ & $n$ \\\\", "\\midrule"]
    rki = json.load(open(os.path.join(STUDY_DIR, "results", "step3_rki_results.json")))
    nav = official_rki["national"]["vs_final_21d"]
    stv = official_rki["states"]["vs_final_21d"]
    for panel, key, label, n in (("national", "national_DE", "RKI National DE", 14),
                                 ("states", "states_16", "RKI 16 states", 128)):
        o = official_rki[panel]["vs_final_21d"]
        cells = []
        for m in ("B1_ChainLadder_Baseline", "B2_Triangle_Likelihood",
                  "B5_Structured_Surveillance_NPE_Tri"):
            v = rki[key][m]
            cells.append(f"{f4(v['nowcast_21d_log_wis'])} ({f3(v['nowcast_21d_cov90'])})")
        lines.append(f"{label} & {f4(o['nc_logwis'])} ({f3(o['nc_cov90'])}) & " +
                     " & ".join(cells) + f" & {n} \\\\")
    lines.append("\\addlinespace")
    for reg, label in (("P0_Base", "Synthetic stationary"), ("P3_Step9", "Synthetic $+9$\\,d step"),
                       ("P6_Freeze7", "Synthetic 7-day freeze")):
        o = official_suite[reg]
        z = np.load(os.path.join(RES_DIR, "official", "suite", f"{reg}_samples.npz"))
        idx = z["idx"]
        vals = []
        for f in ("B1_ChainLadder_Baseline", "B2_Triangle_Likelihood", "B5_Structured_Surveillance_NPE_Tri"):
            a = np.load(os.path.join(RES_DIR, "per_outbreak", f + ".npz"))
            vals.append(f"{f4(float(np.mean(a['nc_logwis'][idx])))} ({f3(float(np.mean(a['nc_cov90'][idx])))})")
        lines.append(f"{label} & {f4(o['nc_logwis'])} ({f3(o['nc_cov90'])}) & " +
                     " & ".join(vals) + f" & {o['n_outbreaks']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_12_official.tex", lines)

    # ---------------- S21/S22: per-regime scoreboards ----------------
    regimes = manifest["regimes"]
    short_reg = {
        "P0_Base": "P0", "P1_Step3": "P1", "P2_Step6": "P2", "P3_Step9": "P3",
        "P4_Freeze3": "P4", "P5_Freeze5": "P5", "P6_Freeze7": "P6", "P7_Step6Freeze5": "P7",
        "P8_Drift": "P8", "P9_Ascertain": "P9", "P10_Weekday": "P10", "P11_Overdisp": "P11",
        "P12_All": "P12", "S1_PiecewiseRt": "S1", "S2_LogLinearRt": "S2", "G1_GIMisspec": "G1",
    }
    for name, metric, label, dp in (
        ("table_s21_v2_wis.tex", "wis14", "Recent-14-day $R_t$ WIS", 4),
        ("table_s22_v2_cov.tex", "cov90_14", "Recent-14-day $R_t$ 90\\% coverage", 3),
    ):
        head = " & ".join(short_reg[r] for r in regimes)
        lines = ["\\begin{table}[!tbp]", "\\centering", "\\tiny",
                 "\\setlength{\\tabcolsep}{2.5pt}",
                 f"\\caption{{{label} by version-2 regime for the nine estimators. Regime codes are "
                 "defined in Table~\\ref{tab:v2_design}.}",
                 f"\\label{{tab:{'s21_v2_wis' if metric == 'wis14' else 's22_v2_cov'}}}",
                 "\\resizebox{\\textwidth}{!}{%",
                 "\\begin{tabular}{l" + "r" * len(regimes) + "}", "\\toprule",
                 "Model & " + head + " \\\\", "\\midrule"]
        for m, lab in MODELS:
            cells = [f"{sb[m][r][metric]:.{dp}f}" for r in regimes]
            lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
        write(name, lines)


if __name__ == "__main__":
    main()
