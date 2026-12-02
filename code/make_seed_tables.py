"""
Tables for the training-seed sweep (main Table 12, supplementary S23) and the
Benjamini-Hochberg family (S24). File names keep the original numbering; the
printed table numbers follow the \\input order in the manuscript.

    python code/make_seed_tables.py
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
RES = os.path.join(STUDY_DIR, "results", "review_round4")
TAB = os.path.join(STUDY_DIR, "paper", "tables")

ARM_LABEL = {
    "B5": r"$B_5$",
    "B5_noCL": r"$B_5$ without explicit CL uplift",
    "B_Shared_eq": r"$B_{\mathrm{Shared, GenNuis}}$ (equal budget)",
    "A4": r"$A_4$",
    "A_Simple": r"$A_{\mathrm{Simple, GenNuis}}$",
}

# Every left arm is a sweep checkpoint; every right arm named "shipped" is the
# released checkpoint, and every other right arm is a sweep checkpoint trained
# with the same seed.
CONTRAST_LABEL = {
    "B5_minus_B2": r"$B_5$ (sweep) $-$ $B_2$",
    "B5_noCL_minus_B2": r"$B_5$ no-CL (sweep) $-$ $B_2$",
    "B_Shared_eq_minus_B2": r"$B_{\mathrm{Shared}}$ (sweep) $-$ $B_2$",
    "A4_minus_B2": r"$A_4$ (sweep) $-$ $B_2$",
    "A_Simple_minus_B2": r"$A_{\mathrm{Simple}}$ (sweep) $-$ $B_2$",
    "B5_minus_B5": r"$B_5$ (sweep) $-$ shipped $B_5$",
    "B5_noCL_minus_B5": r"$B_5$ no-CL (sweep) $-$ shipped $B_5$",
    "B_Shared_eq_minus_B5": r"$B_{\mathrm{Shared}}$ (sweep) $-$ shipped $B_5$",
    "A4_minus_B5": r"$A_4$ (sweep) $-$ shipped $B_5$",
    "B5_minus_A4": r"$B_5$ (sweep) $-$ shipped $A_4$",
    "A4_minus_A4": r"$A_4$ (sweep) $-$ shipped $A_4$",
    "B5_minus_B_Shared_eq": r"$B_5$ (sweep) $-$ $B_{\mathrm{Shared}}$ (sweep)",
    "B5_minus_B5_noCL": r"$B_5$ (sweep) $-$ $B_5$ no-CL (sweep)",
    "A_Simple_minus_A4": r"$A_{\mathrm{Simple}}$ (sweep) $-$ $A_4$ (sweep)",
    "B5_noCL_minus_A4": r"$B_5$ no-CL (sweep) $-$ shipped $A_4$",
    "A_Simple_minus_B5": r"$A_{\mathrm{Simple}}$ (sweep) $-$ shipped $B_5$",
    "B_Shared_eq_minus_A4": r"$B_{\mathrm{Shared}}$ (sweep) $-$ shipped $A_4$",
}


def f4(x):
    return f"{x:.4f}"


def s4(x):
    v = f"{x:+.4f}"
    return r"$-$" + v[1:] if v.startswith("-") else "+" + v[1:]


def write(name, lines):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name)


def multiplicity_table() -> None:
    d = json.load(open(os.path.join(RES, "multiplicity.json"), encoding="utf-8"))
    lines = [
        r"\begin{table}[!tbp]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Benjamini-Hochberg control over the full family of pairwise model contrasts "
        r"on recent-14-day $R_t$ WIS (all pairs among the nine estimators; the two declared headline "
        r"endpoints are not adjusted). Two-sided paired bootstrap $p$-values, "
        r"$B=5{,}000$ paired bootstrap resamples shared across contrasts (stratified by regime on v1; "
        r"epidemic-clustered across the 13 paired reporting regimes on v2). Only contrasts that do not "
        r"survive at $q<0.05$ are listed; all others are significant.}",
        r"\label{tab:s24_multiplicity}", r"\begin{tabular}{llrrr}", r"\toprule",
        r"Suite & Contrast & Difference & $p$ & $q$ \\", r"\midrule",
    ]
    for suite in ("v1", "v2"):
        r = d[suite]
        ns = [x for x in r["contrasts"] if x["q"] >= 0.05]
        if not ns:
            lines.append(f"{suite} & all {r['family_size']} contrasts & & & " + r"\\")
        for x in ns:
            lines.append(f"{suite} & ${x['a']}-{x['b']}$ & {s4(x['mean'])} & "
                         f"{x['p']:.3f} & {x['q']:.3f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table_s24_multiplicity.tex", lines)


def main() -> None:
    d = json.load(open(os.path.join(RES, "seed_variance.json"), encoding="utf-8"))

    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Training-seed variability. Each arm was trained five times on the same "
             "data with different seeds, which change weight initialisation and batch order only. "
             "Entries are the mean over seeds of the per-arm recent-14-day $R_t$ WIS, with the "
             "standard deviation across seeds in parentheses; "
             "coverage is the mean $90\\%$ empirical coverage across seeds. Track~B arms are "
             "evaluated without conformal calibration so that the seed distribution is measured "
             "on the raw flow; $A_4$ is trained for 50 epochs with its training-time calibration, "
             "whereas $A_{\\mathrm{Simple, GenNuis}}$ is trained for 35 epochs without calibration.}",
             "\\label{tab:seed_variance}", "\\begin{tabular}{lrrrr}", "\\toprule",
             "Arm & v1 WIS (seed SD) & v1 coverage & v2 WIS (seed SD) & v2 coverage \\\\",
             "\\midrule"]
    for arm in ("B5", "B5_noCL", "B_Shared_eq", "A4", "A_Simple"):
        e1 = d["arms"]["v1"].get(arm)
        e2 = d["arms"]["v2"].get(arm)
        if not e1 or not e2:
            continue
        lines.append(
            f"{ARM_LABEL.get(arm, arm)} & {f4(e1['wis_mean'])} ({e1['wis_seed_sd']:.4f}) & "
            f"{100*e1['cov_mean']:.1f}\\% & {f4(e2['wis_mean'])} ({e2['wis_seed_sd']:.4f}) & "
            f"{100*e2['cov_mean']:.1f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("table_13_seed_variance.tex", lines)

    keys = sorted(d["contrasts"])
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\scriptsize",
             "\\caption{Paired contrasts on both suites for each of the five training seeds, with "
             "the across-seed mean and standard deviation. Left arms are sweep checkpoints; right "
             "arms are either the fixed $B_2$ baseline or sweep checkpoints trained with the same "
             "seed. A contrast is sign-stable when all five seeds agree.}",
             "\\label{tab:s23_seed_contrasts}",
             "\\resizebox{\\textwidth}{!}{%",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Suite & Contrast & s1 & s2 & s3 & s4 & s5 & mean (SD) \\\\", "\\midrule"]
    for k in keys:
        suite, name = k.split(":", 1)
        name = name.replace("pair_", "", 1)
        v = d["contrasts"][k]
        cells = [s4(x) for x in v["per_seed"]]
        while len(cells) < 5:
            cells.append("--")
        lines.append(f"{suite} & {CONTRAST_LABEL.get(name, name.replace('_', ' '))} & " +
                     " & ".join(cells) + f" & {s4(v['mean'])} ({v['seed_sd']:.4f}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("table_s23_seed_contrasts.tex", lines)
    multiplicity_table()


if __name__ == "__main__":
    main()
