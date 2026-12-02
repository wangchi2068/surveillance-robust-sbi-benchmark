"""Table S26: epinowcast on the RKI national windows and the synthetic subset.

    python code/make_epinowcast_table.py
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
RES = os.path.join(STUDY_DIR, "results", "review_round3")
TAB = os.path.join(STUDY_DIR, "paper", "tables")

MODELS = (("B1_ChainLadder_Baseline", "$B_1$"), ("B2_Triangle_Likelihood", "$B_2$"),
          ("B5_Structured_Surveillance_NPE_Tri", "$B_5$"))


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def sgn(x, dp=4):
    s = f"{x:+.{dp}f}"
    return s.replace("-", "$-$")


def paired_ci(a, b, n_boot=5000, seed=20261202):
    """Mean of a - b and a percentile interval from within-regime resampling."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> None:
    rki = json.load(open(os.path.join(RES, "official_baseline_rki_epinowcast.json"), encoding="utf-8"))
    suite = json.load(open(os.path.join(RES, "official_baseline_suite_epinowcast.json"), encoding="utf-8"))
    rki_ref = json.load(open(os.path.join(STUDY_DIR, "results", "step3_rki_results.json"), encoding="utf-8"))

    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{The \\texttt{epinowcast} model (R package 0.7.0, CmdStan 2.40.0, two chains, "
             "400 warm-up and 400 sampling iterations per chain on both the national windows and the "
             "synthetic rows, giving 800 retained posterior draws per triangle) on the same triangles "
             "used for the official baseline comparison, with "
             "generation-interval misspecification added on the synthetic rows. Entries are nowcast "
             "log-WIS with $90\\%$ coverage in brackets. The in-house comparators are scored on the "
             "same windows and on all forty synthetic outbreaks. $n_{\\mathrm{conv}}$ counts fits "
             "with max $\\hat{R} \\le 1.05$, min bulk ESS $\\ge 100$ and no divergent transition.}",
             "\\label{tab:s26_epinowcast}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Panel & Epinowcast & $B_1$ & $B_2$ & $B_5$ & $n$ & $n_{\\mathrm{conv}}$ \\\\",
             "\\midrule"]

    def nconv(block):
        d = block.get("diagnostics") or {}
        v = d.get("n_converged")
        return "--" if v is None else str(v)

    o = rki["national"]["vs_final_21d"]
    cells = []
    for m, _ in MODELS:
        v = rki_ref["national_DE"][m]
        cells.append(f"{f4(v['nowcast_21d_log_wis'])} ({f3(v['nowcast_21d_cov90'])})")
    lines.append(f"RKI National DE & {f4(o['nc_logwis'])} ({f3(o['nc_cov90'])}) & " +
                 " & ".join(cells) +
                 f" & {rki['national']['n_triangles']} & {nconv(rki['national'])} \\\\")

    lines.append("\\addlinespace")
    panels = (("P0_Base", "Synthetic stationary"), ("P3_Step9", "Synthetic $+9$\\,d step"),
              ("P6_Freeze7", "Synthetic 7-day freeze"),
              ("G1_GIMisspec", "Synthetic GI misspecification"))
    missing = [reg for reg, _ in panels if reg not in suite]
    if missing:
        raise SystemExit(f"suite JSON is missing regimes: {missing}")
    paired = []
    for reg, label in panels:
        s = suite[reg]
        z = np.load(os.path.join(RES, "official", "suite", "epinowcast", f"{reg}_samples.npz"))
        idx = z["idx"]
        per = []
        for m, _ in MODELS:
            a = np.load(os.path.join(RES, "per_outbreak", m + ".npz"))
            per.append(f"{f4(float(np.mean(a['nc_logwis'][idx])))} ({f3(float(np.mean(a['nc_cov90'][idx])))})")
            if m.startswith("B5"):
                b5 = a["nc_logwis"][idx]
        lines.append(f"{label} & {f4(s['nc_logwis'])} ({f3(s['nc_cov90'])}) & " +
                     " & ".join(per) + f" & {s['n_outbreaks']} & {nconv(s)} \\\\")
        mu, lo, hi = paired_ci(np.asarray(s["nc_logwis_per_case"]), b5)
        short = label.replace("Synthetic ", "")
        paired.append(f"{short} {sgn(mu)} [{sgn(lo)},{sgn(hi)}]")

    lines += ["\\bottomrule", "\\end{tabular}"]
    lines.append("\\par\\smallskip\\footnotesize Paired differences (\\texttt{epinowcast} $-$ $B_5$, "
                 "nowcast log-WIS; 95\\% percentile intervals from 5{,}000 resamples within regime, "
                 "negative values favour \\texttt{epinowcast}): " + "; ".join(paired) + ".")
    lines.append("\\end{table}")
    with open(os.path.join(TAB, "table_s26_epinowcast.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote table_s26_epinowcast.tex")


if __name__ == "__main__":
    main()
