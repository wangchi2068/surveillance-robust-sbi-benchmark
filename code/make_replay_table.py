"""Table S25: severity sweep of the RKI reporting-shock replays.

    python code/make_replay_table.py
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
TAB = os.path.join(STUDY_DIR, "paper", "tables")
RES = os.path.join(STUDY_DIR, "results", "step3_rki_results.json")

ORDER = [
    ("HolidayFreeze_AtEval_r30", "Freeze at evaluation, 30\\% retained"),
    ("HolidayFreeze_AtEval", "Freeze at evaluation, 15\\% retained"),
    ("HolidayFreeze_AtEval_r05", "Freeze at evaluation, 5\\% retained"),
    ("AbruptDelayShift_2d", "Delay shift $+2$\\,d"),
    ("AbruptDelayShift_3d", "Delay shift $+3$\\,d"),
    ("AbruptDelayShift_5d", "Delay shift $+5$\\,d"),
]
MODELS = [("B1_ChainLadder_Baseline", "$B_1$"), ("B2_Triangle_Likelihood", "$B_2$"),
          ("B5_Structured_Surveillance_NPE_Tri", "$B_5$")]


def f4(x):
    return f"{x:.4f}"


def main() -> None:
    d = json.load(open(RES, encoding="utf-8"))["adversarial_rki_replay"]
    lines = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Severity sweep of the author-designed RKI replays on the 128 state--wave "
             "triangles: one assessment-day freeze that retains $30\\%$, $15\\%$ or $5\\%$ of the affected "
             "counts, and one abrupt delay shift at $+2$, $+3$ or $+5$ days. Entries are $\\mathrm{NC}_{21}$ log-WIS with "
             "$90\\%$ coverage in brackets, scored against $Y_{\\mathrm{final},21\\mathrm{d}}$. The "
             "$15\\%$ and $+3$\\,d rows are the reference replays quoted in the main text.}",
             "\\label{tab:s25_replay_severity}", "\\begin{tabular}{lrrr}", "\\toprule",
             "Perturbation & $B_1$ & $B_2$ & $B_5$ \\\\", "\\midrule",
             "\\multicolumn{4}{l}{\\textit{Reporting freeze}} \\\\"]
    for key, label in ORDER[:3]:
        cells = []
        for m, _ in MODELS:
            v = d[key]["by_model"][m]
            cells.append(f"{f4(v['nowcast_21d_log_wis'])} ({100*v['nowcast_21d_cov90']:.1f}\\%)")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
    lines.append("\\multicolumn{4}{l}{\\textit{Abrupt delay shift}} \\\\")
    for key, label in ORDER[3:]:
        cells = []
        for m, _ in MODELS:
            v = d[key]["by_model"][m]
            cells.append(f"{f4(v['nowcast_21d_log_wis'])} ({100*v['nowcast_21d_cov90']:.1f}\\%)")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TAB, "table_s25_replay_severity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote table_s25_replay_severity.tex")


if __name__ == "__main__":
    main()
