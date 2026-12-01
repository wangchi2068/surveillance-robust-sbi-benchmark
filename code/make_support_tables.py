#!/usr/bin/env python3
"""Tables S19 (prior-filter effect) and S20 (training-support check) from the analysis outputs.

    python make_support_tables.py <analysis_dir> <tables_dir>
Inputs: analysis/prior_filter.json (analysis_prior_filter.py) and analysis/support_check_rerun.txt
(the reviewer's check_support.py, re-run on a throw-away copy of the repository).
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.dont_write_bytecode = True
ana, tab = sys.argv[1], sys.argv[2]
pf = json.load(open(os.path.join(ana, "prior_filter.json")))
txt = open(os.path.join(ana, "support_check_rerun.txt")).read()


def pct(x, dp=1):
    return f"{100 * x:.{dp}f}"


rows19 = [
    ("Acceptance rate (all prior draws)", pct(pf["acceptance_rate"]) + "\\%", "", ""),
]
acc, rej, allp = pf["accepted"], pf["rejected"], pf["all_proposed"]
lines = ["\\begin{table}[!tbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}",
         f"\\caption{{Effect of the validity filter ($\\sum_t I_t \\ge 200$, $\\max_t I_t \\le 5\\times 10^6$) on the prior over $R_t$, from {pf['n_draws']:,} prior draws (seed {pf['seed']}). "
         f"The acceptance rate is {pct(pf['acceptance_rate'])}\\%. Terciles are taken over all draws.}}",
         "\\label{tab:s19_prior_filter}", "\\begin{tabular}{lrrr}", "\\toprule",
         " & Accepted & Rejected & All draws \\\\", "\\midrule",
         f"Number of draws & {acc['n']:,} & {rej['n']:,} & {allp['n']:,} \\\\",
         f"Mean of $\\log R_t$ over the window & {acc['mean_log_Rt']:+.3f} & {rej['mean_log_Rt']:+.3f} & {allp['mean_log_Rt']:+.3f} \\\\",
         f"Share with $R_{{t=0}} < 1$ (\\%) & {pct(acc['frac_Rt0_below_1'])} & {pct(rej['frac_Rt0_below_1'])} & {pct(allp['frac_Rt0_below_1'])} \\\\",
         f"Share with 7-day mean $R_t > 1$ at the end (\\%) & {pct(acc['frac_Rrecent_above_1'])} & {pct(rej['frac_Rrecent_above_1'])} & {pct(allp['frac_Rrecent_above_1'])} \\\\",
         f"Median $\\log I_0$ & {acc['median_log_I0']:.2f} & {rej['median_log_I0']:.2f} & {allp['median_log_I0']:.2f} \\\\",
         "\\midrule",
         "Acceptance by tercile of mean $\\log R_t$ (\\%) & \\multicolumn{3}{r}{" + ", ".join(pct(x) for x in pf["acceptance_by_mean_logRt_tercile"]) + " (low, middle, high)} \\\\",
         "Acceptance by tercile of $\\log I_0$ (\\%) & \\multicolumn{3}{r}{" + ", ".join(pct(x) for x in pf["acceptance_by_logI0_tercile"]) + " (low, middle, high)} \\\\",
         "\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(tab, "table_s19_prior_filter.tex"), "w").write("\n".join(lines) + "\n")

# ---- S20: parse the support-check output
shock = re.findall(r"shock day (\d+): .*within mean-abs-dev 0\.5d = ([\d.]+); within 1\.0d = ([\d.]+); min=([\d.]+)", txt)
r1 = re.search(r"R1 drift: within 0\.5d = ([\d.]+); within 1\.0d = ([\d.]+)", txt)
r2 = re.search(r"< 0\.1 = ([\d.]+); <0\.2 = ([\d.]+)", txt)
rise = re.search(r">=3d rise in mean delay within 5 days: ([\d.]+); >=5d: ([\d.]+)", txt)
assert len(shock) == 4 and r1 and r2 and rise
lines = ["\\begin{table}[!tbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}",
         "\\caption{Share of 200{,}000 trajectories drawn from the training nuisance generator that lie near the profiles of the held-out and in-family regimes. "
         "Delay profiles are compared by mean absolute deviation of the mean-delay trajectory (days); the $R_2$ ascertainment profile by mean absolute log ratio. "
         "The last row gives the share of training delay trajectories that contain an abrupt rise in mean delay within five days.}",
         "\\label{tab:s20_support}", "\\begin{tabular}{lrrr}", "\\toprule",
         "Profile & Within 0.5\\,d (\\%) & Within 1.0\\,d (\\%) & Closest (d) \\\\", "\\midrule"]
for day, a, b, m in shock:
    lines.append(f"$R_5$ delay step, shock day {day} & {pct(float(a), 2)} & {pct(float(b), 2)} & {float(m):.2f} \\\\")
lines.append(f"$R_1$ logistic delay drift & {pct(float(r1.group(1)), 2)} & {pct(float(r1.group(2)), 2)} & -- \\\\")
lines.append("\\midrule")
lines.append(f"$R_2$ ascertainment drop (log ratio $<0.1$ / $<0.2$) & {pct(float(r2.group(1)), 2)} & {pct(float(r2.group(2)), 2)} & -- \\\\")
lines.append(f"Rise $\\ge 3$\\,d / $\\ge 5$\\,d in mean delay within 5 days & {pct(float(rise.group(1)), 2)} & {pct(float(rise.group(2)), 2)} & -- \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(tab, "table_s20_support_check.tex"), "w").write("\n".join(lines) + "\n")
print("wrote S19, S20")
