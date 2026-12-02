"""Table 10: recent-14-day R_t MAE of B5 and B2 by mechanism block.

Recomputes the block and pooled MAEs from the per-outbreak files and the
stratified paired bootstrap used elsewhere in the version-2 analysis: one
resample of outbreaks per group per draw, the same resampled outbreaks applied
to both models. Writes results/review_round3/rt_mae_summary.json and
paper/tables/table_10_rt_mae.tex.

    python code/make_rt_mae_table.py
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
PER = os.path.join(RES, "per_outbreak")
TAB = os.path.join(STUDY_DIR, "paper", "tables")

B5 = "B5_Structured_Surveillance_NPE_Tri"
B2 = "B2_Triangle_Likelihood"
LABELS = {
    "WellSpecified": "Well-specified",
    "DelayStep": "Delay step",
    "Freeze": "Freeze",
    "CombinedShock": "Step $+$ freeze",
    "Drift": "Delay drift",
    "Ascertainment": "Ascertainment",
    "Weekday": "Weekday",
    "Overdispersion": "Overdispersion",
    "CombinedRoutine": "All routine",
    "OutOfFamilyTruth": "Out-of-family",
    "TransmissionMisspec": "GI misspec.",
}
BOOT = 5000
SEED = 20260901
CRN_REGIMES = {
    "P0_Base", "P1_Step3", "P2_Step6", "P3_Step9",
    "P4_Freeze3", "P5_Freeze5", "P6_Freeze7", "P7_Step6Freeze5",
    "P8_Drift", "P9_Ascertain", "P10_Weekday", "P11_Overdisp", "P12_All",
}


def f4(x: float) -> str:
    s = f"{abs(x):.4f}"
    return s if x >= 0 else "$-$" + s


def signed(x: float) -> str:
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.4f}"


def interval(lo: float, hi: float) -> str:
    return f"[{signed(lo)}, {signed(hi)}]"


def r6(x: float) -> float:
    return round(float(x), 6)


def main() -> None:
    a = np.load(os.path.join(PER, B5 + ".npz"), allow_pickle=True)
    b = np.load(os.path.join(PER, B2 + ".npz"), allow_pickle=True)
    if not (a["regime"] == b["regime"]).all():
        raise SystemExit("per-outbreak regime vectors differ between B5 and B2")
    grp = a["group"]
    reg = a["regime"].astype(str)
    blocks = list(dict.fromkeys(grp.tolist()))
    d = a["rt_err14"] - b["rt_err14"]

    rng = np.random.default_rng(SEED)
    # CRN epidemic-cluster bootstrap: draw ONE shared resample over the 100 latent
    # epidemics across all 13 CRN reporting regimes, plus independent draws for S1, S2, G1.
    crn_draws = rng.integers(0, 100, size=(BOOT, 100))
    indep_draws = {r: rng.integers(0, 100, size=(BOOT, 100)) for r in ("S1_PiecewiseRt", "S2_LogLinearRt", "G1_GIMisspec")}

    boot_blk = {g: np.zeros(BOOT, dtype=np.float64) for g in blocks}
    boot_pool = np.zeros(BOOT, dtype=np.float64)
    total_n = len(d)
    for g in blocks:
        m_g = grp == g
        regs_g = list(dict.fromkeys(reg[m_g]))
        n_g = int(m_g.sum())
        acc = np.zeros(BOOT, dtype=np.float64)
        crn_g = [r for r in regs_g if r in CRN_REGIMES]
        if crn_g:
            mat = np.stack([d[reg == r] for r in crn_g], axis=1)
            acc += mat.sum(axis=1)[crn_draws].sum(axis=1)
        for r in regs_g:
            if r not in CRN_REGIMES:
                vec = d[reg == r]
                acc += vec[indep_draws[r]].sum(axis=1)
        boot_blk[g] = acc / n_g
        boot_pool += acc
    boot_pool /= total_n

    def row(g: str) -> dict:
        m = grp == g
        return {
            "block": g,
            "n": int(m.sum()),
            "b5_mae": r6(a["rt_err14"][m].mean()),
            "b2_mae": r6(b["rt_err14"][m].mean()),
            "diff_b5_minus_b2": r6(d[m].mean()),
            "diff_ci95": [r6(np.quantile(boot_blk[g], 0.025)),
                          r6(np.quantile(boot_blk[g], 0.975))],
            "coverage_diff_pp_b5_minus_b2": r6(
                100.0 * (a["cov90_14"][m].mean() - b["cov90_14"][m].mean())),
        }

    rows = [row(g) for g in blocks]
    pooled = {
        "block": "Pooled_all_1600_outbreaks",
        "n": int(len(d)),
        "b5_mae": r6(a["rt_err14"].mean()),
        "b2_mae": r6(b["rt_err14"].mean()),
        "diff_b5_minus_b2": r6(d.mean()),
        "diff_ci95": [r6(np.quantile(boot_pool, 0.025)),
                      r6(np.quantile(boot_pool, 0.975))],
        "coverage_diff_pp_b5_minus_b2": r6(
            100.0 * (a["cov90_14"].mean() - b["cov90_14"].mean())),
    }

    out = {
        "metric": "recent-14-day R_t mean absolute error (field rt_err14, in R_t units)",
        "suite": "version-2, 1600 outbreaks",
        "n_outbreaks": int(len(d)),
        "models": {"first": B5, "second": B2},
        "difference": "first minus second; lower is better for the first model",
        "bootstrap": {
            "design": ("epidemic-cluster paired bootstrap (sharing the latent-epidemic resample "
                       "across the thirteen paired reporting regimes and resampling independently "
                       "within S1, S2, G1)"),
            "resamples": BOOT,
            "seed": SEED,
            "interval": "percentile [2.5%, 97.5%]",
        },
        "blocks": rows,
        "pooled": pooled,
    }
    with open(os.path.join(RES, "rt_mae_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    lines = [
        "\\begin{table}[!tbp]", "\\centering", "\\footnotesize",
        "\\setlength{\\tabcolsep}{2pt}",
        "\\caption{Recent-14-day $R_t$ mean absolute error (MAE, in $R_t$ units) of the "
        "structured surveillance NPE $B_5$ and the triangle likelihood $B_2$, by mechanism "
        "block and pooled over all 1{,}600 outbreaks of the version-2 suite. Differences are "
        "$B_5-B_2$. The 95\\% intervals are percentile intervals from 5{,}000 epidemic-cluster paired "
        "bootstrap resamples (sharing the latent-epidemic resample across the thirteen paired reporting "
        "regimes and resampling independently within each truth-family regime). Lower MAE is better, so a negative "
        "difference favours $B_5$. Block labels follow Table~\\ref{tab:v2_contrasts}, with "
        "out-of-family the two $R_t$ truth families outside the spline basis and GI the "
        "generation interval.}",
        "\\label{tab:rt_mae}",
        "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
        " & \\multicolumn{2}{c}{MAE} & & \\\\", "\\cmidrule(lr){2-3}",
        "Block & $B_5$ & $B_2$ & $B_5-B_2$ & 95\\% interval \\\\", "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{LABELS.get(r['block'], r['block'])} & {f4(r['b5_mae'])} & {f4(r['b2_mae'])} & "
            f"{signed(r['diff_b5_minus_b2'])} & "
            f"{interval(r['diff_ci95'][0], r['diff_ci95'][1])} \\\\")
    lines += [
        "\\midrule",
        f"Pooled & {f4(pooled['b5_mae'])} & {f4(pooled['b2_mae'])} & "
        f"{signed(pooled['diff_b5_minus_b2'])} & "
        f"{interval(pooled['diff_ci95'][0], pooled['diff_ci95'][1])} \\\\",
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    with open(os.path.join(TAB, "table_10_rt_mae.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"pooled {pooled['diff_b5_minus_b2']:+.4f} "
          f"[{pooled['diff_ci95'][0]:+.4f}, {pooled['diff_ci95'][1]:+.4f}]")
    print("wrote rt_mae_summary.json and table_10_rt_mae.tex")


if __name__ == "__main__":
    main()
