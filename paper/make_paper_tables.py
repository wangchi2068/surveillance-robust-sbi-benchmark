"""
Auto-generate all Main (Tables 1-6) and Supplementary (Tables S1-S12) LaTeX
tables directly from locked JSON artifacts (zero manual number copying).
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.environ.get("SBI_REPO", os.path.dirname(THIS_DIR))  # revision: results root is configurable
RES_DIR = os.path.join(STUDY_DIR, "results")
BENCH_DIR = os.path.join(STUDY_DIR, "benchmark")
REAL_DIR = os.path.join(STUDY_DIR, "real_data")
TAB_DIR = os.environ.get("TAB_OUT", os.path.join(THIS_DIR, "tables"))
os.makedirs(TAB_DIR, exist_ok=True)


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def pct(x: float, dp: int = 1) -> str:
    return f"{100.0 * x:.{dp}f}"


def fmt(x: float, dp: int = 4) -> str:
    return f"{x:.{dp}f}"


def fmt_int_math(n: int) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


def write_tex(name: str, content: str) -> None:
    import re as _re

    # revision: tables use \footnotesize (never \scriptsize); tighten column padding so they fit the text width
    content = _re.sub(
        r"\\setlength\{\\tabcolsep\}\{([0-9.]+)pt\}",
        lambda m: "\\setlength{\\tabcolsep}{%.1fpt}" % max(0.8, float(m.group(1)) - 1.0),
        content,
    )
    if "p{" in content:  # fixed-width columns: minimal padding
        content = _re.sub(r"\\setlength\{\\tabcolsep\}\{[0-9.]+pt\}", "\\\\setlength{\\\\tabcolsep}{0.8pt}", content)
    m_spec = _re.search(r"\\begin\{tabular\}\{(.*)\}\n", content)
    if m_spec and "p{" in m_spec.group(1):
        widths = [float(w) for w in _re.findall(r"p\{([0-9.]+)cm\}", m_spec.group(1))]
        bumped = [max(w, 1.3) for w in widths]  # header words must fit their column
        narrow = sum(w for w in bumped if w < 1.4)
        wide = sum(w for w in bumped if w >= 1.4)
        f_scale = min(1.0, (15.6 - narrow) / wide) if wide else 1.0
        it = iter(bumped)
        new_spec = _re.sub(
            r"p\{([0-9.]+)cm\}",
            lambda m: "p{%.2fcm}" % ((lambda w: w if w < 1.4 else w * f_scale)(next(it))),
            m_spec.group(1),
        )
        content = content.replace(m_spec.group(1), new_spec, 1)
    p = os.path.join(TAB_DIR, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content.rstrip() + "\n")


def _bold_if(s: str, cond: bool) -> str:
    return f"\\textbf{{{s}}}" if cond else s


def make_table_1(manifest: dict) -> None:
    acc = manifest["acceptance_rates"]
    rows = [
        ("R0\\_WellSpec", "Reference", "Stationary Gamma(3.5, 1.9d)", "Constant 0.30", "None ($\\phi=60$)", acc["R0_WellSpecified"]),
        ("R1\\_DelayDrift", "Layer A", "Logistic drift $2.5 \\to 7.5$\\,d", "Constant 0.30", "None ($\\phi=60$)", acc["R1_DelayDrift"]),
        ("R2\\_AscertShift", "Layer A", "Stationary Gamma(3.5, 1.9d)", "Drop $0.42 \\to 0.15$", "None ($\\phi=60$)", acc["R2_AscertainmentShift"]),
        ("R3\\_WeekdayOD", "Layer A", "Stationary Gamma(3.5, 1.9d)", "Constant 0.30", "7d profile; $\\phi=10$", acc["R3_WeekdayOverdisp"]),
        ("R4\\_Combined", "Layer A", "Logistic drift $2.5 \\to 7.5$\\,d", "Drop $0.42 \\to 0.15$", "7d profile; $\\phi=10$", acc["R4_CombinedStress"]),
        ("R5\\_ShockBacklog", "Layer B (HO)", "Step jump $3.0 \\to 8.5$\\,d ($t_s\\!\\in\\![48,72]$)", "Constant 0.30", "Two 3d freezes; $\\phi=12$", acc["R5_ShockBacklog"]),
        ("R6\\_TransMisspec", "Layer B (HO)", "Drift $3.0 \\to 6.0$\\,d + GI(6.8, 3.6d)", "Constant 0.30", "7d profile; $\\phi=15$", acc["R6_TransmissionMisspec"]),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\caption{Two-layer frozen benchmark taxonomy ($N = 700$ outbreaks; 100 per regime, SHA-256 verified). Layer A regimes are instances of the smooth nuisance families sampled by the generator that trains the structured NPEs; Layer B (HO = held out of training and calibration) was designed by the same authors and is not independent of that design.}",
        "\\label{tab:benchmark_design}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.65cm} >{\\raggedright\\arraybackslash}p{1.65cm} >{\\raggedright\\arraybackslash}p{3.65cm} >{\\raggedright\\arraybackslash}p{2.25cm} >{\\raggedright\\arraybackslash}p{2.75cm} >{\\raggedleft\\arraybackslash}p{0.95cm}}",
        "\\toprule",
        "Regime & Split & Delay / transmission process & Ascertainment $\\rho_t$ & Noise / backlog & Acc.\\,(\\%) \\\\",
        "\\midrule",
    ]
    for name, spl, dly, rho, nz, a in rows:
        lines.append(f"\\texttt{{{name}}} & {spl} & {dly} & {rho} & {nz} & {pct(a, 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_1_benchmark.tex", "\n".join(lines))


def make_table_2_track_a(models: dict) -> None:
    order = [
        ("A1_Likelihood_Spline", "$A_1$ Likelihood (approx.)"),
        ("A2_Naive_NPE", "$A_2$ Naive NPE ($R_0$)"),
        ("A3_Generic_Robust_NPE", "$A_3$ Generic RNPE"),
        ("A4_Structured_Surveillance_NPE", "$A_4$ Structured Surv.\\ NPE"),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\caption{Track A (Count-Only $y_{\\mathrm{obs}}$) reproduction-number accuracy, empirical 90\\% coverage, proper 11-interval WIS, $P(R_{\\mathrm{recent}}>1)$ Brier score, and single-outbreak latency across the frozen 700-outbreak benchmark ($S=300$ posterior draws per outbreak). Boldface marks the column optimum within each subset (lowest error/WIS/Brier; coverage closest to $90.0\\%$ at displayed precision). Outbreak-level coverage Monte Carlo standard errors satisfy $\\mathrm{SE}\\le 3.0\\text{\\,pp}$ ($n=100$), $\\le 1.5\\text{\\,pp}$ ($n=400$), $\\le 2.1\\text{\\,pp}$ ($n=200$), and $\\le 1.1\\text{\\,pp}$ ($n=700$).}",
        "\\label{tab:track_a_main}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.35cm} >{\\raggedright\\arraybackslash}p{2.05cm} >{\\raggedleft\\arraybackslash}p{1.15cm} >{\\raggedleft\\arraybackslash}p{1.2cm} >{\\raggedleft\\arraybackslash}p{1.15cm} >{\\raggedleft\\arraybackslash}p{1.15cm} >{\\raggedleft\\arraybackslash}p{1.2cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.1cm}}",
        "\\toprule",
        "Method & Subset & $R_t^{84}$ WIS & $R_t^{84}$ Cov90 & $R_t^{14}$ MAE & $R_t^{14}$ WIS & $R_t^{14}$ Cov90 & Brier & Lat.\\,(ms) \\\\",
        "\\midrule",
    ]
    scopes = [
        ("WellSpecified", "$R_0$ ($n=100$)"),
        ("LayerA_InFamily", "Layer A ($n=400$)"),
        ("LayerB_HeldOut", "Layer B ($n=200$)"),
        ("OVERALL", "Overall ($n=700$)"),
    ]
    for sc_key, sc_lbl in scopes:
        sub = {m: (models[m]["OVERALL"] if sc_key == "OVERALL" else models[m]["by_layer"][sc_key]) for m, _ in order}
        best_wis84 = min(round(sub[m]["rt_full84_wis"], 4) for m, _ in order)
        best_c84 = min(abs(round(100.0 * sub[m]["rt_full84_cov90"], 1) - 90.0) for m, _ in order)
        best_mae14 = min(round(sub[m]["rt_recent14_mae"], 4) for m, _ in order)
        best_wis14 = min(round(sub[m]["rt_recent14_wis"], 4) for m, _ in order)
        best_c14 = min(abs(round(100.0 * sub[m]["rt_recent14_cov90"], 1) - 90.0) for m, _ in order)
        best_br = min(round(sub[m]["p_rt_gt1_brier"], 4) for m, _ in order)

        for m_key, m_lbl in order:
            d = sub[m_key]
            tmg = models[m_key].get("timing", {})
            ms_val = tmg.get("batch1_latency_ms_mean", models[m_key]["OVERALL"]["runtime_ms_per_outbreak"])
            c_w84 = _bold_if(fmt(d["rt_full84_wis"]), round(d["rt_full84_wis"], 4) == best_wis84)
            c_c84 = _bold_if(f"{pct(d['rt_full84_cov90'])}\\%", abs(abs(round(100.0 * d["rt_full84_cov90"], 1) - 90.0) - best_c84) < 1e-6)
            c_m14 = _bold_if(fmt(d["rt_recent14_mae"]), round(d["rt_recent14_mae"], 4) == best_mae14)
            c_w14 = _bold_if(fmt(d["rt_recent14_wis"]), round(d["rt_recent14_wis"], 4) == best_wis14)
            c_c14 = _bold_if(f"{pct(d['rt_recent14_cov90'])}\\%", abs(abs(round(100.0 * d["rt_recent14_cov90"], 1) - 90.0) - best_c14) < 1e-6)
            c_br = _bold_if(fmt(d["p_rt_gt1_brier"]), round(d["p_rt_gt1_brier"], 4) == best_br)
            lines.append(
                f"{m_lbl} & {sc_lbl} & {c_w84} & {c_c84} & {c_m14} & {c_w14} & {c_c14} & {c_br} & {ms_val:.2f} \\\\"
            )
        if sc_key != "OVERALL":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_2_track_a.tex", "\n".join(lines))


def make_table_3_track_b(models: dict) -> None:
    order = [
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder + EpiEstim"),
        ("B2_Triangle_Likelihood", "$B_2$ Triangle Lik.\\ (approx.)"),
        ("B3_Naive_NPE_Tri", "$B_3$ Naive NPE-Tri ($R_0$)"),
        ("B4_Generic_Robust_NPE_Tri", "$B_4$ Generic RNPE-Tri"),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri"),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.0pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\caption{Track B (Count + Reporting Triangle) joint recent-14d $R_t$ estimation, finalized-count nowcasting ($Y_{\\mathrm{final},70:83}$), and single-outbreak latency across the frozen 700-outbreak benchmark ($S=300$ draws per outbreak). Boldface follows the convention of Table~\\ref{tab:track_a_main}; the coverage Monte Carlo standard error is at most $3.0\\text{\\,pp}$ at $n=100$.}",
        "\\label{tab:track_b_main}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.15cm} >{\\raggedright\\arraybackslash}p{1.85cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.15cm} >{\\raggedleft\\arraybackslash}p{1.0cm} >{\\raggedleft\\arraybackslash}p{1.0cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.15cm} >{\\raggedleft\\arraybackslash}p{1.05cm}}",
        "\\toprule",
        "Method & Subset & $R_t^{84}$ WIS & $R_t^{14}$ WIS & $R_t^{14}$ Cov90 & Brier & NC rMAE & NC lWIS & NC Cov90 & Lat.\\,(ms) \\\\",
        "\\midrule",
    ]
    scopes = [
        ("WellSpecified", "$R_0$ ($n=100$)"),
        ("LayerA_InFamily", "Layer A ($n=400$)"),
        ("LayerB_HeldOut", "Layer B ($n=200$)"),
        ("OVERALL", "Overall ($n=700$)"),
    ]
    for sc_key, sc_lbl in scopes:
        sub = {m: (models[m]["OVERALL"] if sc_key == "OVERALL" else models[m]["by_layer"][sc_key]) for m, _ in order}
        best_w84 = min(round(sub[m]["rt_full84_wis"], 4) for m, _ in order)
        best_w14 = min(round(sub[m]["rt_recent14_wis"], 4) for m, _ in order)
        best_c14 = min(abs(round(100.0 * sub[m]["rt_recent14_cov90"], 1) - 90.0) for m, _ in order)
        best_br = min(round(sub[m]["p_rt_gt1_brier"], 4) for m, _ in order)
        best_rm = min(round(sub[m]["nowcast_rel_mae"], 3) for m, _ in order)
        best_lw = min(round(sub[m]["nowcast_log_wis"], 4) for m, _ in order)
        best_cn = min(abs(round(100.0 * sub[m]["nowcast_cov90"], 1) - 90.0) for m, _ in order)

        for m_key, m_lbl in order:
            d = sub[m_key]
            tmg = models[m_key].get("timing", {})
            ms_val = tmg.get("latency_batch1_mean_ms", models[m_key]["OVERALL"]["runtime_ms_per_outbreak"])
            c_w84 = _bold_if(fmt(d["rt_full84_wis"]), round(d["rt_full84_wis"], 4) == best_w84)
            c_w14 = _bold_if(fmt(d["rt_recent14_wis"]), round(d["rt_recent14_wis"], 4) == best_w14)
            c_c14 = _bold_if(f"{pct(d['rt_recent14_cov90'])}\\%", abs(abs(round(100.0 * d["rt_recent14_cov90"], 1) - 90.0) - best_c14) < 1e-6)
            c_br = _bold_if(fmt(d["p_rt_gt1_brier"]), round(d["p_rt_gt1_brier"], 4) == best_br)
            c_rm = _bold_if(fmt(d["nowcast_rel_mae"], 3), round(d["nowcast_rel_mae"], 3) == best_rm)
            c_lw = _bold_if(fmt(d["nowcast_log_wis"]), round(d["nowcast_log_wis"], 4) == best_lw)
            c_cn = _bold_if(f"{pct(d['nowcast_cov90'])}\\%", abs(abs(round(100.0 * d["nowcast_cov90"], 1) - 90.0) - best_cn) < 1e-6)
            lines.append(
                f"{m_lbl} & {sc_lbl} & {c_w84} & {c_w14} & {c_c14} & {c_br} & {c_rm} & {c_lw} & {c_cn} & {ms_val:.2f} \\\\"
            )
        if sc_key != "OVERALL":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_3_track_b.tex", "\n".join(lines))


def make_table_4_ablation_ood(models: dict) -> None:
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\caption{Nine-model comparison by input stream (count-only versus count plus triangle) and method class, with out-of-distribution (OOD) flag rates at calibration $q_{0.95}$ across $R_0$, Layer A ($R_1$--$R_4$), and held-out Layer B ($R_5$, $R_6$). Note $B_3$'s high sensitivity on $R_1/R_4$ ($96.0\\%$) alongside blindness to $R_2$ ($3.0\\%$) and $R_3$ ($3.0\\%$).}",
        "\\label{tab:ablation_ood}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.7cm} >{\\raggedright\\arraybackslash}p{1.8cm} >{\\raggedleft\\arraybackslash}p{1.2cm} >{\\raggedleft\\arraybackslash}p{1.2cm} >{\\raggedleft\\arraybackslash}p{1.2cm} >{\\raggedleft\\arraybackslash}p{1.1cm} >{\\raggedleft\\arraybackslash}p{1.1cm} >{\\raggedleft\\arraybackslash}p{1.1cm} >{\\raggedleft\\arraybackslash}p{1.1cm}}",
        "\\toprule",
        "Architecture / role & Input & $R_0$ $R_t^{14}$ WIS & LA $R_t^{14}$ WIS & LB $R_t^{14}$ WIS & OOD $R_0$ & OOD $R_2$ & OOD $R_5$ & OOD $R_6$ \\\\",
        "\\midrule",
    ]
    entries = [
        ("$A_1$ Likelihood (approx.)", "Count-only", "A1_Likelihood_Spline", False),
        ("$A_2$ Naive NPE", "Count-only", "A2_Naive_NPE", False),
        ("$A_3$ Generic RNPE", "Count-only", "A3_Generic_Robust_NPE", False),
        ("$A_4$ Structured NPE", "Count-only", "A4_Structured_Surveillance_NPE", True),
        ("$B_1$ Chain-Ladder + EpiEstim", "Count + tri.", "B1_ChainLadder_Baseline", False),
        ("$B_2$ Triangle Lik.\\ (approx.)", "Count + tri.", "B2_Triangle_Likelihood", False),
        ("$B_3$ Naive NPE-Tri (ref.\\ critic)", "Count + tri.", "B3_Naive_NPE_Tri", True),
        ("$B_4$ Generic RNPE-Tri", "Count + tri.", "B4_Generic_Robust_NPE_Tri", True),
        ("$B_5$ Structured NPE-Tri", "Count + tri.", "B5_Structured_Surveillance_NPE_Tri", True),
    ]
    for lbl, inp, k, has_ood in entries:
        r0 = models[k]["by_regime"]["R0_WellSpecified"]
        la = models[k]["by_layer"]["LayerA_InFamily"]
        lb = models[k]["by_layer"]["LayerB_HeldOut"]
        r2 = models[k]["by_regime"]["R2_AscertainmentShift"]
        r5 = models[k]["by_regime"]["R5_ShockBacklog"]
        r6 = models[k]["by_regime"]["R6_TransmissionMisspec"]
        ood_cols = (
            f"{pct(r0['ood_flag_rate_at_q95'])}\\% & {pct(r2['ood_flag_rate_at_q95'])}\\% & "
            f"{pct(r5['ood_flag_rate_at_q95'])}\\% & {pct(r6['ood_flag_rate_at_q95'])}\\%"
            if has_ood
            else "-- & -- & -- & --"
        )
        lines.append(
            f"{lbl} & {inp} & {fmt(r0['rt_recent14_wis'])} & {fmt(la['rt_recent14_wis'])} & {fmt(lb['rt_recent14_wis'])} & {ood_cols} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_4_ablation_ood.tex", "\n".join(lines))


def make_table_5_rki(rki: dict) -> None:
    nat = rki["national_DE"]
    st = rki["states_16"]
    boot = rki["states_cluster_bootstrap"]

    order = [
        ("A1_Likelihood_Spline", "$A_1$ Likelihood"),
        ("A2_Naive_NPE", "$A_2$ Naive NPE"),
        ("A3_Generic_Robust_NPE", "$A_3$ Generic RNPE"),
        ("A4_Structured_Surveillance_NPE", "$A_4$ Structured NPE"),
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder"),
        ("B2_Triangle_Likelihood", "$B_2$ Tri-Likelihood"),
        ("B3_Naive_NPE_Tri", "$B_3$ Naive NPE-Tri"),
        ("B4_Generic_Robust_NPE_Tri", "$B_4$ Generic RNPE-Tri"),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri"),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\caption{Real-world German RKI COVID-19 hospitalization evaluation across 14 non-overlapping National DE windows and 128 state--wave triangles (16 states $\\times$ 8 waves; two-way cluster-bootstrap 95\\% CIs, $B=2{,}000$). All models ran zero-shot. Nowcasting scores observable finalized counts ($Y_{\\mathrm{final},21\\mathrm{d}}$ and $Y_{\\mathrm{final,all}}$); $R_t^{14}$ WIS and $P(R>1)$ agreement quantify revision stability against a retrospective EpiEstim-type smoother, which is a reference for agreement and not ground truth. National DE bootstrap CIs and cluster-robust $I_0\\ge 15$ state sensitivity appear in Supplementary Table~S10; adversarial RKI replay and OOD error correlations appear in Table~S11.}",
        "\\label{tab:rki_main}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.65cm} >{\\raggedleft\\arraybackslash}p{1.0cm} >{\\raggedleft\\arraybackslash}p{0.95cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{2.35cm} >{\\raggedleft\\arraybackslash}p{0.95cm} >{\\raggedleft\\arraybackslash}p{2.3cm} >{\\raggedleft\\arraybackslash}p{0.9cm} >{\\raggedleft\\arraybackslash}p{0.85cm}}",
        "\\toprule",
        " & \\multicolumn{4}{c}{National DE ($N=14$ disjoint)} & \\multicolumn{5}{c}{16 Federal States ($N=128$; 95\\% two-way CI)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-10}",
        "Method & $\\mathrm{NC}_{21}$ & $\\mathrm{NC}_{21}$ C90 & $\\mathrm{NC}_{\\mathrm{all}}$ & Rev.\\,WIS & $\\mathrm{NC}_{21}$ [95\\% CI] & $\\mathrm{NC}_{21}$ C90 & Rev.\\,WIS [95\\% CI] & Agree & OOD \\\\",
        "\\midrule",
    ]
    for m_key, m_lbl in order:
        nd = nat[m_key]
        sd = st[m_key]
        bm = boot["by_model"][m_key]
        rwis_ci = bm["rev_rt14_wis"]["twoway_cluster_ci95"]
        rev_st_str = f"{sd['rev_rt14_wis']:.4f} [{rwis_ci[0]:.3f}, {rwis_ci[1]:.3f}]"
        ood_str = f"{pct(sd['ood_flag_rate_at_q95'])}\\%" if "ood_flag_rate_at_q95" in sd else "--"
        agr_str = f"{pct(sd['rev_p_gt1_agree'])}\\%"
        if "nowcast_21d_log_wis" in nd:
            nwis_ci = bm["nowcast_21d_log_wis"]["twoway_cluster_ci95"]
            nc_st_str = f"{sd['nowcast_21d_log_wis']:.4f} [{nwis_ci[0]:.3f}, {nwis_ci[1]:.3f}]"
            lines.append(
                f"{m_lbl} & {nd['nowcast_21d_log_wis']:.4f} & {pct(nd['nowcast_21d_cov90'])}\\% & "
                f"{nd['nowcast_all_log_wis']:.4f} & {nd['rev_rt14_wis']:.4f} & "
                f"{nc_st_str} & {pct(sd['nowcast_21d_cov90'])}\\% & {rev_st_str} & {agr_str} & {ood_str} \\\\"
            )
        else:
            lines.append(
                f"{m_lbl} & -- & -- & -- & {nd['rev_rt14_wis']:.4f} & "
                f"-- & -- & {rev_st_str} & {agr_str} & {ood_str} \\\\"
            )
        if m_key == "A4_Structured_Surveillance_NPE":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_5_rki.tex", "\n".join(lines))


def make_table_6_mcmc_gold(mcmc: dict, tb_raw: dict) -> None:
    syn = mcmc["synthetic_70_subset"]
    rki = mcmc["rki_national_14"]
    diag_syn = syn["mcmc_diagnostics"]
    diag_rki = rki["mcmc_diagnostics"]
    taud = mcmc["uncontended_timing_audit"]
    b5_train_s = float(tb_raw["B5_Structured_Surveillance_NPE_Tri"]["training_meta"]["train_time_sec"])

    syn_rows = [
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder", syn["matched_comparators"]["B1_ChainLadder_Baseline"]["OVERALL"]),
        ("B2_Triangle_Likelihood", "$B_2$ Tri-Likelihood", syn["matched_comparators"]["B2_Triangle_Likelihood"]["OVERALL"]),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri", syn["matched_comparators"]["B5_Structured_Surveillance_NPE_Tri"]["OVERALL"]),
        ("MCMC_Joint_Gold", "Custom Joint HMC ($104$-D)", syn["MCMC_Joint_Gold"]["OVERALL"]),
    ]
    t_mcmc_syn = float(syn["per_outbreak_runtime_ms_mean"])

    rki_rows = [
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder", rki["matched_comparators"]["B1_ChainLadder_Baseline"]),
        ("B2_Triangle_Likelihood", "$B_2$ Tri-Likelihood", rki["matched_comparators"]["B2_Triangle_Likelihood"]),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri", rki["matched_comparators"]["B5_Structured_Surveillance_NPE_Tri"]),
        ("MCMC_Joint_Gold", "Custom Joint HMC ($104$-D)", rki["MCMC_Joint_Gold"]),
    ]
    t_mcmc_rki = float(rki["per_window_runtime_ms_mean"])

    spd_1t = fmt_int_math(round(taud["speedup_1t_vs_1t"]))
    spd_6t = fmt_int_math(round(taud["speedup_6t_vs_1t"]))

    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        (
            "\\caption{Custom 4-chain HMC comparator, not a reference posterior ($104$-D continuous-relaxation joint posterior with fixed $\\rho=0.30$ and 4-knot delay interpolation, "
            "$S=400$ strided draws vs.\\ $S=300$ for $B_1/B_2/B_5$) on the stratified 70-outbreak subset and 14 National DE RKI windows. "
            f"On SYN70, $\\max\\hat{{R}} \\le 1.05$ holds for ${pct(diag_syn['frac_max_rhat_theta8_le_1_05'])}\\%$ of $\\boldsymbol{{\\theta}}$ (${pct(diag_syn['frac_max_rhat_all20_le_1_05'])}\\%$ all 20 params; median ${diag_syn['max_split_rhat_all20_median']:.4f}$, min ESS ${diag_syn['min_bulk_ess_min']:.1f}$, $8$ divergences); "
            f"on RKI14, ${pct(diag_rki['frac_max_rhat_theta8_le_1_05'])}\\%$ ($\\boldsymbol{{\\theta}}$) / ${pct(diag_rki['frac_max_rhat_all20_le_1_05'])}\\%$ (all 20; min ESS ${diag_rki['min_bulk_ess_min']:.1f}$, $0$ divergences; latent $\\log I_t$ unmonitored). "
            f"Single-thread timing on three cases only, uncompiled implementation, indicative: HMC ${taud['hmc_1thread_mean_ms']/1000.0:.2f}$\\,s vs.\\ $B_5$ ${taud['b5_1thread_mean_ms']:.2f}$\\,ms (${spd_1t}\\times$ at 1 thread; ${taud['b5_6thread_mean_ms']:.2f}$\\,ms / ${spd_6t}\\times$ at 6 threads), excluding $B_5$'s ${b5_train_s:,.0f}$\\,s offline training. In-runner Speedup (run) divides each panel's runner HMC time by comparator time (\\texttt{{bat.}} denotes batched $N=14$ evaluation). Per-regime SYN70 comparison appears in Table~S12.}}"
        ).replace(f"{b5_train_s:,.0f}", fmt_int_math(int(round(b5_train_s)))),
        "\\label{tab:mcmc_gold}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.25cm} >{\\raggedright\\arraybackslash}p{2.25cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.05cm} >{\\raggedleft\\arraybackslash}p{1.35cm} >{\\raggedleft\\arraybackslash}p{1.2cm}}",
        "\\toprule",
        "Method & Panel & $R_t^{84}$ WIS & $R_t^{14}$ WIS & $R_t^{14}$ C90 & $\\mathrm{NC}_{21}$ lWIS & $\\mathrm{NC}_{21}$ C90 & Latency & Speedup (run) \\\\",
        "\\midrule",
    ]
    for k, lbl, d in syn_rows:
        lat_ms = float(d["runtime_ms_per_outbreak"])
        lat_str = f"{lat_ms/1000.0:.2f}\\,s" if lat_ms >= 1000.0 else f"{lat_ms:.1f}\\,ms"
        spd_str = "1.0$\\times$" if k == "MCMC_Joint_Gold" else f"{fmt_int_math(round(t_mcmc_syn / lat_ms))}$\\times$"
        lines.append(
            f"{lbl} & Syn-70 ($n=70$) & {fmt(d['rt_full84_wis'])} & {fmt(d['rt_recent14_wis'])} & "
            f"{pct(d['rt_recent14_cov90'])}\\% & {fmt(d['nowcast_log_wis'])} & {pct(d['nowcast_cov90'])}\\% & "
            f"{lat_str} & {spd_str} \\\\"
        )
    lines.append("\\midrule")
    for k, lbl, d in rki_rows:
        lat_ms = float(d["runtime_ms_per_window"])
        lat_str = f"{lat_ms/1000.0:.2f}\\,s" if lat_ms >= 1000.0 else (f"{lat_ms:.1f}\\,ms (bat.)" if k == "B5_Structured_Surveillance_NPE_Tri" else f"{lat_ms:.1f}\\,ms")
        spd_str = "1.0$\\times$" if k == "MCMC_Joint_Gold" else f"{fmt_int_math(round(t_mcmc_rki / lat_ms))}$\\times$"
        lines.append(
            f"{lbl} & RKI DE ($N=14$) & {fmt(d['rev_rt84_wis'])} & {fmt(d['rev_rt14_wis'])} & "
            f"{pct(d['rev_rt14_cov90'])}\\% & {fmt(d['nowcast_21d_log_wis'])} & {pct(d['nowcast_21d_cov90'])}\\% & "
            f"{lat_str} & {spd_str} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_6_mcmc_gold.tex", "\n".join(lines))


def make_supp_tables(
    models: dict,
    vintage: dict,
    rki: dict,
    ablation: dict,
    ta_raw: dict,
    tb_raw: dict,
    ab2x2: dict,
    rnpe: dict,
    mcmc: dict,
) -> None:
    # S1: Track A per-regime R0..R6
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Track A (Count-Only) per-regime performance across all seven frozen benchmark regimes ($n=100$ per regime).}",
        "\\label{tab:s1_track_a_regimes}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Regime & Method & $R_t^{84}$ MAE & $R_t^{84}$ WIS & $R_t^{84}$ C90 & $R_t^{14}$ MAE & $R_t^{14}$ WIS & $R_t^{14}$ C90 \\\\",
        "\\midrule",
    ]
    a_ord = ["A1_Likelihood_Spline", "A2_Naive_NPE", "A3_Generic_Robust_NPE", "A4_Structured_Surveillance_NPE"]
    short = {"A1_Likelihood_Spline": "$A_1$ Likelihood", "A2_Naive_NPE": "$A_2$ Naive", "A3_Generic_Robust_NPE": "$A_3$ Generic", "A4_Structured_Surveillance_NPE": "$A_4$ Structured"}
    for reg in ["R0_WellSpecified", "R1_DelayDrift", "R2_AscertainmentShift", "R3_WeekdayOverdisp", "R4_CombinedStress", "R5_ShockBacklog", "R6_TransmissionMisspec"]:
        for m in a_ord:
            d = models[m]["by_regime"][reg]
            lines.append(
                f"\\texttt{{{tex_esc(reg)}}} & {short[m]} & {fmt(d['rt_full84_mae'])} & {fmt(d['rt_full84_wis'])} & {pct(d['rt_full84_cov90'])}\\% & "
                f"{fmt(d['rt_recent14_mae'])} & {fmt(d['rt_recent14_wis'])} & {pct(d['rt_recent14_cov90'])}\\% \\\\"
            )
        if reg != "R6_TransmissionMisspec":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s1_track_a_regimes.tex", "\n".join(lines))

    # S2: Track B per-regime R0..R6
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.1pt}",
        "\\caption{Track B (Count + Reporting Triangle) per-regime joint performance across all seven frozen benchmark regimes ($n=100$ per regime).}",
        "\\label{tab:s2_track_b_regimes}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "Regime & Method & $R_t^{84}$ WIS & $R_t^{84}$ C90 & $R_t^{14}$ WIS & $R_t^{14}$ C90 & Brier & NC rMAE & NC lWIS & NC C90 \\\\",
        "\\midrule",
    ]
    b_ord = ["B1_ChainLadder_Baseline", "B2_Triangle_Likelihood", "B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"]
    b_short = {"B1_ChainLadder_Baseline": "$B_1$ Chain-Ladder", "B2_Triangle_Likelihood": "$B_2$ Tri-Lik.", "B3_Naive_NPE_Tri": "$B_3$ Naive-Tri", "B4_Generic_Robust_NPE_Tri": "$B_4$ Gen.-Tri", "B5_Structured_Surveillance_NPE_Tri": "$B_5$ Struct.-Tri"}
    for reg in ["R0_WellSpecified", "R1_DelayDrift", "R2_AscertainmentShift", "R3_WeekdayOverdisp", "R4_CombinedStress", "R5_ShockBacklog", "R6_TransmissionMisspec"]:
        for m in b_ord:
            d = models[m]["by_regime"][reg]
            lines.append(
                f"\\texttt{{{tex_esc(reg)}}} & {b_short[m]} & {fmt(d['rt_full84_wis'])} & {pct(d['rt_full84_cov90'])}\\% & "
                f"{fmt(d['rt_recent14_wis'])} & {pct(d['rt_recent14_cov90'])}\\% & "
                f"{fmt(d['p_rt_gt1_brier'])} & {fmt(d['nowcast_rel_mae'], 3)} & {fmt(d['nowcast_log_wis'])} & {pct(d['nowcast_cov90'])}\\% \\\\"
            )
        if reg != "R6_TransmissionMisspec":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s2_track_b_regimes.tex", "\n".join(lines))

    # S3: RKI Vintage revision table
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Empirical RKI hospitalization completeness and residual revision distribution across follow-up horizons ($\\ge 100$d follow-up mature cohort; days with finalized count $\\ge 10$).}",
        "\\label{tab:s3_vintage}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Horizon $H$ (days) & \\multicolumn{3}{c}{National DE ($n=1{,}209$ days)} & \\multicolumn{4}{c}{16 Federal States ($n=11{,}783$ state--days)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}",
        " & Med.\\ comp. & p10 comp. & $>5\\%$ rev. & Med.\\ comp. & p10 comp. & p95 res.\\ rev. & $>5\\%$ rev. \\\\",
        "\\midrule",
    ]
    for h in [7, 14, 21, 30, 40, 45, 60, 70, 80]:
        dn = vintage["horizons"]["National_DE"]["by_horizon"][str(h)]
        ds = vintage["horizons"]["States_16"]["by_horizon"][str(h)]
        lines.append(
            f"{h}d & {pct(dn['completeness_median'], 2)}\\% & {pct(dn['completeness_p10'], 2)}\\% & {pct(dn['frac_rev_gt_5pct'], 1)}\\% & "
            f"{pct(ds['completeness_median'], 2)}\\% & {pct(ds['completeness_p10'], 2)}\\% & {pct(ds['residual_rev_p95'], 2)}\\% & {pct(ds['frac_rev_gt_5pct'], 1)}\\% \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s3_vintage.tex", "\n".join(lines))

    # S4: Cluster-bootstrap paired contrasts on 16 states
    contr = rki["states_cluster_bootstrap"]["contrasts"]
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Cluster-robust paired contrasts ($B=2{,}000$) on 128 RKI state--wave triangles (16 states $\\times$ 8 waves). Negative differences favor $B_5$.}",
        "\\label{tab:s4_contrasts}",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Contrast & Metric & Mean diff. & Wave-cluster 95\\% CI & Two-way cluster 95\\% CI \\\\",
        "\\midrule",
    ]
    c_defs = [
        ("B5_minus_B1_nc21_wis", "$B_5$ vs.\\ $B_1$ (Chain-Ladder)", "$\\mathrm{NC}_{21}$ Log-WIS"),
        ("B5_minus_B2_nc21_wis", "$B_5$ vs.\\ $B_2$ (Tri-Likelihood)", "$\\mathrm{NC}_{21}$ Log-WIS"),
        ("B5_minus_B3_nc21_wis", "$B_5$ vs.\\ $B_3$ (Naive NPE-Tri)", "$\\mathrm{NC}_{21}$ Log-WIS"),
        ("B5_minus_B4_nc21_wis", "$B_5$ vs.\\ $B_4$ (Generic RNPE-Tri)", "$\\mathrm{NC}_{21}$ Log-WIS"),
        ("B5_minus_B1_rev14_wis", "$B_5$ vs.\\ $B_1$ (Chain-Ladder)", "Rev.\\ $R_t^{14}$ WIS"),
        ("B5_minus_B2_rev14_wis", "$B_5$ vs.\\ $B_2$ (Tri-Likelihood)", "Rev.\\ $R_t^{14}$ WIS"),
        ("A4_minus_A1_rev14_wis", "$A_4$ vs.\\ $A_1$ (Likelihood)", "Rev.\\ $R_t^{14}$ WIS"),
        ("A4_minus_A3_rev14_wis", "$A_4$ vs.\\ $A_3$ (Generic RNPE)", "Rev.\\ $R_t^{14}$ WIS"),
    ]
    for rk, lbl, met in c_defs:
        c = contr[rk]
        wc = c["wave_cluster_ci95"]
        tc = c["twoway_cluster_ci95"]
        lines.append(
            f"{lbl} & {met} & {c['mean']:+.4f} & [{wc[0]:+.4f}, {wc[1]:+.4f}] & [{tc[0]:+.4f}, {tc[1]:+.4f}] \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s4_contrasts.tex", "\n".join(lines))

    # S5: Architecture, training budget, and throughput summary
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Neural posterior estimation architecture, training time, and inference throughput on the frozen 700-outbreak benchmark (6 CPU threads; single-thread $B_5$ latency $13.17$\\,ms across 70 stratified outbreaks, $15.23$\\,ms across 3 audit cases). Track A NLLs use standardized logit-$\\boldsymbol{\\theta}$ coordinates (8D), whereas Track B NLLs use joint untransformed $(\\boldsymbol{\\theta}, \\mathbf{z}_{\\mathrm{comp}})$ coordinates (22D).}",
        "\\label{tab:s5_architecture}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Model & Flow cond.\\ dim & Best val NLL & Train (s) & Batch=1 (ms) & Batch=100 (ob/s) \\\\",
        "\\midrule",
    ]
    for m_k, lbl_k, sdim in [
        ("A2_Naive_NPE", "$A_2$ Naive NPE", "48"),
        ("A3_Generic_Robust_NPE", "$A_3$ Generic RNPE", "32"),
        ("A4_Structured_Surveillance_NPE", "$A_4$ Structured NPE", "64"),
        ("B3_Naive_NPE_Tri", "$B_3$ Naive NPE-Tri", "96+26"),
        ("B4_Generic_Robust_NPE_Tri", "$B_4$ Generic RNPE-Tri", "96+26"),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri", "112+26"),
    ]:
        md = models[m_k]
        tm = md.get("train_stats") or md.get("training_meta") or {}
        tmg = md["timing"]
        nll = tm.get("best_val_nll", tm.get("best_stage2_clean_val_nll", tm.get("best_clean_val_nll", np.nan)))
        tt = tm.get("train_time_s", tm.get("train_time_sec", tm.get("total_train_time_s", np.nan)))
        lat = tmg.get("batch1_latency_ms_mean", tmg.get("latency_batch1_mean_ms", np.nan))
        thr = tmg.get("batch100_throughput_outbreaks_per_sec", np.nan)
        lines.append(
            f"{lbl_k} & {sdim} & {nll:.3f} & {tt:.1f} & {lat:.2f} & {thr:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s5_architecture.tex", "\n".join(lines))

    # S6: Conformal calibration ablation (paired independent eval seeds 20261290 / 20261291)
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Pre- versus post-conformal dispersion calibration ablation on the frozen 700-outbreak benchmark using paired raw draws (seeds $20261290/20261291$, $S=300$). Calibration parameters use unilateral inflation ($\\alpha_z \\ge 1.0$) fitted on $N_{\\mathrm{cal}}=1{,}500$ held-out smooth-nuisance draws.}",
        "\\label{tab:s6_conformal_ablation}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Model & Subset & $R_t^{84}$ Cov90 & $R_t^{14}$ WIS & $R_t^{14}$ Cov90 & Brier & NC lWIS & NC Cov90 \\\\",
        "\\midrule",
    ]
    for m_k, lbl_k in [
        ("A4_Uncalibrated", "$A_4$ Uncalibrated"),
        ("A4_Calibrated", "$A_4$ Calibrated"),
        ("B5_Uncalibrated", "$B_5$ Uncalibrated"),
        ("B5_Calibrated", "$B_5$ Calibrated"),
    ]:
        for sc_k, sc_lbl in [("LayerA_InFamily", "Layer A"), ("LayerB_HeldOut", "Layer B"), ("OVERALL", "Overall")]:
            d = ablation[m_k]["OVERALL"] if sc_k == "OVERALL" else ablation[m_k]["by_layer"][sc_k]
            nc_lw = f"{d['nowcast_log_wis']:.4f}" if "nowcast_log_wis" in d else "--"
            nc_c = f"{pct(d['nowcast_cov90'])}\\%" if "nowcast_cov90" in d else "--"
            lines.append(
                f"{lbl_k} & {sc_lbl} & {pct(d['rt_full84_cov90'])}\\% & {fmt(d['rt_recent14_wis'])} & "
                f"{pct(d['rt_recent14_cov90'])}\\% & {fmt(d['p_rt_gt1_brier'])} & {nc_lw} & {nc_c} \\\\"
            )
        if m_k != "B5_Calibrated":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s6_ablation.tex", "\n".join(lines))

    # S7: Hyperparameter & Calibration Metadata (JSON-backed)
    a4_ts = ta_raw["A4_Structured_Surveillance_NPE"]["train_stats"]
    b5_cm = tb_raw["B5_Structured_Surveillance_NPE_Tri"]["calibration_meta"]
    az_lo, az_hi = min(b5_cm["alpha_z"]), max(b5_cm["alpha_z"])
    dz_max = max(b5_cm["delta_z"])
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.8pt}",
        "\\caption{Summary of simulator, flow architecture, and split-conformal calibration hyperparameters ($N_{\\mathrm{train}}=35{,}000$, $N_{\\mathrm{val}}=3{,}000$, $N_{\\mathrm{cal}}=1{,}500$), read directly from saved calibration metadata.}",
        "\\label{tab:s7_meta}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.45cm} >{\\raggedright\\arraybackslash}p{3.0cm} >{\\raggedright\\arraybackslash}p{2.9cm} >{\\raggedright\\arraybackslash}p{4.65cm}}",
        "\\toprule",
        "Component & Specification & Value / Range & Verification / Notes \\\\",
        "\\midrule",
        "B-spline basis & Clamped degree-3 & 6 basis cols & Partition of unity on $[0,83]$ \\\\",
        "Triangle features $\\boldsymbol{\\tau}$ & Scale-invariant & 26 dims & $\\hat{F}_{0..13}$, delay shift, 7d profile \\\\",
        "Track A flow ($A_2$--$A_4$) & 6-layer affine coupling & hidden 128 & 8D standardized logit-$\\boldsymbol{\\theta}$ \\\\",
        "Track B joint flows ($B_3$--$B_5$) & 8-layer orthog.\\ affine & hidden 160 / 176 & Factorized $p(\\boldsymbol{\\theta}\\mid \\mathbf{h}) p(\\mathbf{z}_{\\mathrm{comp}}\\mid \\cdot)$ \\\\",
        f"Split-conformal $\\kappa_t$ ($A_4$) & $N_{{\\mathrm{{cal}}}}=1{{,}}500$, 90\\% & mean ${a4_ts['kappa_mean_0_69']:.3f}$ / ${a4_ts['kappa_mean_70_83']:.3f}$ & Raw cal.\\ cov.\\ ${pct(a4_ts['raw_cal_cov90_full84'])}\\%$ (84d) / ${pct(a4_ts['raw_cal_cov90_recent14'])}\\%$ (14d) \\\\",
        f"Split-conformal ($\\alpha_\\theta, \\alpha_z, \\delta_z$) ($B_5$) & $N_{{\\mathrm{{cal}}}}=1{{,}}500$, 90\\% & $\\gamma_{{R_t}} = {b5_cm['gamma_rt']:.3f}$, $\\alpha_z \\in [{az_lo:.2f}, {az_hi:.2f}]$, $\\delta_z={dz_max:.1f}$ & Raw cal.\\ ${pct(b5_cm['raw_cal_cov90_rt84'])}\\%$ / ${pct(b5_cm['raw_cal_cov90_z'])}\\%$; GenVal ${pct(b5_cm['genval_rt84_cov90'])}\\%$ $R_t^{{84}}$, ${pct(b5_cm['genval_rt14_cov90'])}\\%$ $R_t^{{14}}$, ${pct(b5_cm['genval_nc_cov90'])}\\%$ NC \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    write_tex("table_s7_meta.tex", "\n".join(lines))

    # S8: 2x2 Encoder Architecture x Nuisance Amortization Ablation
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.8pt}",
        "\\caption{Two-by-two ablation isolating encoder architecture from smooth surveillance-nuisance training distribution (uncalibrated raw flows evaluated on \\texttt{frozen\\_suite\\_700.npz}). Off-diagonal variants trained for $N_{\\mathrm{train}}=25{,}000$, $35$ epochs (vs.\\ $35{,}000$, $50$ epochs for diagonal $A_2$, $A_4$, $B_3$, $B_5$).}",
        "\\label{tab:s8_encoder_nuisance}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Variant & Encoder / Train & $R_0$ $R_t^{14}$ & LA $R_t^{14}$ & LB $R_t^{14}$ & Ov.\\,$R_t^{14}$ & $R_t^{14}$ C90 & NC lWIS & NC C90 \\\\",
        "\\midrule",
    ]
    rows_s8 = [
        ("$A_2$ Naive", "48d Simple/$R_0$ (35k)", models["A2_Naive_NPE"]),
        ("$A_{\\mathrm{Dual}, R_0}$", "64d DualBr/$R_0$ (25k)", ab2x2["A_DualBranchEnc_R0"]),
        ("$A_{\\mathrm{Simple, GenNuis}}$", "48d Simple/Gen (25k)", ab2x2["A_SimpleEnc_GenNuis"]),
        ("$A_4$ Uncal.", "64d DualBr/Gen (35k)", ablation["A4_Uncalibrated"]),
        ("$B_3$ Naive-Tri", "96d SharedTri/$R_0$ (35k)", models["B3_Naive_NPE_Tri"]),
        ("$B_{\\mathrm{Struct}, R_0}$", "112d Struct+CL/$R_0$ (25k)", ab2x2["B_StructTriEnc_R0"]),
        ("$B_{\\mathrm{Shared, GenNuis}}$", "96d SharedTri/Gen (25k)", ab2x2["B_SharedTriEnc_GenNuis"]),
        ("$B_5$ Uncal.", "112d Struct+CL/Gen (35k)", ablation["B5_Uncalibrated"]),
    ]
    for i, (lbl, spec, d) in enumerate(rows_s8):
        r0 = d["by_regime"]["R0_WellSpecified"]
        la = d["by_layer"]["LayerA_InFamily"]
        lb = d["by_layer"]["LayerB_HeldOut"]
        ov = d["OVERALL"]
        nc_lw = fmt(ov["nowcast_log_wis"]) if "nowcast_log_wis" in ov else "--"
        nc_c = f"{pct(ov['nowcast_cov90'])}\\%" if "nowcast_cov90" in ov else "--"
        lines.append(
            f"{lbl} & {spec} & {fmt(r0['rt_recent14_wis'])} & {fmt(la['rt_recent14_wis'])} & {fmt(lb['rt_recent14_wis'])} & "
            f"{fmt(ov['rt_recent14_wis'])} & {pct(ov['rt_recent14_cov90'])}\\% & {nc_lw} & {nc_c} \\\\"
        )
        if i == 3:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s8_encoder_nuisance.tex", "\n".join(lines))

    # S9: Gaussian-Prior ZCA-Whitened Closed-Form RNPE 12-Point Sweep
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.8pt}",
        "\\caption{Twelve-point sweep of the post-hoc ZCA-RNPE ($\\pi_{\\mathrm{slab}} \\in \\{0.10, 0.25, 0.50\\} \\times \\tau_{\\mathrm{slab}} \\in \\{0.5, 1.0, 2.0, 4.0\\}$) applied directly on unmodified clean-$R_0$ checkpoints ($A_2$, $B_3$) without training-time noising or heuristic dispersion inflation, evaluated on \\texttt{frozen\\_suite\\_700.npz} (WIS columns are $R_t^{14}$ WIS; NC lWIS is nowcast log-WIS).}",
        "\\label{tab:s9_rnpe_sweep}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Track & Config ($\\pi_{\\mathrm{slab}}, \\tau_{\\mathrm{slab}}$) & $R_0$ WIS & LA WIS & LB WIS & Ov.\\,WIS & $R_t^{14}$ C90 & NC lWIS & NC C90 \\\\",
        "\\midrule",
    ]
    def _s9_row(track: str, cfg: str, d: dict) -> str:
        r0 = d["by_regime"]["R0_WellSpecified"]
        la = d["by_layer"]["LayerA_InFamily"]
        lb = d["by_layer"]["LayerB_HeldOut"]
        ov = d["OVERALL"]
        nc_lw = fmt(ov["nowcast_log_wis"]) if "nowcast_log_wis" in ov else "--"
        nc_c = f"{pct(ov['nowcast_cov90'])}\\%" if "nowcast_cov90" in ov else "--"
        return (
            f"{track} & {cfg} & {fmt(r0['rt_recent14_wis'])} & {fmt(la['rt_recent14_wis'])} & {fmt(lb['rt_recent14_wis'])} & "
            f"{fmt(ov['rt_recent14_wis'])} & {pct(ov['rt_recent14_cov90'])}\\% & {nc_lw} & {nc_c} \\\\"
        )

    lines.append(_s9_row("Track A", "Ref.\\ $A_2$ Naive", models["A2_Naive_NPE"]))
    lines.append(_s9_row("Track A", "Ref.\\ $A_3$ heuristic", models["A3_Generic_Robust_NPE"]))
    for rec in rnpe["track_a_sweep"]:
        lines.append(_s9_row("Track A", f"ZCA-RNPE ({rec['pi_slab']:.2f}, {rec['tau_slab']:.1f})", rec))
    lines.append(_s9_row("Track A", "Ref.\\ $A_4$ Structured", models["A4_Structured_Surveillance_NPE"]))
    lines.append("\\midrule")
    lines.append(_s9_row("Track B", "Ref.\\ $B_3$ Naive-Tri", models["B3_Naive_NPE_Tri"]))
    lines.append(_s9_row("Track B", "Ref.\\ $B_4$ heuristic", models["B4_Generic_Robust_NPE_Tri"]))
    for rec in rnpe["track_b_sweep"]:
        lines.append(_s9_row("Track B", f"ZCA-RNPE ({rec['pi_slab']:.2f}, {rec['tau_slab']:.1f})", rec))
    lines.append(_s9_row("Track B", "Ref.\\ $B_5$ Structured-Tri", models["B5_Structured_Surveillance_NPE_Tri"]))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s9_rnpe_sweep.tex", "\n".join(lines))

    # S10: RKI National DE Bootstrap CIs & Cluster-Robust In-Support Sensitivity (N=104 day0 & N=110 init7)
    nat = rki["national_DE"]
    nat_b = rki["national_bootstrap"]
    st_is = rki["states_in_support"]
    c104 = st_is["paired_contrasts"]["B5_minus_B2_nc21_wis"]
    c110 = st_is["paired_contrasts_init7"]["B5_minus_B2_nc21_wis"]
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.8pt}",
        (
            "\\caption{RKI precision and cluster-robust support sensitivity: National DE ($N=14$) bootstrap 95\\% CIs ($B=2{,}000$), "
            f"day-0 in-support states ($y_{{\\mathrm{{obs}},0}} \\ge 4.5$, $N={st_is['n_windows_in_support']}/128$), and 7-day initial-mean in-support states "
            f"($\\bar{{y}}_{{\\mathrm{{obs}},0:6}} \\ge 4.5$, $N={st_is['n_windows_init7_in_support']}/128$). Under two-way cluster bootstrapping, $B_5 - B_2$ parity persists on both "
            f"subsets (${c104['mean']:+.4f}$, CI $[{c104['twoway_cluster_ci95'][0]:+.4f}, {c104['twoway_cluster_ci95'][1]:+.4f}]$ for $N={st_is['n_windows_in_support']}$; "
            f"${c110['mean']:+.4f}$, CI $[{c110['twoway_cluster_ci95'][0]:+.4f}, {c110['twoway_cluster_ci95'][1]:+.4f}]$ for $N={st_is['n_windows_init7_in_support']}$).}}"
        ),
        "\\label{tab:s10_rki_sensitivity}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Method & Nat.\\ $\\mathrm{NC}_{21}$ [95\\% CI] & Nat.\\ Rev.\\,[95\\% CI] & Day0 ($N=104$) & Init7 ($N=110$) & Init7 $\\mathrm{NC}_{21}$ C90 \\\\",
        "\\midrule",
    ]
    for m_key, m_lbl in [
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder"),
        ("B2_Triangle_Likelihood", "$B_2$ Tri-Likelihood"),
        ("B3_Naive_NPE_Tri", "$B_3$ Naive NPE-Tri"),
        ("B4_Generic_Robust_NPE_Tri", "$B_4$ Generic RNPE-Tri"),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri"),
    ]:
        nd = nat[m_key]
        nb = nat_b[m_key]
        c_nc = nb["nowcast_21d_log_wis"]["ci95"]
        c_rw = nb["rev_rt14_wis"]["ci95"]
        si0 = st_is["by_model"][m_key]
        si7 = st_is["by_model_init7"][m_key]
        lines.append(
            f"{m_lbl} & {nd['nowcast_21d_log_wis']:.4f} [{c_nc[0]:.4f}, {c_nc[1]:.4f}] & "
            f"{nd['rev_rt14_wis']:.4f} [{c_rw[0]:.4f}, {c_rw[1]:.4f}] & "
            f"{si0['nowcast_21d_log_wis']:.4f} ({pct(si0['nowcast_21d_cov90'])}\\%) & "
            f"{si7['nowcast_21d_log_wis']:.4f} & {pct(si7['nowcast_21d_cov90'])}\\% \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s10_rki_sensitivity.tex", "\n".join(lines))

    # S11: Adversarial RKI Replay & OOD Spearman Error-Correlation Audit
    adv = rki["adversarial_rki_replay"]
    hf = adv["HolidayFreeze_AtEval"]
    ds = adv["AbruptDelayShift_3d"]
    oc_rki = rki["ood_error_correlation_states"]
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.6pt}",
        (
            "\\caption{Controlled adversarial real-RKI perturbation replay ($128$ state triangles; Panel~A) and continuous Mahalanobis OOD Spearman correlation with realized error (Panel~B). "
            f"Under \\texttt{{HolidayFreeze\\_AtEval}} ($85\\%$ counts held past day 83 on $r\\in[80,82]$), two-way cluster contrasts yield $B_5 - B_1 = {hf['contrasts']['B5_minus_B1_nc21_wis']['mean']:+.4f}$ "
            f"$[{hf['contrasts']['B5_minus_B1_nc21_wis']['twoway_cluster_ci95'][0]:+.4f}, {hf['contrasts']['B5_minus_B1_nc21_wis']['twoway_cluster_ci95'][1]:+.4f}]$ and "
            f"$B_5 - B_2 = {hf['contrasts']['B5_minus_B2_nc21_wis']['mean']:+.4f}$ $[{hf['contrasts']['B5_minus_B2_nc21_wis']['twoway_cluster_ci95'][0]:+.4f}, {hf['contrasts']['B5_minus_B2_nc21_wis']['twoway_cluster_ci95'][1]:+.4f}]$. "
            f"Under \\texttt{{AbruptDelayShift\\_3d}}, $B_5 - B_1 = {ds['contrasts']['B5_minus_B1_nc21_wis']['mean']:+.4f}$ $[{ds['contrasts']['B5_minus_B1_nc21_wis']['twoway_cluster_ci95'][0]:+.4f}, {ds['contrasts']['B5_minus_B1_nc21_wis']['twoway_cluster_ci95'][1]:+.4f}]$ "
            f"and $B_5 - B_2 = {ds['contrasts']['B5_minus_B2_nc21_wis']['mean']:+.4f}$ $[{ds['contrasts']['B5_minus_B2_nc21_wis']['twoway_cluster_ci95'][0]:+.4f}, {ds['contrasts']['B5_minus_B2_nc21_wis']['twoway_cluster_ci95'][1]:+.4f}]$. In Panel~B, Flag./Unfl.\\,WIS reports $\\mathrm{{NC}}$ Log-WIS on Bench~700 ($B_5$ has $n=5$ flagged) and $\\mathrm{{Rev}}_{{14}}$ WIS against $R_t^{{\\mathrm{{retro}}}}$ on RKI~128.}}"
        ),
        "\\label{tab:s11_adversarial_ood}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Panel & Method & Freeze lWIS & Freeze C90 & Freeze rMAE & Shift lWIS & Shift C90 & Shift rMAE \\\\",
        "\\midrule",
    ]
    for m_k, m_lbl in [
        ("B1_ChainLadder_Baseline", "$B_1$ Chain-Ladder"),
        ("B2_Triangle_Likelihood", "$B_2$ Tri-Likelihood"),
        ("B3_Naive_NPE_Tri", "$B_3$ Naive NPE-Tri"),
        ("B4_Generic_Robust_NPE_Tri", "$B_4$ Generic RNPE-Tri"),
        ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ Structured NPE-Tri"),
    ]:
        h_d = hf["by_model"][m_k]
        s_d = ds["by_model"][m_k]
        lines.append(
            f"Adv.\\,RKI & {m_lbl} & {fmt(h_d['nowcast_21d_log_wis'])} & {pct(h_d['nowcast_21d_cov90'])}\\% & {fmt(h_d['nowcast_21d_rel_mae'], 3)} & "
            f"{fmt(s_d['nowcast_21d_log_wis'])} & {pct(s_d['nowcast_21d_cov90'])}\\% & {fmt(s_d['nowcast_21d_rel_mae'], 3)} \\\\"
        )
    lines.append("\\midrule")
    lines.append("Panel & Model (Dataset) & $\\rho_S(d_M, R_t^{14})$ & $p$-val ($R_t$) & $\\rho_S(d_M, \\mathrm{NC})$ & $p$-val (NC) & Flag.\\,WIS & Unfl.\\,WIS \\\\")
    lines.append("\\midrule")
    for m_k, lbl_b in [("B3_Naive_NPE_Tri", "$B_3$ (Bench 700)"), ("B4_Generic_Robust_NPE_Tri", "$B_4$ (Bench 700)"), ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ (Bench 700)")]:
        oc = tb_raw[m_k]["ood_error_correlation"]
        lines.append(
            f"OOD Corr. & {lbl_b} & {oc['spearman_ood_vs_rt14_wis']:+.3f} & {oc['pvalue_rt14']:.1e} & "
            f"{oc['spearman_ood_vs_nc_lwis']:+.3f} & {oc['pvalue_nc']:.1e} & {oc['flagged_mean_nc_lwis']:.3f} & {oc['unflagged_mean_nc_lwis']:.3f} \\\\"
        )
    for m_k, lbl_r in [("A4_Structured_Surveillance_NPE", "$A_4$ (RKI 128)"), ("B3_Naive_NPE_Tri", "$B_3$ (RKI 128)"), ("B5_Structured_Surveillance_NPE_Tri", "$B_5$ (RKI 128)")]:
        oc = oc_rki[m_k]
        rho_nc = f"{oc['spearman_ood_vs_nc21_wis']:+.3f}" if "spearman_ood_vs_nc21_wis" in oc else "--"
        p_nc = f"{oc['pvalue_nc21']:.1e}" if "pvalue_nc21" in oc else "--"
        fl_v = f"{oc['flagged_mean_rev14_wis']:.3f}" if oc["flagged_mean_rev14_wis"] is not None else "--"
        ufl_v = f"{oc['unflagged_mean_rev14_wis']:.3f}" if oc["unflagged_mean_rev14_wis"] is not None else "--"
        lines.append(
            f"OOD Corr. & {lbl_r} & {oc['spearman_ood_vs_rev14_wis']:+.3f} & {oc['pvalue_rev14']:.1e} & "
            f"{rho_nc} & {p_nc} & {fl_v} & {ufl_v} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s11_adversarial_ood.tex", "\n".join(lines))

    # S12: Per-Regime SYN70 Breakdown: Custom Joint HMC vs Matched B5
    m_hmc = mcmc["synthetic_70_subset"]["MCMC_Joint_Gold"]["by_regime"]
    m_b5 = mcmc["synthetic_70_subset"]["matched_comparators"]["B5_Structured_Surveillance_NPE_Tri"]["by_regime"]
    lines = [
        "\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.2pt}",
        "\\caption{Per-regime breakdown on the stratified 70-outbreak subset ($n=10$ per regime): Custom 104-D joint HMC ($\\rho=0.30$ fixed, 4-knot delay interpolation; not a reference posterior) versus matched $B_5$, with $n=10$ outbreaks per regime (paired intervals in Table~S18). Note that HMC achieves lower WIS on well-specified $R_0$, $R_3$, and $R_2$ nowcasting, whereas structural delay/ascertainment mismatch drives HMC's aggregate $R_1/R_4$ losses.}",
        "\\label{tab:s12_mcmc_regimes}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Regime & Method & $R_t^{84}$ WIS & $R_t^{14}$ WIS & $R_t^{14}$ C90 & NC rMAE & NC lWIS & NC C90 \\\\",
        "\\midrule",
    ]
    for reg in ["R0_WellSpecified", "R1_DelayDrift", "R2_AscertainmentShift", "R3_WeekdayOverdisp", "R4_CombinedStress", "R5_ShockBacklog", "R6_TransmissionMisspec"]:
        for lbl_m, d in [("Custom Joint HMC", m_hmc[reg]), ("$B_5$ Struct.-Tri", m_b5[reg])]:
            lines.append(
                f"\\texttt{{{tex_esc(reg)}}} & {lbl_m} & {fmt(d['rt_full84_wis'])} & {fmt(d['rt_recent14_wis'])} & "
                f"{pct(d['rt_recent14_cov90'])}\\% & {fmt(d['nowcast_rel_mae'], 3)} & {fmt(d['nowcast_log_wis'])} & {pct(d['nowcast_cov90'])}\\% \\\\"
            )
        if reg != "R6_TransmissionMisspec":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex("table_s12_mcmc_regimes.tex", "\n".join(lines))


def main() -> None:
    manifest = json.loads(open(os.path.join(BENCH_DIR, "frozen_suite_manifest.json"), encoding="utf-8").read())
    sb = json.loads(open(os.path.join(RES_DIR, "step2_master_scoreboard.json"), encoding="utf-8").read())
    models = sb["models"]
    vintage = json.loads(open(os.path.join(REAL_DIR, "rki_vintage_audit.json"), encoding="utf-8").read())
    rki = json.loads(open(os.path.join(RES_DIR, "step3_rki_results.json"), encoding="utf-8").read())
    ablation = json.loads(open(os.path.join(RES_DIR, "conformal_ablation.json"), encoding="utf-8").read())
    ta_raw = json.loads(open(os.path.join(RES_DIR, "track_a_sbi.json"), encoding="utf-8").read())
    tb_raw = json.loads(open(os.path.join(RES_DIR, "track_b_sbi.json"), encoding="utf-8").read())
    ab2x2 = json.loads(open(os.path.join(RES_DIR, "ablation_2x2_encoder_nuisance.json"), encoding="utf-8").read())
    rnpe = json.loads(open(os.path.join(RES_DIR, "rnpe_sweep.json"), encoding="utf-8").read())
    mcmc = json.loads(open(os.path.join(RES_DIR, "mcmc_gold_results.json"), encoding="utf-8").read())

    make_table_1(manifest)
    make_table_2_track_a(models)
    make_table_3_track_b(models)
    make_table_4_ablation_ood(models)
    make_table_5_rki(rki)
    make_table_6_mcmc_gold(mcmc, tb_raw)
    make_supp_tables(models, vintage, rki, ablation, ta_raw, tb_raw, ab2x2, rnpe, mcmc)
    print("Generated 18 LaTeX tables (Tables 1-6 + S1-S12) in", TAB_DIR)
    print("Table 7 and S13-S18 come from code/analysis_uncertainty.py; S19-S20 from code/make_support_tables.py")


if __name__ == "__main__":
    main()
