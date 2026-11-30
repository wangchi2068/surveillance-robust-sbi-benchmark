"""
Strict context-anchored numeric alignment, table-ordering, hygiene, & BibTeX bijectivity checker.

Covers abstract, methods (incl. Proposition 1), results (incl. adversarial RKI replay,
OOD Spearman correlations, 2x2 reversal, ZCA-RNPE, and uncontended HMC timings),
discussion, conclusions, supplementary sequential table ordering (S1->S12),
all 18 LaTeX tables (Tables 1-6 and S1-S12), and BibTeX bijectivity across all .tex files.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SECTIONS = PAPER / "sections"
TABLES = PAPER / "tables"


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check_regex(
    text: str, pattern: str, label: str, results: List[Tuple[str, bool, str]], multiline: bool = False
) -> None:
    flags = re.S if multiline else 0
    m = re.search(pattern, text, flags=flags)
    results.append((label, m is not None, pattern if m is None else m.group(0)[:72].replace("\n", " ")))


def main() -> None:
    sb = load_json("results/step2_master_scoreboard.json")
    models = sb["models"]
    rki = load_json("results/step3_rki_results.json")
    vintage = load_json("real_data/rki_vintage_audit.json")
    paudit = load_json("real_data/rki_panel_audit.json")
    manifest = load_json("benchmark/frozen_suite_manifest.json")
    ablation = load_json("results/conformal_ablation.json")
    ab2x2 = load_json("results/ablation_2x2_encoder_nuisance.json")
    rnpe = load_json("results/rnpe_sweep.json")
    mcmc = load_json("results/mcmc_gold_results.json")
    tb_raw = load_json("results/track_b_sbi.json")

    abs_txt = (SECTIONS / "abstract.tex").read_text(encoding="utf-8")
    meth_txt = (SECTIONS / "methods.tex").read_text(encoding="utf-8")
    res_txt = (SECTIONS / "results.tex").read_text(encoding="utf-8")
    disc_txt = (SECTIONS / "discussion.tex").read_text(encoding="utf-8")
    conc_txt = (SECTIONS / "conclusions.tex").read_text(encoding="utf-8")
    supp_txt = (PAPER / "supplementary.tex").read_text(encoding="utf-8")
    paper_txt = (PAPER / "paper.tex").read_text(encoding="utf-8")
    all_tex = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PAPER.rglob("*.tex")))

    t1 = (TABLES / "table_1_benchmark.tex").read_text(encoding="utf-8")
    t2 = (TABLES / "table_2_track_a.tex").read_text(encoding="utf-8")
    t3 = (TABLES / "table_3_track_b.tex").read_text(encoding="utf-8")
    t4 = (TABLES / "table_4_ablation_ood.tex").read_text(encoding="utf-8")
    t5 = (TABLES / "table_5_rki.tex").read_text(encoding="utf-8")
    t6 = (TABLES / "table_6_mcmc_gold.tex").read_text(encoding="utf-8")
    ts1 = (TABLES / "table_s1_track_a_regimes.tex").read_text(encoding="utf-8")
    ts2 = (TABLES / "table_s2_track_b_regimes.tex").read_text(encoding="utf-8")
    ts3 = (TABLES / "table_s3_vintage.tex").read_text(encoding="utf-8")
    ts4 = (TABLES / "table_s4_contrasts.tex").read_text(encoding="utf-8")
    ts5 = (TABLES / "table_s5_architecture.tex").read_text(encoding="utf-8")
    ts6 = (TABLES / "table_s6_ablation.tex").read_text(encoding="utf-8")
    ts7 = (TABLES / "table_s7_meta.tex").read_text(encoding="utf-8")
    ts8 = (TABLES / "table_s8_encoder_nuisance.tex").read_text(encoding="utf-8")
    ts9 = (TABLES / "table_s9_rnpe_sweep.tex").read_text(encoding="utf-8")
    ts10 = (TABLES / "table_s10_rki_sensitivity.tex").read_text(encoding="utf-8")
    ts11 = (TABLES / "table_s11_adversarial_ood.tex").read_text(encoding="utf-8")
    ts12 = (TABLES / "table_s12_mcmc_regimes.tex").read_text(encoding="utf-8")

    checks: List[Tuple[str, bool, str]] = []

    a1_ov = models["A1_Likelihood_Spline"]["OVERALL"]
    a2_ov = models["A2_Naive_NPE"]["OVERALL"]
    a3_ov = models["A3_Generic_Robust_NPE"]["OVERALL"]
    a4_ov = models["A4_Structured_Surveillance_NPE"]["OVERALL"]
    a4_la = models["A4_Structured_Surveillance_NPE"]["by_layer"]["LayerA_InFamily"]
    a4_lb = models["A4_Structured_Surveillance_NPE"]["by_layer"]["LayerB_HeldOut"]

    b1_ov = models["B1_ChainLadder_Baseline"]["OVERALL"]
    b4_ov = models["B4_Generic_Robust_NPE_Tri"]["OVERALL"]
    b5_ov = models["B5_Structured_Surveillance_NPE_Tri"]["OVERALL"]
    b5_la = models["B5_Structured_Surveillance_NPE_Tri"]["by_layer"]["LayerA_InFamily"]
    b5_lb = models["B5_Structured_Surveillance_NPE_Tri"]["by_layer"]["LayerB_HeldOut"]
    b5_lat = models["B5_Structured_Surveillance_NPE_Tri"]["timing"]["latency_batch1_mean_ms"]

    st = rki["states_16"]
    st_is = rki["states_in_support"]
    nat = rki["national_DE"]
    nat_b = rki["national_bootstrap"]
    contr = rki["states_cluster_bootstrap"]["contrasts"]
    adv = rki["adversarial_rki_replay"]
    taud = mcmc["uncontended_timing_audit"]

    # 1. Abstract checks
    check_regex(abs_txt, rf"\b{manifest['n_total']}-outbreak\b", "Abstract 700-outbreak", checks)
    check_regex(
        abs_txt,
        rf"cut overall recent-14d \$R_t\$ weighted interval score \(WIS\) to \${a4_ov['rt_recent14_wis']:.4f}\$ \(\${100*a4_ov['rt_recent14_cov90']:.1f}\\%\$ coverage\) versus \${a1_ov['rt_recent14_wis']:.4f}\$ \(\${100*a1_ov['rt_recent14_cov90']:.1f}\\%\$\), \${a2_ov['rt_recent14_wis']:.4f}\$ \(\${100*a2_ov['rt_recent14_cov90']:.1f}\\%\$\), and \${a3_ov['rt_recent14_wis']:.4f}\$ \(\${100*a3_ov['rt_recent14_cov90']:.1f}\\%\$\)",
        "Abstract Track A overall",
        checks,
    )
    check_regex(
        abs_txt,
        rf"lowest overall \$R_t\^\{{\\?84\}}\$ WIS \(\${b5_ov['rt_full84_wis']:.4f}\$, \${100*b5_ov['rt_full84_cov90']:.1f}\\%\$ coverage\), \$R_t\^\{{\\?14\}}\$ WIS \(\${b5_ov['rt_recent14_wis']:.4f}\$, \${100*b5_ov['rt_recent14_cov90']:.1f}\\%\$ coverage; Layer~B \${b5_lb['rt_recent14_wis']:.4f}\$\), and well-calibrated nowcasts \(\$\\mathrm\{{NC\}}\$ Log-WIS \${b5_ov['nowcast_log_wis']:.4f}\$, \${100*b5_ov['nowcast_cov90']:.1f}\\%\$ coverage vs\.\\\s+\${b1_ov['nowcast_log_wis']:.4f}\$ chain-ladder and \${b4_ov['nowcast_log_wis']:.4f}\$ generic RNPE-Tri\) at \${b5_lat:.2f}\$\\,ms per outbreak",
        "Abstract Track B overall & latency",
        checks,
    )
    hf_b5 = adv["HolidayFreeze_AtEval"]["by_model"]["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"]
    hf_b1 = adv["HolidayFreeze_AtEval"]["by_model"]["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"]
    ds_b5 = adv["AbruptDelayShift_3d"]["by_model"]["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"]
    ds_b1 = adv["AbruptDelayShift_3d"]["by_model"]["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"]
    check_regex(
        abs_txt,
        rf"attained \$\\mathrm\{{NC\}}_\{{\\?21\}}\$ Log-WIS \${nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f}\$ \(\${100*nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_cov90']:.1f}\\%\$ coverage\) nationally and \${st['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f}\$ \(\${100*st['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_cov90']:.1f}\\%\$ coverage\) across 128 states.*?decisively outperformed both \(\${hf_b5:.4f}\$ vs\.\\\s+\${hf_b1:.4f}\$.*?\${ds_b5:.4f}\$ vs\.\\\s+\${ds_b1:.4f}\$",
        "Abstract RKI & adversarial replay",
        checks,
    )

    # 2. Methods & Proposition 1 & Provenance checks
    acc_vals = list(manifest["acceptance_rates"].values())
    check_regex(
        meth_txt,
        rf"accepted cleanly in \${100*min(acc_vals):.1f}\\%\$--\${100*max(acc_vals):.1f}\\%\$ of draws",
        "Methods acceptance rate range",
        checks,
    )
    check_regex(meth_txt, r"Proposition 1 \(Amortized Conformal Coverage and Feature-Invariance Scope\)", "Methods Proposition 1 present", checks)
    check_regex(paper_txt, re.escape(manifest["sha256"]), "Paper SHA-256 provenance", checks)

    # 3. Results checks
    check_regex(
        res_txt,
        r"span 5th--95th percentiles of \$0\.49\$ to \$1\.66\$ \(full support \$\[0\.35, 3\.00\]\$\)",
        "Results Rt 5th-95th & full support",
        checks,
    )
    check_regex(
        res_txt,
        rf"\$A_4\$ cuts overall \$R_t\^\{{\\?14\}}\$ WIS nearly in half to \${a4_ov['rt_recent14_wis']:.4f}\$ \(\${100*a4_ov['rt_recent14_cov90']:.1f}\\%\$ coverage, Brier \${a4_ov['p_rt_gt1_brier']:.4f}\$, ECE \${a4_ov['p_rt_gt1_ece']:.4f}\$\), maintaining strong performance on Layer~A \(\${a4_la['rt_recent14_wis']:.4f}\$, \${100*a4_la['rt_recent14_cov90']:.1f}\\%\$ coverage\) and transferring cleanly to strictly held-out Layer~B \(\${a4_lb['rt_recent14_wis']:.4f}\$, \${100*a4_lb['rt_recent14_cov90']:.1f}\\%\$ coverage, Brier \${a4_lb['p_rt_gt1_brier']:.4f}\$\)",
        "Results Track A A4 LayerA/B/Overall",
        checks,
    )
    check_regex(
        res_txt,
        rf"structured \$B_5\$ achieves the lowest overall \$R_t\^\{{\\?84\}}\$ WIS \(\${b5_ov['rt_full84_wis']:.4f}\$, \${100*b5_ov['rt_full84_cov90']:.1f}\\%\$ coverage\) and \$R_t\^\{{\\?14\}}\$ WIS \(\${b5_ov['rt_recent14_wis']:.4f}\$, \${100*b5_ov['rt_recent14_cov90']:.1f}\\%\$ coverage; Brier \${b5_ov['p_rt_gt1_brier']:.4f}\$\), alongside well-calibrated nowcasts \(\$\\mathrm\{{NC\}}\$ Log-WIS \${b5_ov['nowcast_log_wis']:.4f}\$, \${100*b5_ov['nowcast_cov90']:.1f}\\%\$ coverage overall; \${100*b5_la['nowcast_cov90']:.1f}\\%\$ on Layer~A\) at \${b5_lat:.2f}\$\\,ms",
        "Results Track B B5 Overall",
        checks,
    )
    check_regex(
        res_txt,
        rf"\$A_\{{\\mathrm\{{Simple, GenNuis\}}\}}\$ attains \${ab2x2['A_SimpleEnc_GenNuis']['OVERALL']['rt_recent14_wis']:.4f}\$ \$R_t\^\{{\\?14\}}\$ WIS.*?\$B_\{{\\mathrm\{{Shared, GenNuis\}}\}}\$ attains \${ab2x2['B_SharedTriEnc_GenNuis']['OVERALL']['rt_recent14_wis']:.4f}\$ \$R_t\^\{{\\?14\}}\$ WIS and \${ab2x2['B_SharedTriEnc_GenNuis']['OVERALL']['nowcast_log_wis']:.4f}\$ NC Log-WIS",
        "Results 2x2 ablation text",
        checks,
    )
    best_a_rnpe = min(r["OVERALL"]["rt_recent14_wis"] for r in rnpe["track_a_sweep"])
    best_b_rnpe = min(r["OVERALL"]["rt_recent14_wis"] for r in rnpe["track_b_sweep"])
    check_regex(
        res_txt,
        rf"Track~A reaches \$R_t\^\{{\\?14\}}\$ WIS \${best_a_rnpe:.4f}\$.*?Track~B reaches \${best_b_rnpe:.4f}\$",
        "Results ZCA-RNPE sweep text",
        checks,
    )
    spd1 = re.escape(f"{int(round(taud['speedup_1t_vs_1t'])):,}".replace(",", "{,}"))
    spd6 = re.escape(f"{int(round(taud['speedup_6t_vs_1t'])):,}".replace(",", "{,}"))
    check_regex(
        res_txt,
        rf"1-thread HMC averages \${taud['hmc_1thread_mean_ms']/1000.0:.2f}\$\\,s per outbreak versus \${taud['b5_1thread_mean_ms']:.2f}\$\\,ms for 1-thread \$B_5\$ \(\${spd1}\\times\$ speedup.*?\${taud['b5_6thread_mean_ms']:.2f}\$\\,ms for 6-thread \$B_5\$ \(\${spd6}\\times\$ speedup",
        "Results uncontended HMC vs B5 speedup",
        checks,
    )

    # 4. RKI empirical delay, adversarial, OOD, & cluster checks
    lag0_med = 100.0 * paudit["national_panel"]["rki_empirical_delay_shape"]["lag0_median"]
    check_regex(res_txt, rf"median lag-0 completeness alone is \${lag0_med:.1f}\\%\$", "Results RKI lag-0 zero-inflation", checks)
    v_de_21 = vintage["horizons"]["National_DE"]["by_horizon"]["21"]
    v_de_45 = vintage["horizons"]["National_DE"]["by_horizon"]["45"]
    v_de_80 = vintage["horizons"]["National_DE"]["by_horizon"]["80"]
    v_st_21 = vintage["horizons"]["States_16"]["by_horizon"]["21"]
    v_st_45 = vintage["horizons"]["States_16"]["by_horizon"]["45"]
    v_st_80 = vintage["horizons"]["States_16"]["by_horizon"]["80"]
    check_regex(
        res_txt,
        rf"median 21-day completeness is \${100*v_de_21['completeness_median']:.2f}\\%\$ nationally \(\${100*v_de_21['completeness_p10']:.2f}\\%\$ p10\) and \${100*v_st_21['completeness_median']:.2f}\\%\$ across states \(\${100*v_st_21['completeness_p10']:.2f}\\%\$ p10\), with \${100*v_de_45['frac_rev_gt_5pct']:.1f}\\%\$ of days still undergoing \$>5\\%\$ upward revision past day~45 \(state p95 residual \${100*v_st_45['residual_rev_p95']:.2f}\\%\$\) and stabilizing only by day~80 \(\${100*v_de_80['completeness_median']:.2f}\\%\$ / \${100*v_st_80['completeness_median']:.2f}\\%\$\)",
        "Results RKI vintage profile",
        checks,
    )
    check_regex(
        res_txt,
        rf"HolidayFreeze\\_AtEval.*?\${hf_b5:.4f}\$.*?AbruptDelayShift\\_3d.*?\${ds_b5:.4f}\$",
        "Results adversarial RKI replay",
        checks,
    )
    rho_b5_rki = re.escape(f"{rki['ood_error_correlation_states']['B5_Structured_Surveillance_NPE_Tri']['spearman_ood_vs_rev14_wis']:+.3f}")
    check_regex(
        res_txt,
        rf"predicts real-time \$R_t\^\{{\\?14\}}\$ revision instability against \$R_t\^\{{\\mathrm\{{retro\}}\}}\$ \(\$\\rho_S = {rho_b5_rki}\$",
        "Results RKI B5 OOD Spearman correlation",
        checks,
    )

    def fmt_ci(c: dict) -> tuple[str, str, str]:
        return (
            re.escape(f"{c['mean']:+.4f}"),
            re.escape(f"{c['twoway_cluster_ci95'][0]:+.4f}"),
            re.escape(f"{c['twoway_cluster_ci95'][1]:+.4f}"),
        )

    m3, l3, u3 = fmt_ci(contr["B5_minus_B3_nc21_wis"])
    m4, l4, u4 = fmt_ci(contr["B5_minus_B4_nc21_wis"])
    m1, l1, u1 = fmt_ci(contr["B5_minus_B1_nc21_wis"])
    m2, l2, u2 = fmt_ci(contr["B5_minus_B2_nc21_wis"])
    check_regex(
        res_txt,
        rf"\$B_5\$ significantly beats \$B_3\$ \(\${m3}\$, \$\[{l3}, {u3}\]\$\) and \$B_4\$ \(\${m4}\$, \$\[{l4}, {u4}\]\$\) while showing statistical parity with \$B_1\$ \(\${m1}\$, \$\[{l1}, {u1}\]\$\) and \$B_2\$ \(\${m2}\$, \$\[{l2}, {u2}\]\$",
        "Results 16-State two-way cluster CIs",
        checks,
    )

    # 5. Supplementary sequential ordering check (CRITICAL!)
    supp_inputs = re.findall(r"\\input\{tables/(table_s[^}]+)\}", supp_txt)
    expected_supp_order = [
        "table_s1_track_a_regimes",
        "table_s2_track_b_regimes",
        "table_s3_vintage",
        "table_s4_contrasts",
        "table_s5_architecture",
        "table_s6_ablation",
        "table_s7_meta",
        "table_s8_encoder_nuisance",
        "table_s9_rnpe_sweep",
        "table_s10_rki_sensitivity",
        "table_s11_adversarial_ood",
        "table_s12_mcmc_regimes",
    ]
    checks.append(("Supplementary sequential table order S1..S12", supp_inputs == expected_supp_order, f"found={supp_inputs}"))

    # 6. Exact single-line checks across ALL 18 tables
    mc_syn = mcmc["synthetic_70_subset"]
    mc_rki = mcmc["rki_national_14"]
    b5_cm = tb_raw["B5_Structured_Surveillance_NPE_Tri"]["calibration_meta"]
    check_regex(t1, rf"\\texttt\{{R0\\_WellSpec\}} & Reference .*? {100*manifest['acceptance_rates']['R0_WellSpecified']:.1f} \\\\", "Table 1 R0 row", checks)
    check_regex(t2, rf"\$A_4\$ Structured Surv\.\\ NPE & Overall \(\$n=700\$\) & \\textbf\{{{a4_ov['rt_full84_wis']:.4f}\}} & \\textbf\{{{100*a4_ov['rt_full84_cov90']:.1f}\\%\}} & \\textbf\{{{a4_ov['rt_recent14_mae']:.4f}\}} & \\textbf\{{{a4_ov['rt_recent14_wis']:.4f}\}} & \\textbf\{{{100*a4_ov['rt_recent14_cov90']:.1f}\\%\}} & \\textbf\{{{a4_ov['p_rt_gt1_brier']:.4f}\}}", "Table 2 A4 Overall row", checks)
    check_regex(t3, rf"\$B_5\$ Structured NPE-Tri & Overall \(\$n=700\$\) & \\textbf\{{{b5_ov['rt_full84_wis']:.4f}\}} & \\textbf\{{{b5_ov['rt_recent14_wis']:.4f}\}} & \\textbf\{{{100*b5_ov['rt_recent14_cov90']:.1f}\\%\}} & {b5_ov['p_rt_gt1_brier']:.4f} & {b5_ov['nowcast_rel_mae']:.3f} & {b5_ov['nowcast_log_wis']:.4f} & \\textbf\{{{100*b5_ov['nowcast_cov90']:.1f}\\%\}} & {b5_lat:.2f}", "Table 3 B5 Overall row", checks)
    b3_r0 = models["B3_Naive_NPE_Tri"]["by_regime"]["R0_WellSpecified"]
    b3_r2 = models["B3_Naive_NPE_Tri"]["by_regime"]["R2_AscertainmentShift"]
    b3_r5 = models["B3_Naive_NPE_Tri"]["by_regime"]["R5_ShockBacklog"]
    b3_r6 = models["B3_Naive_NPE_Tri"]["by_regime"]["R6_TransmissionMisspec"]
    check_regex(t4, rf"\$B_3\$ Naive NPE-Tri \(ref\.\\ critic\) & Count \+ tri\. & {b3_r0['rt_recent14_wis']:.4f} & {models['B3_Naive_NPE_Tri']['by_layer']['LayerA_InFamily']['rt_recent14_wis']:.4f} & {models['B3_Naive_NPE_Tri']['by_layer']['LayerB_HeldOut']['rt_recent14_wis']:.4f} & {100*b3_r0['ood_flag_rate_at_q95']:.1f}\\% & {100*b3_r2['ood_flag_rate_at_q95']:.1f}\\% & {100*b3_r5['ood_flag_rate_at_q95']:.1f}\\% & {100*b3_r6['ood_flag_rate_at_q95']:.1f}\\% \\\\", "Table 4 B3 exact row", checks)
    check_regex(t5, rf"\$B_5\$ Structured NPE-Tri & {nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f} & {100*nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_cov90']:.1f}\\% & {nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_all_log_wis']:.4f} & {nat['B5_Structured_Surveillance_NPE_Tri']['rev_rt14_wis']:.4f} & {st['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f}", "Table 5 B5 exact row", checks)
    check_regex(t6, rf"\$B_5\$ Structured NPE-Tri & RKI DE \(\$N=14\$\) & {mc_rki['matched_comparators']['B5_Structured_Surveillance_NPE_Tri']['rev_rt84_wis']:.4f} & {mc_rki['matched_comparators']['B5_Structured_Surveillance_NPE_Tri']['rev_rt14_wis']:.4f} & 100\.0\\% & {nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f}", "Table 6 B5 RKI==Table 5 parity", checks)
    check_regex(ts1, rf"\\texttt\{{R1\\_DelayDrift\}} & \$A_4\$ Structured & .*? & {models['A4_Structured_Surveillance_NPE']['by_regime']['R1_DelayDrift']['rt_recent14_wis']:.4f}", "Table S1 A4 R1 row", checks)
    check_regex(ts2, rf"\\texttt\{{R5\\_ShockBacklog\}} & \$B_5\$ Struct\.-Tri & {models['B5_Structured_Surveillance_NPE_Tri']['by_regime']['R5_ShockBacklog']['rt_full84_wis']:.4f} & {100*models['B5_Structured_Surveillance_NPE_Tri']['by_regime']['R5_ShockBacklog']['rt_full84_cov90']:.1f}\\%", "Table S2 B5 R5 row", checks)
    check_regex(ts3, rf"45d & {100*v_de_45['completeness_median']:.2f}\\%", "Table S3 45d vintage row", checks)
    b5b2_rev = re.escape(f"{contr['B5_minus_B2_rev14_wis']['mean']:+.4f}")
    check_regex(ts4, rf"\$B_5\$ vs\.\\ \$B_2\$ \(Tri-Likelihood\) & Rev\.\\ \$R_t\^\{{\\?14\}}\$ WIS & {b5b2_rev}", "Table S4 symmetric row", checks)
    check_regex(ts5, rf"Model & Flow cond\.\\ dim & Best val NLL", "Table S5 Flow cond dim header", checks)
    check_regex(ts6, rf"\$B_5\$ Calibrated & Overall & {100*ablation['B5_Calibrated']['OVERALL']['rt_full84_cov90']:.1f}\\% & {ablation['B5_Calibrated']['OVERALL']['rt_recent14_wis']:.4f} & {100*ablation['B5_Calibrated']['OVERALL']['rt_recent14_cov90']:.1f}\\% & {ablation['B5_Calibrated']['OVERALL']['p_rt_gt1_brier']:.4f} & {ablation['B5_Calibrated']['OVERALL']['nowcast_log_wis']:.4f} & {100*ablation['B5_Calibrated']['OVERALL']['nowcast_cov90']:.1f}\\%", "Table S6 B5 Calibrated Overall row", checks)
    check_regex(ts7, rf"\$\\gamma_\{{\\?R_t\}} = {b5_cm['gamma_rt']:.3f}\$.*?\$\\alpha_z \\in \[1\.00, 1\.00\]\$, \$\\delta_z=0\.0\$", "Table S7 B5 unilateral metadata", checks)
    check_regex(ts8, rf"\$B_\{{\\mathrm\{{Shared, GenNuis\}}\}}\$ & 96d SharedTri/Gen \(25k\) & .*? & {ab2x2['B_SharedTriEnc_GenNuis']['OVERALL']['rt_recent14_wis']:.4f}", "Table S8 B_Shared_GenNuis row", checks)
    check_regex(ts9, rf"Track A & ZCA-RNPE \(0\.50, 1\.0\) & .*? & {best_a_rnpe:.4f}", "Table S9 Track A ZCA-RNPE row", checks)
    check_regex(ts10, rf"\$B_5\$ Structured NPE-Tri & {nat['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']:.4f} \[{nat_b['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']['ci95'][0]:.4f}, {nat_b['B5_Structured_Surveillance_NPE_Tri']['nowcast_21d_log_wis']['ci95'][1]:.4f}\]", "Table S10 B5 row", checks)
    check_regex(ts11, rf"Adv\.\\,RKI & \$B_5\$ Structured NPE-Tri & {hf_b5:.4f} .*? & {ds_b5:.4f}", "Table S11 Adversarial RKI B5 row", checks)
    check_regex(ts12, rf"\\texttt\{{R0\\_WellSpecified\}} & Custom Joint HMC & {mc_syn['MCMC_Joint_Gold']['by_regime']['R0_WellSpecified']['rt_full84_wis']:.4f} & {mc_syn['MCMC_Joint_Gold']['by_regime']['R0_WellSpecified']['rt_recent14_wis']:.4f}", "Table S12 HMC R0 row", checks)

    # 7. Hygiene & BibTeX bijectivity across ALL .tex files
    all_tables_txt = t1 + t2 + t3 + t4 + t5 + t6 + ts1 + ts2 + ts3 + ts4 + ts5 + ts6 + ts7 + ts8 + ts9 + ts10 + ts11 + ts12
    checks.append(("Zero 'nan' in all 18 tables", "nan" not in all_tables_txt.lower(), "nan scan"))
    checks.append(("Zero markdown bold ** in all .tex", "**" not in all_tex, "markdown check"))
    checks.append(("Zero raw backticks in all .tex", "`" not in all_tex, "backtick check"))

    cited = set()
    for grp in re.findall(r"\\cite[tp]?\{([^}]+)\}", all_tex):
        cited.update(k.strip() for k in grp.split(","))
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", (PAPER / "references.bib").read_text(encoding="utf-8")))
    missing_bib = sorted(cited - bib_keys)
    uncited_bib = sorted(bib_keys - cited)
    checks.append((f"BibTeX bijectivity ({len(cited)} cited == {len(bib_keys)} entries)", not missing_bib and not uncited_bib, f"missing={missing_bib}, uncited={uncited_bib}"))

    failed = [c for c in checks if not c[1]]
    for lbl, ok, info in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {lbl} :: {info}")
    if failed:
        raise SystemExit(f"verify_text_numbers failed {len(failed)}/{len(checks)} checks")
    print(f"All {len(checks)} strict context-anchored numeric, ordering, and BibTeX checks passed.")


if __name__ == "__main__":
    main()
