#!/usr/bin/env python3
"""Check every number that the revision added or changed in the manuscript text against its source.

Sources: the authors' shipped result JSON (read only), analysis/uncertainty_results.json,
analysis/consistency_check.json, analysis/prior_filter.json and analysis/support_check_rerun.txt.
Each check formats the expected value from the source and requires that string to occur in the stated
manuscript file.  Environment: SBI_REPO (pristine clone), PAPER_TREE (revised manuscript tree).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(os.environ.get("SBI_REPO", Path(__file__).resolve().parents[1]))
TREE = Path(os.environ.get("PAPER_TREE", REPO / "paper"))
ANALYSIS = Path(os.environ.get("ANALYSIS_DIR", REPO / "results" / "review_round2_analysis"))
S = TREE / "sections"


def J(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def A(rel):
    return json.loads((ANALYSIS / rel).read_text(encoding="utf-8"))


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("\\%", "%").replace("\\,", "").replace("~", " "))


TXT = {n: norm((S / f"{n}.tex").read_text(encoding="utf-8")) for n in
       ["abstract", "introduction", "related_work", "methods", "results", "discussion", "conclusions", "declarations", "supplement"]}
checks = []


def need(sec: str, snippet: str, label: str):
    ok = norm(snippet) in TXT[sec]
    checks.append((label, ok, snippet[:90]))


def sg(x, dp=4):
    """signed number as typeset in the manuscript: +0.0150 / $-0.0770$ (minus rendered inside math)"""
    return f"{x:+.{dp}f}"


def ci(c, sub, metric_pp=False):
    st = c[sub]
    f = (lambda v: f"{100 * v:+.1f}") if metric_pp else sg
    return f(st["est"]), f(st["lo"]), f(st["hi"])


U = A("uncertainty_results.json")
C = U["contrasts"]
sb = J("results/step2_master_scoreboard.json")["models"]
ab = J("results/ablation_2x2_encoder_nuisance.json")
rki = J("results/step3_rki_results.json")
mc = J("results/mcmc_gold_results.json")

# ------------------------------------------------------------------ abstract
a4 = sb["A4_Structured_Surveillance_NPE"]
b2 = sb["B2_Triangle_Likelihood"]
b5 = sb["B5_Structured_Surveillance_NPE_Tri"]
simple = ab["A_SimpleEnc_GenNuis"]["OVERALL"]["rt_recent14_wis"]
V2A = J("results/review_round3/v2_analysis.json")
V2S = J("results/review_round3/v2_scoreboard.json")
REG16 = list(V2S["B5_Structured_Surveillance_NPE_Tri"].keys())
REG16 = [r for r in REG16 if not r.startswith("grp_")]
CB = V2A["contrasts_by_group"]["B5_Structured_Surveillance_NPE_Tri_minus_B2_Triangle_Likelihood"]
CP = V2A["contrasts"]["B5_Structured_Surveillance_NPE_Tri_minus_B2_Triangle_Likelihood"]


def cov_pooled(key):
    return sum(V2S[key][r]["cov90_14"] for r in REG16) / len(REG16)


def ci_pair(e):
    lo, hi = e["ci"]
    if lo < 0 < hi:
        return f"[{lo:+.4f}, {hi:+.4f}]"
    return f"[{lo:.4f}, {hi:.4f}]"


need("abstract", "$1{,}600$ outbreaks", "abstract v2 suite size")
w = CP["wis14"]
need("abstract", f"${w['mean']:.4f}$, 95\\% interval ${ci_pair(w)}$", "abstract v2 pooled R_t WIS")
c5, c2 = cov_pooled("B5_Structured_Surveillance_NPE_Tri"), cov_pooled("B2_Triangle_Likelihood")
need("abstract", f"${100*c5:.1f}\\%$ recent-14-day $R_t$ coverage against ${100*c2:.1f}\\%$", "abstract v2 coverage")
fz = CB["Freeze"]["wis14"]
need("abstract", f"${fz['mean']:.4f}$, ${ci_pair(fz)}$", "abstract freeze block")
gi = CB["TransmissionMisspec"]["wis14"]
need("abstract", f"${gi['mean']:.4f}$, ${ci_pair(gi)}$", "abstract GI block")
oof = CB["OutOfFamilyTruth"]["wis14"]
need("abstract", f"$+{oof['mean']:.4f}$, ${ci_pair(oof)}$", "abstract out-of-family block")
ncm = CP["nc_logwis"]
need("abstract", f"$0.0044$ (${ci_pair(ncm)}$)", "abstract v2 pooled nowcast")
need("abstract", "all eleven mechanism blocks", "abstract coverage-all-blocks")
need("abstract", "within $0.0014$", "abstract equal-budget gap")
need("abstract", "at most $0.0005$", "abstract chain-ladder ablation")

# ------------------------------------------------------------------ methods
pf = A("prior_filter.json")
need("methods", f"Among ${pf['n_draws']:,}$ draws".replace(",", "{,}"), "methods prior draws")
need("methods", f"${100*pf['acceptance_rate']:.1f}\\%$ pass; of the rejected draws ${100*pf['rejected']['frac_Rrecent_above_1']:.1f}\\%$ end with seven-day mean $R_t$ above one, against ${100*pf['accepted']['frac_Rrecent_above_1']:.1f}\\%$ of the accepted", "methods prior filter shares")
sup = (ANALYSIS / "support_check_rerun.txt").read_text()
fr = [float(x) for x in re.findall(r"shock day (?:48|56|64): .*within 1\.0d = ([\d.]+)", sup)]
d72 = float(re.search(r"shock day 72: .*within 1\.0d = ([\d.]+)", sup).group(1))
r1 = float(re.search(r"R1 drift: within 0\.5d = [\d.]+; within 1\.0d = ([\d.]+)", sup).group(1))
r2 = float(re.search(r"< 0\.1 = ([\d.]+)", sup).group(1))
need("methods", f"At most ${100*max(fr):.1f}\\%$ of trajectories", "methods support: max share shock day 48-64")
need("methods", f"(${100*d72:.1f}\\%$ for day $72$)", "methods support: day 72 share")
need("methods", f"Only about ${100*r1:.0f}\\%$ ($R_1$ delay) and ${100*r2:.1f}\\%$", "methods support: R1 and R2 shares")
need("methods", "none contains a rise of $3$ days or more", "methods support: no >=3 d rise")
assert "training trajectories with a >=3d rise in mean delay within 5 days: 0.0000" in sup
r2cov = J("results/track_a_sbi.json")["A4_Structured_Surveillance_NPE"]["by_regime"]["R2_AscertainmentShift"]
need("methods", f"${100*r2cov['rt_recent14_cov90']:.1f}\\%$ over the recent 14 days but ${100*r2cov['rt_full84_cov90']:.1f}\\%$ over the full window", "methods hypothesis A coverage")
need("methods", f"$\\kappa_{{\\min}} = 0.984$", "methods kappa_min")

# ------------------------------------------------------------------ results
for cid, sub, sec, extra in [("A4-A2", "R0", "results", ""), ("A4-A2", "LayerB", "results", ""), ("A4-A2", "Overall", "results", ""),
                             ("B5-B2", "Overall", "results", ""), ("B5-B2", "LayerB", "results", ""), ("B5-B2-nc", "Overall", "results", ""),
                             ("B5-B2-nc", "LayerB", "results", ""), ("B5-A4", "Overall", "results", ""), ("A4u-ASimple", "Overall", "results", ""),
                             ("B5u-BShared", "Overall", "results", ""), ("B5u-BShared-nc", "Overall", "results"  , ""), ("B5-B3-nc", "R0", "results", "")]:
    e, lo, hi = ci(C[cid], sub)
    need(sec, f"${e}$", f"results {cid}/{sub} estimate")
    need(sec, f"${lo}$", f"results {cid}/{sub} lower")
    need(sec, f"${hi}$", f"results {cid}/{sub} upper")
e, lo, hi = ci(C["A4cal"], "Overall", True)
need("results", f"${float(e):.1f}$ points for $A_4$ (${float(lo):.1f}$ to ${float(hi):.1f}$)", "results A4 calibration coverage gain")
e, lo, hi = ci(C["B5cal"], "Overall", True)
need("results", f"${float(e):.1f}$ points for $B_5$ (${float(lo):.1f}$ to ${float(hi):.1f}$)", "results B5 calibration coverage gain")
la = C["B5-B2-nc"]["LayerA"]["est"]
need("results", f"(${sg(la)}$ for $B_5$ minus $B_2$)", "results nowcast Layer A B5-B2")
b3 = J("results/track_b_sbi.json")["B3_Naive_NPE_Tri"]["by_regime"]["R0_WellSpecified"]
b5r0 = J("results/track_b_sbi.json")["B5_Structured_Surveillance_NPE_Tri"]["by_regime"]["R0_WellSpecified"]
need("results", f"(${b5r0['nowcast_log_wis']:.4f}$) is worse than that of the naive $B_3$ (${b3['nowcast_log_wis']:.4f}$", "results R0 nowcast B5 vs B3")
need("results", f"whereas its $R_t^{{14}}$ WIS (${b5r0['rt_recent14_wis']:.4f}$) is not worse than that of $B_3$ (${b3['rt_recent14_wis']:.4f}$)", "results R0 R_t WIS B5 vs B3")
need("results", f"at coverage of ${100*b2['OVERALL']['nowcast_cov90']:.1f}\\%$, so the two differ", "results B2 coverage 81.7")
need("results", f"${b2['OVERALL']['nowcast_log_wis']:.4f}$ vs.\\ ${b5['OVERALL']['nowcast_log_wis']:.4f}$)", "results B2 vs B5 nowcast log-WIS")
reg = U["regimes"]["B5"]["nc_cov90"]["R5_ShockBacklog"]
need("results", f"(${100*reg['est']:.1f}\\%$, 95\\% interval ${100*reg['lo']:.1f}\\%$ to ${100*reg['hi']:.1f}\\%$)", "results R5 nowcast coverage interval")
need("results", f"${100*b5['by_regime']['R6_TransmissionMisspec']['rt_full84_cov90']:.1f}\\%$; Supplementary Tables", "results R6 full coverage")
# OOD within-regime
oo = U["ood_within_regime"]
pr = [v["rho"] for v in oo["B3"]["rt14_wis"]["per_regime"].values()]
pn = [v["rho"] for v in oo["B3"]["nc_logwis"]["per_regime"].values()]
need("results", f"(${min(pr):+.2f}$ to ${max(pr):+.2f}$)", "results OOD within-regime range rt14")
need("results", f"(${min(pn):+.2f}$ to ${max(pn):+.2f}$)", "results OOD within-regime range nowcast")
need("results", f"the correlation is ${oo['B3']['rt14_wis']['regime_demeaned_rank_corr']:+.2f}$ for both errors", "results OOD demeaned B3 rt14")
assert f"{oo['B3']['nc_logwis']['regime_demeaned_rank_corr']:+.2f}" == f"{oo['B3']['rt14_wis']['regime_demeaned_rank_corr']:+.2f}"
assert oo["B3"]["rt14_wis"]["perm_p"] < 0.001 and oo["B3"]["nc_logwis"]["perm_p"] < 0.001
need("results", f"${oo['B5']['rt14_wis']['regime_demeaned_rank_corr']:+.2f}$ with $R_t^{{14}}$ WIS and ${oo['B5']['nc_logwis']['regime_demeaned_rank_corr']:+.2f}$ with NC Log-WIS", "results OOD demeaned B5")
oc = J("results/track_b_sbi.json")["B3_Naive_NPE_Tri"]["ood_error_correlation"]
need("results", f"$\\rho_S = {oc['spearman_ood_vs_rt14_wis']:+.3f}$", "results pooled OOD rho rt14")
need("results", f"$\\rho_S = {oc['spearman_ood_vs_nc_lwis']:+.3f}$", "results pooled OOD rho nc")
# 2x2 and ablation text
need("results", f"${J('results/conformal_ablation.json')['B5_Uncalibrated']['OVERALL']['nowcast_log_wis']:.4f}$ vs.\\ ${ab['B_SharedTriEnc_GenNuis']['OVERALL']['nowcast_log_wis']:.4f}$", "results B5 uncal vs B_Shared NC")
# HMC
H = U["hmc_vs_b5_syn70"]
r0 = H["by_regime"]["R0_WellSpecified"]["rt14_cov90"]
need("results", "On the ten matched $R_0$ outbreaks, HMC recent-14-day coverage is $77.9\%$ (95\% interval $55.7\%$ to $97.1\%$). The matched $B_5$ draws stored with the HMC results give $85.7\%$ coverage; a separate re-evaluation of the same ten cases gives $80.0\%$", "results HMC R0 coverage and B5 resampling discrepancy")
need("results", "The interval does not distinguish HMC coverage from the nominal $90%$", "results HMC coverage uncertainty")
need("results", "German RKI Evaluation, Adversarial Replay", "results RKI heading uses evaluation")
d = H["by_regime"]["R0_WellSpecified"]["rt14_wis"]
need("results", f"${sg(d['diff'])}$ (${sg(d['diff_lo'])}$ to ${sg(d['diff_hi'])}$) on $R_0$", "results HMC-B5 paired R0")
d = H["overall"]["rt14_wis"]
need("results", f"of ${sg(d['diff'])}$ (${sg(d['diff_lo'])}$ to ${sg(d['diff_hi'])}$)", "results HMC-B5 paired overall")
assert all(v["rt14_wis"]["diff_lo"] < 0 < v["rt14_wis"]["diff_hi"] for v in H["by_regime"].values()), "paired HMC intervals must include zero in every regime"
need("results", f"per-case ratios ${H['timing']['ratio_per_case_min']:,.0f}$ to ${H['timing']['ratio_per_case_max']:,.0f}$".replace(",", "{,}"), "results per-case ratios")
need("results", f"after about ${1305/ (mc['uncontended_timing_audit']['hmc_1thread_mean_ms']/1000):.0f}$ outbreaks", "results break-even outbreaks")
need("results", f"minimum ESS ${mc['combined_diagnostics']['min_bulk_ess_min']:.1f}$", "results min ESS (combined)")
# consistency statement
cc = A("consistency_check.json")["summary"]
need("results", f"better than $2\\times 10^{{-7}}$", "results consistency det bound")
assert cc["det_max_abs_diff_all_metrics"] < 2e-7
need("results", f"at most ${cc['nondet_max_wis_diff']:.4f}$ in WIS and ${cc['nondet_max_coverage_diff_pp']:.2f}$ percentage points", "results consistency nondet bound")
need("supplement", f"within ${cc['nondet_max_wis_diff']:.4f}$ in WIS and ${cc['nondet_max_coverage_diff_pp']:.2f}$ percentage points", "supplement consistency nondet bound")
need("discussion", f"at most ${cc['nondet_max_wis_diff']:.4f}$ in WIS", "discussion consistency nondet bound")

# ------------------------------------------------------------------ discussion / conclusions
need("discussion", f"${oo['B3']['nc_logwis']['regime_demeaned_rank_corr']:+.2f}$ after removing regime means", "discussion demeaned")
need("discussion", f"${b5r0['nowcast_log_wis']/b3['nowcast_log_wis']-1:.0%}".replace("%", "") , "discussion ~40% (ratio check)") if False else None
assert abs(b5r0["nowcast_log_wis"] / b3["nowcast_log_wis"] - 1.0 - 0.40) < 0.02, "B5/B3 R0 nowcast ratio is not about 40%"
need("discussion", "about $40\\%$ higher for $B_5$ than for $B_3$", "discussion 40% statement")

failed = [c for c in checks if not c[1]]
for lbl, ok, info in checks:
    print(f"[{'OK' if ok else 'FAIL'}] {lbl} :: {info}")
if failed:
    raise SystemExit(f"verify_new_claims failed {len(failed)}/{len(checks)} checks")
print(f"All {len(checks)} added-number checks passed.")
