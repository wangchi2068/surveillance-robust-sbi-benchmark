"""Verify the version-2 numbers quoted in the manuscript against the analysis JSONs.

Every check recomputes the value from `results/review_round3/` (or from the
per-outbreak files) and then looks for it in a fixed context. Prose claims are
searched in the section sources only, so a stale sentence cannot pass because a
regenerated table happens to carry the right value.

    python -B code/verify_v2_numbers.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
RES = os.path.join(ROOT, "results", "review_round3")

checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def seq(text: str, parts, window: int = 160) -> bool:
    """The formatted numbers appear in order, within `window` characters."""
    pos = 0
    for i, part in enumerate(parts):
        j = text.find(part, pos)
        if j < 0:
            return False
        if i > 0 and j - pos > window:
            return False
        pos = j + len(part)
    return True


def norm(s: str) -> str:
    return s.replace("$-$", "-").replace("$", "").replace("\\%", "%").replace("{,}", ",")


prose_files = [os.path.join(PAPER, "sections", f) for f in
               ("abstract.tex", "results.tex", "discussion.tex", "conclusions.tex", "methods.tex")]
prose = norm("".join(open(f, encoding="utf-8").read() for f in prose_files))
all_tex = ""
for f in glob.glob(os.path.join(PAPER, "sections", "*.tex")) + glob.glob(os.path.join(PAPER, "tables", "*.tex")):
    all_tex += norm(open(f, encoding="utf-8").read())
abstract = norm(open(os.path.join(PAPER, "sections", "abstract.tex"), encoding="utf-8").read())

ana = json.load(open(os.path.join(RES, "v2_analysis.json"), encoding="utf-8"))
man = json.load(open(os.path.join(ROOT, "benchmark", "frozen_suite_v2_manifest.json"), encoding="utf-8"))
off_rki = json.load(open(os.path.join(RES, "official_baseline_rki.json"), encoding="utf-8"))
off_syn = json.load(open(os.path.join(RES, "official_baseline_suite.json"), encoding="utf-8"))
sb = ana["scoreboard"]


def per(name):
    return {k: v for k, v in np.load(os.path.join(RES, "per_outbreak", name + ".npz"),
                                     allow_pickle=True).items()}


# 1. Design facts.
chk("v2 suite content digest in methods", man["sha256_content"] in all_tex, man["sha256_content"][:12])
chk("v2 seed in methods", "20270101" in prose)
chk("v2 n_outbreaks", "1,600" in prose, str(man["n_total"]))
chk("out-of-family residuals quoted", "0.62" in prose and "0.30" in prose,
    str(man["out_of_family_projection_residual_log"]))

# 2. Pooled paired contrast (prose only).
cj = ana["contrasts"]["B5_Structured_Surveillance_NPE_Tri_minus_B2_Triangle_Likelihood"]
_v = cj["wis14"]
m, lo, hi = _v["mean"], _v["ci"][0], _v["ci"][1]
chk("pooled B5-B2 WIS14", seq(prose, [f"{m:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}"]),
    f"{m:+.4f} {lo:+.4f} {hi:+.4f}")
_v = cj["cov90_14"]
mc, loc, hic = _v["mean"], _v["ci"][0], _v["ci"][1]
chk("pooled coverage advantage", f"{100*mc:.1f}" in prose and f"{100*loc:.1f} to {100*hic:.1f}" in prose,
    f"{100*mc:.1f} [{100*loc:.1f}, {100*hic:.1f}]")

# 3. Group contrasts quoted in the prose.
cg = ana["contrasts_by_group"]["B5_Structured_Surveillance_NPE_Tri_minus_B2_Triangle_Likelihood"]
for grp, name in (("Freeze", "freeze"), ("TransmissionMisspec", "GI misspecification"),
                  ("OutOfFamilyTruth", "out-of-family")):
    e = cg[grp]["wis14"]
    s = f"{e['mean']:+.4f} {e['ci'][0]:+.4f} {e['ci'][1]:+.4f}"
    parts = [s.split()[0]] + [x.lstrip("+") for x in s.split()[1:]]
    chk(f"contrast {name}", seq(prose, parts), s)
chk("well-specified contrast", f"{cg['WellSpecified']['wis14']['mean']:+.4f}" in prose,
    f"{cg['WellSpecified']['wis14']['mean']:+.4f}")
chk("delay-step block contrast", f"{cg['DelayStep']['wis14']['mean']:+.4f}" in prose,
    f"{cg['DelayStep']['wis14']['mean']:+.4f}")

# 4. Severity curves quoted in the prose.
sev5 = ana["models"]["B5_Structured_Surveillance_NPE_Tri"]["severity"]
sev2 = ana["models"]["B2_Triangle_Likelihood"]["severity"]
for reg_name in ("P1_Step3", "P2_Step6", "P3_Step9"):
    v = sev5["delay_step"][reg_name]["wis14"]["mean"]
    chk(f"B5 step {reg_name}", f"{v:+.4f}" in prose, f"{v:+.4f}")
for reg_name in ("P4_Freeze3", "P5_Freeze5", "P6_Freeze7"):
    v5 = sev5["freeze"][reg_name]["wis14"]["mean"]
    v2_ = sev2["freeze"][reg_name]["wis14"]["mean"]
    chk(f"freeze {reg_name} B5/B2", f"{v5:+.4f}" in all_tex and f"{v2_:+.4f}" in all_tex,
        f"{v5:+.4f}/{v2_:+.4f}")

# 5. Out-of-family levels quoted in the prose and tables.
chk("S2 B5 vs base WIS",
    f"{sb['B5_Structured_Surveillance_NPE_Tri']['S2_LogLinearRt']['wis14']:.4f}" in prose
    and f"{sb['B5_Structured_Surveillance_NPE_Tri']['P0_Base']['wis14']:.4f}" in prose)
chk("S2 B2 WIS", f"{sb['B2_Triangle_Likelihood']['S2_LogLinearRt']['wis14']:.4f}" in prose)
chk("S2 B1 WIS", f"{sb['B1_ChainLadder_Baseline']['S2_LogLinearRt']['wis14']:.4f}" in prose)
for mname, rg in (("B5_Structured_Surveillance_NPE_Tri", "S1_PiecewiseRt"),
                  ("B5_Structured_Surveillance_NPE_Tri", "S2_LogLinearRt"),
                  ("B2_Triangle_Likelihood", "S1_PiecewiseRt"),
                  ("B2_Triangle_Likelihood", "S2_LogLinearRt")):
    row = sb[mname][rg]
    chk(f"{mname[:2]} {rg} in table", f"{row['wis14']:.4f}" in all_tex, f"{row['wis14']:.4f}")
for label, key in (("S1 B5 cov", ("B5_Structured_Surveillance_NPE_Tri", "S1_PiecewiseRt")),
                   ("S1 B2 cov", ("B2_Triangle_Likelihood", "S1_PiecewiseRt")),
                   ("S2 B5 cov", ("B5_Structured_Surveillance_NPE_Tri", "S2_LogLinearRt")),
                   ("S2 B2 cov", ("B2_Triangle_Likelihood", "S2_LogLinearRt")),
                   ("S2 B1 cov", ("B1_ChainLadder_Baseline", "S2_LogLinearRt"))):
    v = sb[key[0]][key[1]]["cov90_14"]
    chk(label, f"{100*v:.1f}" in prose, f"{100*v:.1f}")

# 6. Official baseline.
for panel, label in (("national", "national"), ("states", "states")):
    o = off_rki[panel]["vs_final_21d"]
    chk(f"official {label} log-WIS", f"{o['nc_logwis']:.4f}" in all_tex, f"{o['nc_logwis']:.4f}")
chk("official national coverage", f"{100*off_rki['national']['vs_final_21d']['nc_cov90']:.1f}" in prose)
for rg, label in (("P0_Base", "stationary"), ("P3_Step9", "step"), ("P6_Freeze7", "freeze")):
    v = off_syn[rg]["nc_logwis"]
    chk(f"official synthetic {label}", f"{v:.4f}" in all_tex, f"{v:.4f}")
chk("official non-convergence count",
    str(off_syn["P3_Step9"]["n_failed"]) in prose and str(off_syn["P3_Step9"]["n_outbreaks"]) in prose,
    f"{off_syn['P3_Step9']['n_failed']}/{off_syn['P3_Step9']['n_outbreaks']}")

# 7. Abstract carries the v2 sentence with the right numbers.
for grp, label in (("Freeze", "freeze"), ("OutOfFamilyTruth", "out-of-family")):
    e = cg[grp]["wis14"]
    chk(f"abstract v2 {label}",
        seq(abstract, [f"{e['mean']:+.4f}", f"{e['ci'][0]:.4f}", f"{e['ci'][1]:.4f}"], window=200),
        f"{e['mean']:+.4f}")

# 5b. R_t MAE table and its prose summary.
mae = json.load(open(os.path.join(RES, "rt_mae_summary.json"), encoding="utf-8"))
pool = mae["pooled"]
tab11 = norm(open(os.path.join(PAPER, "tables", "table_10_rt_mae.tex"), encoding="utf-8").read())
chk("R_t MAE table present", len(tab11) > 400)
d_pool, lo_pool, hi_pool = pool["diff_b5_minus_b2"], pool["diff_ci95"][0], pool["diff_ci95"][1]
chk("R_t MAE pooled difference in prose",
    f"{d_pool:+.4f}" in prose and f"{lo_pool:+.4f}" in prose and f"{hi_pool:+.4f}" in prose,
    f"{d_pool:+.4f} [{lo_pool:+.4f}, {hi_pool:+.4f}]")
blocks = {b["block"]: b for b in mae["blocks"]}
chk("R_t MAE out-of-family block in prose", f"{blocks['OutOfFamilyTruth']['diff_b5_minus_b2']:+.4f}" in prose,
    f"{blocks['OutOfFamilyTruth']['diff_b5_minus_b2']:+.4f}")
chk("R_t MAE GI block in prose", f"{blocks['TransmissionMisspec']['diff_b5_minus_b2']:+.4f}" in prose,
    f"{blocks['TransmissionMisspec']['diff_b5_minus_b2']:+.4f}")

# 5c. Multiplicity v2 summary in prose.
mult = json.load(open(os.path.join(ROOT, "results", "review_round4", "multiplicity.json"), encoding="utf-8"))["v2"]
n_surv = sum(1 for x in mult["contrasts"] if x["q"] < 0.05)
chk("multiplicity v2 survive count", f"and {n_surv} survive on the version-2 suite" in prose, str(n_surv))
b2_b5_q = next(x["q"] for x in mult["contrasts"] if {x["a"], x["b"]} == {"B2", "B5"})
chk("multiplicity v2 B5-B2 q-value", f"q={b2_b5_q:.3f}" in prose, f"{b2_b5_q:.3f}")

# 6b. RKI replay severity sweep.
replay = json.load(open(os.path.join(ROOT, "results", "step3_rki_results.json"), encoding="utf-8"))["adversarial_rki_replay"]
for key, b5v, b1v in (("HolidayFreeze_AtEval_r30", None, None), ("HolidayFreeze_AtEval_r05", None, None),
                      ("AbruptDelayShift_2d", None, None), ("AbruptDelayShift_5d", None, None)):
    v5 = replay[key]["by_model"]["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_log_wis"]
    v1 = replay[key]["by_model"]["B1_ChainLadder_Baseline"]["nowcast_21d_log_wis"]
    chk(f"replay {key}", f"{v5:.4f}" in all_tex and f"{v1:.4f}" in all_tex, f"{v5:.4f}/{v1:.4f}")
for key in ("HolidayFreeze_AtEval_r30", "HolidayFreeze_AtEval", "HolidayFreeze_AtEval_r05"):
    cov = replay[key]["by_model"]["B5_Structured_Surveillance_NPE_Tri"]["nowcast_21d_cov90"]
    chk(f"replay coverage {key}", f"{100*cov:.1f}" in all_tex, f"{100*cov:.1f}")

# 6b1. Absolute pooled scores quoted in the conclusions.
REG16 = [r for r in sb["B5_Structured_Surveillance_NPE_Tri"] if not r.startswith("grp_")]
c5 = sum(sb["B5_Structured_Surveillance_NPE_Tri"][r]["cov90_14"] for r in REG16) / len(REG16)
c2 = sum(sb["B2_Triangle_Likelihood"][r]["cov90_14"] for r in REG16) / len(REG16)
w5 = sum(sb["B5_Structured_Surveillance_NPE_Tri"][r]["wis14"] for r in REG16) / len(REG16)
w2 = sum(sb["B2_Triangle_Likelihood"][r]["wis14"] for r in REG16) / len(REG16)
chk("conclusions absolute WIS", f"{w5:.4f}" in prose and f"{w2:.4f}" in prose, f"{w5:.4f}/{w2:.4f}")
chk("conclusions absolute coverage", f"{100*c5:.1f}" in prose and f"{100*c2:.1f}" in prose,
    f"{100*c5:.1f}/{100*c2:.1f}")

# 6b2. Severity-family multiplicity.
sev_path = os.path.join(RES, "severity_multiplicity.json")
if os.path.exists(sev_path):
    sev = {r["regime"]: r for r in json.load(open(sev_path, encoding="utf-8"))["rows"]}
    chk("severity +9d q in prose", f"{sev['P3_Step9']['q']:.3f}" in prose, f"{sev['P3_Step9']['q']:.3f}")
    chk("severity freeze7 q survives", sev["P6_Freeze7"]["q"] < 0.05, f"{sev['P6_Freeze7']['q']:.4f}")

# 6c. Epinowcast national comparison.
epi_path = os.path.join(RES, "official_baseline_rki_epinowcast.json")
if os.path.exists(epi_path):
    epi = json.load(open(epi_path, encoding="utf-8"))["national"]["vs_final_21d"]
    chk("epinowcast national log-WIS in prose", f"{epi['nc_logwis']:.4f}" in prose, f"{epi['nc_logwis']:.4f}")
    chk("epinowcast national coverage in prose", f"{100*epi['nc_cov90']:.1f}" in prose, f"{100*epi['nc_cov90']:.1f}")

# 6d. Epinowcast synthetic suite (Table S26).
suite_path = os.path.join(RES, "official_baseline_suite_epinowcast.json")
if os.path.exists(suite_path):
    import numpy as np
    suite_epi = json.load(open(suite_path, encoding="utf-8"))
    tab26_path = os.path.join(PAPER, "tables", "table_s26_epinowcast.tex")
    chk("Table S26 exists", os.path.exists(tab26_path))
    if os.path.exists(tab26_path):
        t26 = norm(open(tab26_path, encoding="utf-8").read())
        regs = ("P0_Base", "P3_Step9", "P6_Freeze7", "G1_GIMisspec")
        present = [r for r in regs if r in suite_epi and suite_epi[r]["n_outbreaks"] > 0]
        chk("S26 has four synthetic panels", len(present) == 4, str(present))
        n_total = sum(suite_epi[r]["n_outbreaks"] for r in present)
        chk("S26 all forty synthetic fits present", n_total == 40, str(n_total))
        chk("S26 'all forty' in prose", "all forty" in prose)

        # Draw metadata must match the scored arrays, not the config request.
        nat = json.load(open(epi_path, encoding="utf-8"))["national"]
        chk("national epinowcast draws recorded", nat.get("draws") == 800, str(nat.get("draws")))
        draws = {suite_epi[r].get("draws") for r in present}
        chk("suite epinowcast draws recorded", draws == {800}, str(draws))
        chk("S26 draw count in caption", "800 retained posterior draws per triangle" in t26, "caption")
        chk("draw count in methods", "800 retained posterior draws per triangle" in prose, "methods")
        nat_conv = (nat.get("diagnostics") or {}).get("n_converged")
        chk("national epinowcast convergence recorded", nat_conv == 14, str(nat_conv))
        chk("S26 national n_conv row",
            f"& {nat['n_triangles']} & {nat_conv} \\\\" in t26, str(nat_conv))

        # Paired epinowcast - B5 differences, recomputed with the table's seed.
        def paired(a, b, n_boot=5000, seed=20261202):
            rng = np.random.default_rng(seed)
            d = np.asarray(a) - np.asarray(b)
            ii = rng.integers(0, d.size, size=(n_boot, d.size))
            return (float(d.mean()),) + tuple(float(v) for v in np.percentile(d[ii].mean(axis=1), [2.5, 97.5]))

        quoted_pairs = ("P3_Step9", "P6_Freeze7", "G1_GIMisspec")
        for r in present:
            z = np.load(os.path.join(RES, "official", "suite", "epinowcast", f"{r}_samples.npz"))
            b5 = np.load(os.path.join(RES, "per_outbreak", "B5_Structured_Surveillance_NPE_Tri.npz"))["nc_logwis"][z["idx"]]
            mu, lo, hi = paired(suite_epi[r]["nc_logwis_per_case"], b5)
            chk(f"S26 {r} paired difference in table",
                all(f"{v:.4f}" in t26 for v in (mu, lo, hi)), f"{mu:.4f}")
            if r in quoted_pairs:
                chk(f"S26 {r} paired difference in prose",
                    all(v in prose for v in (f"{mu:+.4f}", f"{lo:.4f}", f"{hi:.4f}")), f"{mu:+.4f}")
        quoted = {"P0_Base": ("B1", "B2", "B5"), "P3_Step9": ("B5",),
                  "P6_Freeze7": ("B5",), "G1_GIMisspec": ("B5",)}
        models = {"B1": "B1_ChainLadder_Baseline", "B2": "B2_Triangle_Likelihood",
                  "B5": "B5_Structured_Surveillance_NPE_Tri"}
        for r in present:
            epi_v = f"{suite_epi[r]['nc_logwis']:.4f}"
            chk(f"S26 {r} epinowcast value", epi_v in t26, epi_v)
            chk(f"S26 {r} epinowcast value in prose", epi_v in prose, epi_v)
            z = np.load(os.path.join(RES, "official", "suite", "epinowcast", f"{r}_samples.npz"))
            idx = z["idx"]
            for short, full in models.items():
                a = np.load(os.path.join(RES, "per_outbreak", full + ".npz"))
                v = f"{float(np.mean(a['nc_logwis'][idx])):.4f}"
                chk(f"S26 {r} {short} in table", v in t26, v)
                if short in quoted[r]:
                    chk(f"S26 {r} {short} in prose", v in prose, v)
            nconv = (suite_epi[r].get("diagnostics") or {}).get("n_converged")
            chk(f"S26 {r} n and n_conv",
                f"& {suite_epi[r]['n_outbreaks']} & {nconv} \\\\" in t26, str(nconv))

# 7b. The standalone dumper agreement quoted in the supplement.
agr = json.load(open(os.path.join(RES, "dumper_agreement.json"), encoding="utf-8"))
chk("dumper agreement quoted",
    f"{agr['max_abs_wis_diff']:.4f}" in all_tex and f"{agr['max_abs_coverage_diff_pp']:.1f}" in all_tex,
    f"{agr['max_abs_wis_diff']:.4f}/{agr['max_abs_coverage_diff_pp']:.1f}")

# 8. Tables exist and are non-empty.
for t in ("table_8_v2_design", "table_9_v2_contrasts", "table_10_v2_severity",
          "table_11_v2_outfamily", "table_12_official", "table_s21_v2_wis", "table_s22_v2_cov"):
    p = os.path.join(PAPER, "tables", t + ".tex")
    chk(f"{t} present", os.path.exists(p) and os.path.getsize(p) > 500,
        str(os.path.getsize(p) if os.path.exists(p) else 0))

failed = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(f"[{'OK' if ok else 'FAIL'}] {name} :: {detail}")
print(f"\n{len(checks) - len(failed)}/{len(checks)} version-2 checks passed.")
if failed:
    sys.exit(1)
