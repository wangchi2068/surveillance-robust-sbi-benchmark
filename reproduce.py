#!/usr/bin/env python3
"""
One-command verification script for T2 Formal Study.

Runs:
  1. Frozen benchmark SHA-256 & contract checks (`benchmark/test_benchmark_contracts.py`)
  2. Core unit tests (`tests/test_core.py`)
  3. Empirical RKI vintage audit check (`real_data/audit_rki_vintages.py`)
  4. Auxiliary experiment JSON integrity check (`ablation_2x2`, `rnpe_sweep`, `mcmc_gold`)
  4a. Verification of the version-1 suite against the committed file by content digest
      (`benchmark/freeze_benchmark.py --compare`; nothing is written)
  4b. Verification of the version-2 suite against the committed file by content digest
      (`benchmark/freeze_benchmark_v2.py --compare`; nothing is written)
  4c. Benjamini-Hochberg family over the pairwise contrasts (`code/analysis_multiplicity.py`)
  4c2. Benjamini-Hochberg family over the six severity interactions
       (`code/analysis_severity_multiplicity.py`)
  4d. Replay severity table (`code/make_replay_table.py`)
  4d2. Block R_t MAE table (`code/make_rt_mae_table.py`)
  4e. Epinowcast table (`code/make_epinowcast_table.py`), when the suite JSON exists
  5. Deterministic regeneration of the base LaTeX tables (`paper/make_paper_tables.py`)
  5b. Regeneration of Table 6 and S13-S18 from the per-outbreak scores, compared with the
      shipped tables (`code/analysis_uncertainty.py`)
  5c. Rebuild the version-2 tables (`code/make_v2_tables.py`)
  5d. Rebuild the training-seed tables (`code/make_seed_tables.py`)
  6. Verifiers, run last so that they see the output of any optional step
     (`code/verify_text_numbers_revised.py`, `code/verify_new_claims.py`,
     `code/verify_v2_numbers.py`, `code/verify_seed_numbers.py`)

Optional flags:
  --with-baselines   Re-run deterministic/seeded baselines (`B1`, `B2`) and assert numerical
                     agreement (<= 1e-3) against `results/step2_master_scoreboard.json`
  --with-sbi-eval    Re-calibrate & re-evaluate committed `.pt` checkpoints (`track_b_train_eval.py --skip-train`,
                     `results/conformal_ablation.py`) using the sibling `.venv` PyTorch environment
  --with-rki         Re-run full zero-shot 9-model RKI evaluation (`real_data/eval_rki_all.py`, needs `.venv`)
  --with-v2          Re-evaluate the nine estimators on the version-2 suite, redo the paired analysis
                     and rebuild its tables (needs `.venv`)
  --with-seeds       Re-evaluate the 25 sweep checkpoints on both suites, redo the seed-variance
                     analysis and rebuild its tables (needs `.venv` and the sweep checkpoints)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.abspath(__file__))


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] ===", flush=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def _check_finite_json(obj: object, path: str = "") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_json(v, f"{path}[{i}]")


def check_auxiliary_jsons() -> None:
    print("\n=== [4. Auxiliary Experiment JSON Integrity] ===", flush=True)
    for rel in (
        "results/ablation_2x2_encoder_nuisance.json",
        "results/rnpe_sweep.json",
        "results/mcmc_gold_results.json",
    ):
        p = os.path.join(ROOT, rel)
        assert os.path.exists(p), f"Missing required result JSON: {rel}"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        _check_finite_json(data, rel)
        print(f"  [OK] {rel} parsed with 0 non-finite entries")


def verify_baseline_agreement() -> None:
    print("\n=== [Baseline Numerical Agreement Check] ===", flush=True)
    with open(os.path.join(ROOT, "results", "track_b_baselines.json"), "r", encoding="utf-8") as f:
        fresh = json.load(f)
    with open(os.path.join(ROOT, "results", "step2_master_scoreboard.json"), "r", encoding="utf-8") as f:
        sb = json.load(f)["models"]

    for m in ("B1_ChainLadder_Baseline", "B2_Triangle_Likelihood"):
        for metric in ("rt_full84_wis", "rt_recent14_wis", "nowcast_log_wis"):
            v_fresh = float(fresh[m]["OVERALL"][metric])
            v_sb = float(sb[m]["OVERALL"][metric])
            diff = abs(v_fresh - v_sb)
            assert diff <= 1e-3, f"Mismatch for {m}.{metric}: fresh={v_fresh:.6f} vs sb={v_sb:.6f}"
        print(f"  [OK] {m} matches step2_master_scoreboard.json within 1e-3")


def _resolve_torch_python(default_py: str) -> str:
    """Resolve a Python executable with PyTorch available (portable across standalone & sibling envs)."""
    env_py = os.environ.get("T2_TORCH_PYTHON")
    if env_py and os.path.exists(env_py):
        return env_py
    try:
        subprocess.run([default_py, "-B", "-c", "import torch"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return default_py
    except Exception:
        pass
    for cand in (
        os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
        os.path.join(ROOT, ".venv", "bin", "python"),
        os.path.join(os.path.dirname(ROOT), "t2-surveillance-robust-sbi", ".venv", "Scripts", "python.exe"),
    ):
        if os.path.exists(cand):
            return cand
    return default_py


def check_added_tables() -> None:
    """Regenerate Table 7 and S13-S18 from the committed per-outbreak scores.

    The generated tables are compared with the ones in the paper, so the check
    fails if either the analysis code or a shipped table drifts.
    """
    print("\n=== [5b. Regenerate Added Tables (7, S13-S18)] ===", flush=True)
    import tempfile

    tmp = tempfile.mkdtemp(prefix="t2_tables_")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-B", "code/analysis_uncertainty.py",
         "--dump", "results/review_round2_analysis/per_outbreak",
         "--results", "results", "--out", tmp],
        cwd=ROOT, env=env, check=True,
    )
    gen = os.path.join(tmp, "tables")
    names = sorted(f for f in os.listdir(gen) if f.endswith(".tex"))
    assert names, "analysis_uncertainty.py produced no tables"
    for f in names:
        fresh = open(os.path.join(gen, f), encoding="utf-8").read().strip()
        shipped = open(os.path.join(ROOT, "paper", "tables", f), encoding="utf-8").read().strip()
        assert fresh == shipped, f"{f} differs from the shipped table"
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  [OK] {len(names)} added tables reproduce byte for byte")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-baselines", action="store_true", help="Re-run Track B baselines B1/B2 on frozen benchmark and assert agreement")
    ap.add_argument("--with-sbi-eval", action="store_true", help="Re-evaluate committed Track B SBI checkpoints & conformal ablation (needs PyTorch)")
    ap.add_argument("--with-rki", action="store_true", help="Re-run zero-shot 9-model RKI evaluation (needs PyTorch)")
    ap.add_argument("--with-seeds", action="store_true",
                    help="Re-evaluate the training-seed sweep checkpoints and redo the seed-variance analysis (needs PyTorch and the sweep checkpoints)")
    ap.add_argument("--with-v2", action="store_true", help="Re-freeze the version-2 paired suite, re-evaluate the nine estimators and rebuild its tables (needs PyTorch)")
    ap.add_argument("--torch-python", default=None, help="Python executable with PyTorch, NumPy, SciPy and Pandas for optional full checks")
    args = ap.parse_args()

    py = sys.executable
    if args.torch_python:
        os.environ["T2_TORCH_PYTHON"] = args.torch_python
    venv_py = _resolve_torch_python(py) if (args.with_sbi_eval or args.with_rki or args.with_v2 or args.with_seeds) else py

    run_step([py, "-B", "benchmark/test_benchmark_contracts.py"], "1. Frozen Benchmark Contracts")
    run_step([py, "-B", "tests/test_core.py"], "2. Core Unit Tests")
    run_step([py, "-B", "real_data/audit_rki_vintages.py"], "3. Empirical RKI Vintage Audit")
    check_auxiliary_jsons()
    run_step([py, "-B", "benchmark/freeze_benchmark.py",
              "--compare", "benchmark/frozen_suite_700.npz"],
             "4a. Version-1 Suite Verification (content digest)")
    run_step([py, "-B", "benchmark/freeze_benchmark_v2.py",
              "--compare", "benchmark/frozen_suite_v2.npz"],
             "4b. Version-2 Suite Verification (content digest)")
    run_step([py, "-B", "code/analysis_multiplicity.py"], "4c. Multiplicity (BH) Analysis")
    run_step([py, "-B", "code/analysis_severity_multiplicity.py"], "4c2. Severity-Family BH")
    run_step([py, "-B", "code/make_replay_table.py"], "4d. Replay Severity Table")
    run_step([py, "-B", "code/make_rt_mae_table.py"], "4d2. R_t MAE Table")
    if os.path.exists(os.path.join(ROOT, "results", "review_round3", "official_baseline_suite_epinowcast.json")):
        run_step([py, "-B", "code/make_epinowcast_table.py"], "4e. Epinowcast Table")
    run_step([py, "-B", "paper/make_paper_tables.py"], "5. Regenerate Base LaTeX Tables (1-6, S1-S12)")
    check_added_tables()
    run_step([py, "-B", "code/make_v2_tables.py"], "5c. Version-2 Tables")
    run_step([py, "-B", "code/make_seed_tables.py"], "5d. Training-Seed Tables")
    run_step([py, "-B", "code/make_support_tables.py", "results/review_round2_analysis",
              "paper/tables"], "5e. Support Tables (S19-S20)")

    if args.with_baselines:
        run_step([py, "-B", "baselines/track_b_chainladder.py"], "7a. Baseline B1 Chain-Ladder")
        run_step([py, "-B", "baselines/track_b_likelihood.py"], "7b. Baseline B2 Triangle-Likelihood")
        verify_baseline_agreement()

    if args.with_sbi_eval:
        import tempfile

        eval_out = os.path.join(tempfile.mkdtemp(prefix="t2_reeval_"), "track_b_sbi.json")
        run_step([venv_py, "-B", "sbi/track_b_train_eval.py", "--skip-train", "--eval-out", eval_out],
                 "8a. Track B SBI Checkpoint Eval")
        shutil.rmtree(os.path.dirname(eval_out), ignore_errors=True)
        run_step([venv_py, "-B", "results/conformal_ablation.py"], "8b. Conformal Ablation Eval")

    if args.with_rki:
        run_step([venv_py, "-B", "real_data/eval_rki_all.py"], "9. Zero-Shot RKI 9-Model Evaluation")

    if args.with_seeds:
        run_step([venv_py, "-B", "code/eval_seed_sweep.py", "--force"], "11a. Seed-Sweep Checkpoint Evaluation")
        run_step([py, "-B", "code/analysis_seed_variance.py"], "11b. Seed-Variance Analysis")
        run_step([py, "-B", "code/make_seed_tables.py"], "11c. Rebuild Seed Tables")

    if args.with_v2:
        run_step([venv_py, "-B", "code/eval_v2_suite.py"], "10a. Nine-Estimator Evaluation on the v2 Suite")
        run_step([py, "-B", "code/analysis_v2.py"], "10b. Paired v2 Analysis")
        run_step([py, "-B", "code/make_v2_tables.py"], "10c. Rebuild v2 Tables")

    # Verifiers run last so that they see the output of any optional step above.
    run_step([py, "-B", "code/verify_text_numbers_revised.py"], "12a. Revised Manuscript Numbers & BibTeX")
    run_step([py, "-B", "code/verify_new_claims.py"], "12b. Added-Claim Verification")
    run_step([py, "-B", "code/verify_v2_numbers.py"], "12c. Version-2 Numbers")
    run_step([py, "-B", "code/verify_seed_numbers.py"], "12d. Training-Seed Numbers")

    print("\nALL REPRODUCIBILITY & CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
