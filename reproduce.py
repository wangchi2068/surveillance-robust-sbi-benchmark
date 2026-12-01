#!/usr/bin/env python3
"""
One-command verification script for T2 Formal Study.

Runs:
  1. Frozen benchmark SHA-256 & contract checks (`benchmark/test_benchmark_contracts.py`)
  2. Core unit tests (`tests/test_core.py`)
  3. Empirical RKI vintage audit check (`real_data/audit_rki_vintages.py`)
  4. Auxiliary experiment JSON integrity check (`ablation_2x2`, `rnpe_sweep`, `mcmc_gold`)
  5. Deterministic regeneration check of all 18 LaTeX tables (`paper/make_paper_tables.py`)
  6. Revised manuscript numeric alignment and BibTeX bijectivity checks (`code/verify_text_numbers_revised.py`, `code/verify_new_claims.py`)

Optional flags:
  --with-baselines   Re-run deterministic/seeded baselines (`B1`, `B2`) and assert numerical
                     agreement (<= 1e-3) against `results/step2_master_scoreboard.json`
  --with-sbi-eval    Re-calibrate & re-evaluate committed `.pt` checkpoints (`track_b_train_eval.py --skip-train`,
                     `results/conformal_ablation.py`) using the sibling `.venv` PyTorch environment
  --with-rki         Re-run full zero-shot 9-model RKI evaluation (`real_data/eval_rki_all.py`, needs `.venv`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-baselines", action="store_true", help="Re-run Track B baselines B1/B2 on frozen benchmark and assert agreement")
    ap.add_argument("--with-sbi-eval", action="store_true", help="Re-evaluate committed Track B SBI checkpoints & conformal ablation (needs PyTorch)")
    ap.add_argument("--with-rki", action="store_true", help="Re-run zero-shot 9-model RKI evaluation (needs PyTorch)")
    ap.add_argument("--torch-python", default=None, help="Python executable with PyTorch, NumPy, SciPy and Pandas for optional full checks")
    args = ap.parse_args()

    py = sys.executable
    if args.torch_python:
        os.environ["T2_TORCH_PYTHON"] = args.torch_python
    venv_py = _resolve_torch_python(py) if (args.with_sbi_eval or args.with_rki) else py

    run_step([py, "-B", "benchmark/test_benchmark_contracts.py"], "1. Frozen Benchmark Contracts")
    run_step([py, "-B", "tests/test_core.py"], "2. Core Unit Tests")
    run_step([py, "-B", "real_data/audit_rki_vintages.py"], "3. Empirical RKI Vintage Audit")
    check_auxiliary_jsons()
    run_step([py, "-B", "paper/make_paper_tables.py"], "5. Regenerate All 18 LaTeX Tables")
    run_step([py, "-B", "code/verify_text_numbers_revised.py"], "6a. Revised Manuscript Numbers & BibTeX")
    run_step([py, "-B", "code/verify_new_claims.py"], "6b. Added-Claim Verification")

    if args.with_baselines:
        run_step([py, "-B", "baselines/track_b_chainladder.py"], "7a. Baseline B1 Chain-Ladder")
        run_step([py, "-B", "baselines/track_b_likelihood.py"], "7b. Baseline B2 Triangle-Likelihood")
        verify_baseline_agreement()

    if args.with_sbi_eval:
        run_step([venv_py, "-B", "sbi/track_b_train_eval.py", "--skip-train"], "8a. Track B SBI Checkpoint Eval")
        run_step([venv_py, "-B", "results/conformal_ablation.py"], "8b. Conformal Ablation Eval")

    if args.with_rki:
        run_step([venv_py, "-B", "real_data/eval_rki_all.py"], "9. Zero-Shot RKI 9-Model Evaluation")

    print("\nALL REPRODUCIBILITY & CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
