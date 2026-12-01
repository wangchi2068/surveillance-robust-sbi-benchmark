# T2 Formal Study: Surveillance-Structured Robust Simulation-Based Inference and Known-Truth Benchmark

## Overview
- `benchmark/`: Canonical single-source-of-truth cubic B-spline renewal simulator (`simulator.py`), 11-interval WIS / Brier / ECE metrics (`metrics.py`), frozen 700-outbreak two-layer suite (`frozen_suite_700.npz`, SHA-256 `48f32713abb3b59136297e62d2ac22159df949ffede80f210262a89daa266426`), and contract tests (`test_benchmark_contracts.py`).
- `baselines/`: `A1_Likelihood_Spline` (Count-Only, `track_a_likelihood.py`), `B1_ChainLadder_Baseline` (modular chain-ladder + EpiEstim, `track_b_chainladder.py`), `B2_Triangle_Likelihood` (`track_b_likelihood.py`), and `MCMC_Joint_Gold` (104-D 4-chain custom joint HMC comparator, `mcmc_joint_baseline.py`).
- `sbi/`: Count-Only (`A2–A4`) and Count+Triangle (`B3–B5`) conditional normalizing flows + unilateral split-conformal calibration + Mahalanobis OOD scoring (`checkpoints_a/`, `checkpoints_b/`), plus the 2x2 encoder-versus-nuisance ablation (`ablation_encoder_nuisance.py`, `checkpoints_ablation/`) and 12-point ZCA-whitened closed-form post-hoc RNPE sweep (`run_rnpe_sweep.py`).
- `real_data/`: Pinned German RKI COVID-19 hospitalization reporting triangle (`data_manifest.json`), empirical vintage and lag-0 delay-shape audit (`audit_rki_vintages.py`), non-overlapping National DE (14 windows) and 16-State x 8-wave panels (`build_rki_panels.py`), and zero-shot + adversarial RKI evaluation with two-way cluster bootstrapping (`eval_rki_all.py`).
- `results/`: Locked master scoreboard (`step2_master_scoreboard.json`, `step2_tables.csv`), RKI evaluation (`step3_rki_results.json`), paired conformal ablation (`conformal_ablation.py`, `conformal_ablation.json`), 2x2 ablation (`ablation_2x2_encoder_nuisance.json`), ZCA-RNPE sweep (`rnpe_sweep.json`), and MCMC gold comparator (`mcmc_gold_results.json`).
- `paper/`: Round-2 proposed manuscript (`paper.pdf`), supplementary appendix (`supplementary.pdf`), sources under `paper/sections/`, 20 supplementary tables S1–S20 plus main Tables 1–7, and figures (`fig_01`–`fig_06`). The review-copy provenance is stated in the manuscript Declarations; the PDF is not author-approved.
- `results/review_round2_analysis/`: per-outbreak scores and bootstrap/support analysis inputs used for Tables 6–7 and S13–S20. Rebuild paired analyses with `code/analysis_uncertainty.py`; the inputs are re-evaluated shipped checkpoints, not new training runs.
- `review-round2/`: complete review-copy package, including the 39-page PDF, self-contained HTML view and round-2 review.
- `tests/` & `code/`: Unit tests (`test_core.py`) and strict context-anchored numeric/BibTeX verification (`verify_text_numbers.py`).

## Quick Start & Verification Scope
Create a Python 3.11+ environment and install dependencies:
```bash
pip install -r requirements.txt
python -B reproduce.py
```
`reproduce.py` verifies:
1. Frozen benchmark SHA-256 and contract invariants (`benchmark/test_benchmark_contracts.py`);
2. Five core unit tests (`tests/test_core.py`);
3. Empirical RKI vintage audit against the pinned raw CSV (`real_data/audit_rki_vintages.py`);
4. Auxiliary experiment JSON integrity (`ablation_2x2`, `rnpe_sweep`, `mcmc_gold`);
5. Regeneration of all 18 original author tables from committed JSONs (`paper/make_paper_tables.py`);
6. Revised manuscript numeric, structural and citation checks (`code/verify_text_numbers_revised.py`, `code/verify_new_claims.py`).

The manuscript revision adds Tables 7 and S13--S20 from the per-outbreak scores under `results/review_round2_analysis/`.

Optional full-reproduction flags:
- `--with-baselines`: re-runs `B1`/`B2` and asserts numerical agreement (`<= 1e-3`) against `step2_master_scoreboard.json`;
- `--with-sbi-eval`: re-evaluates committed `.pt` checkpoints (`track_b_train_eval.py --skip-train`, `conformal_ablation.py`, requires `torch`);
- `--with-rki`: re-runs zero-shot + adversarial 9-model evaluation on RKI panels (requires `torch`, `eval_rki_all.py`).

To recompile the canonical paper PDFs from the repository root:
```bash
cd paper
xelatex paper.tex && bibtex paper && xelatex paper.tex && xelatex paper.tex
xelatex supplementary.tex && xelatex supplementary.tex
```
The round-2 manuscript uses the archived result files and per-outbreak scores under `results/review_round2_analysis/`. Numeric checks for the revised manuscript are `python -B code/verify_text_numbers_revised.py` and `python -B code/verify_new_claims.py`. The latter reads `results/review_round2_analysis/` by default. The source and compiled PDF are a third-party proposed revision and require author review before submission.
