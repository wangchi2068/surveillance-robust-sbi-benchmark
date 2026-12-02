# T2 Formal Study: Nuisance-Amortized Simulation-Based Inference and a Known-Truth Simulated Benchmark

## Overview
- `benchmark/`: Canonical single-source-of-truth cubic B-spline renewal simulator (`simulator.py`), 11-interval WIS / Brier / ECE metrics (`metrics.py`), the frozen 700-outbreak two-layer suite (`frozen_suite_700.npz`, SHA-256 `48f32713abb3b59136297e62d2ac22159df949ffede80f210262a89daa266426`), contract tests (`test_benchmark_contracts.py`), and the version-2 paired suite (`simulator_v2.py`, `freeze_benchmark_v2.py`, `frozen_suite_v2.npz`).
- `baselines/`: `A1_Likelihood_Spline` (Count-Only, `track_a_likelihood.py`), `B1_ChainLadder_Baseline` (modular chain-ladder + EpiEstim, `track_b_chainladder.py`), `B2_Triangle_Likelihood` (`track_b_likelihood.py`), and `MCMC_Joint_Gold` (104-D 4-chain custom joint HMC comparator, `mcmc_joint_baseline.py`).
- `sbi/`: Count-Only (`A2–A4`) and Count+Triangle (`B3–B5`) conditional normalizing flows + unilateral split-conformal calibration + Mahalanobis OOD scoring (`checkpoints_a/`, `checkpoints_b/`), plus the 2x2 encoder-versus-nuisance ablation (`ablation_encoder_nuisance.py`, `checkpoints_ablation/`) and 12-point ZCA-whitened closed-form post-hoc RNPE sweep (`run_rnpe_sweep.py`).
- `real_data/`: Pinned German RKI COVID-19 hospitalization reporting triangle (`data_manifest.json`), empirical vintage and lag-0 delay-shape audit (`audit_rki_vintages.py`), non-overlapping National DE (14 windows) and 16-State x 8-wave panels (`build_rki_panels.py`), zero-shot + adversarial RKI evaluation with two-way cluster bootstrapping (`eval_rki_all.py`), and the official `baselinenowcast` and `epinowcast` comparisons (`run_baselinenowcast.R`, `run_epinowcast.R`, `code/eval_official_baseline.py`).
- `results/`: Locked master scoreboard (`step2_master_scoreboard.json`, `step2_tables.csv`), RKI evaluation (`step3_rki_results.json`), paired conformal ablation (`conformal_ablation.py`, `conformal_ablation.json`), 2x2 ablation (`ablation_2x2_encoder_nuisance.json`), ZCA-RNPE sweep (`rnpe_sweep.json`), and MCMC gold comparator (`mcmc_gold_results.json`).
- `paper/`: Manuscript (`paper.pdf`, 44 pages), supplementary appendix (`supplementary.pdf`, 15 pages), sources under `paper/sections/`, main Tables 1–14 plus supplementary Tables S1–S26 under `paper/tables/`, and figures (`fig_01`–`fig_06`).
- `results/review_round2_analysis/`: per-outbreak scores and bootstrap/support inputs used for Tables 6–7 and S13–S20. Rebuild paired analyses with `code/analysis_uncertainty.py`; the inputs are re-evaluated shipped checkpoints, not new training runs.
- `results/review_round3/`: version-2 suite outputs. `per_outbreak/` holds the per-outbreak scores of all nine estimators, `v2_scoreboard.json` and `v2_analysis.json` the regime and paired summaries, `rt_mae_summary.json` the block MAE contrasts, and `official_baseline_*.json` + `official/` the official `baselinenowcast` and `epinowcast` comparisons. Rebuild with `code/eval_v2_suite.py`, `code/analysis_v2.py`, `code/make_v2_tables.py`, `code/make_rt_mae_table.py` and `code/make_epinowcast_table.py`.
- `tests/` & `code/`: Unit tests (`test_core.py`), the original `verify_text_numbers.py`, the current manuscript checks (`verify_text_numbers_revised.py`, `verify_new_claims.py`, `verify_v2_numbers.py`, `verify_seed_numbers.py`), the per-outbreak dumper (`dump_per_outbreak.py`), the training-support and prior-filter checks (`check_support.py`, `analysis_prior_filter.py`), and the training-seed sweep (`sbi/train_seed_sweep.py`, `code/eval_seed_sweep.py`, `code/analysis_seed_variance.py`) with the multiplicity analysis (`code/analysis_multiplicity.py`).
- `sbi/checkpoints_sweep/`: five arms (B5, B5 without chain-ladder input, equal-budget shared encoder, A4, A_Simple) trained with five seeds each; `results/review_round4/` holds their per-outbreak scores, the seed-variance summary and the Benjamini-Hochberg table.

## Quick Start & Verification Scope
Create a Python 3.11+ environment and install dependencies:
```bash
pip install -r requirements.txt
python -B reproduce.py
```
The default checks are consistency and regeneration checks, not a re-run of the inference engines. `reproduce.py` verifies:
1. Frozen v1 benchmark SHA-256 and contract invariants (`benchmark/test_benchmark_contracts.py`);
2. Five core unit tests (`tests/test_core.py`);
3. Empirical RKI vintage audit against the pinned raw CSV (`real_data/audit_rki_vintages.py`);
4. Auxiliary experiment JSON integrity (`ablation_2x2`, `rnpe_sweep`, `mcmc_gold`);
5. Content-digest verification of the version-2 suite against the committed file, without rewriting it (`benchmark/freeze_benchmark_v2.py --compare`), the multiplicity analysis (`code/analysis_multiplicity.py`) and the replay severity table (`code/make_replay_table.py`);
6. Regeneration of the base tables from committed JSONs (`paper/make_paper_tables.py`);
7. Regeneration of Table 7 and S13–S18 from the committed per-outbreak scores, compared byte for byte with the shipped tables (`code/analysis_uncertainty.py`);
8. Rebuild and verification of the version-2 and training-seed tables (`code/make_v2_tables.py`, `code/make_seed_tables.py`);
9. Manuscript numeric, structural and citation checks, run last (`code/verify_text_numbers_revised.py`, `code/verify_new_claims.py`, `code/verify_v2_numbers.py`, `code/verify_seed_numbers.py`).

Optional flags, and what they actually run:
- `--with-baselines` (about 2 min): re-runs `B1`/`B2` and asserts numerical agreement (`<= 1e-3`) against `step2_master_scoreboard.json`;
- `--with-sbi-eval` (about 4 min): re-calibrates and re-evaluates the committed `.pt` checkpoints (`track_b_train_eval.py --skip-train --eval-out <tmp>`, `conformal_ablation.py`); evaluation-only runs no longer rewrite tracked checkpoints or results;
- `--with-rki` (about 3 min): re-runs the zero-shot + adversarial 9-model RKI evaluation (`eval_rki_all.py`);
- `--with-v2` (about 10 min): re-evaluates all nine estimators on the version-2 suite, redoes the paired analysis and rebuilds its tables (`code/eval_v2_suite.py`, `code/analysis_v2.py`);
- `--with-seeds` (about 25 min): re-evaluates all 25 sweep checkpoints on both suites (`--force`), then redoes the seed-variance analysis and tables (`code/eval_seed_sweep.py`, `code/analysis_seed_variance.py`).

The optional R and official-baseline step is not part of `reproduce.py` because it needs CRAN. With R >= 4.1 and `baselinenowcast` 0.2.2 installed:
```bash
Rscript -e 'install.packages("baselinenowcast")'
python -B code/eval_official_baseline.py --source rki
python -B code/eval_official_baseline.py --source suite --regimes P0_Base,P3_Step9,P6_Freeze7
```
Saved posterior samples under `results/review_round3/official/` let the official-baseline numbers be re-scored without R via `--rescore`.

The `epinowcast` comparison (R package 0.7.0 with CmdStan) is run with `--engine epinowcast`. The fitted model is cached under `$ENW_CACHE` when set, otherwise under `${XDG_CACHE_HOME:-$HOME/.cache}/enw_stan`:
```bash
Rscript -e 'install.packages("epinowcast")'
python -B code/eval_official_baseline.py --source rki --engine epinowcast \
    --panels national --chains 2 --warmup 400 --sampling 400
python -B code/eval_official_baseline.py --source suite --engine epinowcast \
    --chains 2 --warmup 400 --sampling 400 \
    --regimes P0_Base,P3_Step9,P6_Freeze7,G1_GIMisspec
```
`run_epinowcast.R` writes a `*_diagnostics.json` sidecar beside every fit with Rhat, bulk and tail ESS, E-BFMI, divergence and maximum-treedepth counts, and a `converged` flag. Rhat and ESS are computed over the model parameters only: generated quantities (`pp_*`) and `lp__` are excluded. The rule is max Rhat <= 1.05, min bulk ESS >= 100 and no divergent transition; treedepth counts are reported separately. The evaluator aggregates the sidecars into the `diagnostics` block of the result JSON and copies each sidecar into `results/review_round3/official/`. The shipped fits were produced with two chains and 400 warm-up plus 400 sampling iterations per chain, so each triangle retains 800 posterior draws.

To recompile the PDFs from the repository root:
```bash
cd paper
xelatex paper.tex && bibtex paper && xelatex paper.tex && xelatex paper.tex
xelatex supplementary.tex && xelatex supplementary.tex
```
The manuscript sources use `Times New Roman` through `fontspec`; on Linux, change `\setmainfont` to an installed serif such as `Liberation Serif`, or install the Microsoft core fonts.

Numeric checks are `python -B code/verify_text_numbers_revised.py`, `python -B code/verify_new_claims.py` and `python -B code/verify_v2_numbers.py`.
