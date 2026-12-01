# Delivery README: peer review (round 2) of the revised surveillance-robust SBI benchmark manuscript

Round 1 reviewed the authors' repository (score 5/10). A follow-up step revised the manuscript and recompiled it. This delivery step is round 2: a re-review of the revised PDF, with a response check against round 1, a re-score (6/10), and the final packaging.

## Key findings

1. **Round-2 recommendation: revise (moderate), score 6/10 (round 1: 5/10).** The score rises by one point only for weaknesses confirmed fixed in the compiled PDF (claims aligned with evidence, proof of Proposition 1, positioning, test-suite uncertainty, limitations). It stays at the bottom of the 6 to 7 band because the training-dependent controls were not run. Evidence: `review.md`, section 6.
2. **Response check: 56 round-1 items, 30 resolved, 13 partly resolved, 13 open.** Every open item needs training, new software or new data (matched-budget multi-seed NPE, compiled-NUTS reference, Hub and baseline-nowcast comparison, adaptive baseline in the replays, new simulator regimes, training variability). Evidence: `review.md`, section 5 (table with manuscript page, table or section for each item).
3. **Every number I checked in the revised manuscript is right, and its claims are mostly aligned with the evidence.** 43 spot-checks against the authors' result files and per-outbreak arrays agree, five paired bootstrap intervals were recomputed independently with another seed, and the PDF rebuilds from the delivered sources with identical text. Evidence: `review.md`, section 7; `.work/surveillance-robust-sbi-benchmark-review/review/round2_spotcheck_output.txt`.
4. **Defects fixed in the updated review copy.** The abstract now compares calibrated/uncalibrated A4 consistently and reports the B2--B5 nowcast difference as not distinguishable overall; HMC/B5 coverage on ten R0 cases lists both 85.7% (matched HMC-file draws) and 80.0% (separate paired-table re-evaluation); the endpoints are marked post hoc; Table S9 uses heuristic labels; and Declarations identifies the document as a third-party review copy requiring author verification. Evidence: the current `paper/paper.pdf` and `paper/sections/` sources. The licence remains unspecified.
5. **The scientific core is unchanged.** Nuisance training, not the structured encoder, explains the count-only gain (paired difference +0.0006, 95% interval -0.0013 to +0.0025). In the triangle track a structured-encoder advantage is visible but confounded by budget and a single run. Evidence: `paper/paper.pdf` Table 6 (p. 16) and Section 4.5; `review.md`, section 4.1.
6. **No GPU or training budget was available on this platform, so training-dependent revisions were not done.** They are listed as future work in the manuscript and should be rerun at full scale (three or more seeds, equal budgets, compiled NUTS on all 700 outbreaks, a fresh test suite). Evidence: `paper/paper.pdf` Section 5.3 "Future work" (pp. 22 to 23).
7. **Underlying artefact reproduces, with one new nuance.** B3 to B5 and both ablations reproduce to better than 2e-7; A1 to A4, B1 and B2 are not bit-reproducible (up to 0.0003 in WIS, 0.28 points of coverage), which the manuscript now reports. Evidence: `paper/paper.pdf` Section 4.4 (p. 13); `paper/tables/consistency_check.json`.

## File guide

- `review.md`: the primary deliverable. Round-2 review of the revised manuscript: summary, strengths, weaknesses, detailed comments, response check against round 1, recommendation and score, what was verified, references.
- `paper/paper.pdf`: the updated proposed revision (39 pages, including supplementary Tables S1 to S20). `paper/paper.html`: self-contained reading view generated from the current source tree.
- `paper/main.tex`, `paper/sections/`, `paper/tables/`, `paper/figures/`, `paper/bibliography.bib`, `paper/unsrtnat.bst`, `paper/compile.sh`: sources to rebuild the PDF.
- `.work/surveillance-robust-sbi-benchmark-review/review/review_round1.md`: the round-1 review, kept as history (not a deliverable).
- `.work/surveillance-robust-sbi-benchmark-review/review/round2_spotcheck_output.txt` with `.work/surveillance-robust-sbi-benchmark-review/scripts/review_spotcheck.py` and `.work/surveillance-robust-sbi-benchmark-review/scripts/check_html.py`: my own round-2 verification scripts and output.
- `.work/surveillance-robust-sbi-benchmark-review/review/repro_log.md`, `.work/surveillance-robust-sbi-benchmark-review/review/support_check.txt`: round-1 reproduction and training-support checks.
- `.work/surveillance-robust-sbi-benchmark-review/paper/CHANGES.md`, `.work/surveillance-robust-sbi-benchmark-review/paper/analysis/`, `.work/surveillance-robust-sbi-benchmark-review/paper/code/`: the revision step's change list, analysis outputs and scripts. Other files under `.work/` are process material and can be skipped.

## Latest upgrade (2026-12-01)

The review-copy manuscript now uses consistent A4 values, describes the overall B2--B5 nowcast difference as statistically unresolved, reports both B5 HMC-subset coverage estimates (85.7% matched and 80.0% re-evaluated), labels endpoints post hoc, corrects the Table S9 metric caption and removes the stale Table S9 labels, renames the RKI section as an evaluation, and discloses third-party revision provenance. The paired tables and HTML were regenerated from the verified per-outbreak arrays.

Verification: 42 strict text/table/BibTeX checks and all 81 added-number checks pass; xelatex/bibtex rebuilds 39 pages; HTML is self-contained with 28 embedded images and no external assets. This Windows host lacks Liberation Serif, so the source selects Times New Roman; 3 hyperref bookmark warnings remain. No model training, compiled NUTS, Hub comparison or new simulator suite was run. The review remains 6/10; those experiments are still needed to resolve the method attribution and generalisation claims.

| Item | Requirement | Status | Evidence in the delivered artefacts |
|---|---|---|---|
| R1 | Act as a rigorous academic peer reviewer for the paper at the repository | Completed | `review.md` (round 2 of the revised manuscript; round 1 in `.work/surveillance-robust-sbi-benchmark-review/review/review_round1.md`) |
| R2 | Summary, strengths, weaknesses, detailed comments, recommendation with a score from 1 to 10 | Completed | `review.md` sections 1 (summary), 2 (strengths), 3 (weaknesses), 4 (detailed comments), 6 (recommendation, 6/10) |
| R3 | Save the review as a Markdown file in the output folder | Completed | `review.md` (Markdown only, first item of the deliverables list) |
| R4 | Deliverable language: English | Completed | `review.md`, `README.md`, `paper/paper.pdf` and `paper.html` are English; language gate passed |
| R5 | Make all feasible changes and recompile ("upgrade") | Completed for everything feasible; training-dependent changes not done | `paper/paper.pdf` (new Section 2, Section 4.4, Table 6, Figure 4, Proposition 1 proof, Declarations, Section 5.3); not done and listed in `paper/paper.pdf` pp. 22 to 23: matched-budget multi-seed NPE, compiled NUTS on 700 outbreaks, Hub and baseline-nowcast comparison, adaptive replay baseline, fresh suite, R_t family outside the prior |
| R6 | English for review, README and manuscript text | Completed | same as R4 |
| R7 | Rerun all code from scratch | Completed for evaluation, tables and checks; training and the 104-D HMC were not rerun | Timeline rows 09:47:47, 09:48:29, 10:38:34 below; the shipped checkpoints were re-evaluated instead of retrained |
| R8 | Round-2 re-review with response check, honest re-score, verified-versus-unverified statement, at least five numbers spot-checked | Completed | `review.md` sections 5, 6, 7; `.work/surveillance-robust-sbi-benchmark-review/review/round2_spotcheck_output.txt` (43 checks) |

## Timeline

Times are UTC.

| Time | Step | Status |
|---|---|---|
| 2026-11-30 07:53:31 | Round 1: read instructions; confirmed no uploads; cloned the repository | Completed |
| 2026-11-30 07:54:26 | Round 1: pickle-safety inspection of shipped data and checkpoints; scan for risky calls | Verified (method: loading with pickle disabled; opcode scan) |
| 2026-11-30 07:55:21 | Round 1: default `reproduce.py` (6 checks) | Verified (all pass; tables identical to committed) |
| 2026-11-30 07:58:19 | Round 1: training-generator support check for held-out regimes | Verified (computed on 200,000 draws) |
| 2026-11-30 08:04:31 | Round 1: baseline re-run, checkpoint re-evaluation, conformal ablation | Verified (B3 to B5 exact; B1 and B2 within 1e-3) |
| 2026-11-30 08:07:46 | Round 1: zero-shot RKI evaluation re-run | Verified (exact except B1 at Monte-Carlo level) |
| 2026-11-30 08:12:17 | Round 1: review written; literature existence checks completed before this time | Completed |
| 2026-11-30 09:47:47 | Revision: fresh re-run of all code in a throw-away copy (reproduction check, baselines, checkpoint evaluations, ablations, conformal, RKI), per-outbreak scores recorded | Completed (finished 10:00:49) |
| 2026-11-30 09:48:29 | Revision: default `reproduce.py` (6 checks, 41 text-number checks) | Verified (all pass) |
| 2026-11-30 09:53:00 | Revision: bibliography verification of the 35 existing entries and six new works | Verified (all exist; two title mismatches fixed) |
| 2026-11-30 10:38:34 | Revision: bootstrap analysis, tables, figure and number verifiers re-run end to end | Verified (39 adapted and 81 added-number checks pass) |
| 2026-11-30 10:41:27 | Revision: final compile (38 pages), reading view, quality checks | Verified (manuscript QA 0 errors, render QA 0 defects) |
| 2026-11-30 10:42:30 | Revision: published paper folder; PDF and HTML hashes equal the working copies | Verified |
| 2026-11-30 10:51:01 | Round 2: read contract, plan protocol, round-1 review, revision notes, README and the full text of the revised PDF; round-1 review copied to history | Completed |
| 2026-11-30 10:55:45 | Round 2: independent rebuild of the manuscript from the delivered sources (38 pages, 0 overfull, 0 undefined references, text identical to paper.pdf) | Verified (method: fresh xelatex and bibtex run in a scratch directory, text diff) |
| 2026-11-30 10:55:56 | Round 2: twelve rendered pages opened (title, figures, forest plot, tables); reading HTML checked (28 embedded images, no external references) | Verified (method: visual inspection and script) |
| 2026-11-30 10:58:01 | Round 2: 43 number spot-checks against result files and per-outbreak arrays, five paired bootstrap intervals recomputed with a different seed | Verified (43 of 43 agree) |
| 2026-11-30 11:01:12 | Round 2: review.md rewritten | Completed |
| 2026-11-30 11:01:12 | Matched-budget multi-seed NPE, compiled NUTS on 700 outbreaks, fresh suite, Hub and baseline-nowcast comparison, adaptive replay baseline | Unverified assumption (not run; no GPU or training budget on this platform) |
| 2026-11-30 11:01:12 | Authors' explanatory claims (for example why A1 under-covers; why the RKI lag-0 shape biases A1 to A3 and B3) and the claim that all unit tests passed | Unverified assumption (taken from the manuscript; not tested here) |
| 2026-11-30 11:01:23 | Round 2: quality gates on review.md | Completed (9 checks passed) |
| 2026-11-30 11:05:50 | Round 2: README rewritten; final quality gates on all deliverables | Completed (14 gate checks passed: style, markdown, territory, glyph, brand, citation, language, readme, estimates, images, internal) |

## Known defects

- **Current build.** `paper/paper.pdf` was rebuilt from the updated sources on 1 December (39 pages, Times New Roman substituted for unavailable Liberation Serif); `paper/paper.html` was regenerated with 28 embedded images and no external assets. Rebuild logs are in the current `paper/` directory and `.work/.../paper_run/logs/` retains the earlier build history.
- **Remaining manuscript defects.** Figure 4 panel (b) compresses the informative contrasts; the abstract remains dense; the R5 profile-proximity rows do not measure abruptness; the upstream extract and code reuse terms remain unspecified; and the primary endpoints are explicitly post hoc.
- **Authors' figures.** Figures 1 to 3, 5 and 6 are the authors' PNG files, because the archive has no figure source scripts. In-figure labels ("Strictly Held-Out", "2x2 Ablation") remain; the captions explain them.
- **The style review keeps 43 reviewed warnings** (long specification sentences and enumerations in Methods) and the dense supplementary tables use a small font.
- **The round-2 reviewer is not independent** of the revision (same task, same assistant); see the independence disclosure in `review.md`.
- **Source-table gaps.** In the manuscript-reference table below, entries that were not read in full show "not located" for the location in the source; no location was guessed. No field-exemplar full texts were retrieved for the paper profile.
- **Citation gate.** On the review, the manuscript and its ledger it checked 39 identifiers with 0 problems. It could not check 36 bibliography entries individually because the `.bib` file carries no identifiers by design (identifiers are in the source table below); the ledger has an identifier for 40 of 41 references and the gate output does not itemise which were checked. The revision step's own registry verification of those entries was not repeated here.

## Environment and tool issues

- The platform had 4 CPU cores, 8 GiB of memory and no GPU. Only inexpensive re-evaluations were possible; no model was trained and no HMC was rerun. Absolute latencies in the manuscript were measured on the authors' hardware (not recorded in the archive) and were not used for any conclusion.
- Re-evaluating A1 to A4, B1 and B2 gives slightly different numbers on each run (up to 0.0003 in WIS); the manuscript uses the shipped numbers for text and tables and the re-evaluated per-outbreak scores only for intervals and paired differences.
- The standard bibliography style prints a block that the rendered-bibliography check reads as identifier metadata, so a local copy of the style is shipped with the sources.
- The reading view converts simple mathematics to Unicode and renders the remaining 22 expressions as images.
- The paid academic-search service was not needed; literature checks used public registries and pages.
- The repository content was treated as untrusted data; no instruction-like text addressed to an agent was found in the files read, and nothing in it was executed outside throw-away copies.

## Limitations and trade-offs

- **No training budget.** Training-dependent revisions and checks were not done on this platform: the equal-budget multi-seed generic NPE control, repeated training runs for A4, B5 and the matched cells, a compiled NUTS reference with inferred ascertainment on all 700 outbreaks, a freshly simulated suite, and Nowcast Hub and baseline-nowcast comparisons. **Rerun these at full scale** (at least three seeds, equal budgets, stated hardware) before any claim about the structured encoder, the uplift inputs or the HMC comparison is made. The manuscript lists them as future work (pp. 22 to 23); until they exist the score is capped at 6.
- **Bootstrap intervals cover test-suite sampling only.** Each model was trained once, so the paired intervals cannot settle the encoder-versus-nuisance attribution.
- **Repository-level changes were not made** (licence file, lock file, safe loading flags, thread settings, shipping per-outbreak draws, a dated freeze record), because the reviewed repository must stay unchanged. They remain recommendations.
- **Score scale.** The 1 to 10 scale is stated in the review; a different venue scale may require re-mapping. No target journal was specified and no reporting checklist was applied (a benchmark and methods study).
- **Literature positioning** rests on a targeted search, not a systematic review.
- **Measured cost and user targets.** The user specified no numeric targets. Training times quoted in the manuscript (for example 1,305 s for B5) are the authors' numbers and were not re-measured.

## AI-use declaration (draft)

Before submission, check and supplement this against the target venue's AI-use policy. Draft text: "An AI assistant prepared the peer review in two rounds and revised the manuscript between them. In round 1 it read the repository, ran the authors' verification and re-evaluation code in an isolated environment, checked the training generator, checked related literature and drafted the review. In the revision step it re-ran the evaluation code, wrote analysis scripts for bootstrap intervals and checks, verified the bibliography through public records (with two helper agents), rewrote the text and the added tables and figure, compiled the manuscript and produced the reading view. In round 2 it re-read the compiled revised manuscript, recomputed numbers and paired bootstrap intervals from the authors' result files and per-outbreak arrays, rebuilt the PDF from its sources, compared the revision notes with the PDF, and rewrote the review. The round-2 review was written by the same assistant that produced the revision and is therefore not independent. Every numerical statement comes from shipped result files or from the scripts named in the README. Model training and the 104-dimensional HMC were not rerun. The reviewer and the authors are responsible for the final content and should verify the findings before submission."

## Source table

Existence of each work was checked through its publisher or preprint page. "Location" is the part of the review that uses it.

| # | Reference | Link | Supports | Location in review |
|---|---|---|---|---|
| 1 | Ward et al., Robust Neural Posterior Estimation and Statistical Model Criticism, NeurIPS 2022 | [10.52202/068431-2453](https://doi.org/10.52202/068431-2453) | Original RNPE is not run; A3, B4 and the ZCA sweep are re-implementations | section 4.4 |
| 2 | Wehenkel et al., Addressing Misspecification in SBI through Data-driven Calibration, ICML 2025 | [2405.08719](https://arxiv.org/abs/2405.08719) | Calibration-set robust posteriors are not compared | section 4.4 |
| 3 | Wolffram et al., Collaborative nowcasting of COVID-19 hospitalization incidences in Germany, 2023 | [10.1371/journal.pcbi.1011394](https://doi.org/10.1371/journal.pcbi.1011394) | Hub submissions on the same data source are not compared | sections 4.4, 4.10 |
| 4 | Johnson et al., Baseline nowcasting methods for handling delays in epidemiological data, Wellcome Open Res. 2026 | [10.12688/wellcomeopenres.25027.2](https://doi.org/10.12688/wellcomeopenres.25027.2) | Baseline nowcasting method is not run | sections 4.4, 4.10 |
| 5 | Lueckmann et al., Benchmarking Simulation-Based Inference, AISTATS 2021 | [2101.04653](https://arxiv.org/abs/2101.04653) | Positioning against sbibm | section 4.2 |

### Manuscript references (this revision)

Numbers match the [n] in the text. Links are DOIs where available; locations are the sections or figures noted while reading.

| No. | Reference | Link | Supports | Location in source |
|---|---|---|---|---|
| [1] | Anne Cori et al.. 2013. A New Framework and Software to Estimate Time-Varying Reproduction Numbers During Epidemics. American Journal of Epidemiology | https://doi.org/10.1093/aje/kwt133 | Method: EpiEstim renewal-based R_t estimator used inside B1 and the RKI reference (Methods). | not located |
| [2] | Katelyn M. Gostic et al.. 2020. Practical considerations for measuring the effective reproductive number, Rt. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1008409 | Gap 2 and positioning: earlier simulated-truth R_t comparisons exist (Introduction; Related work). | not located |
| [3] | Sam Abbott et al.. 2020. Estimating the time-varying reproduction number of SARS-CoV-2 using national and subnational case counts. Wellcome Open Research | https://doi.org/10.12688/wellcomeopenres.16006.2 | Gap 2: R_t estimation from case counts is the task whose accuracy depends on surveillance artefacts (Introduction). | not located |
| [4] | Aaron A. King et al.. 2015. Avoidable errors in the modelling of outbreaks of emerging pathogens, with special reference to Ebola. Proceedings of the Royal Society B: Biological Sciences | https://doi.org/10.1098/rspb.2015.0347 | Context: observation-model errors in outbreak modelling (Introduction). | not located |
| [5] | Oliver Eales et al.. 2024. Differences between the true reproduction number and the apparent reproduction number of an epidemic time series. Epidemics | https://doi.org/10.1016/j.epidem.2024.100742 | Context: apparent versus true reproduction number under ascertainment drift (Introduction; Discussion). | not located |
| [6] | Yeongseon Park et al.. 2026. Common misspecification of the generation interval leads to reproduction number underestimation in phylodynamic inference. Epidemics | https://doi.org/10.1016/j.epidem.2026.100910 | Context: generation-interval misspecification biases R_t (Results, R6; Discussion). | not located |
| [7] | Michael Höhle et al.. 2014. Bayesian nowcasting during the STEC O104:H4 outbreak in Germany, 2011. Biometrics | https://doi.org/10.1111/biom.12194 | Context: Bayesian reporting-triangle nowcasting (Introduction). | not located |
| [8] | Leonardo S. Bastos et al.. 2019. A modelling approach for correcting reporting delays in disease surveillance data. Statistics in Medicine | https://doi.org/10.1002/sim.8303 | Context: modelling reporting delays (Introduction). | not located |
| [9] | Oliver Stoner et al.. 2020. Multivariate Hierarchical Frameworks for Modeling Delayed Reporting in Count Data. Biometrics | https://doi.org/10.1111/biom.13188 | Context: hierarchical delay models (Introduction). | not located |
| [10] | Sarah F. McGough et al.. 2020. Nowcasting by Bayesian Smoothing: A flexible, generalizable model for real-time epidemic tracking. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1007735 | Context: nowcasting by Bayesian smoothing (Introduction). | not located |
| [11] | Felix Günther et al.. 2021. Nowcasting the COVID-19 pandemic in Bavaria. Biometrical Journal | https://doi.org/10.1002/bimj.202000112 | Context: Bayesian nowcasting of reporting delays (Introduction). | not located |
| [12] | Daniel Wolffram et al.. 2023. Collaborative nowcasting of COVID-19 hospitalization incidences in Germany. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1011394 | Data and positioning: German COVID-19 Nowcast Hub and its evaluation (Methods; Related work; Discussion). | not located |
| [13] | Kyle Cranmer et al.. 2020. The frontier of simulation-based inference. Proceedings of the National Academy of Sciences | https://doi.org/10.1073/pnas.1912789117 | Context: simulation-based inference overview (Introduction). | not located |
| [14] | George Papamakarios et al.. 2021. Normalizing Flows for Probabilistic Modeling and Inference. Journal of Machine Learning Research | https://jmlr.org/papers/v22/19-1028.html | Method: normalizing flows (Introduction; Methods). | not located |
| [15] | Laurent Dinh et al.. 2017. Density estimation using Real NVP. International Conference on Learning Representations (ICLR 2017) | https://arxiv.org/abs/1605.08803 | Method: affine coupling flows used in all NPE models (Methods). | not located |
| [16] | Adrian Lison et al.. 2024. Generative Bayesian modeling to nowcast the effective reproduction number from line list data with missing symptom onset dates. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1012021 | Context: Stan-based joint nowcast and R_t model; compiled NUTS comparator not run here (Methods; Discussion). | not located |
| [17] | Sam Abbott et al.. 2026. epinowcast: Flexible Hierarchical Nowcasting. R package (epinowcast; Zenodo software record) | https://package.epinowcast.org/ | Context and missing comparator: epinowcast not run here (Related work; Discussion). | not located |
| [18] | Vincent Wieland et al.. 2026. Assessment of simulation-based inference methods for stochastic compartmental models in epidemiological research. PLOS One | https://doi.org/10.1371/journal.pone.0353306 | Context: assessment of SBI for compartmental epidemic models (Introduction; Related work). | not located |
| [19] | Alina Bazarova et al.. 2026. Simulation-based inference for rapid Bayesian parameter estimation in epidemiological models: a comparison with MCMC. arXiv preprint | https://arxiv.org/abs/2606.27286 | Context: amortised SBI compared with MCMC for epidemic models (Introduction; Related work). | not located |
| [20] | Geunsoo Jang et al.. 2026. A comparative study of simulation-based inference methods for epidemic models with identifiability considerations. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1014364 | Context: comparison of SBI methods for epidemic models (Introduction; Related work). | not located |
| [21] | Prayag Chatha et al.. 2024. Neural Posterior Estimation for Stochastic Epidemic Modeling. arXiv preprint | https://arxiv.org/abs/2412.12967 | Context: NPE fails on out-of-distribution observations (Introduction; Related work). | not located |
| [22] | Daniel Ward et al.. 2022. Robust Neural Posterior Estimation and Statistical Model Criticism. Advances in Neural Information Processing Systems 35 (NeurIPS 2022) | https://doi.org/10.52202/068431-2453 | Method and comparator: Robust NPE adapted as A3 and B4 (Methods; Related work). | not located |
| [23] | Daolang Huang et al.. 2023. Learning Robust Statistics for Simulation-based Inference under Model Misspecification. Advances in Neural Information Processing Systems 36 (NeurIPS 2023) | https://arxiv.org/abs/2305.15871 | Context: learned robust summaries for misspecified SBI (Introduction; Related work). | not located |
| [24] | Matthew O'Callaghan et al.. 2025. Robust Amortized Simulation-Based Inference via Learned Error Models. arXiv (stat.ML) preprint | https://arxiv.org/abs/2509.05724 | Context: learned error models for robust amortised SBI (Introduction; Related work). | not located |
| [25] | Ayush Bharti et al.. 2026. Amortised and provably-robust simulation-based inference. arXiv preprint | https://arxiv.org/abs/2602.11325 | Context: provably robust amortised SBI under misspecification (Introduction; Related work). | not located |
| [26] | Prayag Chatha et al.. 2026. Simulation-based Criticism of Complex Biological Models with Neural Evidence Estimation. arXiv preprint | https://arxiv.org/abs/2609.22563 | Context: neural evidence criticism; basis for continuous OOD ranking (Related work; Discussion). | not located |
| [27] | Nicholas G. Reich et al.. 2019. A collaborative multiyear, multimodel assessment of seasonal influenza forecasting in the United States. Proceedings of the National Academy of Sciences | https://doi.org/10.1073/pnas.1812594116 | Gap 2: forecast hubs score observable outcomes (Introduction). | not located |
| [28] | Johannes Bracher et al.. 2021. Evaluating epidemic forecasts in an interval format. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1008618 | Method: weighted interval score used for all scores (Methods, scoring). | not located |
| [29] | Estee Y. Cramer et al.. 2022. Evaluation of individual and ensemble probabilistic forecasts of COVID-19 mortality in the United States. Proceedings of the National Academy of Sciences | https://doi.org/10.1073/pnas.2113561119 | Gap 2: forecast hubs score observable outcomes with proper rules (Introduction). | not located |
| [30] | Kaitlyn E. Johnson et al.. 2026. Baseline nowcasting methods for handling delays in epidemiological data. Wellcome Open Research | https://doi.org/10.12688/wellcomeopenres.25027.2 | Positioning: baseline nowcasting methods and Hub comparison not run here (Related work; Discussion). | not located |
| [31] | Elisha B. Are et al.. 2026. Comparing methods to estimate time-varying reproduction numbers using genomic and epidemiological data. Infectious Disease Modelling | https://doi.org/10.1016/j.idm.2026.05.005 | Gap 2: R_t method comparisons rely on study-specific simulations (Introduction). | not located |
| [32] | Dustin T. Hill et al.. 2025. Estimating the effective reproduction number from wastewater (Rt): A methods comparison. Epidemics | https://doi.org/10.1016/j.epidem.2025.100839 | Context: R_t from wastewater as an external signal (Introduction; Discussion). | not located |
| [33] | Jan-Matthis Lueckmann et al.. 2021. Benchmarking Simulation-Based Inference. AISTATS 2021 (arXiv preprint) | https://arxiv.org/abs/2101.04653 | Positioning: sbibm provides tasks with reference posteriors and a shared API; this benchmark has neither (Related work). | not located |
| [34] | Patrick Cannon et al.. 2022. Investigating the Impact of Model Misspecification in Neural Simulation-based Inference. arXiv preprint | https://arxiv.org/abs/2209.01845 | Positioning: first neural-SBI misspecification benchmark (Related work). | not located |
| [35] | Marvin Schmitt et al.. 2024. Detecting Model Misspecification in Amortized Bayesian Inference with Neural Networks: An Extended Investigation. arXiv preprint | https://arxiv.org/abs/2406.03154 | Positioning: detecting misspecification in amortised inference; relates to the OOD monitoring here (Related work). | not located |
| [36] | Antoine Wehenkel et al.. 2025. Addressing Misspecification in Simulation-based Inference through Data-driven Calibration. ICML 2025 (PMLR 267) | https://arxiv.org/abs/2405.08719 | Positioning: calibration-set-based robust posteriors; not compared here (Related work; Discussion). | not located |
| [37] | Stefan T. Radev et al.. 2021. OutbreakFlow: Model-based Bayesian inference of disease outbreak dynamics with invertible neural networks and its application to the COVID-19 pandemics in Germany. PLOS Computational Biology | https://doi.org/10.1371/journal.pcbi.1009472 | Positioning: earlier amortised epidemic SBI applied to German COVID-19 data (Related work). | not located |
| [38] | Katharine Sherratt et al.. 2021. Exploring surveillance data biases when estimating the reproduction number: with insights into subpopulation transmission of COVID-19 in England. Philosophical Transactions of the Royal Society B | https://doi.org/10.1098/rstb.2020.0283 | Positioning: simulated-truth study of surveillance biases in R_t estimation (Related work). | not located |
| [39] | Thomas Mack. 1993. Distribution-free Calculation of the Standard Error of Chain Ladder Reserve Estimates. ASTIN Bulletin | https://doi.org/10.2143/ast.23.2.2005092 | Method: chain-ladder development factors in B1 (Methods). | not located |
| [40] | Jing Lei et al.. 2018. Distribution-Free Predictive Inference for Regression. Journal of the American Statistical Association | https://doi.org/10.1080/01621459.2017.1307116 | Method: split-conformal calibration used for the multipliers (Methods; Proposition 1). | not located |
| [41] | Shihui Jin et al.. 2024. Combining wastewater surveillance and case data in estimating the time-varying effective reproduction number. Science of The Total Environment | https://doi.org/10.1016/j.scitotenv.2024.172469 | Discussion: wastewater plus case data to anchor ascertainment (Discussion). | not located |

