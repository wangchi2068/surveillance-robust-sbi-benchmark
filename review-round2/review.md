# Peer review, round 2: "Nuisance-Amortized Simulation-Based Inference and a Known-Truth Simulated Benchmark for Real-Time Epidemic Nowcasting and Reproduction-Number Estimation" (revised manuscript)

Manuscript reviewed: `paper/paper.pdf` in this delivery folder. The original round-2 review examined the 38-page PDF compiled on 30 November; the manuscript was updated again on 1 December to fix the editing defects listed below, and the current PDF is 39 pages. The baseline is the authors' public repository `wangchi2068/surveillance-robust-sbi-benchmark`, commit `bfdc3967f014085c8fe1421b0d8994656e1e10ba`. Page references in the round-2 analysis refer to the 38-page version unless explicitly identified as current. The round-1 review is kept in the process files as history.

**Independence disclosure.** The revision under review was produced in the same task and by the same assistant that wrote the round-1 review. That is not an independent reviewer. To limit the bias I read the compiled PDF itself and not the revision notes, recomputed numbers from the authors' result files and from per-outbreak arrays with my own code, rebuilt the PDF from the delivered sources, and I record every place where the revision notes overstate what the PDF contains (Section 5).

## 1. Summary

The revised manuscript presents (i) a frozen benchmark of 700 simulated outbreaks with known R_t and known final counts, in seven regimes (a well-specified reference R0, four smooth reporting perturbations R1 to R4, and two regimes described as held out of training, R5 with an abrupt delay step plus holiday batch dumps and R6 with a misspecified generation interval); (ii) nine count-only or reporting-triangle estimators, including neural posterior estimators (NPE) trained on a broad distribution of smooth reporting nuisances; (iii) a factorial encoder-by-training-distribution ablation, a post-hoc robust-NPE sweep and a custom 104-dimensional joint HMC comparator; and (iv) a zero-shot evaluation on 14 national and 128 state-level German RKI hospitalization windows with author-designed replays of reporting shocks.

Compared with the original submission reviewed in round 1, the revision changes the claims rather than the experiments. In the current review copy, the abstract compares the simple encoder's $R_t^{14}$ WIS (0.0884) with uncalibrated A4 (0.0891), and reports their paired difference as +0.0006 (95% interval -0.0013 to +0.0025; p. 1). It also states that the Track B encoder contribution remains unresolved. The term "surveillance-robust", the HMC "gold" label, "pre-registered" and "zero real-data leakage" are gone. Related work positions the study against sbibm and the misspecification literature (pp. 2 to 3). Proposition 1 has a short proof and an explicit scope statement (pp. 7 to 8). Bootstrap intervals and paired contrasts cover the key synthetic comparisons, and the manuscript states its limitations and future controls.

Headline results as now stated: B5 (the structured triangle estimator) has the lowest overall recent-14-day R_t WIS (0.0792), 0.0053 below the triangle likelihood B2 (95% interval -0.0079 to -0.0026) with the whole difference coming from Layer B, whereas B2 has the lower nowcast log-WIS (0.0775 versus 0.0800; paired difference +0.0025, interval -0.0002 to +0.0051) at lower coverage (81.7% versus 91.0%). Held-out coverage stays below nominal (83.2% for B5). On routine RKI data B5 is at parity with chain-ladder nowcasts, and under author-designed replays it degrades less but with coverage of only 53.1% and 78.7%.

## 2. Strengths

1. **Claims now match the evidence in most places.** The attribution (nuisance training, not encoder, for count-only R_t), the parity on routine RKI data, the "smoother, not truth" status of the real-data R_t reference, the non-reference status of the HMC comparator and the single-simulator-family scope are all stated plainly in the abstract, introduction, discussion and conclusions (pp. 1, 2, 20 to 23). The revision does not hide results that cut against the headline (the +21% R0 cost of A4, the roughly 40% worse R0 nowcast log-WIS of B5 against B3, the 98.5% national over-coverage).
2. **Uncertainty is now quantified where the narrative leans on small differences.** Regime-stratified bootstrap intervals with paired resamples cover the contrasts that matter (Table 6, Table S13, Figure 4). The intervals change conclusions: B5 versus B2 on R_t is a Layer B effect only (R0 and Layer A intervals include zero); B5 versus B2 on nowcasts is not distinguishable from zero overall; A4 versus the simple encoder is not distinguishable from zero. I reproduced five of these paired intervals with an independent bootstrap (Section 7).
3. **Honest handling of the HMC comparator.** The revision pairs HMC with B5 outbreak by outbreak (Table S18), shows every per-regime interval for R_t WIS includes zero, reports the minimum ESS (24.1), the fixed ascertainment, the per-case timing ratios (1,420 to 1,810) and the n = 3 basis of the speed-up, and removes the speed-up from the abstract (pp. 17 to 18).
4. **Useful new diagnostics.** The training-support check (Table S20) and the prior-filter analysis (Table S19: rejected draws are mostly fast-growth, 92.8% versus 44.6% with seven-day mean R_t above one) answer two round-1 questions with data. The within-regime and regime-demeaned OOD correlations (Table S17, p. 34) correctly deflate the pooled p-values (3e-64) and the revision says so in the text (p. 13).
5. **Theory repaired.** The proof of Proposition 1 is correct (fix the calibration sample, bound the coverage difference by total variation, average), and the scope paragraph says what it does not give: no estimate of epsilon, a vacuous bound for the shifts studied, and a calibration that departs from exact split conformal (pp. 7 to 8). The two "counterexamples" are recast as hypotheses formulated with knowledge of the results.
6. **Transparent provenance and licence statements.** The Declarations now say that only a digest exists, that there was no registration, that the archive has a single commit, that leakage cannot be excluded from the archive alone, and that no licence file exists (pp. 23 to 24).
7. **The compiled artefact is reproducible from its sources.** The original round-2 PDF rebuild reproduced the 38-page file and its text. This update rebuilt the corrected sources to a 39-page PDF and regenerated the self-contained reading HTML; the current tree is the record for the fixes below.

## 3. Weaknesses (summary)

Remaining major weaknesses, all of which need new training or new data and therefore could not be fixed by editing:

1. **The decisive attribution control is still missing.** Whether the structured encoder, the chain-ladder uplift inputs and the calibration add anything beyond nuisance training is still unresolved in Track B, where the only available comparison (B5 uncalibrated versus the shared-triangle encoder trained on nuisances) favours B5 with intervals that exclude zero (R_t WIS -0.0065, nowcast log-WIS -0.0053) but is confounded by training budget, flow width and a single training run (pp. 16 to 17). No equal-budget, multi-seed controls exist.
2. **One simulator family, authored shifts, truth inside the prior.** No R_t family outside the spline prior, no long-tailed or zero-inflated delay regime, no size-stratified results, and no fresh test suite. The suite is, by the manuscript's own admission, a development and evaluation set (p. 22).
3. **No reference posterior and no external comparators.** The HMC comparator is uncompiled, fixed-length, fixes ascertainment and was run on 70 outbreaks; no Nowcast Hub submissions, no baseline-nowcast or epinowcast run, no adaptive baseline in the replays, no calibration-set or learned-error-model SBI comparator.
4. **Intervals do not include training variability.** Each model was trained once (stated on pp. 8 to 9 and in Table 6's caption).

Problems introduced or left by the revision (Section 4 gives detail):

5. The HMC-versus-$B_5$ comparison has substantial draw-level Monte Carlo variability: the matched HMC-file draws give $85.7\%$ coverage for $B_5$ on ten $R_0$ cases, while the separate re-evaluation used for the paired table gives $80.0\%$. The updated manuscript reports both; a single coverage estimate is not stable at this sample size.
6. **Fixed in the updated review copy:** the abstract now compares $0.0884$ with uncalibrated $A_4$ at $0.0891$, matching the paired difference $+0.0006$, and states that the overall $B_2$--$B_5$ nowcast difference is not distinguishable from zero.
7. **Fixed in the updated review copy:** the primary endpoints are explicitly labelled post hoc.
8. Residual defects: the proximity rows of Table S20 do not measure abruptness; Figure 4 panel (b) is dominated by one contrast; the abstract remains dense.
9. **Authorship of the revised text.** The revised manuscript is a third-party rewrite of the authors' text. A provenance note has been added to the Declarations; it states that this is a proposed revision for author verification and that the carried-over contribution, competing-interest and funding declarations require confirmation. The repository still has no licence, so redistribution terms remain unresolved.

## 4. Detailed comments

### 4.1 Attribution of the gain (round-1 M1)

- **What improved.** Abstract, introduction (p. 2, "The evidence has limits"), Section 4.5 (pp. 16 to 17), Section 5.1 (p. 20) and Conclusions (p. 23) now say that the gain over R0-trained NPE comes from nuisance training and that the study is "not about a new inference method". Table 6 and Figure 4 show the paired differences. I consider the reframing fair for Track A: A4 versus A2 is -0.0770 overall (-0.0854 to -0.0685), A4 uncalibrated versus the simple encoder is +0.0006 (-0.0013 to +0.0025), and the R0-trained dual-branch encoder collapses (0.1684).
- **What is not resolved.** In Track B the revision reports, correctly, that B5 uncalibrated beats the shared-triangle encoder trained on nuisances by -0.0065 (-0.0086 to -0.0044) in R_t WIS and -0.0053 (-0.0070 to -0.0037) in nowcast log-WIS, and then says the budget, width and single-run confounds prevent attribution (p. 17). That is the right reading, but it means the abstract's sentence "attributes the gain ... mainly to this nuisance training and not to the encoder" holds for count-only R_t only. The abstract should state the Track B result, because it is the single place where an encoder or uplift-input effect is statistically visible. The equal-budget, three-seed control is listed as future work (p. 22); until it exists the attribution question stays open.
- **Mixed numbers in the abstract — resolved in the updated review copy.** It now compares $0.0884$ with uncalibrated $A_4$ at $0.0891$, matching the paired difference of $+0.0006$ and its interval; it also states that the overall nowcast difference between $B_5$ and $B_2$ is not distinguishable from zero.

### 4.2 Benchmark scope, generalisation and positioning (M2, M3, M4)

- **Positioning (M2) is resolved.** Section 2 (pp. 2 to 3) places the work against sbibm, the misspecification benchmark, robust-NPE variants, OutbreakFlow and known-truth R_t evaluation, and replaces the "no known-truth benchmarks" claim with a precise statement ("this packaging, and not the existence of known-truth R_t evaluation, is the contribution", p. 3). It also says which compared methods were not run. The positioning against sbibm [5] and the misspecification literature is adequate for a resource paper.
- **The undefined term (M3) is resolved** by dropping it. No formal robustness criterion was added, which is acceptable given the modest claims now made.
- **Held-out status (M4) is described accurately but not strengthened.** Table S20 (p. 35) confirms that no training delay trajectory contains a rise of 3 days or more in mean delay within 5 days (0 of 200,000), which supports calling the R5 delay step held out. Two cautions. First, the proximity rows (share of training trajectories within 0.5 d or 1.0 d mean absolute deviation of the R5 profile: 0.00 to 0.01% and 0.70 to 4.19%) are dominated by the flat parts of an 84-day window, so a smooth logistic with the same start and end values is "close" to a step; those rows do not measure abruptness and the text should not lean on them (p. 5). The rise criterion is the meaningful one. Second, the manuscript says R6 lies outside the simulator "by construction", which is true of the generation-interval kernel but says nothing about how far the combined R6 shift is from the support in observation space.
- **Still absent (open, needs a new benchmark):** an R_t family outside the spline prior, a long-tailed delay regime (the 21-day cap is now disclosed, p. 22), a severity sweep for R5, results stratified by epidemic size, and a freshly simulated test suite. The revision notes list size-stratified results as future work, but the Future work list on pp. 22 to 23 does not contain them.

### 4.3 Statistical validity (M8)

- **Resolved.** Bootstrap intervals for the headline scores and contrasts (Tables 6, S13 to S16), regime-stratified resampling with paired resamples, intervals for the n = 10 HMC comparison (Table S18), declared primary endpoints and an explicit statement that other metrics are not multiplicity-adjusted (p. 8), within-regime OOD correlations (Table S17), and the statement that pooled p-values re-detect regime differences (p. 13).
- **Partly resolved.**
  - The intervals cover test-suite sampling only. Training-run variability, which is what the encoder-versus-nuisance question needs, is not captured. The revision says so repeatedly (pp. 8, 14, 16, 22); it is a design limit, not a wording issue.
  - The RKI OOD p-values (2.3e-8, 1.4e-8) still treat 128 state-wave triangles as independent and are labelled indicative (pp. 19 to 20).
  - The primary endpoints are declared after the fact (see 4.8).
  - National and state analyses are described as non-independent (p. 19) but no combined cluster analysis was done.
- **Reading note on Table 6.** The Layer B intervals (for example B5 versus B2 on R_t, -0.0214, -0.0276 to -0.0156) describe two regimes designed by the authors, 200 outbreaks in all. They quantify sampling noise within this suite and say nothing about shifts that are not in it.

### 4.4 Comparators and the HMC comparison (M6)

- **Resolved.** "Gold" is removed; A1 and B2 are described as misspecified by construction outside R0 (p. 5); B1's non-shared spline prior is stated; the speed-up is out of the abstract and described as a property of two implementations (p. 17); the hardware gap is acknowledged (pp. 11 and 17).
- **Open.** Nowcast Hub submissions [3], the baseline-nowcast method [4], epinowcast/EpiNow2, a compiled NUTS reference with inferred ascertainment on all 700 outbreaks, a calibration-set or learned-error-model SBI comparator [2], and the original Ward et al. RNPE [1] are all absent and are listed as not run (pp. 3, 22). These require computation or software that was not available; they are the main reason the comparator question stays open.
- **HMC R0 coverage: discrepancy clarified, not eliminated.** The revised text and Table S18 now explain that the HMC-matched B5 draws give 85.7%, while the paired-table re-evaluation gives 80.0%; the paired interval uses the latter and the text no longer interprets this ten-case comparison as diagnostic. The 5.7-point difference remains a Monte Carlo reproducibility issue, so a single B5 coverage number should not be treated as definitive.
- **Correction of my own round-1 inference.** In round 1 I wrote that the 77.9% R0 coverage "points to sampler or relaxation problems, not just misspecification". With n = 10 and an interval of 55.7% to 97.1% that was over-confident. The revised wording is the better-supported one.
- **Untested explanation.** The statement that HMC's aggregate loss is "consistent with its fixed rho = 0.30 and 4-knot linear delay interpolation overshooting terminal R1/R4 delays" (p. 17) is not tested. Table S18 shows no distinguishable HMC-versus-B5 difference in R_t WIS on R2 (+0.0085, interval -0.0115 to +0.0372), where fixed rho is also wrong.

### 4.5 Real-data evidence (M7)

- **Resolved in the text.** The RKI R_t reference is described as a smoother and an agreement reference, structurally closer to B1 (pp. 9, 18 to 19, 22); the replays are described as author-designed with no adaptive baseline and no severity sweep (p. 9, p. 20); the triangles are described as reconstructed from lag-indexed increments of one file (p. 9, p. 22); routine parity and 98.5% national over-coverage are stated (p. 18); the conclusion speaks of revision stability and not accuracy (p. 23). The abstract and conclusions no longer say "validation" for R_t.
- **Open.** No adaptive or short-window baseline in the replays, no severity sweep, no Nowcast Hub comparison on the 2021 to 2022 overlap. Even for B5 coverage under the replays is 53.1% and 78.7%. The statement "B5 degrades less than the trailing-window comparators" is accurate; the size of the advantage over adaptive methods is unknown, as the paper says (p. 20).
- **Smaller point.** Table 8 (p. 21) shows that on P(R > 1) agreement A4 (60.2%) is the lowest of all nine models on the 128 state-wave triangles and B5 (68.8%) is below B1 (84.4%) and B2 (80.5%). The text gives a reason (the smoother shares B1's kernel); that reason is plausible but is not tested.

### 4.6 Theory (M5)

The proof on p. 7 is correct and the scope paragraph (pp. 7 to 8) is honest. Two remaining observations. The proposition is a direct consequence of split-conformal validity plus the definition of total variation and therefore carries little weight in the paper; the discussion says so (p. 20). Epsilon is neither estimated nor bounded, so the proposition cannot be connected to any reported coverage number; the classifier two-sample test is listed as future work. Hypothesis A (p. 8) uses the approximation "M_w(-lambda) approx exp(-lambda g)" for the moment-generating function of the generation-interval weights. By Jensen's inequality the left side is at least the right side and the two agree only to first order in lambda; the approximation is used heuristically, so I do not count it as a defect.

### 4.7 Reproducibility, availability and repository-level items

- **Documented in the manuscript, not changed in the repository:** missing licence file and the upstream data licence (p. 24), per-outbreak draws not shipped (p. 24), thread counts, lock file, pickle flags, and the one-command check not covering the re-evaluation by default. These are properties of the authors' repository and a manuscript revision cannot fix them. They remain recommendations.
- **New finding recorded by the revision.** Re-running every shipped model gives bit-identical B3 to B5, ablation and conformal results (differences below 2e-7) but not A1 to A4, B1 and B2 (up to 0.0003 in WIS and 0.28 points in coverage), which the manuscript reports (pp. 13, 22). I confirmed the 0.0003 bound from the per-outbreak arrays (worst difference 0.00029 for A4). None of the conclusions depends on it.
- **Table S9 labels — resolved in the updated copy.** The generated rows now identify A3 and B4 as heuristic comparators rather than “v1” variants.
- **Training not exercised.** No training was re-run in either round; training times (for example 1,305 s for B5) and budgets are the authors' reported numbers.

### 4.8 Reporting, presentation and provenance of the revision

- **The primary endpoints are now labelled post hoc** (Methods, revised PDF p. 8). They remain headline endpoints selected after the results were inspected, and no multiplicity adjustment is applied.
- **Abstract.** The revised abstract fixes the mixed A4 values, distinguishes the overall B2--B5 nowcast difference from zero, and states the Track B encoder control remains unresolved. It remains dense, with many results compressed into one paragraph.
- **Latency.** Five latency figures with different thread counts and sample sizes remain (7.37, 8.82, 8.92, 13.17, 15.23 ms), each labelled; hardware is stated as unrecorded. Acceptable given the archive.
- **Figures.** Figures 1 to 3, 5 and 6 are the authors' images, with in-figure labels ("Strictly Held-Out", "2x2 Ablation") that the captions disambiguate (pp. 11, 14). Figure 4 (p. 14) is legible, but panel (b) spends most of its axis on the B5 versus B3 contrast (down to about -0.4), compressing the contrasts that matter (B5 versus B2, B5 versus the shared encoder) into the right-hand corner. A separate axis or a zoomed inset would help.
- **Style.** The Methods remain dense; Table 1 (p. 5) helps. The double-blind decision belongs to the authors; the author block is anonymous but the public repository exposes identity (unchanged).
- **Authorship and licence of the revised text.** This is a third-party proposed revision, not an author-approved manuscript, and the Declarations now say so and require the authors to confirm the carried-over contribution, competing-interest and funding statements. The repository still has no licence, so permission to redistribute a modified manuscript remains unresolved. The PDF should be treated as a review artefact until the authors approve it and confirm the declarations.

### 4.9 Ethics, limitations and societal considerations

Resolved. The limitations section lists the points I asked for: same group designed the training nuisances and the held-out regimes, truth inside the training prior, single process family, 21-day cap, narrow R5 family, development-set status of the suite, single training runs and non-independent national and state series (pp. 21 to 23). The societal-considerations paragraph is appropriately short and ties the 53.1% replay coverage to the risk of reading nominal intervals at face value.

### 4.10 Questions to the authors (for the revised manuscript)

1. Can the equal-budget generic NPE trained on the nuisance distribution be run with at least three seeds for A4, B5 and the matched cells? Without it, Section 4.5 cannot settle the encoder question in Track B.
The questions about the matched NPE control, external comparators, hyperparameter history and new regimes remain open; the HMC coverage discrepancy is now documented with both evaluation values.
3. Which hyperparameters (35-day window, c_prior = 2, kappa and gamma grids, ZCA grid) were chosen on the frozen suite? The manuscript says the archive does not record it; the authors can.
4. How do B5 nowcasts compare with the Hub submissions [3] and the baseline-nowcast method [4] on the November 2021 to April 2022 overlap?
5. Please add a regime with a long-tailed, zero-inflated delay and an R_t family outside the spline prior, and report coverage against shock severity for R5 and the replays.

## 5. Response check against round 1

Status words: **resolved** (the revised PDF shows the fix), **partly resolved**, **open**. Page numbers are PDF pages of the revised manuscript. Items marked "needs training" or "needs new data" could not be fixed by editing and cap the score.

| Round-1 item | What the revision did (location in the revised PDF) | Status |
|---|---|---|
| M1 Attribution: gain from nuisance training, not the encoder; decisive control missing | Title, abstract, introduction p. 2, Sections 4.4 to 4.5 (pp. 13 to 17), Table 6, Figure 4, Section 5.1 p. 20, Conclusions p. 23 reframed; paired intervals added. The abstract now compares 0.0884 with uncalibrated A4 at 0.0891 and states the Track B control remains unresolved. Equal-budget multi-seed control not run (Future work, p. 22). | Partly resolved; the control needs training |
| M2 Positioning against sbibm, misspecification literature, known-truth R_t work | New Section 2 (pp. 2 to 3) with six verified additions; "lack known-truth benchmarks" replaced by a precise statement (p. 3). | Resolved |
| M3 "Surveillance-robust" undefined | Term removed throughout (0 occurrences in the PDF text); claims limited to nuisance amortization with stated limits (pp. 1, 20). | Resolved |
| M4 One generator, one prior, authored shifts | Disclosed in introduction p. 2, Section 3.2 p. 4, Section 5.3 pp. 21 to 22; support check Table S20 p. 35 and prior-filter Table S19 p. 35. No new regime, no R_t family outside the prior, no fresh suite. | Partly resolved; the rest needs new data |
| M4-min a: y_final capped at 21 days | Disclosed (p. 22); no long-tail regime added. | Open (new data) |
| M4-min b: R5 narrow family, no response curve | Disclosed (p. 22); no severity sweep. | Open (new data) |
| M4-min c: no results stratified by epidemic size | Not in the manuscript or in its Future work list (pp. 22 to 23). | Open |
| M5 Proposition 1 unproved, TV premise, counterexamples | Proof added (p. 7); scope paragraph (pp. 7 to 8); counterexamples recast as hypotheses formulated after the results (p. 8); abstract no longer says theory "establishes" anything. Epsilon not estimated. | Resolved (empirical epsilon is future work) |
| M5-min a: OOD detector evaluation mixes regimes | Within-regime and regime-demeaned correlations, Table S17 p. 34; text p. 13 and p. 21. | Resolved |
| M5-min b: "guarantees zero degradation" | Reworded as a property of the realised calibration (p. 20). | Resolved |
| M5-min c: R_t is the generating parameter | Stated on p. 4 (end of Section 3.1). | Resolved |
| M6a A1/B2 misspecified by construction | Stated for A1 (p. 5) and B2 (p. 6), and in Section 5.3 (p. 22). | Resolved |
| M6b B1 penalised on spline-truth benchmark | Stated (pp. 6, 13, 22). | Resolved |
| M6c HMC "gold" is not a reference posterior | Label removed; fixed rho, ESS 24.1, divergences, 70 outbreaks stated (pp. 6, 17); paired analysis Table S18 p. 34. The ten-case B5 coverage discrepancy (85.7% matched draws versus 80.0% re-evaluation) is disclosed in the text and Table S18. | Partly resolved |
| M6d Timing claim (n = 3, uncompiled, hardware) | Speed-up removed from abstract; n = 3 and per-case ratios stated (p. 17); hardware stated as unrecorded (pp. 11, 17). | Resolved (hardware cannot be recovered) |
| M6e Missing baselines (Hub submissions, baseline-nowcast, epinowcast, R_t pipelines, original RNPE, calibration-set SBI) | Listed as not run (pp. 3, 22). | Open (needs software, computation) |
| M7a RKI R_t reference is a smoother | Stated as agreement reference, closer to B1 (pp. 9, 19, 22). | Resolved |
| M7b Routine nowcasts at parity; national over-coverage | Stated in abstract, p. 18 and p. 23. | Resolved |
| M7c Authored, unwinnable adversarial replays; no adaptive baseline, no severity sweep | Stated as author-designed with no adaptive baseline or sweep (pp. 9, 20). | Partly resolved; the baseline and sweep need new runs |
| M7d Reconstructed triangles, not archived vintages | Stated (pp. 9, 22). | Resolved |
| M8a No uncertainty on synthetic metrics | Tables 6, S13 to S16, S14, S15, Figure 4; independently reproduced (Section 7). | Resolved for test-suite sampling |
| M8b Single training run per model | Stated in every relevant caption; no retraining. | Open (needs training) |
| M8c Coverage claims need intervals (incl. n = 10 HMC) | Table S16 (per-regime intervals), Table S18 (HMC). | Resolved |
| M8d Pooled OOD correlations; RKI p-values not clustered | Within-regime table S17 (resolved for synthetic); RKI p-values still unclustered but marked indicative (p. 20). | Partly resolved |
| M8e Same epidemic, few waves; separate trivial from informative contrasts | Stated (p. 19); informative comparisons identified (p. 19). No combined cluster analysis. | Partly resolved |
| M8f Multiplicity, primary endpoints | Named on p. 8 and explicitly marked as post hoc; other metrics are secondary and no multiplicity adjustment is applied. | Resolved as a reporting issue; endpoints remain post hoc |
| M9 "Pre-registered" and "zero real-data leakage" unsupported | Removed; Declarations p. 23 state digest only, no registration, single commit, leakage not excludable. Hyperparameter-selection history stated as unknown (p. 22). Fresh suite not run. | Resolved (claims); the development-set problem stays open |
| 4.6 Licence and data terms | Data and code availability states no licence file, upstream page states none (pp. 23 to 24). Repository unchanged. | Resolved in the manuscript; repository action open |
| 4.6 One-command check scope, runtimes, hardware | Not addressed in the manuscript (repository-level). | Open |
| 4.6 Per-outbreak outputs not shipped | Stated (p. 24); revision's own per-outbreak scores kept in process files only. | Open (authors' repository) |
| 4.6 Training code not exercised | Unchanged; no training in either round. | Open (needs training) |
| 4.6 Environment: lock file, thread counts, pickle loading | Not addressed (repository-level). | Open |
| 4.6 Small non-determinism | Documented and quantified (pp. 13, 22, 26 to 27); I confirmed the 0.0003 bound. | Resolved (documented) |
| 4.6 Internal "v1" labels | Replaced in Table S9 by heuristic comparator descriptions in the updated table generator and output. | Resolved |
| 4.8a Abstract density | Reduced (about 25 numbers instead of more than 40), still a single dense block (p. 1). | Partly resolved |
| 4.8b Abstract comparator selection (B2) | B2 trade-off stated (p. 1). Wording should note the nowcast difference is not distinguishable overall. | Resolved (with the wording note) |
| 4.8c Inconsistent latency figures | Removed from abstract; each figure labelled; five figures remain (pp. 11 to 13, 17, 28). | Partly resolved |
| 4.8d "2x2" label used for two things | Figure 3 caption states the in-panel label (p. 14); Table S8 uses the name for the real ablation. In-figure label still present. | Resolved (caption) |
| 4.8e Long sentences, estimator table | Table 1 (p. 5) added; Methods still dense. | Partly resolved |
| 4.8f Double-blind versus public repository | Author block anonymous; repository unchanged. | Open (authors' decision) |
| 4.8g O'Callaghan title | Reference [24] now carries the current arXiv title (p. 37). | Resolved |
| 4.9a Ethics / broader impact sentence | Societal considerations paragraph (p. 22). | Resolved |
| 4.9b Limitations to add | Added (pp. 21 to 22). | Resolved |
| 4.10-1 Validity filter effect | Table S19 and text (p. 4). | Resolved |
| 4.10-2 B5 R0 nowcast cost next to the R0 cost | Stated with a paired interval (p. 13) and in Section 5.1 (p. 20). | Resolved |
| 4.10-3 "Transferring cleanly" wording | Removed (0 occurrences); held-out coverage stated as below nominal (pp. 1, 12, 13). | Resolved |
| 4.10-4 Coverage and conformal wording | Multipliers near identity; coverage "mostly reflects the calibration of the flow" (p. 8). | Resolved |
| 4.10-5 National and state analyses not independent | Stated (p. 19, p. 22). No combined analysis. | Partly resolved |
| 4.11 Q1 (matched NPE, seeds) | Not run. | Open (needs training) |
| 4.11 Q2 (how hyperparameters were chosen) | Answered as "not recorded" (p. 22). | Resolved (as disclosure) |
| 4.11 Q3 (dated record of the freeze) | Answered: none (p. 23). | Resolved (as disclosure) |
| 4.11 Q4 (HMC R0 under-coverage, compiled NUTS) | Paired analysis (Table S18); compiled NUTS not run; see new issue in 4.4. | Partly resolved |
| 4.11 Q5 (Hub submissions, baseline-nowcast) | Not run. | Open |
| 4.11 Q6 (within-regime OOD correlations) | Table S17. | Resolved |
| 4.11 Q7 (formal definition of "surveillance-robust") | Term dropped. | Resolved |
| 4.11 Q8 (long-tail delay regime, R_t family outside prior) | Future work (p. 23). | Open (new data) |

Count: of 56 rows, **32 are resolved, 11 partly resolved and 13 open**. The remaining open scientific items are the matched multi-seed control, broader benchmark coverage, external comparators, adaptive replay baselines and training variability.

## 6. Overall recommendation

**Recommendation: revise, moderate (the scientific claims are now better calibrated, while several material controls still require new experiments).**
**Score: 6 / 10** (scale unchanged from round 1: 1 to 2 reject; 3 to 4 weak reject or major flaws; 5 borderline, sound engineering but central claims not supported; 6 to 7 accept with minor revisions; 8 to 10 strong accept; I place this at the bottom of the 6 to 7 band because what remains open is not minor). Round-1 score was 5 / 10.

Why 6 and not higher. The updated manuscript resolves the editing defects identified in this second review: its central claims are aligned with the ablations, the HMC/B5 coverage discrepancy and post hoc endpoint status are explicit, the third-party revision is disclosed, and the stale Table S9 labels are corrected. The proof and scope statement, literature positioning, test-suite uncertainty and limitations are also present. I did not raise the score further because the experiments that would convert a careful statement of limits into evidence were not run: no equal-budget multi-seed generic-NPE control, no new regime or fresh suite, no reference posterior or external comparator, and no adaptive baseline in the replays. These require training, new software or new data.

What would raise it to 7: the equal-budget, three-seed control for A4, B5 and the matched cells; a fresh suite with one $R_t$ family outside the prior and a long-tailed delay regime; the Hub and baseline-nowcast comparison on the overlapping period; and an adaptive baseline in the replays.

**Confidence:** high on the numerical consistency of the quoted values and on the compile and self-containment checks (I recomputed them); medium on novelty and positioning (targeted, not systematic literature check); medium-low on whether the revision's text would satisfy the authors, who did not write it.

## 7. What was verified and what was not

Verified by me in this round:

- **Compiled PDF.** I opened `paper/paper.pdf` (39 pages, rebuilt in this update with the available Times New Roman font) and checked the corrected abstract, endpoint statement, HMC coverage discussion, provenance declaration and Table S9 labels. The current source rebuild succeeds; the earlier round-2 rebuild used the prior 38-page artefact and Liberation Serif. The reading HTML is self-contained.
- **Reading HTML.** 28 embedded images, 0 external references or scripts, 0 leaked LaTeX commands, 0 unrendered dollar-math.
- **Numbers against result files.** My own script checked 43 items against the authors' `results/*.json` files, the 2x2 and conformal ablation files, and the per-outbreak arrays: A4, B5, B2, B3, A2 scoreboard values (Tables 3 and 4: for example B5 overall R_t14 WIS 0.0792, nowcast log-WIS 0.0800, coverage 91.0%, Layer B coverage 83.2%, B5 R5 nowcast coverage 68.5%, B5 R0 nowcast log-WIS 0.0352 versus B3 0.0251); ablation cells (0.0884, 0.0859, 0.0851, 2.1482); conformal values (0.0891, 89.6%, 89.5%); HMC diagnostics (minimum ESS 24.1, 88.6% and 90.0% of R-hat criteria, 8 divergences of which 7 on one R0 outbreak, R0 coverage 77.9%); timing ratios (1,593 and 2,719; per-case 1,420 to 1,810); RKI national and replay values (0.0359, 98.5%, 0.0356, 0.0492, 0.0647, 0.3642, 53.1%, 0.4456, 78.7%). All matched within rounding. I also recomputed five paired bootstrap contrasts from the per-outbreak arrays with my own seed (A4 uncalibrated minus simple encoder; B5 minus B2 overall and on Layer B for R_t; B5 minus B2 for nowcasts; A4 minus A2 on Layer B): point estimates and interval ends agree to within 0.0002. Per-outbreak array means agree with the shipped aggregates for all nine models (worst WIS difference 0.00029).
- **Citations.** The delivery citation gate checked 39 identifiers (those of this review's five references and of the manuscript's reference ledger) against Crossref and arXiv and found 0 problems. It could not check 36 bibliography entries individually, because the `.bib` file carries no identifiers by design (the identifiers are in the README source table); the ledger has an identifier for 40 of the 41 references, and the gate output does not itemise which ones were among the 39. I did not redo the revision step's own verification of those entries. The existence of the five additional works cited in this review was checked in round 1.
- **Text claims versus revision notes.** The updated sources now remove the stale “v1” labels, mark endpoints as post hoc, and disclose the HMC coverage resampling discrepancy. The prior run's revision notes still describe the earlier source state; the delivered PDF and source files are the current record.

Not verified:

- Any number that depends on model training, the 104-dimensional HMC runs or the 2x2 and ZCA sweeps beyond consistency with the shipped JSON. No GPU or training budget existed on this platform; training-dependent revisions (matched-budget multi-seed NPE, compiled-NUTS reference, new suite) were not attempted and should be rerun at full scale.
- The per-outbreak arrays themselves: they were produced by the revision step by re-evaluating the shipped models; I verified their consistency with the shipped aggregates, not their generation.
- The authors' claim that all core unit tests passed (p. 9), the explanatory statements about why A1 under-covers or why RKI lag-0 inflation produces bias in A1 to A3 and B3, and the remaining entries of the bibliography beyond the gate checks.
- Any comparison with Nowcast Hub submissions or the baseline-nowcast method.

## References

Works cited in this review (existence checked).

**[1]** Ward D., Cannon P., Beaumont M., Fasiolo M., Schmon S. Robust Neural Posterior Estimation and Statistical Model Criticism. NeurIPS 2022. DOI: [10.52202/068431-2453](https://doi.org/10.52202/068431-2453)

**[2]** Wehenkel A., Gamella J. L., Sener O., Behrmann J., Sapiro G., Jacobsen J.-H., Cuturi M. Addressing Misspecification in Simulation-based Inference through Data-driven Calibration. ICML 2025. arXiv: [2405.08719](https://arxiv.org/abs/2405.08719)

**[3]** Wolffram D., Abbott S., an der Heiden M., et al. Collaborative nowcasting of COVID-19 hospitalization incidences in Germany. PLOS Computational Biology 19(8): e1011394, 2023. DOI: [10.1371/journal.pcbi.1011394](https://doi.org/10.1371/journal.pcbi.1011394)

**[4]** Johnson K. E., Tang M., Tyszka E., et al. Baseline nowcasting methods for handling delays in epidemiological data. Wellcome Open Research 10:614, 2026. DOI: [10.12688/wellcomeopenres.25027.2](https://doi.org/10.12688/wellcomeopenres.25027.2)

**[5]** Lueckmann J.-M., Boelts J., Greenberg D., Gonçalves P., Macke J. Benchmarking Simulation-Based Inference. AISTATS 2021. arXiv: [2101.04653](https://arxiv.org/abs/2101.04653)
