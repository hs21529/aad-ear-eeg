# Ear-SAAD D1 and D2

Extract eard beside earabc and src at the root of aad-ear-eeg. Keep the installed earabc package unchanged. Uses the existing environment, dataset and split manifest. No changes to src, previous results, checkpoints or EEG files. Run one command at a time in PowerShell and stop on an error.

    conda activate earaad
    python -m eard smoke
    python -m eard audit --run ref01
    python -m eard d1 --run ref01
    python -m eard d2 --pilot --run pilot01
    python -m eard d2 --run ref01

Audit, D1 and D2 may share a run name. Give pilot a separate run name. An interrupted run can resume with the original command plus --resume. Code, input, manifest and settings must be unchanged. A new run name starts fresh. Completed cells are reused only within that exact phase. Pilot uses subject 3 trial 2 and does not check the six-participant speech matrix. Time the pilot to estimate the 30-fold D2 run. Three random paths per fold are the default. For a more precise random benchmark choose e.g. --random 10 before starting D2.

## Source and feasibility

* Ear-SAAD distribution and preprocessing script listing [Zenodo](https://zenodo.org/records/16536441).
* Geirnaert, Kappel and Kidmose, Scientific Reports (2025), [Methods and Fig. 7](https://doi.org/10.1038/s41598-025-25576-2). Two amplifiers, 19 around-ear contacts, shared Fp1 position and CPz ground. The publication used CAR by default and also examined same-ear, other-ear and external references. These experiments use subsets and our previous decoder protocol. The paper's full-montage performance is not a target value for these folds.
* The project loader calls the ear amplifier forehead channel Fp1-cr and the scalp amplifier channel Fp1. The presence of a name cannot establish physical units, the signal's processing history or whether a recording has been independently re-referenced. Confirm the label mapping and common scale with the release metadata before interpreting the diagnostic. The actual local .mat files are checked at runtime. The provided split manifest and the old results contain no waveforms.
* D1 reads the stored trials before the repository's CAR, never the CAR output for another reference. A common offset cancels under differencing if both traces share it. A previous independent reference, normalization, artifact reconstruction or omitted hardware signal cannot be undone. The audit reports the mean absolute samplewise mean divided by mean absolute signal on complete 19-channel samples. A near-zero value flags possible prior CAR, and a nonzero value does not establish the acquisition reference.
* Do not subtract scalp Fp1, C3, Cz or FC5 directly from ear traces. In principle an external scalp reference R requires (ear minus Fp1-cr) minus (R minus scalp Fp1) with synchronized, compatible scales and offsets. Trial-wise independent rescaling would change this operation. This cross-amplifier bridge is omitted. Neither CPz ground nor a new physical ear clip is available as an independent reference trace in the project's listed channels.

## D1 · Reference only

Fixed bilateral indices per ear are 7, then 2/7, then 2/4/7, then 2/4/7/9. The primary comparison uses ridge with two-second windows. All alternatives are paired to fixed selected-contact CAR at the same count, decoder, participant, trial and window length.

| Code | Computation | Interpretation |
|---|---|---|
| car | Subtract the finite selected-contact mean | Baseline, nominal rank C−1 |
| other | Subtract mean of selected contacts on opposite ear | 4/6/8 only. At 2 the result is scaled CAR. At higher counts this can reweight the inter-ear contrast under ridge |
| same | Subtract each ear's own finite mean | 4/6/8 only. Nominal rank C−2, removes inter-ear mean contrast |
| bipolar | Successive differences within each ear in selected index order | 6/8 only. With four contacts same-ear CAR already spans one paired difference per side. Indices need not be anatomical neighbors |
| stored | Use stored channels with no extra digital subtraction | Diagnostic only. Unknown upstream reference support. No claim that this is an acquisition-reference wearable |
| fp1cr | Each selected channel minus the ear-system forehead trace | Conditional diagnostic requiring one additional forehead contact. Excluded when unavailable in all recordings. No substitution or mixing amplifiers |

For two contacts the fixed pair uses one per side. Within-ear CAR there would be zero. D2 tests same-side pairs as well. For complete data the within-ear bipolar chain and same-ear CAR span the same contrast subspace. Results can differ through regularization and missingness. Input counts describe selected physical contacts, excluding ground/bias and unobserved acquisition support. The bipolar chain outputs C−2 decoder columns, so check the reported cost too.

Re-reference finite samples, zero missing outputs and normalize by the whole-trial Frobenius norm times sqrt(number of output entries). Same-ear samples require two available contacts on at least one side. Other-ear samples require both sides present. Bipolar uses available pairs. Forehead requires one ear contact plus a valid forehead sample. Stored requires one finite ear contact. Missing or flat forehead trials are treated as unavailable. All scheduled decisions stay in the strict denominator. Partial gaps retain available signals. Check half-credit, coverage, common-window deltas and flagged rows together. Common-window comparisons require both layouts to have usable signals, and omit a fold when no window is shared. Check common_folds versus rows.

## D2 · Placement only

D2 keeps CAR regardless of D1 results. This isolates placement and avoids choosing a reference on the evaluation trials. It does not test a jointly optimized reference by placement interaction.

* For each subject and each development validation trial, keep the four remaining trials. Neither the validation EEG nor its label is passed to the selector. Within those four trials, rotate one as inner validation and fit ridge on three. Recompute CAR, scaling, availability and lagged features for every candidate.
* Score all 171 unordered electrode pairs (90 across ears, 36 left only, 45 right only). Keep the highest total correct on 1,192 scheduled 2 s training-side decisions. Ties are broken by higher mean signed margin then index order. Add the best remaining contact one at a time through eight. This gives 258 candidate layouts per fold including odd sizes. Only pairs are exhaustive. Never use the search table's maximum as final accuracy.
* Refit the 2/4/6/8 selected layouts on four training trials and evaluate the fifth. Compare against the fixed layout and three seeded random nested paths drawn without replacement within each path. Random paths can coincide with fixed or chosen layouts. The random summary averages draws, no cherry-picking. Paths may be unilateral and electrode counts are total across ears. This estimates personalized selection with access to 19 channels during calibration. It does not establish a universal hardware layout.
* Use those same placements for ridge, canonical2 and logit3. Only ridge is optimized for sensor selection. The logit3 projection margins are cross-fitted conditional on the layout selected using all four training trials. The held-out evaluation trial remains unseen. CCA and logistic comparisons measure transfer of a ridge-selected layout. No decoder-specific search.
* As in EarABC, use subjects 1–6 trials 2–6, no trial 1 or participants 7–15 in analysis. Nonpilot runs check all 30 manifest splits and both envelope fingerprints. The earlier recurring speech/attention confound is still relevant. All results are exploratory. No cross-participant training.
* Direct Pearson correlations use 2/5/10/20/30/60 s windows, current through +400 ms EEG and CCA current through 200 ms past audio. This is offline and uses whole-trial normalization. Training masks use complete 2 s blocks with nonflat inputs. If fewer than three training trials have usable data, score ties for that cell. No participant is silently removed.

## Read the outputs

Each phase writes results/eard/RUN/PHASE and results/eard/RUN/RUN_PHASE.zip. Only the full D1 and D2 ZIPs are needed for analysis. They include audits and summaries, no raw EEG. If results/earabc/curve01/c/folds.csv or results/earabc/curve01/curve01_c.zip exists, fixed CAR strict accuracies must reproduce the prior run. Otherwise the numerical check falls back to the repository's preprocessing and synthetic tests. Inspect complete.json for curve01_matched.

* audit.csv lists missing samples, electrode labels and forehead availability. A full absence of cEL2 and cER2 on S1 T3 can eliminate all four-contact within-ear contrasts. Inspect flagged.csv.
* start_here_2s.csv shows strict ridge accuracy, improvement in percentage points over fixed CAR, paired common-window improvement, predictive log-loss gain in bits, shifted control scores and participants improved. Strict ties count as errors. Half-credit ties receive 0.5. Positive delta_bits means lower log loss than fixed CAR. It does not estimate neural mutual information.
* summary.csv and participants.csv contain all three decoders and window lengths. folds.csv records ties, score changes and the number of fixed and lost decisions. curves.png compares 2 s and 20 s ridge performance. Dashed D1 lines are diagnostics. Filter MAC counts omit referencing, feature normalization, correlation, memory, readout and calibration.
* layouts.csv records the contacts and training trials. D2 search.csv contains inner scores only. frequency.csv counts selection across folds, which share training data. These are not independent replicates.
* Compare D1 references to car and D2 selected to fixed and random. Check whether strict and half-credit changes agree, whether they persist on common windows and across participants, and whether shifts are near chance. Consider performance against the 8-contact fixed ridge baseline. Do not select a winner using every development contrast and call its performance a test result.
