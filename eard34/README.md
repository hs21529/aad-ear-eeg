# D3 and D4 paired ridge experiments

Extract eard34 beside eard, earabc, src and splits in aad-ear-eeg. Keep the original D2 archive in results/eard/ref01/ref01_d2.zip. No changes to those packages are needed. Uses their existing dependencies. From PowerShell in the repo root run each command after the preceding step succeeds.

    conda activate earaad
    python -m eard34 smoke
    python -m eard34 pilot
    python -m eard34 run

Pilot scores S3 T2 only but loads development data for integrity checks. The full run includes this fold once. Supply --d2 'path/to/ref01_d2.zip' if moved. The full report is results/eard34/lag01_run.zip. Rerunning resumes complete fold checkpoints automatically. Use --run lag02 for a new experiment. Do not move or edit the output folder during execution.

## Design

For each participant 1–6 and validation trial 2–6, hold the saved D2 CAR layout fixed for each of 2, 4, 6 and 8 contacts. Leave each of the other four trials out in turn, fit on three, and maximize the number of strictly correct 2 s decisions across the four calibration trials. The layout was previously selected using all four of these trials. Inner scores are conditional tuning diagnostics and are optimistic. No validation trial is used for its own layout or parameter selection. Refit on four, then evaluate on the fifth. Trial 1 is excluded from fitting and evaluation. These are development results.

- D2 uses 0–400 ms, alpha 0.1 and must reproduce archived ridge metrics.
- D3 varies lag only. Inclusive ranges in ms are 0–200, 0–300, 0–400, 50–300, 100–400 and 0–600 at 20 Hz.
- D4 varies alpha only across 0.001, 0.01, 0.1, 1 and 10. The diagonal penalty is alpha times the mean diagonal of the centered training Gram matrix.
- Joint searches all 30 pairs. Ties prefer D2, then fewer coefficients, alpha closest to 0.1 on log scale, then tuple order.

EEG at t plus each lag predicts speech at t. A 2 s decision can use up to 600 ms additional EEG. Full-trial normalization makes this offline analysis. Secondary durations use the same 2 s tuned settings. No windows cross trial boundaries. Missing-sample masks follow each lag range. Zero margins including unavailable windows count as errors. Partial windows can be retained as in D2.

## Reading the results

Start with start_here_2s.csv and curves.png. The participant mean strict_pct weights each participant equally. delta_pp compares to D2 at the same contact count. common_pp restricts to windows usable for both arms, averaged by fold then participant. shifted_pct averages five speech shifts. improved counts participants with positive change. Check participants.csv, folds.csv and ties.csv for heterogeneity or coverage effects. choices.csv counts settings chosen. inner_grid.csv is for diagnostics only. summary.csv includes all durations. filter_macs_s counts ridge filter operations only, excluding preprocessing and training. Compare paired participants, never count overlapping training folds or windows as independent people. Development gains need independent confirmation.
