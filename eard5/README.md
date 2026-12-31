# D5 auditory representation comparison

Extract the eard5 directory into the aad-ear-eeg root beside earabc, eard, src and splits. Keep results/eard/ref01/ref01_d2.zip intact. Uses the existing D2 environment. No D3 or D4 files needed.

From the repository root in PowerShell run each step after the previous one succeeds.

    conda activate earaad
    python -m eard5 smoke
    python -m eard5 pilot
    python -m eard5 run

Pilot scores S3 trial 2 for all four sizes. Both commands load all development records for D2 data digest, speech and split checks. If the archive was moved, add --d2 "full path to ref01_d2.zip" to pilot and run. Output is results/eard5/feature01_run.zip and the matching folder. Repeat the same command after interruption to reuse completed folds. Use --run feature02 for a fresh output. Keep the folder in place until completion.

## Protocol

Participants 1–6, trials 2–6 only. Each fold uses four calibration recordings for fitting, and a fifth trial for evaluation. No trial 1 or other participants enter fitting or scoring. All arms use the same D2 selected CAR layout for that fold, 20 Hz, nine EEG lags from 0 to +400 ms relative to speech, trace-scaled ridge penalty 0.1 and D2 availability rules. Layouts were optimized for envelope ridge, so this tests adding features to that system. It does not measure the best achievable onset-specific layout.

- D5A reconstructs the attended envelope and checks six metrics against D2 at each duration.
- D5B reconstructs max(envelope[t] minus envelope[t-1], 0) for each recording. This is an onset proxy derived from supplied envelopes, with no raw audio requirement. It is computed before trimming. A zero-variance window contributes zero correlation for the affected stream.
- D5C reuses both predictions and averages their two Pearson correlation differences with fixed 50/50 weights. No additional parameters are tuned. Compared to A or B alone, C doubles the ridge coefficients and filtering operations. Costs exclude preprocessing, feature extraction, correlations and training.

Primary comparison is D5C minus D5A at 2 seconds. D5B helps interpret it. Secondary windows are 5, 10, 20, 30 and 60 seconds. Offline processing uses whole-trial scaling and up to 400 ms of EEG beyond the speech window. Strict scoring counts ties and unavailable decisions as incorrect. Shift controls use the same five circular speech offsets as D2.

## Results

Start with start_here_2s.csv and curves.png. delta_pp is the paired change relative to A. common_pp restricts it to windows passing D2 availability checks. half_pct assigns ties half credit. improved counts participants with positive change. Compare participants.csv before drawing conclusions. summary.csv includes every duration. folds.csv and ties.csv show detailed counts. windows_2s.csv gives signed margins for all 298 decisions per fold and size. Positive means correct, negative means incorrect and zero means a tie. These signed margins use ground truth for analysis only. Do not feed them into a live decoder. Use participants as the comparison unit, not individual windows. Keep these development results separate from final validation.
