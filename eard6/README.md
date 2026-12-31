# D6 | Decision history and simulated reversals

Extract eard6 beside eard5 and results in the aad-ear-eeg root. Use the same environment as D5 (Python, NumPy, pandas and Matplotlib). No raw EEG or model retraining is needed.

    conda activate earaad
    python -m eard6 smoke
    python -m eard6 check
    python -m eard6 run

Check and run read results/eard5/feature01_run.zip. To change the input append --d5 "path/to/feature01_run.zip". Output is results/eard6/history01.zip plus a folder. Append --run history02 for another run. Run repeats all checks. The supplied precomputed archive uses the same input and settings.

## Recorded attention

Read start_here.csv first. D5A means envelope ridge. D5C means equal-weight envelope and positive-derivative ridge margins. D5B is checked but omitted from the replay. The D5 signed margins are multiplied by the attended-column sign from speech.csv to recover candidate 1 minus candidate 0 scores. This inversion requires the original trial labels. Only recovered scores go into each filter. A live implementation would use candidate differences directly. All filters start neutral at each trial. Unavailable evidence is zero and time advances. History may support a decision during missing input. Zero output counts as incorrect.

The raw comparator is one 2 s window. For n = 3, 5, 10, 15 or 30 updates, span_s is 2n seconds.

- D6A uses the last n scores, equally weighted.
- D6B uses an exponential average with alpha = 2/(n+1). Older evidence persists beyond n. At span 60 the half-life is about 20.8 s.
- D6C uses the last n scores weighted by absolute score magnitude, a confidence proxy. This can amplify large errors.
- D6D uses a symmetric two-state Bayesian recursion with transition probability 1/(n+1) per step and assumed log likelihood ratio 0.25 times the score. This fixed gain is exploratory. The probabilities are uncalibrated. The transition matches the local decay of D6B, so similar results are expected.

accuracy_pct uses the same final 269 of 298 decisions per trial for all rows, including raw. This allows a 30-window moving average to fill. delta_raw_pp compares against those matched raw decisions. full_pct includes startup and reproduces D5 for raw. own_warm_pct drops n-1 initial decisions per setting. usable_pct restricts matched decisions to usable EEG. ties is mean matched ties per trial. flips_min counts direct changes between nonzero opposite decisions per minute. The rolling plot uses D6A and raw. See steady.csv, participants.csv and folds.csv for details. Recorded summaries weight each participant equally. Overlapping updates are dependent. All comparisons are exploratory for subjects 1–6. D5 uses offline preprocessing and EEG through +400 ms. Causal score filtering alone does not establish live performance.

## D6E simulation only

Replay five segments per trial with reversal boundaries at window indices 45, 95, 145, 195 and 245. Each starts neutral with 30 pre-event scores. Flip the sign of all subsequent 30 scores to simulate reversed evidence. Replay an unchanged copy as a paired control. This models a candidate reversal, not measured brain activity during a real attention switch. Adjacent segments overlap. The simulation cannot measure physiological latency.

Of 150 scheduled segments per configuration, eligible counts those with two consecutive correct pre-event decisions. Eligibility differs by method. Detection requires two consecutive opposite outputs and is timed at completion of the second window (minimum 4 s). hit30_pct and hit60_pct include misses in the eligible denominator. false30_pct and false60_pct are the same event on unchanged evidence. These measure at least one false reversal over the specified interval, not the fraction of incorrect windows. final_correct_pct measures the last post-reversal decision. median_detected_s excludes misses. Blank times mean ineligible or no detection within 60 s. Simulation summaries pool eligible segments. See simulated_events.csv and simulation.csv. Compare hits with false alarms and eligibility. No claims of significance or clinical reliability follow from these simulations.
