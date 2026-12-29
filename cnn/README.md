# Part D | Around-ear CNN development

Copy part_d beside src and tests. Run commands from aad-ear-eeg in PowerShell.
No changes to your linear scripts, CSVs or config are needed if your current interfaces match.
Use your current environment if torch.optim.NAdam is present. Otherwise clone earaad
and install a compatible CPU build of PyTorch in the clone.

    python -m unittest part_d.test_model -v
    python -m part_d.pilot --mode check
    python -m part_d.pilot --mode smoke
    python -m part_d.pilot --mode smoke --channels 19 --budget high
    python -m part_d.pilot --mode tune --channels 4 --budget low

Defaults: subject 1, outer fold 1 (one-based). No test scores. Training uses CPU.
Smoke runs two epochs on the first inner split. Tune runs 5 validation trials x 2 rates.
For seed sensitivity repeat the same tune command with --seed 2027 and --seed 2028.
Compare mean_acc2 across seeds descriptively. Never pick the best seed.
For recovery repeat the original command with --resume "path printed after Output".
Completed fits are reused. The active interrupted fit restarts. Keep imported src
modules unchanged since the fingerprint only covers the pilot, model, settings,
PyTorch version and prepared development data. Never run two jobs in one folder.

## Integration and checks
pilot.py imports load_subject, RESULTS_DIR and AROUND_EAR_NAMES from src.dataset_utils,
CNN_BUDGETS, CNN_INPUT_SAMPLES, PRIMARY_WINDOW_S and RANDOM_SEED from src.experiment_utils.
prepare_trial in src.linear_aad must return X, envelopes, zero-based attended column,
lags. The call with 0..0 ms reuses CAR, Frobenius normalization and NaN handling.
src.evaluation_utils.evaluate_reconstruction must return accuracy as a fraction.
An identity check can fail if a speaker is constant or the envelopes tie. Inspect
that trial before changing the invalid-window policy. This check cannot validate
the original dataset's label convention. The four-channel input uses the 2 s row
of the matching greedy outer fold. Nineteen uses all channels.

## How to read these files
model.windows: [time,C] to [time,1,C,20], future EEG t through t+19, zero-padded
only at trial end. This adds up to 950 ms of lookahead before preprocessing delay.
model.build_model: temporal filter, spatial depthwise filter, then separable
temporal block. Both temporal kernels length 3 with symmetric one-sample padding.
model.fit: shuffled training windows, scalar targets, negative Pearson over each
batch plus explicit L2 on conv and output weights. Validation in eval mode.
pilot.score: full trial r for epoch selection and existing 2 s evaluator for AAD.
Per-epoch CSVs show one training probe trial and one validation trial.
fits.csv summarizes each fit at best validation r. tuning.csv ranks rates by
mean best r, ties favor smaller rate. refit_epochs is the median selected epoch
at that rate. A shrinking validation r alongside rising train_probe_r suggests
overfitting. Check multiple folds. Probe is only one training trial.

## Boundary with Part E
The montage is selected using the five development trials, including inner
validation data. These are conditional tuning diagnostics. Keep outer trials
untouched. If you redesign the protocol based on subject 1, flag subject 1 as
exploratory and report a sensitivity analysis excluding them.
Freeze protocol before full grid. In each outer fold and condition tune separately,
then call fit(list(dev.values()), budget, rate, seed, int(refit_epochs)) without
validation for a fresh model. Reconstruct the test trial once and evaluate all
windows with your existing evaluator. Keep 2 s primary. Use the same montage for
linear and all CNN widths. The automated outer sweep is outside this pilot.
