# Ear-SAAD results guide

Paths below are relative to this directory. Use the repository root for module commands. Keep original ZIP bytes and run names stable. Compare a full run once, excluding its pilots and overlapping earlier runs.

## Dataset and attribution

Simon Geirnaert, Simon Lind Kappel and Preben Kidmose (2025). [Ear-SAAD dataset](https://doi.org/10.5281/zenodo.16536441). Zenodo. Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). See also the [associated study](https://doi.org/10.1038/s41598-025-25576-2).

This project derived the two development split manifests and the A through D6 results from the published preprocessed data. We grouped repeated speech, assigned calibration and validation roles, evaluated electrode layouts and decoders, and summarized prediction scores and simulated attention reversals. The archives include numeric participant and trial codes, quality summaries and model outputs. They contain no EEG or speech recordings. These analyses and simulations are the work of this project. No endorsement by the dataset creators is implied. The repository's MIT software license does not replace the dataset license.

## Canonical development runs

| Phase | Run and archive | Purpose |
|---|---|---|
| A | `earabc/dev01/a/`, `dev01_a.zip` | Speech groups, controls, assignments and missing channels |
| B and C | `earabc/curve01/{b,c}/`, `curve01_b.zip`, `curve01_c.zip` | Four contact counts, ridge, CCA and readouts. D checks fixed CAR against C folds or the C ZIP. |
| D1 | `eard/ref01/d1/`, `ref01_d1.zip` | Reference comparison. Keep audit and flagged rows. |
| D2 | `eard/ref01/d2/`, `ref01_d2.zip` | D3 through D5 read this exact ZIP. Filter layouts.csv to selected CAR by subject, validation trial and count. The 120 placements optimize 2 s ridge. |
| D3 and D4 | `eard34/lag01_run/`, `lag01_run.zip` | Lag, penalty and joint choices |
| D5 | `eard5/feature01_run/`, `feature01_run.zip` | Envelope, onset and combined margins. D6 checks this ZIP. Signed windows include correctness labels. Recover candidate order before filtering. |
| D6 | `eard6/history01/`, `history01.zip` | Start with start_here.csv and steady.csv. Simulation uses synthetic reversals. The archive records NumPy 2.3.5 and pandas 2.2.3. Local checks passed with 2.0.2 and 2.3.3. |

Preserve configuration, completion metadata where present, layouts, fold and participant tables, summaries, diagnostics and exact reference archives. The development manifest is `../splits/dev_speech_splits.csv`. Participants 1-6, trials 2-6 contribute 30 folds. All 12 repeated speech groups have fixed attention status. Interpret audio-only results and small gains cautiously.

## Historical work and pilots

- `earabc/dev01/{b,c}/` overlaps the full curve. Keep `eard/pilot01/`, `eard34/lag01_pilot/` and `eard5/feature01_pilot/` separate.
- `earscale/20261230_141001_922298/` is the full earlier population comparison. The 131303 and 131316 runs are a check and pilot respectively.
- `baseline/`, `validation/`, `greedy_selection/` and `random_selection/` preserve historical controls. Earlier greedy results cover all 15 participants and trials 1-6. Plot scripts use these paths and cnn/pilot.py reads greedy_selection/selection_2s_v1/folds/.
- Preserve `CNN/`, `cca_pilot/`, `dual_stream/` and `sparse_audit/`. The three sparse audit ZIPs and `CNN/cnn/cnn_19_electrode_tune.zip` contain unique files.

## Generated files

EarABC B caches in `earabc/*/b/cache/` are hash-checked inputs to C. Keep them locally or rebuild B before replay. Report ZIPs may omit caches and fold checkpoints. Keep cell, grid, win and fold CSVs for resume. Use fresh run names for changed settings. E and F have no results yet.
