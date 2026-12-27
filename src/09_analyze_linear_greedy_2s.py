import numpy as np
import pandas as pd

from src.dataset_utils import (
    RESULTS_DIR,
    N_SUBJECTS,
    N_TRIALS,
    AROUND_EAR_NAMES
)

from src.experiment_utils import (
    LINEAR_SELECTION_COUNTS,
    LINEAR_EVALUATION_COUNTS,
    GREEDY_EVALUATION_WINDOWS_S,
    PRIMARY_WINDOW_S
)

results_dir = (
    RESULTS_DIR
    / "greedy_selection"
    / "selection_2s_v1"
)

fold_files = sorted(
    (results_dir / "folds").glob("subject_*_fold_*.csv")
)

assert len(fold_files) == N_SUBJECTS * N_TRIALS

outer_folds = pd.concat(
    [pd.read_csv(path) for path in fold_files],
    ignore_index=True
)

assert outer_folds["selection_window_s"].eq(2).all()

assert len(outer_folds) == (
    N_SUBJECTS
    * N_TRIALS
    * len(LINEAR_SELECTION_COUNTS)
    * len(GREEDY_EVALUATION_WINDOWS_S)
)

assert not outer_folds.duplicated([
    "subject",
    "outer_fold",
    "channel_count",
    "decision_window_s"
]).any()

subject_summary = (
    outer_folds
    .groupby(
        [
            "subject",
            "channel_count",
            "decision_window_s"
        ],
        as_index=False
    )
    .agg(
        correct_decisions=("correct_decisions", "sum"),
        total_decisions=("total_decisions", "sum"),
        undecided_decisions=("undecided_decisions", "sum")
    )
)

subject_summary["accuracy"] = (
    subject_summary["correct_decisions"]
    / subject_summary["total_decisions"]
)

subject_summary["montage"] = "greedy_around_ear"

baseline = pd.read_csv(
    RESULTS_DIR
    / "baseline"
    / "multiwindow"
    / "around_ear_linear_baseline_subjects.csv"
)

assert baseline["channel_count"].eq(19).all()

assert set(baseline["decision_window_s"]) == set(
    GREEDY_EVALUATION_WINDOWS_S
)

subject_summary = pd.concat(
    [subject_summary, baseline],
    ignore_index=True
)

subject_summary["accuracy_percent"] = (
    subject_summary["accuracy"] * 100
)

subject_summary.to_csv(
    results_dir / "linear_electrode_subject_summary.csv",
    index=False
)

primary_summary = subject_summary[
    subject_summary["decision_window_s"]
    == PRIMARY_WINDOW_S
].copy()

primary_outer_folds = outer_folds[
    outer_folds["decision_window_s"]
    == PRIMARY_WINDOW_S
].copy()

# Calculate paired accuracy differences from the 19-electrode baseline
paired_accuracy = primary_summary.pivot(
    index="subject",
    columns="channel_count",
    values="accuracy"
)

assert len(paired_accuracy) == N_SUBJECTS

assert set(paired_accuracy.columns) == set(
    LINEAR_EVALUATION_COUNTS
)

assert not paired_accuracy.isna().any().any()

paired_delta = (
    paired_accuracy.subtract(
        paired_accuracy[19],
        axis=0
    ) * 100
)

paired_delta.to_csv(
    results_dir / "linear_paired_accuracy_delta_2s.csv"
)

# Electrode-selection frequency analysis
frequency_rows = []

for n_channels in LINEAR_SELECTION_COUNTS:

    selected_folds = primary_outer_folds[
        primary_outer_folds["channel_count"] == n_channels
    ]

    n_outer_folds = len(selected_folds)

    assert n_outer_folds == N_SUBJECTS * N_TRIALS

    electrode_counts = {
        channel: 0
        for channel in AROUND_EAR_NAMES
    }

    for configuration in selected_folds["selected_channels"]:

        selected_channels = configuration.split(";")

        assert len(selected_channels) == n_channels
        assert len(set(selected_channels)) == n_channels

        for channel in selected_channels:

            electrode_counts[channel] += 1

    assert sum(electrode_counts.values()) == (
        n_outer_folds * n_channels
    )

    expected_random_frequency = n_channels / 19

    for channel in AROUND_EAR_NAMES:

        selection_count = electrode_counts[channel]

        selection_frequency = (
            selection_count / n_outer_folds
        )

        frequency_rows.append({
            "channel_count": n_channels,
            "electrode": channel,
            "selection_count": selection_count,
            "selection_frequency": selection_frequency,
            "expected_random_frequency": expected_random_frequency,
            "frequency_delta_pp": (
                selection_frequency
                - expected_random_frequency
            ) * 100
        })

frequency_df = pd.DataFrame(frequency_rows)

assert len(frequency_df) == (
    len(LINEAR_SELECTION_COUNTS)
    * len(AROUND_EAR_NAMES)
)

frequency_df.to_csv(
    results_dir / "linear_electrode_selection_frequency_2s.csv",
    index=False
)