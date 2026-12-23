from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS / CONSTANTS
# ---------------------------------------------------------------------

INPUT_PATH = Path(
    "results/greedy_selection/"
    "around_ear_linear_aad_greedy_nested_cv_results.csv"
)

OUTPUT_PATH = Path(
    "results/greedy_selection/"
    "around_ear_linear_aad_greedy_analysis.csv"
)

TARGET_ELECTRODE_COUNTS = [
    19,
    12,
    8,
    6,
    4,
    2
]

REDUCED_ELECTRODE_COUNTS = [
    12,
    8,
    6,
    4,
    2
]

AROUND_EAR_ELECTRODES = [
    "cEL1",
    "cEL2",
    "cEL3",
    "cEL4",
    "cEL5",
    "cEL6",
    "cEL7",
    "cEL8",
    "cEL9",
    "cER1",
    "cER2",
    "cER3",
    "cER4",
    "cER5",
    "cER6",
    "cER7",
    "cER8",
    "cER9",
    "cER10"
]

N_SUBJECTS = 15
N_OUTER_FOLDS = 6

N_BOOTSTRAP_SAMPLES = 10000
RANDOM_SEED = 2026
# ---------------------------------------------------------------------
# BOOTSTRAP 95% CI FOR A MEAN
# ---------------------------------------------------------------------

def bootstrap_mean_ci(values, rng):

    values = np.asarray(
        values,
        dtype=float
    )

    bootstrap_samples = rng.choice(
        values,
        size=(
            N_BOOTSTRAP_SAMPLES,
            len(values)
        ),
        replace=True
    )

    bootstrap_means = np.mean(
        bootstrap_samples,
        axis=1
    )

    lower_ci = np.percentile(
        bootstrap_means,
        2.5
    )

    upper_ci = np.percentile(
        bootstrap_means,
        97.5
    )

    return lower_ci, upper_ci


# ---------------------------------------------------------------------
# LOAD RESULTS
# ---------------------------------------------------------------------

results = pd.read_csv(
    INPUT_PATH
)

subject_summary = results[
    results["result_level"]
    == "subject_summary"
].copy()

outer_folds = results[
    results["result_level"]
    == "outer_fold"
].copy()


# ---------------------------------------------------------------------
# BASIC VALIDATION
# ---------------------------------------------------------------------

assert len(subject_summary) == (
    N_SUBJECTS
    * len(TARGET_ELECTRODE_COUNTS)
)

assert subject_summary[
    "subject"
].nunique() == N_SUBJECTS

assert set(
    subject_summary[
        "electrode_count"
    ].astype(int)
) == set(
    TARGET_ELECTRODE_COUNTS
)

assert len(outer_folds) == (
    N_SUBJECTS
    * N_OUTER_FOLDS
    * len(TARGET_ELECTRODE_COUNTS)
)


# ---------------------------------------------------------------------
# ANALYSIS OUTPUT
# ---------------------------------------------------------------------

analysis_rows = []

rng = np.random.default_rng(
    RANDOM_SEED
)


# =====================================================================
# 1. SUBJECT-LEVEL ACCURACY
#
# Used directly for Figure 2:
# individual participant trajectories / points
# =====================================================================

for _, row in subject_summary.iterrows():

    analysis_rows.append({
        "analysis_type":
            "subject_accuracy",

        "subject":
            int(row["subject"]),

        "electrode_count":
            int(row["electrode_count"]),

        "aad_accuracy_percent":
            float(
                row["aad_accuracy_percent"]
            )
    })


# =====================================================================
# 2. GROUP ACCURACY BY ELECTRODE COUNT
#
# Used for Figure 2:
# group mean + 95% participant-level bootstrap CI
# =====================================================================
print()
print("GROUP AAD ACCURACY")
print("=" * 60)

for n_channels in TARGET_ELECTRODE_COUNTS:

    accuracies = subject_summary.loc[
        subject_summary[
            "electrode_count"
        ] == n_channels,
        "aad_accuracy_percent"
    ].to_numpy(
        dtype=float
    )

    assert len(accuracies) == N_SUBJECTS

    group_mean = np.mean(
        accuracies
    )

    group_sd = np.std(
        accuracies,
        ddof=1
    )

    (
        ci_lower,
        ci_upper
    ) = bootstrap_mean_ci(
        accuracies,
        rng
    )

    analysis_rows.append({
        "analysis_type":
            "group_accuracy",

        "electrode_count":
            n_channels,

        "group_mean_accuracy_percent":
            group_mean,

        "group_sd_accuracy_percent":
            group_sd,

        "ci_95_lower_percent":
            ci_lower,

        "ci_95_upper_percent":
            ci_upper,

        "n_subjects":
            N_SUBJECTS
    })
    print(
        n_channels,
        "electrodes:",
        round(group_mean, 2),
        "%",
        "| 95% CI:",
        round(ci_lower, 2),
        "to",
        round(ci_upper, 2),
        "%"
    )

# =====================================================================
# 3. PAIRED PERFORMANCE CHANGE FROM 19 ELECTRODES
#
# Used for Figure 3:
#
# delta =
# reduced montage accuracy
# -
# same participant's 19-electrode accuracy
#
# Negative = performance loss
# Positive = reduced montage performed better
# =====================================================================

accuracy_by_subject = (
    subject_summary.pivot(
        index="subject",
        columns="electrode_count",
        values="aad_accuracy_percent"
    )
)

print()
print("PAIRED CHANGE FROM 19 ELECTRODES")
print("=" * 60)

for n_channels in REDUCED_ELECTRODE_COUNTS:

    deltas = []
    for subject_number in accuracy_by_subject.index:

        reduced_accuracy = (
            accuracy_by_subject.loc[
                subject_number,
                n_channels
            ]
        )

        full_accuracy = (
            accuracy_by_subject.loc[
                subject_number,
                19
            ]
        )

        delta = (
            reduced_accuracy
            - full_accuracy
        )

        deltas.append(
            delta
        )

        analysis_rows.append({
            "analysis_type":
                "paired_delta",

            "subject":
                int(subject_number),

            "electrode_count":
                n_channels,

            "delta_from_19_percent_points":
                delta
        })
    deltas = np.asarray(
        deltas,
        dtype=float
    )

    mean_delta = np.mean(
        deltas
    )

    (
        delta_ci_lower,
        delta_ci_upper
    ) = bootstrap_mean_ci(
        deltas,
        rng
    )

    analysis_rows.append({
        "analysis_type":
            "paired_delta_summary",

        "electrode_count":
            n_channels,

        "mean_delta_from_19_percent_points":
            mean_delta,

        "ci_95_lower_percent":
            delta_ci_lower,

        "ci_95_upper_percent":
            delta_ci_upper,

        "n_subjects":
            N_SUBJECTS
    })

    print(
        n_channels,
        "vs 19 electrodes:",
        round(mean_delta, 2),
        "percentage points",
        "| 95% CI:",
        round(delta_ci_lower, 2),
        "to",
        round(delta_ci_upper, 2)
    )

# =====================================================================
# 4. ELECTRODE SELECTION FREQUENCY
#
# Used for Figure 4.
#
# Each reduced montage size has:
# 15 subjects x 6 outer folds = 90 selected configurations.
#
# Frequency = percentage of those 90 configurations
# containing a given electrode.
# =====================================================================

print()
print("ELECTRODE SELECTION FREQUENCY")
print("=" * 60)

for n_channels in REDUCED_ELECTRODE_COUNTS:

    size_results = outer_folds[
        outer_folds[
            "electrode_count"
        ] == n_channels
    ].copy()

    expected_n_selections = (
        N_SUBJECTS
        * N_OUTER_FOLDS
    )

    assert (
        len(size_results)
        == expected_n_selections
    )

    selected_montages = (
        size_results[
            "selected_channels"
        ]
        .astype(str)
        .apply(
            lambda channels:
                channels.split(";")
        )
    )
    #Each stored montage should contain exactly
    #the requested number of electrodes
    assert all(
        len(montage) == n_channels
        for montage in selected_montages
    )

    for electrode in AROUND_EAR_ELECTRODES:

        selection_count = sum(
            electrode in montage
            for montage in selected_montages
        )

        selection_frequency = (
            selection_count
            / expected_n_selections
            * 100
        )

        analysis_rows.append({
            "analysis_type":
                "selection_frequency",

            "electrode_count":
                n_channels,

            "electrode":
                electrode,

            "selection_count":
                selection_count,

            "n_possible_outer_fold_selections":
                expected_n_selections,

            "selection_frequency_percent":
                selection_frequency
        })

# ---------------------------------------------------------------------
# SAVE ONE GRAPH-READY ANALYSIS CSV
# ---------------------------------------------------------------------

analysis = pd.DataFrame(
    analysis_rows
)

column_order = [
    "analysis_type",
    "subject",
    "electrode_count",
    "electrode",
    "aad_accuracy_percent",
    "group_mean_accuracy_percent",
    "group_sd_accuracy_percent",
    "ci_95_lower_percent",
    "ci_95_upper_percent",
    "delta_from_19_percent_points",
    "mean_delta_from_19_percent_points",
    "selection_count",
    "n_possible_outer_fold_selections",
    "selection_frequency_percent",
    "n_subjects"
]

analysis = analysis.reindex(
    columns=column_order
)

analysis.to_csv(
    OUTPUT_PATH,
    index=False
)


# ---------------------------------------------------------------------
# FINAL VALIDATION
# ---------------------------------------------------------------------
expected_rows = (
    #15 subjects x 6 montage sizes
    90

    #6 group means
    + 6

    #15 subjects x 5 reduced montage sizes
    + 75

    #5 group paired-delta summaries
    + 5

    #5 reduced montage sizes x 19 electrodes
    + 95
)

assert len(analysis) == expected_rows


print()
print("=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print(
    "Analysis rows:",
    len(analysis)
)

print(
    "Saved to:",
    OUTPUT_PATH
)
