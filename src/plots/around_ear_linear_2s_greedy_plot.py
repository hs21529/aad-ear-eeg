import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.dataset_utils import (
    RESULTS_DIR,
    FIGURES_DIR,
    AROUND_EAR_NAMES,
    N_SUBJECTS
)

from src.experiment_utils import (
    LINEAR_SELECTION_COUNTS,
    LINEAR_EVALUATION_COUNTS,
    TARGET_ELECTRODE_COUNTS,
    REDUCED_ELECTRODE_COUNTS,
    PRIMARY_WINDOW_S,
    RANDOM_SEED
)

# PATHS AND SETTINGS

INPUT_DIR = (
    RESULTS_DIR
    / "greedy_selection"
    / "selection_2s_v1"
)

OUTPUT_DIR = (
    FIGURES_DIR
    / "linear_greedy_2s"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ELECTRODE_COUNTS = LINEAR_EVALUATION_COUNTS
REDUCED_COUNTS = LINEAR_SELECTION_COUNTS

AROUND_EAR_ELECTRODES = AROUND_EAR_NAMES

N_BOOTSTRAP_SAMPLES = 10000

SHOW_PLOTS = False

# Load multi-window participant-level accuracy
df = pd.read_csv(
    INPUT_DIR / "linear_electrode_subject_summary.csv"
)

# Load paired accuracy differences at 2 seconds
paired_df = pd.read_csv(
    INPUT_DIR / "linear_paired_accuracy_delta_2s.csv",
    index_col="subject"
)

# Load electrode-selection frequencies
frequency_df = pd.read_csv(
    INPUT_DIR / "linear_electrode_selection_frequency_2s.csv"
)

# Create the primary 2-second analysis subset
primary_df = df[
    df["decision_window_s"] == PRIMARY_WINDOW_S
].copy()

assert primary_df["subject"].nunique() == N_SUBJECTS

assert set(primary_df["channel_count"]) == set(
    ELECTRODE_COUNTS
)

assert len(primary_df) == (
    N_SUBJECTS * len(ELECTRODE_COUNTS)
)

assert not primary_df.duplicated([
    "subject", "channel_count"
]).any()

def bootstrap_mean_ci(values, rng):

    values = np.asarray(
        values,
        dtype=float
    )

    assert len(values) == N_SUBJECTS
    assert np.isfinite(values).all()

    bootstrap_samples = rng.choice(
        values,
        size=(N_BOOTSTRAP_SAMPLES, len(values)),
        replace=True
    )

    bootstrap_means = np.mean(
        bootstrap_samples,
        axis=1
    )

    lower_ci, upper_ci = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return lower_ci, upper_ci

def summarize_accuracy_by_count(data, value_column):

    rng = np.random.default_rng(RANDOM_SEED)

    summary_rows = []

    for channel_count, rows in data.groupby("channel_count"):

        assert rows["subject"].nunique() == N_SUBJECTS

        values = rows[value_column].to_numpy(
            dtype=float
        )

        lower_ci, upper_ci = bootstrap_mean_ci(
            values,
            rng
        )

        summary_rows.append({
            "channel_count": channel_count,
            "mean": np.mean(values),
            "ci_lower": lower_ci,
            "ci_upper": upper_ci
        })

    return pd.DataFrame(summary_rows).sort_values(
        "channel_count"
    )

# ============================================================
# FIGURE 1: AAD ACCURACY ACROSS ELECTRODE COUNTS
# ============================================================

subjects = primary_df.copy()

subjects = subjects.sort_values([
    "subject",
    "channel_count"
])

group = summarize_accuracy_by_count(
    subjects,
    value_column="accuracy_percent"
)

fig, ax = plt.subplots(
    figsize=(8, 5.6),
    constrained_layout=True
)

# Individual participant trajectories
for subject, rows in subjects.groupby("subject"):

    rows = rows.sort_values("channel_count")

    ax.plot(
        rows["channel_count"],
        rows["accuracy_percent"],
        color="steelblue",
        alpha=0.45,
        linewidth=1.2,
        marker="o",
        markersize=4,
        label=(
            "Individual participants"
            if subject == subjects["subject"].iloc[0]
            else None
        ),
        zorder=3
    )

# Group mean and 95% confidence intervals
ax.errorbar(
    group["channel_count"],
    group["mean"],
    yerr=[
        group["mean"] - group["ci_lower"],
        group["ci_upper"] - group["mean"]
    ],
    fmt="o",
    color="brown",
    markersize=7,
    capsize=5,
    capthick=1.5,
    linestyle="none",
    label="Group mean (95% CI)",
    zorder=5
)

# Annotate group means
for i, (_, row) in enumerate(group.iterrows()):

    ax.annotate(
        f'{row["mean"]:.2f}%',
        (
            row["channel_count"],
            row["mean"]
        ),
        textcoords="offset points",
        xytext=(0, 12 if i % 2 == 0 else -20),
        ha="center",
        fontsize=8,
        color="brown"
    )

# Nominal chance level
ax.axhline(
    50,
    linestyle="--",
    linewidth=1.4,
    color="0.35",
    label="Nominal chance level (50%)"
)

ax.set_xlabel("Number of electrodes")
ax.set_ylabel("AAD accuracy (%)")

ax.set_title(
    "Linear AAD accuracy across around-ear electrode counts\n"
    "2-second decision windows",
    fontsize=15
)

ax.set_xticks(ELECTRODE_COUNTS)

# Accommodate all individual accuracy values
y_min = min(
    subjects["accuracy_percent"].min(),
    group["ci_lower"].min(),
    50
)

y_max = max(
    subjects["accuracy_percent"].max(),
    group["ci_upper"].max(),
    50
)

padding = max((y_max - y_min) * 0.15, 3)

ax.set_ylim(
    max(0, y_min - padding),
    min(100, y_max + padding)
)

ax.grid(axis="y", alpha=0.25)

ax.legend(
    frameon=False,
    loc="best",
    fontsize=9
)

output_path = (
    OUTPUT_DIR
    / "around_ear_linear_accuracy_2s.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 1: {output_path}")

if SHOW_PLOTS:
    plt.show()

plt.close(fig)


# ============================================================
# FIGURE 2: PAIRED PERFORMANCE CHANGE FROM 19 ELECTRODES
# ============================================================

# Convert electrode-count column names from strings to integers
paired_df.columns = paired_df.columns.astype(int)

# Reshape paired differences into long format
paired = (
    paired_df[list(REDUCED_COUNTS)]
    .reset_index()
    .melt(
        id_vars="subject",
        var_name="channel_count",
        value_name="delta_from_19_percent_points"
    )
)

paired["channel_count"] = paired[
    "channel_count"
].astype(int)

paired = paired.sort_values([
    "subject",
    "channel_count"
])

paired_summary = summarize_accuracy_by_count(
    paired,
    value_column="delta_from_19_percent_points"
)

fig, ax = plt.subplots(
    figsize=(8, 5.6),
    constrained_layout=True
)

# Individual participant paired differences
for subject, rows in paired.groupby("subject"):

    rows = rows.sort_values("channel_count")

    ax.plot(
        rows["channel_count"],
        rows["delta_from_19_percent_points"],
        color="steelblue",
        alpha=0.45,
        linewidth=1.2,
        marker="o",
        markersize=4,
        label=(
            "Individual participants"
            if subject == paired["subject"].iloc[0]
            else None
        ),
        zorder=3
    )

# Group mean paired difference and 95% CI
ax.errorbar(
    paired_summary["channel_count"],
    paired_summary["mean"],
    yerr=[
        paired_summary["mean"]
        - paired_summary["ci_lower"],

        paired_summary["ci_upper"]
        - paired_summary["mean"]
    ],
    fmt="o",
    color="brown",
    markersize=8,
    capsize=5,
    capthick=1.5,
    linestyle="none",
    label="Group mean (95% CI)",
    zorder=5
)

# Annotate group means
for i, (_, row) in enumerate(paired_summary.iterrows()):

    ax.annotate(
        f'{row["mean"]:+.2f}',
        (
            row["channel_count"],
            row["mean"]
        ),
        textcoords="offset points",
        xytext=(0, 12 if i % 2 == 0 else -20),
        ha="center",
        fontsize=8,
        color="brown"
    )

# Zero represents no change from the 19-electrode baseline
ax.axhline(
    0,
    linestyle="--",
    linewidth=1.4,
    color="0.35",
    label="No change from 19-electrode baseline"
)

ax.set_xlabel("Number of electrodes")
ax.set_ylabel(
    "AAD accuracy change from 19 electrodes (percentage points)"
)

ax.set_title(
    "Performance change relative to 19 electrodes\n"
    "2-second decision windows",
    fontsize=15
)

ax.set_xticks(REDUCED_COUNTS)

# Automatically accommodate the observed participant differences
all_deltas = paired[
    "delta_from_19_percent_points"
].dropna()

y_min = min(
    all_deltas.min(),
    paired_summary["ci_lower"].min(),
    0
)

y_max = max(
    all_deltas.max(),
    paired_summary["ci_upper"].max(),
    0
)

padding = max((y_max - y_min) * 0.12, 2)

ax.set_ylim(
    y_min - padding,
    y_max + padding
)

ax.grid(axis="y", alpha=0.25)

ax.legend(
    frameon=False,
    loc="best",
    fontsize=9
)

output_path = (
    OUTPUT_DIR
    / "around_ear_linear_paired_performance_2s.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 2: {output_path}")

if SHOW_PLOTS:
    plt.show()

plt.close(fig)


# ============================================================
# FIGURE 3: ELECTRODE SELECTION FREQUENCY HEATMAP
# ============================================================

selection = frequency_df.copy()

# Arrange rows and columns consistently
heatmap_data = selection.pivot(
    index="channel_count",
    columns="electrode",
    values="frequency_delta_pp"
)

heatmap_data = heatmap_data.reindex(
    index=REDUCED_COUNTS[::-1],
    columns=AROUND_EAR_ELECTRODES
)

assert not heatmap_data.isna().any().any()

values = heatmap_data.to_numpy()

color_limit = max(
    np.nanmax(np.abs(values)),
    1.0
)

fig, ax = plt.subplots(
    figsize=(13, 5.8),
    constrained_layout=True
)

image = ax.imshow(
    values,
    aspect="auto",
    cmap="coolwarm",
    vmin=-color_limit,
    vmax=color_limit
)

# Axis labels
ax.set_xticks(
    np.arange(len(AROUND_EAR_ELECTRODES))
)

ax.set_xticklabels(
    AROUND_EAR_ELECTRODES,
    rotation=45,
    ha="right"
)

ax.set_yticks(
    np.arange(len(heatmap_data.index))
)

ax.set_yticklabels(
    [f"{n} electrodes" for n in heatmap_data.index]
)

ax.set_xlabel("Around-ear electrode")
ax.set_ylabel("Selected montage size")

ax.set_title(
    "Around-ear electrode selection frequency\n"
    "Deviation from uniform random placement — 2-second selection",
    fontsize=15
)

# Annotate each cell with its deviation from expected frequency
for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        value = values[i, j]

        text_color = (
            "white"
            if abs(value) > color_limit * 0.65
            else "black"
        )

        ax.text(
            j,
            i,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=7,
            color=text_color
        )

n_left_electrodes = sum(
    name.startswith("cEL")
    for name in AROUND_EAR_ELECTRODES
)

ax.axvline(
    n_left_electrodes - 0.5,
    color="black",
    linewidth=1.5
)

# Colorbar
colorbar = fig.colorbar(
    image,
    ax=ax,
    pad=0.02
)

colorbar.set_label(
    "Selection frequency deviation (percentage points)"
)

output_path = (
    OUTPUT_DIR
    / "around_ear_linear_electrode_frequency_2s.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
) 

print(f"Saved Figure 3: {output_path}")

if SHOW_PLOTS:
    plt.show()

plt.close(fig)

# ============================================================
# FIGURE 4: ACCURACY ACROSS DECISION-WINDOW DURATIONS
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5.6),
    constrained_layout=True
)

for n_channels in TARGET_ELECTRODE_COUNTS:

    montage_data = df[
        df["channel_count"] == n_channels
    ]

    window_summary = (
        montage_data
        .groupby("decision_window_s")["accuracy_percent"]
        .mean()
        .sort_index()
    )

    ax.plot(
        window_summary.index,
        window_summary.values,
        marker="o",
        linewidth=2,
        markersize=5,
        label=f"{n_channels} electrodes"
    )

ax.axhline(
    50,
    linestyle="--",
    linewidth=1.4,
    color="0.35",
    label="Nominal chance level"
)

ax.axvline(
    PRIMARY_WINDOW_S,
    linestyle=":",
    linewidth=1.5,
    color="gray",
    label="Primary decision window"
)

ax.set_xscale("log")

decision_windows = sorted(
    df["decision_window_s"].unique()
)

ax.set_xticks(decision_windows)

ax.set_xticklabels([
    str(window)
    for window in decision_windows
])

ax.set_xlabel("Decision window (seconds)")

ax.set_ylabel("Mean participant AAD accuracy (%)")

ax.set_title(
    "Linear AAD accuracy across decision-window durations\n"
    "Reduced montages selected at 2 seconds",
    fontsize=15
)

ax.grid(axis="y", alpha=0.25)

ax.legend(
    frameon=False,
    fontsize=9,
    loc="best"
)

output_path = (
    OUTPUT_DIR
    / "around_ear_linear_accuracy_vs_window.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 4: {output_path}")

if SHOW_PLOTS:
    plt.show()

plt.close(fig)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 60)
print("ALL FOUR LINEAR GREEDY FIGURES GENERATED")
print("=" * 60)

print(f"Output folder: {OUTPUT_DIR}")