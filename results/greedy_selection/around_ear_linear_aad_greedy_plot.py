
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results" / "greedy_selection" / "around_ear_linear_aad_greedy_analysis.csv"

OUTPUT_DIR = ROOT / "results" / "greedy_selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ELECTRODE_COUNTS = [2, 4, 6, 8, 12, 19]
REDUCED_COUNTS = [2, 4, 6, 8, 12]

AROUND_EAR_ELECTRODES = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5",
    "cEL6", "cEL7", "cEL8", "cEL9",
    "cER1", "cER2", "cER3", "cER4", "cER5",
    "cER6", "cER7", "cER8", "cER9", "cER10"
]

# Load analysis results
df = pd.read_csv(DATA_PATH)


# ============================================================
# FIGURE 1: AAD ACCURACY ACROSS ELECTRODE COUNTS
# ============================================================

subjects = df.loc[
    df["analysis_type"] == "subject_accuracy"
].copy()

group = df.loc[
    df["analysis_type"] == "group_accuracy"
].copy()

subjects["subject"] = pd.to_numeric(subjects["subject"])
subjects["electrode_count"] = pd.to_numeric(
    subjects["electrode_count"]
)

group["electrode_count"] = pd.to_numeric(
    group["electrode_count"]
)

subjects = subjects.sort_values(
    ["subject", "electrode_count"]
)

group = group.sort_values("electrode_count")

fig, ax = plt.subplots(
    figsize=(8, 5.6),
    constrained_layout=True
)

# Individual participant trajectories
for subject, rows in subjects.groupby("subject"):

    rows = rows.sort_values("electrode_count")

    ax.plot(
        rows["electrode_count"],
        rows["aad_accuracy_percent"],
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
    group["electrode_count"],
    group["group_mean_accuracy_percent"],
    yerr=[
        group["group_mean_accuracy_percent"]
        - group["ci_95_lower_percent"],

        group["ci_95_upper_percent"]
        - group["group_mean_accuracy_percent"]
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
for _, row in group.iterrows():

    ax.annotate(
        f'{row["group_mean_accuracy_percent"]:.2f}%',
        (
            row["electrode_count"],
            row["group_mean_accuracy_percent"]
        ),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9,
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
    "AAD accuracy across around-ear electrode counts",
    fontsize=18
)

ax.set_xticks(ELECTRODE_COUNTS)

# Accommodate all individual accuracy values
ax.set_ylim(35, 95)

ax.grid(axis="y", alpha=0.25)

ax.legend(
    frameon=False,
    loc="best",
    fontsize=9
)

output_path = OUTPUT_DIR / "figure2_around_ear_aad_accuracy.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 1: {output_path}")

plt.show()
plt.close(fig)


# ============================================================
# FIGURE 2: PAIRED PERFORMANCE CHANGE FROM 19 ELECTRODES
# ============================================================

paired = df.loc[
    df["analysis_type"] == "paired_delta"
].copy()

paired_summary = df.loc[
    df["analysis_type"] == "paired_delta_summary"
].copy()

paired["subject"] = pd.to_numeric(paired["subject"])
paired["electrode_count"] = pd.to_numeric(
    paired["electrode_count"]
)

paired_summary["electrode_count"] = pd.to_numeric(
    paired_summary["electrode_count"]
)

paired = paired.sort_values(
    ["subject", "electrode_count"]
)

paired_summary = paired_summary.sort_values(
    "electrode_count"
)

fig, ax = plt.subplots(
    figsize=(8, 5.6),
    constrained_layout=True
)

# Individual participant paired differences
for subject, rows in paired.groupby("subject"):

    rows = rows.sort_values("electrode_count")

    ax.plot(
        rows["electrode_count"],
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
    paired_summary["electrode_count"],
    paired_summary["mean_delta_from_19_percent_points"],
    yerr=[
        paired_summary["mean_delta_from_19_percent_points"]
        - paired_summary["ci_95_lower_percent"],

        paired_summary["ci_95_upper_percent"]
        - paired_summary["mean_delta_from_19_percent_points"]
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
for _, row in paired_summary.iterrows():

    ax.annotate(
        f'{row["mean_delta_from_19_percent_points"]:+.2f}',
        (
            row["electrode_count"],
            row["mean_delta_from_19_percent_points"]
        ),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9,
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
    "Performance change relative to 19 electrodes",
    fontsize=18
)

ax.set_xticks(REDUCED_COUNTS)

# Automatically accommodate the observed participant differences
all_deltas = paired["delta_from_19_percent_points"].dropna()

y_min = min(all_deltas.min(), paired_summary["ci_95_lower_percent"].min())
y_max = max(all_deltas.max(), paired_summary["ci_95_upper_percent"].max())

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

output_path = OUTPUT_DIR / "figure3_around_ear_paired_performance.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 2: {output_path}")

plt.show()
plt.close(fig)


# ============================================================
# FIGURE 3: ELECTRODE SELECTION FREQUENCY HEATMAP
# ============================================================

selection = df.loc[
    df["analysis_type"] == "selection_frequency"
].copy()

selection["electrode_count"] = pd.to_numeric(
    selection["electrode_count"]
)

# Convert observed selection frequency into deviation
# from the expected frequency under uniform random selection.
selection["expected_frequency_percent"] = (
    selection["electrode_count"] / 19 * 100
)

selection["frequency_deviation_percent"] = (
    selection["selection_frequency_percent"]
    - selection["expected_frequency_percent"]
)

# Arrange rows and columns consistently
heatmap_data = selection.pivot(
    index="electrode_count",
    columns="electrode",
    values="frequency_deviation_percent"
)

heatmap_data = heatmap_data.reindex(
    index=[12, 8, 6, 4, 2],
    columns=AROUND_EAR_ELECTRODES
)

values = heatmap_data.to_numpy()

# Symmetric color scale centered at zero
color_limit = np.nanmax(np.abs(values))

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
    "Around-ear electrode selection frequency",
    fontsize=18
)

# Annotate each cell with its deviation from expected frequency
for i in range(values.shape[0]):
    for j in range(values.shape[1]):

        value = values[i, j]

        ax.text(
            j,
            i,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=7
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

output_path = OUTPUT_DIR / "figure4_around_ear_electrode_selection_heatmap.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Saved Figure 3: {output_path}")

plt.show()
plt.close(fig)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 60)
print("ALL THREE AROUND-EAR FIGURES GENERATED")
print("=" * 60)

print(f"Output folder: {OUTPUT_DIR}")
