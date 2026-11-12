from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

ANALYSIS_PATH = Path(
    "results/greedy_selection/"
    "in_ear_linear_aad_greedy_analysis.csv"
)

FIGURE_DIRECTORY = Path(
    "results/figures/lisef"
)

FIGURE_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------------------
# LOAD ANALYSIS DATA
# ---------------------------------------------------------------------

analysis = pd.read_csv(
    ANALYSIS_PATH
)


# ---------------------------------------------------------------------
# SELECT FIGURE 3 DATA
# ---------------------------------------------------------------------

paired_delta = analysis[
    analysis["analysis_type"] == "paired_delta"
].copy()

paired_delta_summary = analysis[
    analysis["analysis_type"] == "paired_delta_summary"
].copy()

electrode_counts = [
    2,
    4,
    6,
    8
]


# ---------------------------------------------------------------------
# CREATE FIGURE
# ---------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5.5)
)


# ---------------------------------------------------------------------
# COLORS
# ---------------------------------------------------------------------

participant_color = "tab:blue"
group_mean_color = "tab:red"


# ---------------------------------------------------------------------
# PLOT PARTICIPANT-SPECIFIC CHANGES
#
# Each line connects only measurements from the SAME participant.
# These are measured results at 2, 4, 6, and 8 electrodes.
# ---------------------------------------------------------------------

subject_numbers = sorted(
    paired_delta[
        "subject"
    ].dropna().unique()
)

for subject_index, subject_number in enumerate(
    subject_numbers
):

    subject_data = paired_delta[
        paired_delta["subject"] == subject_number
    ].sort_values(
        "electrode_count"
    )

    ax.plot(
        subject_data["electrode_count"],
        subject_data[
            "delta_from_12_percent_points"
        ],
        marker="o",
        markersize=5,
        linewidth=1.2,
        alpha=0.22,
        color=participant_color,
        label=(
            "Individual participants"
            if subject_index == 0
            else "_nolegend_"
        )
    )


# ---------------------------------------------------------------------
# PREPARE GROUP MEAN + 95% CI
# ---------------------------------------------------------------------

paired_delta_summary = (
    paired_delta_summary
    .sort_values(
        "electrode_count"
    )
)

mean_delta = paired_delta_summary[
    "mean_delta_from_12_percent_points"
].to_numpy()

ci_lower = paired_delta_summary[
    "ci_95_lower_percent"
].to_numpy()

ci_upper = paired_delta_summary[
    "ci_95_upper_percent"
].to_numpy()

lower_error = (
    mean_delta
    - ci_lower
)

upper_error = (
    ci_upper
    - mean_delta
)


# ---------------------------------------------------------------------
# PLOT GROUP MEANS + 95% CI
#
# IMPORTANT:
# No line connects the group means.
# Each brown point is a discrete measured montage size.
# ---------------------------------------------------------------------

ax.errorbar(
    paired_delta_summary[
        "electrode_count"
    ],
    mean_delta,
    yerr=[
        lower_error,
        upper_error
    ],
    fmt="o",
    linestyle="none",
    markersize=8,
    capsize=5,
    capthick=1.8,
    elinewidth=2,
    color=group_mean_color,
    label="Group mean ± 95% CI",
    zorder=5
)


# ---------------------------------------------------------------------
# LABEL EXACT GROUP-MEAN CHANGES
# ---------------------------------------------------------------------

for x_value, y_value in zip(
    paired_delta_summary[
        "electrode_count"
    ],
    mean_delta
):

    ax.annotate(
        f"{y_value:+.2f}",
        xy=(
            x_value,
            y_value
        ),
        xytext=(
            8,
            0
        ),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=9,
        color=group_mean_color,
        zorder=6
    )


# ---------------------------------------------------------------------
# 12-ELECTRODE REFERENCE
#
# y = 0 means reduced sensing produced exactly the same accuracy
# as that participant's 12-electrode result.
# ---------------------------------------------------------------------

ax.axhline(
    0,
    linestyle="--",
    linewidth=1.5,
    color="dimgray",
    label="No change from full in-ear (12-electrode) baseline",
    zorder=1
)


# ---------------------------------------------------------------------
# AXIS FORMATTING
# ---------------------------------------------------------------------

ax.set_xticks(
    electrode_counts
)

ax.set_xlabel(
    "Number of In-Ear Electrodes"
)

ax.set_ylabel(
    "Change in AAD Accuracy\n"
    "(percentage points)"
)

ax.set_title(
    "Performance Cost of Reducing In-Ear Electrodes"
)


# ---------------------------------------------------------------------
# LIGHT HORIZONTAL GRID
# ---------------------------------------------------------------------

ax.grid(
    axis="y",
    alpha=0.18
)


# ---------------------------------------------------------------------
# LEGEND
# ---------------------------------------------------------------------

ax.legend(
    loc="best",
    frameon=True
)


# ---------------------------------------------------------------------
# FINAL LAYOUT
# ---------------------------------------------------------------------

fig.tight_layout()


# ---------------------------------------------------------------------
# SAVE FIGURE
# ---------------------------------------------------------------------

output_path = (
    FIGURE_DIRECTORY
    / "03_accuracy_change_from_12_electrodes.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(
    "Figure saved to:",
    output_path
)


# ---------------------------------------------------------------------
# SHOW FIGURE
# ---------------------------------------------------------------------

plt.show()

# =====================================================================
# FIGURE 4
# Electrode selection preference relative to montage-size expectation
# =====================================================================

selection_frequency = analysis[
    analysis["analysis_type"] == "selection_frequency"
].copy()


# ---------------------------------------------------------------------
# ELECTRODE / MONTAGE ORDER
# ---------------------------------------------------------------------

electrode_order = [
    "ELA",
    "ELB",
    "ELC",
    "ELE",
    "ELI",
    "ELT",
    "ERA",
    "ERB",
    "ERC",
    "ERE",
    "ERI",
    "ERT"
]

electrode_counts = [
    2,
    4,
    6,
    8
]

total_available_electrodes = 12


# ---------------------------------------------------------------------
# BUILD RAW SELECTION-FREQUENCY MATRIX
#
# Each value is the percentage of participant-by-outer-fold selections
# in which that electrode appeared.
#
# There are:
# 15 participants × 6 outer folds = 90 selections
# for each montage size.
# ---------------------------------------------------------------------

frequency_matrix = (
    selection_frequency
    .pivot(
        index="electrode_count",
        columns="electrode",
        values="selection_frequency_percent"
    )
    .reindex(
        index=electrode_counts,
        columns=electrode_order
    )
)


# ---------------------------------------------------------------------
# CONVERT RAW FREQUENCY TO SELECTION ENRICHMENT
#
# Raw frequencies cannot be compared directly across montage sizes.
#
# If electrode selection were evenly distributed:
#
# 2 electrodes  ->  2/12 = 16.67%
# 4 electrodes  ->  4/12 = 33.33%
# 6 electrodes  ->  6/12 = 50.00%
# 8 electrodes  ->  8/12 = 66.67%
#
# Therefore:
#
# selection enrichment =
# observed selection frequency
# - expected frequency for that montage size
#
# Positive value:
# electrode was selected MORE often than expected.
#
# Negative value:
# electrode was selected LESS often than expected.
# ---------------------------------------------------------------------

frequency_enrichment = frequency_matrix.copy()

for electrode_count in electrode_counts:

    expected_frequency = (
        electrode_count
        / total_available_electrodes
        * 100
    )

    frequency_enrichment.loc[
        electrode_count
    ] = (
        frequency_matrix.loc[
            electrode_count
        ]
        - expected_frequency
    )


# ---------------------------------------------------------------------
# USE A SYMMETRIC COLOR SCALE AROUND ZERO
#
# This ensures that equal positive and negative deviations have
# equal visual strength.
# ---------------------------------------------------------------------

max_absolute_enrichment = abs(
    frequency_enrichment.to_numpy()
).max()


# ---------------------------------------------------------------------
# CREATE FIGURE
# ---------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)


# ---------------------------------------------------------------------
# CREATE HEATMAP
#
# Blue = selected less often than expected
# White = approximately expected
# Red = selected more often than expected
# ---------------------------------------------------------------------

image = ax.imshow(
    frequency_enrichment.to_numpy(),
    aspect="auto",
    cmap="RdBu_r",
    vmin=-max_absolute_enrichment,
    vmax=max_absolute_enrichment
)


# ---------------------------------------------------------------------
# COLORBAR
# ---------------------------------------------------------------------

colorbar = fig.colorbar(
    image,
    ax=ax
)

colorbar.set_label(
    "Difference from Size-Based Average Selection Rate\n"
    "(percentage points)"
)


# ---------------------------------------------------------------------
# AXIS TICKS
# ---------------------------------------------------------------------

ax.set_xticks(
    range(
        len(electrode_order)
    )
)

ax.set_xticklabels(
    electrode_order
)

ax.set_yticks(
    range(
        len(electrode_counts)
    )
)

ax.set_yticklabels(
    [
        f"{count} electrodes"
        for count in electrode_counts
    ]
)


# ---------------------------------------------------------------------
# AXIS LABELS / TITLE
# ---------------------------------------------------------------------

ax.set_xlabel(
    "In-Ear Electrode"
)

ax.set_ylabel(
    "Target Configuration Size"
)

ax.set_title(
    "Electrode Selection Preference Across Participants and Outer Folds"
)

fig.text(
    0.5,
    0.01,
    "0 = average selection rate expected from configuration size alone",
    ha="center",
    fontsize=9
)


# ---------------------------------------------------------------------
# ADD VALUES TO EACH CELL
#
# Values are percentage-point differences from the expected selection
# frequency for that montage size.
#
# Example:
# +12.7 = selected 12.7 percentage points more often than expected
# ---------------------------------------------------------------------

for row_index in range(
    len(electrode_counts)
):

    for column_index in range(
        len(electrode_order)
    ):

        value = frequency_enrichment.iloc[
            row_index,
            column_index
        ]

        # Use white text on strongly colored cells
        # and black text near the neutral center.
        if (
            abs(value)
            > 0.55 * max_absolute_enrichment
        ):
            text_color = "white"

        else:
            text_color = "black"

        ax.text(
            column_index,
            row_index,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=8,
            color=text_color
        )


# ---------------------------------------------------------------------
# FINAL LAYOUT
# ---------------------------------------------------------------------

fig.tight_layout(
    rect=[0, 0.04, 1, 1]
)


# ---------------------------------------------------------------------
# SAVE FIGURE
# ---------------------------------------------------------------------

output_path = (
    FIGURE_DIRECTORY
    / "04_electrode_selection_preference.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(
    "Figure saved to:",
    output_path
)


# ---------------------------------------------------------------------
# SHOW FIGURE
# ---------------------------------------------------------------------

plt.show()

# =====================================================================
# FIGURE 5
# Conceptual sensing-computation tradeoff / Pareto-efficient designs
# =====================================================================

from matplotlib.lines import Line2D


# ---------------------------------------------------------------------
# X-AXIS POSITIONS
# - Move measured linear more toward the center of its own left-side box
# - Keep the nonlinear decoder settings evenly spaced
# ---------------------------------------------------------------------

x_positions = {
    "linear": 0.95,
    "compact": 2.50,
    "standard": 3.50,
    "expanded": 4.50
}

compute_rank = {
    "linear": 0.0,
    "compact": 0.5,
    "standard": 1.0,
    "expanded": 2.0
}


# ---------------------------------------------------------------------
# ELECTRODE COUNTS
# ---------------------------------------------------------------------

electrode_counts = [2, 4, 6, 8, 12]


# ---------------------------------------------------------------------
# ACCURACY VALUES
#
# Linear = measured
# Nonlinear = hypothetical
#
# Same Pareto-efficient configurations as before:
#   2-electrode compact
#   4-electrode compact
#   6-electrode compact
#   6-electrode standard
#   6-electrode expanded
#
# Nonlinear relationships are now NOT linear:
# - some plateau
# - some diminish
# - some improve more strongly early than later
# ---------------------------------------------------------------------

accuracy_values = {
    2: {
        "linear": 55.00,
        "compact": 59.0,
        "standard": 58.6,
        "expanded": 58.1
    },

    4: {
        "linear": 57.00,
        "compact": 62.0,
        "standard": 61.9,
        "expanded": 61.0
    },

    6: {
        "linear": 57.78,
        "compact": 65.0,
        "standard": 68.0,
        "expanded": 71.0
    },

    8: {
        "linear": 56.78,
        "compact": 64.0,
        "standard": 67.0,
        "expanded": 70.0
    },

    12: {
        "linear": 61.33,
        "compact": 64.3,
        "standard": 67.0,
        "expanded": 70.0
    }
}


# ---------------------------------------------------------------------
# COLORS
# ---------------------------------------------------------------------

electrode_colors = {
    2: "tab:blue",
    4: "tab:orange",
    6: "tab:green",
    8: "tab:red",
    12: "tab:purple"
}


# ---------------------------------------------------------------------
# BUILD CONFIGURATION LIST
# ---------------------------------------------------------------------

system_points = []

for electrode_count in electrode_counts:
    for model_type in ["linear", "compact", "standard", "expanded"]:
        system_points.append(
            {
                "electrodes": electrode_count,
                "model": model_type,
                "x": x_positions[model_type],
                "compute": compute_rank[model_type],
                "accuracy": accuracy_values[electrode_count][model_type]
            }
        )


# ---------------------------------------------------------------------
# PARETO-EFFICIENCY TEST
#
# A nonlinear point is dominated if another nonlinear point has:
# - no more electrodes
# - no more compute
# - at least as much accuracy
# and is strictly better in at least one of those dimensions.
#
# Measured linear results are shown only as reference points and are
# NOT included in the Pareto test.
# ---------------------------------------------------------------------

def is_pareto_efficient(candidate, all_points):

    for other in all_points:

        if other is candidate:
            continue

        no_more_electrodes = (
            other["electrodes"] <= candidate["electrodes"]
        )

        no_more_compute = (
            other["compute"] <= candidate["compute"]
        )

        no_lower_accuracy = (
            other["accuracy"] >= candidate["accuracy"]
        )

        strictly_better_somewhere = (
            other["electrodes"] < candidate["electrodes"]
            or other["compute"] < candidate["compute"]
            or other["accuracy"] > candidate["accuracy"]
        )

        if (
            no_more_electrodes
            and no_more_compute
            and no_lower_accuracy
            and strictly_better_somewhere
        ):
            return False

    return True


nonlinear_points = [
    point
    for point in system_points
    if point["model"] != "linear"
]

for point in system_points:
    if point["model"] == "linear":
        point["pareto"] = None
    else:
        point["pareto"] = is_pareto_efficient(
            point,
            nonlinear_points
        )


# ---------------------------------------------------------------------
# CREATE FIGURE
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))


# ---------------------------------------------------------------------
# DIVIDER BETWEEN MEASURED LINEAR AND HYPOTHETICAL NONLINEAR SPACE
# ---------------------------------------------------------------------

ax.axvline(
    1.55,
    linestyle=":",
    linewidth=1.4,
    color="gray",
    alpha=0.8
)


# ---------------------------------------------------------------------
# CONNECT ONLY NONLINEAR SETTINGS
# (No line between measured linear and AADNet settings)
# ---------------------------------------------------------------------

for electrode_count in electrode_counts:

    nonlinear_x = [
        x_positions["compact"],
        x_positions["standard"],
        x_positions["expanded"]
    ]

    nonlinear_y = [
        accuracy_values[electrode_count]["compact"],
        accuracy_values[electrode_count]["standard"],
        accuracy_values[electrode_count]["expanded"]
    ]

    ax.plot(
        nonlinear_x,
        nonlinear_y,
        linestyle="--",
        linewidth=1.5,
        alpha=0.55,
        color=electrode_colors[electrode_count],
        zorder=1
    )


# ---------------------------------------------------------------------
# PLOT POINTS
# - Linear: filled circles with black outline
# - Hypothetical Pareto-efficient: filled squares with black outline
# - Hypothetical dominated: faded squares
# ---------------------------------------------------------------------

for point in system_points:

    color = electrode_colors[point["electrodes"]]

    if point["model"] == "linear":

        ax.scatter(
            point["x"],
            point["accuracy"],
            s=150,
            marker="o",
            color=color,
            edgecolors="black",
            linewidths=1.6,
            alpha=1.0,
            zorder=4
        )

    elif point["pareto"]:

        ax.scatter(
            point["x"],
            point["accuracy"],
            s=190,
            marker="s",
            color=color,
            edgecolors="black",
            linewidths=2.0,
            alpha=1.0,
            zorder=5
        )

    else:

        ax.scatter(
            point["x"],
            point["accuracy"],
            s=120,
            marker="s",
            color=color,
            edgecolors=color,
            linewidths=1.0,
            alpha=0.35,
            zorder=3
        )


# ---------------------------------------------------------------------
# ANNOTATIONS
# ---------------------------------------------------------------------

ax.annotate(
    "Pareto-efficient\ntradeoff",
    xy=(x_positions["standard"], accuracy_values[6]["standard"]),
    xytext=(2.95, 70.8),
    arrowprops=dict(
        arrowstyle="->",
        linewidth=1.2
    ),
    fontsize=11,
    ha="center"
)

ax.annotate(
    "Dominated:\nsame accuracy,\nsame complexity,\nmore electrodes",
    xy=(x_positions["standard"], accuracy_values[12]["standard"]),
    xytext=(4.05, 64.4),
    arrowprops=dict(
        arrowstyle="->",
        linewidth=1.2
    ),
    fontsize=11,
    ha="center"
)


# ---------------------------------------------------------------------
# NOMINAL CHANCE LINE
# ---------------------------------------------------------------------

ax.axhline(
    50,
    linestyle=":",
    linewidth=1.4,
    color="gray",
    alpha=0.7
)

ax.text(
    4.25,
    50.25,
    "Nominal chance (50%)",
    fontsize=10,
    ha="left",
    va="bottom",
    color="gray"
)


# ---------------------------------------------------------------------
# AXES / LABELS
# ---------------------------------------------------------------------

ax.set_xticks(
    [
        x_positions["linear"],
        x_positions["compact"],
        x_positions["standard"],
        x_positions["expanded"]
    ]
)

ax.set_xticklabels(
    [
        "Measured Linear",
        "Compact AADNet\n0.5× channels",
        "Standard AADNet\n1× channels",
        "Expanded AADNet\n2× channels"
    ],
    fontsize=12
)

ax.set_xlabel(
    "Decoder Complexity",
    fontsize=18,
    labelpad=10
)

ax.set_ylabel(
    "AAD Accuracy (%)",
    fontsize=18
)

ax.set_title(
    "Conceptual Sensing–Computation Tradeoff",
    fontsize=18,
    pad=10
)

ax.set_ylim(48, 75)
ax.set_xlim(0.75, 4.70)
ax.tick_params(axis="y", labelsize=12)


# ---------------------------------------------------------------------
# HYPOTHETICAL NOTE
# ---------------------------------------------------------------------

ax.text(
    0.50,
    0.975,
    "Nonlinear values are hypothetical — shown only to illustrate the proposed design space",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=12,
    fontstyle="italic"
)


# ---------------------------------------------------------------------
# GRID
# ---------------------------------------------------------------------

ax.grid(axis="y", alpha=0.18)


# ---------------------------------------------------------------------
# LEGEND
# ---------------------------------------------------------------------

legend_handles = []

for electrode_count in electrode_counts:
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=electrode_colors[electrode_count],
            markeredgecolor=electrode_colors[electrode_count],
            label=f"{electrode_count} electrodes",
            markersize=8
        )
    )

legend_handles.append(
    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.5,
        label="Measured linear baseline",
        markersize=9
    )
)

legend_handles.append(
    Line2D(
        [0],
        [0],
        marker="s",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=2,
        label="Hypothetical Pareto-efficient",
        markersize=10
    )
)

legend_handles.append(
    Line2D(
        [0],
        [0],
        marker="s",
        linestyle="none",
        markerfacecolor="gray",
        markeredgecolor="gray",
        alpha=0.35,
        label="Hypothetical dominated",
        markersize=9
    )
)

ax.legend(
    handles=legend_handles,
    loc="upper left",
    ncol=2,
    fontsize=10,
    frameon=True
)


# ---------------------------------------------------------------------
# FOOTNOTE
# ---------------------------------------------------------------------

fig.text(
    0.5,
    0.02,
    "Pareto-efficient = no other hypothetical nonlinear design is at least as accurate "
    "while using both no more computation and no more electrodes.",
    ha="center",
    fontsize=10
)


# ---------------------------------------------------------------------
# FINAL LAYOUT / SAVE / SHOW
# ---------------------------------------------------------------------

fig.tight_layout(rect=[0, 0.06, 1, 1])

output_path = (
    FIGURE_DIRECTORY
    / "05_conceptual_sensing_computation_pareto.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("Figure saved to:", output_path)

plt.show()