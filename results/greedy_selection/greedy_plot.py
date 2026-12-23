from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results" / "greedy_selection" / "in_ear_linear_aad_greedy_analysis.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "figure2_main_sensing_performance.png"

df = pd.read_csv(DATA_PATH)

subjects = df.loc[df["analysis_type"] == "subject_accuracy"].copy()
group = df.loc[df["analysis_type"] == "group_accuracy"].copy()

# Sort consistently so each participant's line connects 2, 4, 6, 8, and 12 electrodes.
subjects["subject"] = pd.to_numeric(subjects["subject"])
subjects["electrode_count"] = pd.to_numeric(subjects["electrode_count"])
group["electrode_count"] = pd.to_numeric(group["electrode_count"])
subjects = subjects.sort_values(["subject", "electrode_count"])
group = group.sort_values("electrode_count")

fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)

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
        label="Individual participants" if subject == subjects["subject"].iloc[0] else None,
        zorder=3
    )

ax.errorbar(
    group["electrode_count"],
    group["group_mean_accuracy_percent"],
    yerr=[
        group["group_mean_accuracy_percent"] - group["ci_95_lower_percent"],
        group["ci_95_upper_percent"] - group["group_mean_accuracy_percent"]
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

ax.axhline(
    50,
    linestyle="--",
    linewidth=1.4,
    color="0.35",
    label="Nominal chance level (50%)",
)

ax.set_xlabel("Number of electrodes")
ax.set_ylabel("AAD accuracy (%)")
ax.set_title("AAD accuracy across electrode counts",fontsize=18)
ax.set_xticks(group["electrode_count"])
ax.set_ylim(35, 80)
ax.grid(axis="y", alpha=0.25)
ax.legend(
    frameon=False,
    loc="best",
    fontsize=9
)

fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"Saved figure to: {OUTPUT_PATH}")
plt.show()