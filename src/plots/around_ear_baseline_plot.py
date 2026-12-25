import pandas as pd
import matplotlib.pyplot as plt
from src.dataset_utils import RESULTS_DIR, FIGURES_DIR

# Read CSV
df = pd.read_csv(RESULTS_DIR / "baseline/around_ear_linear_aad.csv")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Convert accuracy to percentages
df["accuracy_percent"] = df["accuracy"] * 100

# Calculate mean accuracy
mean_accuracy = df["accuracy_percent"].mean()

# Original around-ear baseline
original_baseline = 67.22

# Create figure
plt.figure(figsize=(8, 6))

# Shade below chance level
plt.axhspan(
    0, 50,
    color="brown",
    alpha=0.12,
    label="Below chance level"
)

# Plot individual subjects
plt.scatter(
    df["subject"],
    df["accuracy_percent"],
    color="steelblue",
    s=65,
    zorder=3,
    label="Individual subjects"
)

# Chance-level line
plt.axhline(
    y=50,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label="Nominal chance level (50%)"
)

# Original published baseline
plt.axhline(
    y=original_baseline,
    color="purple",
    linestyle="-.",
    linewidth=1.8,
    label="Published around-ear linear decoder mean accuracy (67.22%)"
)

# Mean of current results
plt.axhline(
    y=mean_accuracy,
    color="green",
    linestyle="-",
    linewidth=1.8,
    label=f"Reproduced around-ear linear decoder mean accuracy ({mean_accuracy:.2f}%)"
)

# Labels and title
plt.xlabel("Subject", fontsize=12)
plt.ylabel("Classification Accuracy (%)", fontsize=12)

plt.title(
    "Published vs. Reproduced Around-Ear Linear Decoder Performance",
    fontsize=18
)

# Axis formatting
plt.xticks(df["subject"])
plt.xlim(0.5, 15.5)
plt.ylim(45, 85)

plt.grid(axis="y", linestyle=":", alpha=0.4)
plt.legend(loc="upper right")

plt.tight_layout()

# Save and display
plt.savefig(
    FIGURES_DIR / "around_ear_baseline_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Mean accuracy: {mean_accuracy:.2f}%")
print(
    f"Difference from published baseline: "
    f"{mean_accuracy - original_baseline:.2f} percentage points"
)
