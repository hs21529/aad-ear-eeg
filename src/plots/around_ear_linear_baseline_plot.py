import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.dataset_utils import (RESULTS_DIR, N_SUBJECTS)
from src.experiment_utils import (PRIMARY_WINDOW_S, BASELINE_WINDOW_S)

results_dir = (RESULTS_DIR / "baseline" / "multiwindow")

#Accuracy vs decision-window duration

df = pd.read_csv(results_dir / "around_ear_linear_baseline_subjects.csv")

assert df["subject"].nunique() == N_SUBJECTS
assert df["channel_count"].eq(19).all()

figures_dir = results_dir / "figures"
figures_dir.mkdir(parents = True, exist_ok = True)
summary = (df.groupby("decision_window_s")["accuracy"].agg(["mean", "sem"]).sort_index())

fig, ax = plt.subplots(figsize = (8, 5))

# Individual participant trajectories
for subject_number, subject_data in df.groupby("subject"):

    subject_data = subject_data.sort_values(
        "decision_window_s"
    )

    ax.plot(
        subject_data["decision_window_s"],
        subject_data["accuracy"] * 100,
        color="gray",
        alpha=0.25,
        linewidth=1
    )

# Group mean and standard error
ax.errorbar(
    summary.index,
    summary["mean"] * 100,
    yerr=summary["sem"] * 100,
    marker="o",
    linewidth=2,
    capsize=4,
    color="navy",
    label="Mean ± SEM"
)

ax.axhline(
    50,
    color="gray",
    linestyle="--",
    label="Nominal chance level"
)

ax.axvline(
    PRIMARY_WINDOW_S,
    color="teal",
    linestyle=":",
    label="Primary decision window"
)

ax.set_xscale("log")

ax.set_xticks(summary.index)
ax.set_xticklabels(summary.index)

ax.set_xlabel("Decision window (s)")
ax.set_ylabel("AAD accuracy (%)")
ax.set_title("AAD Performance of 19 around-ear electrodes x linear model")
ax.set_ylim(0, 100)

ax.legend()

fig.tight_layout()

fig.savefig(
    figures_dir / "accuracy_vs_decision_window.png",
    dpi=300
)

plt.show()

#Individual participant performance at 2 seconds
primary_df = (
    df[df["decision_window_s"] == PRIMARY_WINDOW_S]
    .sort_values("subject")
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    primary_df["subject"],
    primary_df["accuracy"] * 100,
    color="steelblue"
)

ax.axhline(
    50,
    color="gray",
    linestyle="--",
    label="Nominal chance level"
)

ax.axhline(
    primary_df["accuracy"].mean() * 100,
    color="navy",
    linestyle=":",
    label="Group mean"
)

ax.set_xticks(primary_df["subject"])
ax.set_xlabel("Participant")
ax.set_ylabel("AAD accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    f"Participant-specific linear AAD at {PRIMARY_WINDOW_S} s"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    figures_dir / "participant_accuracy_2s.png",
    dpi=300
)

plt.show()