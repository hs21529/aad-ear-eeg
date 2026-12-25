#Reproduce 12-channel in-ear Ear-SAAD linear AAD baseline after applying in-ear CAR and trial-wise Frobenius normalization
#Used to validate reconstructed preprocessing pipeline before reduced-electrode greedy selection

from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.montage_preprocessing import preprocess_montage
from src.linear_aad import (
    build_lagged_matrix,
    prepare_trial,
    train_linear_decoder,
    evaluate_fold
)

#Upper case variable name indicates values will be constant
IN_EAR_NAMES = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT",
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT"
]

#Reusable subject loader
def load_subject(project_root, subject_number):
    subject_file = (
        project_root
        / "data"
        / "published_preprocessed"
        / "preprocessedData"
        / f"dataSubject{subject_number}.mat"
    )

    subject_data = loadmat(
        subject_file,
        squeeze_me=True,
        struct_as_record=False
    )

    return subject_data

#Run all six leave-one-trial-out folds for one participant
def evaluate_subject(project_root, subject_number, selected_channel_names, decision_window_seconds = 60):
    #Load this participant's data
    subject_data = load_subject(project_root, subject_number)

    fs = subject_data["fs"]
    n_trials = len(subject_data["eegTrials"])

    assert fs == 20
    assert n_trials ==6

    #Prepare all six trials
    prepared_trials = []

    for trial_index in range(n_trials):
        X_trial, envelopes_trial, attended_column, lags = prepare_trial(subject_data, trial_index, selected_channel_names = selected_channel_names)

        prepared_trials.append((X_trial, envelopes_trial, attended_column))

    #Store results across all six held-out trials
    fold_accuracies = []
    all_correct_predictions = []

    for test_trial_index in range(n_trials):
        fold_accuracy, correct_predictions = evaluate_fold(prepared_trials, test_trial_index, fs, decision_window_seconds = decision_window_seconds)

        fold_accuracies.append(fold_accuracy)

        all_correct_predictions.extend(correct_predictions)

    #At 60 second windows, 6 trials x 10 decision windows per trial = 60 decisions
    assert len(all_correct_predictions) == 60
    
    #Calculate accuracy across all six folds
    subject_accuracy = np.mean(all_correct_predictions)

    return (subject_accuracy, fold_accuracies, all_correct_predictions)

project_root = Path(__file__).resolve().parents[1]

#Run full 12 channel in-ear baseline for all 15 Ear-SAAD participants
subject_accuracies = []

#Store baseline results row for each participant
baseline_results = []

for subject_number in range(1, 16):
    subject_accuracy, fold_accuracies, correct_predictions = evaluate_subject(project_root, subject_number, selected_channel_names=IN_EAR_NAMES, decision_window_seconds=60)

    subject_accuracies.append(subject_accuracy)

    baseline_results.append(
        {"subject": subject_number,
        "model": "linear",
        "montage": "full in ear",
        "channel_count": len(IN_EAR_NAMES),
        "decision_window_s": 60,
        "preprocessing": "published_preprocessed + montage CAR + Frobenius",
        "correct_decisions": sum(correct_predictions),
        "total_decisions": len(correct_predictions),
        "accuracy": subject_accuracy
        }
    )

    print("Subject", subject_number, "60-second AAD accuracy: ", round(subject_accuracy * 100, 2), "%")

baseline_results_df = pd.DataFrame(baseline_results)

#Set path for saved baseline results
baseline_results_path = (project_root/"results"/"baseline"/"in_ear_linear_aad_preprocessed.csv")

#Create folder if it does not already exist
baseline_results_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

#Save baseline results withou an extra row-number column
baseline_results_df.to_csv(baseline_results_path, index=False)

print("Baseline results saved to:", baseline_results_path)

print()

#Calculate mean accuracy across all 15 participants
group_accuracy = baseline_results_df["accuracy"].mean()
print("Mean 12-channel in-ear 60-second AAD accuracy with CAR + Frobenius normalization:", round(group_accuracy * 100, 2), "%")

print()

print("Ear-SAAD published in-ear accuracy: 61.11%")

print("Difference from published result:", round(group_accuracy * 100 - 61.11, 2), "percentage points")