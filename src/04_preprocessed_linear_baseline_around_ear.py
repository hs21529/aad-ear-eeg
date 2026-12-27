#Evaluate the full 19-electrode around-ear linear AAD baseline
#Uses subject-specific leave-one-trial-out cross-validation
#Trains once per fold and evaluates multiple decision windows
#Provides the reference condition for reduced-electrode and comptuational complexity optimization experiments

import argparse
import numpy as np
import pandas as pd

from src.dataset_utils import (
    load_subject,
    AROUND_EAR_NAMES,
    N_SUBJECTS,
    N_TRIALS,
    SAMPLING_RATE_HZ,
    EXPECTED_SAMPLES_PER_TRIAL,
    RESULTS_DIR
)

from src.experiment_utils import (
    BASELINE_WINDOW_S,
    BASELINE_EVALUATION_WINDOWS_S,
    LINEAR_LAG_START_MS,
    LINEAR_LAG_END_MS,
    PRIMARY_WINDOW_S
)

from src.linear_aad import (
    prepare_trial,
    reconstruct_fold
)

from src.evaluation_utils import (
    evaluate_reconstruction,
    evaluate_multiple_windows
)


#Evaluate all leave-one-trial-out folds for one participant
def evaluate_subject(subject_number, selected_channel_names, decision_window_seconds):
    #Load participant data
    subject_data = load_subject(subject_number)

    fs = int(subject_data["fs"])
    n_trials = len(subject_data["eegTrials"])

    assert fs == SAMPLING_RATE_HZ
    assert n_trials == N_TRIALS

    #Prepare each trial once for this electrode configuraiton
    prepared_trials = []

    for trial_index in range(n_trials):
        X_trial, envelopes_trial, attended_column, lags = (
            prepare_trial(
                subject_data, 
                trial_index, 
                selected_channel_names = selected_channel_names, 
                lag_start_ms = LINEAR_LAG_START_MS, 
                lag_end_ms = LINEAR_LAG_END_MS
            )
        )

        assert X_trial.shape[0] == EXPECTED_SAMPLES_PER_TRIAL

        prepared_trials.append((X_trial, envelopes_trial, attended_column))

    fold_results = []
    decision_results = []

    for test_trial_index in range(n_trials):
        (reconstructed_envelope, test_speech_envelopes, true_attended_column) = reconstruct_fold(prepared_trials, test_trial_index)

        assert reconstructed_envelope.shape == (EXPECTED_SAMPLES_PER_TRIAL,)
        assert test_speech_envelopes.shape == (EXPECTED_SAMPLES_PER_TRIAL, 2)

        results_by_window = evaluate_multiple_windows(
            reconstructed_envelope,
            test_speech_envelopes,
            true_attended_column,
            fs,
            decision_window_seconds,
            legacy_behavior = False
        )

        legacy_results = evaluate_reconstruction(
            reconstructed_envelope,
            test_speech_envelopes,
            true_attended_column,
            fs,
            decision_window_seconds = BASELINE_WINDOW_S,
            legacy_behavior = True
        )

        for window_s, results in results_by_window.items():

            correct_predictions = np.asarray(
                results["correct_predictions"],
                dtype=bool
            )

            predicted_speakers = np.asarray(
                results["predicted_speakers"]
            )

            correlation_margins = np.asarray(
                results["correlation_margins"]
            )

            n_decisions = len(correct_predictions)

            expected_decisions = (
                EXPECTED_SAMPLES_PER_TRIAL
                // int(window_s * fs)
            )

            assert n_decisions == expected_decisions
            assert len(predicted_speakers) == n_decisions
            assert len(correlation_margins) == n_decisions

            correct_decisions = int(
                np.sum(correct_predictions)
            )

            undecided_decisions = int(
                np.sum(predicted_speakers == -1)
            )

            fold_results.append({
                "subject": subject_number,
                "outer_fold": test_trial_index + 1,
                "model": "linear",
                "montage": "full_around_ear",
                "channel_count": len(selected_channel_names),
                "decision_window_s": window_s,
                "preprocessing": (
                    "published_preprocessed + montage CAR + Frobenius"
                ),
                "correct_decisions": correct_decisions,
                "total_decisions": n_decisions,
                "undecided_decisions": undecided_decisions,
                "accuracy": correct_decisions / n_decisions,
                "legacy_60s_accuracy": (
                    legacy_results["accuracy"]
                    if window_s == BASELINE_WINDOW_S
                    else np.nan
                )
            })

            for decision_index in range(n_decisions):

                decision_results.append({
                    "subject": subject_number,
                    "outer_fold": test_trial_index + 1,
                    "model": "linear",
                    "montage": "full_around_ear",
                    "channel_count": len(selected_channel_names),
                    "decision_window_s": window_s,
                    "decision_index": decision_index,
                    "window_start_s": decision_index * window_s,
                    "attended_speaker": true_attended_column,
                    "predicted_speaker": int(
                        predicted_speakers[decision_index]
                    ),
                    "correct": int(
                        correct_predictions[decision_index]
                    ),
                    "correlation_margin": float(
                        correlation_margins[decision_index]
                    )
                })

    return fold_results, decision_results

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--subject", type = int, choices = range(1, N_SUBJECTS + 1), default = None)

    args = parser.parse_args()

    if args.subject is None:
        subject_numbers= range(1, N_SUBJECTS + 1)
    else:
        subject_numbers = [args.subject]

    all_fold_results = []
    all_decision_results = []

    assert len(AROUND_EAR_NAMES) == 19

    for subject_number in subject_numbers:
        print(f"\nRunning Subject {subject_number}")

        fold_results, decision_results = evaluate_subject(
            subject_number = subject_number, 
            selected_channel_names = AROUND_EAR_NAMES,
            decision_window_seconds=BASELINE_EVALUATION_WINDOWS_S
            )

        all_fold_results.extend(fold_results)
        all_decision_results.extend(decision_results)

        subject_fold_df = pd.DataFrame(fold_results)

        print(
            subject_fold_df
            .groupby("decision_window_s")["accuracy"]
            .mean()
            .mul(100)
            .round(2)
            .to_string()
        )

    fold_df = pd.DataFrame(all_fold_results)
    decision_df = pd.DataFrame(all_decision_results)

    grouping_columns = [
        "subject",
        "model",
        "montage",
        "channel_count",
        "decision_window_s",
        "preprocessing"
    ]

    subject_df = (
        fold_df
        .groupby(grouping_columns, as_index=False)
        .agg(
            correct_decisions=("correct_decisions", "sum"),
            total_decisions=("total_decisions", "sum"),
            undecided_decisions=("undecided_decisions", "sum")
        )
    )

    subject_df["accuracy"] = (
        subject_df["correct_decisions"]
        / subject_df["total_decisions"]
    )

    n_subjects_run = len(subject_numbers)
    n_windows = len(BASELINE_EVALUATION_WINDOWS_S)

    assert len(subject_df) == n_subjects_run * n_windows

    assert len(fold_df) == (
        n_subjects_run * N_TRIALS * n_windows
    )

    assert len(decision_df) == (
        fold_df["total_decisions"].sum()
    )

    assert subject_df["accuracy"].between(0, 1).all()

    assert (
        subject_df["correct_decisions"]
        <= subject_df["total_decisions"]
    ).all()

    assert (
        subject_df["undecided_decisions"]
        <= subject_df["total_decisions"]
    ).all()

    output_dir = (
        RESULTS_DIR
        / "baseline"
        / "multiwindow"
    )

    if args.subject is not None:
        output_dir = (
            output_dir
            / f"pilot_subject_{args.subject:02d}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    subject_df.to_csv(
        output_dir / "around_ear_linear_baseline_subjects.csv",
        index=False
    )

    fold_df.to_csv(
        output_dir / "around_ear_linear_baseline_folds.csv",
        index=False
    )

    decision_df.to_csv(
        output_dir / "around_ear_linear_baseline_decisions.csv",
        index=False
    )

    group_summary = (
        subject_df
        .groupby("decision_window_s")["accuracy"]
        .agg(["mean", "std", "sem", "count"])
    )

    print("\nMean participant accuracy:")

    for window_s, row in group_summary.iterrows():

        print(
            f"{window_s} s | "
            f"Accuracy: {row['mean'] * 100:.2f}% | "
            f"N: {int(row['count'])}"
        )

    primary_accuracy = group_summary.loc[
        PRIMARY_WINDOW_S, "mean"
    ]

    print(
        f"\nPrimary {PRIMARY_WINDOW_S}-second accuracy: "
        f"{primary_accuracy * 100:.2f}%"
    )

    legacy_subject_accuracies = (
        fold_df[
            fold_df["decision_window_s"] == BASELINE_WINDOW_S
        ]
        .groupby("subject")["legacy_60s_accuracy"]
        .mean()
    )

    print(
        "\nHistorical-policy 60-second accuracy: "
        f"{legacy_subject_accuracies.mean() * 100:.2f}%"
    )

    print(f"\nResults saved to: {output_dir}")

if __name__ == "__main__":
    main()

    