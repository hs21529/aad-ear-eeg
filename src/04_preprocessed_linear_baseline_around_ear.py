
#Reproduce the full 19-channel around-ear Ear-SAAD linear AAD baseline using montage-specific CAR and trial-wise Frobenius normalization.
#Replication checkpoint before reduced-electrode selection and nonlinear decoding experiments.

import argparse
import numpy as np
import pandas as pd

from src.dataset_utils import (
    AROUND_EAR_NAMES,
    RESULTS_DIR,
    N_SUBJECTS,
    N_TRIALS,
    TRIAL_DURATION_SECONDS,
    load_subject,
    validate_subject_structure
)

from src.experiment_utils import (
    BASELINE_WINDOW_S,
    LINEAR_LAG_START_MS,
    LINEAR_LAG_END_MS
)

from src.linear_aad import (
    prepare_trial,
    evaluate_fold
)


#Evaluate all leave-one-trial-out folds for one participant
def evaluate_subject(subject_number):
    subject_data = load_subject(subject_number)
    validate_subject_structure(subject_data)
    
    fs = subject_data["fs"]

    prepared_trials = []

    #Prepare each trial once using all around-ear electrodes
    for trial_index in range(N_TRIALS):

        X, envelopes, attended_column, lags = prepare_trial(
            subject_data,
            trial_index,
            AROUND_EAR_NAMES,
            lag_start_ms=LINEAR_LAG_START_MS,
            lag_end_ms=LINEAR_LAG_END_MS
        )

        prepared_trials.append((X, envelopes, attended_column))

    #Store all held-out decisions
    all_correct_predictions = []
    expected_decisions_per_trial = (
        TRIAL_DURATION_SECONDS // BASELINE_WINDOW_S
    )

    #Leave-one-trial-out cross-validation
    for test_trial_index in range(N_TRIALS):
        fold_accuracy, correct_predictions = evaluate_fold(
            prepared_trials,
            test_trial_index,
            fs,
            decision_window_seconds=BASELINE_WINDOW_S
        )
        
        assert len(correct_predictions) == expected_decisions_per_trial

        all_correct_predictions.extend(correct_predictions)

        print(
            f"  Fold {test_trial_index + 1}: "
            f"{fold_accuracy * 100:.2f}%"
        )

    expected_total_decisions = (N_TRIALS * expected_decisions_per_trial)

    assert len(all_correct_predictions) == expected_total_decisions

    subject_accuracy = float(
        np.mean(all_correct_predictions)
    )

    return {
        "subject": subject_number,
        "model": "linear",
        "montage": "full around ear",
        "channel_count": len(AROUND_EAR_NAMES),
        "decision_window_s": BASELINE_WINDOW_S,
        "preprocessing": "published_preprocessed + montage CAR + Frobenius",
        "correct_decisions": int(sum(all_correct_predictions)),
        "total_decisions": len(all_correct_predictions),
        "accuracy": subject_accuracy
    }


def main():

    # Allow a single-participant pilot or the full dataset
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        type=int,
        choices=range(1, N_SUBJECTS + 1),
        default=None
    )

    args = parser.parse_args()

    if args.subject is None:

        subjects = range(1, N_SUBJECTS + 1)

        filename = "around_ear_linear_aad_preprocessed.csv"

    else:

        subjects = [args.subject]

        filename = (
            f"around_ear_linear_aad_preprocessed_"
            f"subject{args.subject:02d}.csv"
        )

    baseline_results = []

    for subject_number in subjects:

        print(f"\nEvaluating Subject {subject_number}")

        result = evaluate_subject(subject_number)

        baseline_results.append(result)

        print(
            f"Subject {subject_number} accuracy: "
            f"{result['accuracy'] * 100:.2f}%"
        )

    baseline_results_df = pd.DataFrame(baseline_results)

    output_dir = RESULTS_DIR / "baseline"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / filename

    baseline_results_df.to_csv(
        output_path,
        index=False
    )

    print("\nBaseline results saved to:", output_path)

    mean_accuracy = baseline_results_df["accuracy"].mean()

    print(
        f"Mean {BASELINE_WINDOW_S}-second AAD accuracy: "
        f"{mean_accuracy * 100:.2f}%"
    )

    if args.subject is None:

        print("Published Ear-SAAD benchmark: approximately 67.2%")

        print(
            f"Difference from published benchmark: "
            f"{mean_accuracy * 100 - 67.2:+.2f} percentage points"
        )


if __name__ == "__main__":
    main()
