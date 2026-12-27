import argparse
import time

import pandas as pd

from src.dataset_utils import (
    AROUND_EAR_NAMES,
    N_SUBJECTS,
    N_TRIALS,
    RESULTS_DIR,
    load_subject
)

from src.experiment_utils import (
    LINEAR_SELECTION_COUNTS,
    GREEDY_SELECTION_WINDOW_S,
    GREEDY_EVALUATION_WINDOWS_S,
    PRIMARY_WINDOW_S
)

from src.greedy_selection_utils import (
    run_greedy_selection,
    resolve_target_size_tie
)

from src.linear_selection_utils import (
    prepare_trials_for_montage,
    score_candidate_inner_cv,
    evaluate_outer_fold,
    get_fold_metrics
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "greedy_selection"
    / "selection_2s_v1"
)

FOLD_OUTPUT_DIR = OUTPUT_DIR / "folds"

assert len(AROUND_EAR_NAMES) == 19
assert len(set(AROUND_EAR_NAMES)) == 19

#Run electrode selection and outer-test evaluation for one outer fold
def run_outer_fold(
    subject_data,
    subject_number,
    outer_test_trial_index,
    weight_cache
):

    fs = int(subject_data["fs"])

    #Identify development trials
    development_trial_indices = [
        trial_index
        for trial_index in range(N_TRIALS)
        if trial_index != outer_test_trial_index
    ]

    assert outer_test_trial_index not in development_trial_indices
    assert len(development_trial_indices) == N_TRIALS - 1

    print(
        f"\nSubject {subject_number} | "
        f"Outer fold {outer_test_trial_index + 1}",
        flush=True
    )

    #Score one candidate using only the development trials
    def score_candidate(configuration):

        return score_candidate_inner_cv(
            subject_data=subject_data,
            development_trial_indices=development_trial_indices,
            selected_channel_names=configuration,
            weight_cache=weight_cache
        )

    #Run tie-preserving greedy electrode selection
    selection_history = run_greedy_selection(
        available_channels=AROUND_EAR_NAMES,
        score_candidate=score_candidate,
        max_channel_count=max(LINEAR_SELECTION_COUNTS)
    )

    assert selection_history[2]["n_candidates"] == 171

    fold_rows = []

    #Evaluate every selected electrode budget
    for n_channels in LINEAR_SELECTION_COUNTS:

        selection_result = selection_history[n_channels]

        #Resolve ties using inner-CV information only
        (
            selected_result,
            selection_method,
            tie_break_seed
        ) = resolve_target_size_tie(
            selection_result,
            subject_number,
            outer_test_trial_index,
            n_channels
        )

        selected_configuration = selected_result["channels"]

        assert len(selected_configuration) == n_channels
        assert len(set(selected_configuration)) == n_channels

        #Prepare all six trials using the finalized montage
        prepared_trials = prepare_trials_for_montage(
            subject_data,
            selected_configuration,
            list(range(N_TRIALS))
        )

        #Train on five trials and evaluate the untouched sixth trial
        results_by_window = evaluate_outer_fold(
            prepared_trials,
            outer_test_trial_index,
            fs
        )

        #Store results for every decision-window duration
        for window_s, results in results_by_window.items():

            metrics = get_fold_metrics(results)

            expected_decisions = (
                prepared_trials[outer_test_trial_index][0].shape[0]
                // int(window_s * fs)
            )

            assert (
                metrics["total_decisions"]
                == expected_decisions
            )

            fold_rows.append({
                "subject": subject_number,
                "outer_fold": outer_test_trial_index + 1,

                "development_trials": ";".join(
                    str(index + 1)
                    for index in development_trial_indices
                ),

                "model": "linear",
                "montage": "greedy_around_ear",
                "channel_count": n_channels,

                "selected_channels": ";".join(
                    selected_configuration
                ),

                "selection_method": selection_method,
                "selection_window_s": GREEDY_SELECTION_WINDOW_S,
                "decision_window_s": window_s,

                "inner_cv_selection_accuracy":
                    selected_result["accuracy"],

                "selected_mean_correlation_margin":
                    selected_result["mean_correlation_margin"],

                "n_candidates":
                    selection_result["n_candidates"],

                "n_accuracy_ties":
                    len(selection_result["tied_results"]),

                "tie_break_seed": tie_break_seed,

                "outer_correct_predictions": ";".join(
                    "1" if correct else "0"
                    for correct in results["correct_predictions"]
                ),

                **metrics
            })

            if window_s == PRIMARY_WINDOW_S:

                print(
                    f"{n_channels} electrodes | "
                    f"Outer {window_s}s accuracy: "
                    f"{metrics['accuracy'] * 100:.2f}%",
                    flush=True
                )

    return fold_rows

#Save one completed outer fold
def save_outer_fold(fold_rows, output_path):

    fold_df = pd.DataFrame(fold_rows)

    expected_rows = (
        len(LINEAR_SELECTION_COUNTS)
        * len(GREEDY_EVALUATION_WINDOWS_S)
    )

    assert len(fold_df) == expected_rows

    assert not fold_df.duplicated([
        "subject",
        "outer_fold",
        "channel_count",
        "decision_window_s"
    ]).any()

    temporary_path = output_path.with_suffix(".tmp")

    fold_df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)

#Run nested cross-validation for one participant
def run_subject_nested_cv(
    subject_number,
    outer_fold=None
):

    subject_data = load_subject(subject_number)

    #Verify requested electrodes exist for this participant
    missing_channels = [
        channel
        for channel in AROUND_EAR_NAMES
        if channel not in subject_data["channels"]
    ]

    assert not missing_channels, (
        f"Missing around-ear electrodes: {missing_channels}"
    )

    #Create a new decoder weight cache for this participant
    weight_cache = {}

    #Determine which outer folds to evaluate
    if outer_fold is None:

        outer_fold_indices = range(N_TRIALS)

    else:

        outer_fold_indices = [outer_fold - 1]

    for outer_test_trial_index in outer_fold_indices:

        output_path = (
            FOLD_OUTPUT_DIR
            / (
                f"subject_{subject_number:02d}_"
                f"fold_{outer_test_trial_index + 1:02d}.csv"
            )
        )

        #Skip previously completed outer folds
        if output_path.exists():

            print(
                f"Skipping completed checkpoint: "
                f"{output_path.name}"
            )

            continue

        start_time = time.perf_counter()

        fold_rows = run_outer_fold(
            subject_data,
            subject_number,
            outer_test_trial_index,
            weight_cache
        )

        save_outer_fold(
            fold_rows,
            output_path
        )

        elapsed = time.perf_counter() - start_time

        print(
            f"Completed fold in {elapsed / 60:.2f} minutes",
            flush=True
        )

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        type=int,
        choices=range(1, N_SUBJECTS + 1),
        default=None
    )

    parser.add_argument(
        "--outer-fold",
        type=int,
        choices=range(1, N_TRIALS + 1),
        default=None
    )

    args = parser.parse_args()

    assert len(AROUND_EAR_NAMES) == 19

    assert (
        GREEDY_SELECTION_WINDOW_S
        == PRIMARY_WINDOW_S
        == 2
    )

    if args.outer_fold is not None and args.subject is None:

        parser.error("--outer-fold requires --subject")

    FOLD_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    subject_numbers = (
        range(1, N_SUBJECTS + 1)
        if args.subject is None
        else [args.subject]
    )

    for subject_number in subject_numbers:

        run_subject_nested_cv(
            subject_number,
            outer_fold=args.outer_fold
        )


if __name__ == "__main__":
    main()