import numpy as np
import csv
from itertools import combinations
from pathlib import Path

from ear_aad_utils import (
    load_subject,
    N_TRIALS
)

# 19-channel around-ear montage: 9 left-ear + 10 right-ear electrodes
AROUND_EAR_NAMES = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5",
    "cEL6", "cEL7", "cEL8", "cEL9",
    "cER1", "cER2", "cER3", "cER4", "cER5",
    "cER6", "cER7", "cER8", "cER9", "cER10"
]

assert len(AROUND_EAR_NAMES) == 19
assert len(set(AROUND_EAR_NAMES)) == 19

from linear_aad import (
    prepare_trial,
    evaluate_fold
)

#Evaluate one candidate electrode configuration across all five inner folds of the development set
#Returns one overall score used to compare candidate configurations
def score_candidate_inner_cv(subject_data, development_trial_indices, selected_channel_names, decision_window_seconds=30):
    fs = subject_data["fs"]

    #One of sx trials reserved as outer test trial, leaving exactly five development trials for electrode selection
    assert len(development_trial_indices) == 5

    prepared_trials = []
    

    #Prepare SAME candidate electrode configuration on each of the five development rtials
    for trial_index in development_trial_indices:
        (X_trial, envelopes_trial, attended_column, lags) = prepare_trial(subject_data, trial_index, selected_channel_names)

        prepared_trials.append((X_trial, envelopes_trial, attended_column))

    all_correct_predictions = []
    all_correlation_margins = []

    #Evaluate SAME candidate configuration five times; each development trial becomes inner validation trial once
    for inner_test_index in range(len(prepared_trials)):
        (fold_accuracy, correct_predictions, correlation_margins) = evaluate_fold(prepared_trials, inner_test_index, fs, decision_window_seconds = decision_window_seconds, return_margins = True)

        all_correct_predictions.extend(correct_predictions)
        all_correlation_margins.extend(correlation_margins)

    #Combine all inner-validation decisions into one score for this candidate configuration
    candidate_accuracy = np.mean(all_correct_predictions)

    #Convert correlation margins to array for calculation
    correlation_margins_array = np.array(all_correlation_margins, dtype =float)

    #A NaN margin means the reconstructed envelope had no variance, so that window provided no evidence favoring either speaker 
    correlation_margins_array = np.nan_to_num(correlation_margins_array, nan=0.0)

    #Average attended-minus-unattended correlation separation across all 100 held-out inner validation windows
    candidate_mean_margin = np.mean(correlation_margins_array)

    if decision_window_seconds == 30:
        assert len(all_correct_predictions) == 100
        assert len(all_correlation_margins) == 100

    return (candidate_accuracy, all_correct_predictions, candidate_mean_margin)

#Evaluate every possible 2-electrode starting pair using the same inner CV
#Return pair with highest development-set accuracy
def select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=30):
    #Generate all possible 2-electrode combinations combinations from the 19 around-ear electrodes
    candidate_pairs = list(combinations(AROUND_EAR_NAMES, 2))

    #19 choose 2 = 171 possible pairs
    assert len(candidate_pairs) == 171

    best_pairs = []
    best_accuracy = -1.0
    candidate_results = []

    for pair_index, candidate_pair in enumerate(candidate_pairs):
        #Convert tuple returned by combinations() into channel-name list expected by decoder
        candidate_pair = list(candidate_pair)

        candidate_accuracy, correct_predictions, candidate_mean_margin = score_candidate_inner_cv(subject_data, development_trial_indices, candidate_pair, decision_window_seconds=decision_window_seconds)

        candidate_results.append({"channels":candidate_pair, "accuracy": candidate_accuracy, "correct_predictions": correct_predictions, "mean_correlation_margin": candidate_mean_margin})

        print("Pair", pair_index + 1, "of", len(candidate_pairs), candidate_pair, "->", round(candidate_accuracy * 100, 2), "%")

        
        #Only compare configurations AFTER this candidate completed all five inner folds
        #If pairs tie in inner-CV accuracy, preserve all tied best pairs
        if candidate_accuracy > best_accuracy: 
            best_accuracy = candidate_accuracy
            best_pairs = [candidate_pair]
        elif np.isclose(candidate_accuracy, best_accuracy):
            best_pairs.append(candidate_pair)

    return best_pairs, best_accuracy, candidate_results
#Add each remaining available electrode to current selected configuration
#Return expanded configuration with the highest inner CV accuracy
#If configuration accuracy is tied, add one more electrode and compare resulting configurations together
def select_best_next_electrode(subject_data, development_trial_indices, selected_configurations, decision_window_seconds=30):
    candidate_configurations = []

    #Generate one-electrode expansions from every surviving configuration
    for selected_channels in selected_configurations:
        remaining_channels = [channel for channel in AROUND_EAR_NAMES if channel not in selected_channels]

        for new_channel in remaining_channels:
            candidate_config = selected_channels + [new_channel]
            #Put channels into fixed canonical order so the same configuration reached through different paths is recognized as identical
            candidate_config = [channel for channel in AROUND_EAR_NAMES if channel in candidate_config]

            if candidate_config not in candidate_configurations:
                candidate_configurations.append(candidate_config)

    best_configurations = []
    best_accuracy = -1.0
    candidate_results = []

    for candidate_index, candidate_config in enumerate(candidate_configurations):
        candidate_accuracy, correct_predictions, candidate_mean_margin = score_candidate_inner_cv(subject_data, development_trial_indices, candidate_config, decision_window_seconds=decision_window_seconds)

        candidate_results.append({"channels": candidate_config, "accuracy": candidate_accuracy, "correct_predictions": correct_predictions, "mean_correlation_margin": candidate_mean_margin})

        print("Candidate", candidate_index + 1, "of", len(candidate_configurations), candidate_config, "->", round(candidate_accuracy * 100, 2), "%")

        #Strictly better score: replace all previous winners
        if candidate_accuracy > best_accuracy:
            best_accuracy = candidate_accuracy
            best_configurations = [candidate_config]
        #Equal score: preserve this path too
        elif np.isclose(candidate_accuracy, best_accuracy):
            best_configurations.append(candidate_config)

    return (best_configurations, best_accuracy, candidate_results)

def compare_config_predictions(label_1, predictions_1, label_2, predictions_2):
    predictions_1 = np.array(predictions_1, dtype=bool)
    predictions_2 = np.array(predictions_2, dtype=bool)

    assert len(predictions_1) == len(predictions_2)

    n_different = np.sum(predictions_1 != predictions_2)

    print(label_1, "vs", label_2, "->", n_different, "of", len(predictions_1), "decision outcomes differ")

#Collect the 100 inner-CV correlation margins for one electrode configuration
def get_inner_cv_margins(
    subject_data,
    development_trial_indices,
    selected_channel_names,
    decision_window_seconds=30
):
    fs = subject_data["fs"]

    prepared_trials = []

    for trial_index in development_trial_indices:
        (
            X_trial,
            envelopes_trial,
            attended_column,
            lags
        ) = prepare_trial(
            subject_data,
            trial_index,
            selected_channel_names
        )

        prepared_trials.append(
            (
                X_trial,
                envelopes_trial,
                attended_column
            )
        )

    all_correlation_margins = []

    for inner_test_index in range(len(prepared_trials)):
        (
            fold_accuracy,
            correct_predictions,
            correlation_margins
        ) = evaluate_fold(
            prepared_trials,
            inner_test_index,
            fs,
            decision_window_seconds=decision_window_seconds,
            return_margins=True
        )

        all_correlation_margins.extend(
            correlation_margins
        )

    assert len(all_correlation_margins) == 100

    return all_correlation_margins

#Compare whether two configurations produce different correlation evidence
#even when their final correct/incorrect decisions are identical
def compare_margin_vectors(
    label_1,
    margins_1,
    label_2,
    margins_2
):
    margins_1 = np.array(margins_1, dtype=float)
    margins_2 = np.array(margins_2, dtype=float)

    assert len(margins_1) == len(margins_2)

    same_margin = np.isclose(
        margins_1,
        margins_2,
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True
    )

    n_different = np.sum(~same_margin)

    valid = (
        ~np.isnan(margins_1)
        & ~np.isnan(margins_2)
    )

    mean_absolute_difference = np.mean(
        np.abs(
            margins_1[valid]
            - margins_2[valid]
        )
    )

    print(
        label_1,
        "vs",
        label_2,
        "->",
        n_different,
        "of",
        len(margins_1),
        "correlation margins differ"
    )

    print(
        "Mean absolute margin difference:",
        mean_absolute_difference
    )

def run_greedy_selection(subject_data, development_trial_indices, decision_window_seconds=30, max_channels=19):
    selection_history = {}

    #Exhaustively evaluate every possible 2-electrode pair
    (best_configurations, best_accuracy, candidate_results) = select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=decision_window_seconds)

    selection_history[2] = {"best_configurations": best_configurations, "best_accuracy": best_accuracy, "candidate_results": candidate_results}

    print()
    print("Selected", 2, "channels:", best_configurations, "->", round(best_accuracy * 100, 2), "%")

    #Add one electrode at a time
    for n_channels in range(3, max_channels + 1):
        print()
        print("Selecting best", n_channels,"-channel configuration(s)...")

        (best_configurations, best_accuracy, candidate_results) = select_best_next_electrode(subject_data, development_trial_indices, best_configurations, decision_window_seconds=decision_window_seconds)

        selection_history[n_channels] = {"best_configurations": best_configurations, "best_accuracy": best_accuracy, "candidate_results": candidate_results}

        print("Selected", n_channels, "channels:", best_configurations, "->", round(best_accuracy * 100, 2), "%")

    return selection_history
#Evaluate one already-selected electrode configuration on the untouched outer trial
#The decoder is trained on all five development trials and tested once on the outer trial
def evaluate_outer_fold(subject_data, outer_test_trial_index, selected_channel_names, decision_window_seconds=60):
    fs = subject_data["fs"]

    prepared_trials = []

    #Prepare all six trials using the already-selected configuration
    for trial_index in range(N_TRIALS):
        (X_trial, envelopes_trial, attended_column, lags) = prepare_trial(subject_data, trial_index, selected_channel_names)

        prepared_trials.append((X_trial, envelopes_trial, attended_column))

    #evaluate_fold trains on every trial except outer_test_trial_index, then evaluates only on the untouched outer trial
    outer_accuracy, outer_correct_predictions = evaluate_fold(prepared_trials, outer_test_trial_index, fs, decision_window_seconds=decision_window_seconds)

    #One 10-minute trial / 60-second windows = 10 outer-test decisions
    if decision_window_seconds == 60:
        assert len(outer_correct_predictions) == 10

    return outer_accuracy, outer_correct_predictions

#Run the complete around-ear nested-CV procedure across all six outer folds for one subject
def run_subject_nested_cv(subject_number, target_channel_counts=(2, 4, 6, 8, 12)):
    subject_data = load_subject(subject_number)

    #Store detailed results from every outer fold
    outer_fold_results= []

    #Combine outer-test correct/incorrect decisions across folds
    outer_predictions_by_size = {n_channels: [] for n_channels in target_channel_counts}

    #Record folds where electrode selections ended in a tie
    tied_outer_folds_by_size = {n_channels: [] for n_channels in target_channel_counts}

    #Each of the six trials becomes the completely untouched outer test trial once
    for outer_test_trial_index in range(N_TRIALS):
        development_trial_indices = [trial_index for trial_index in range(N_TRIALS) if trial_index != outer_test_trial_index]

        print()
        print("=" * 70)
        print("SUBJECT", subject_number, "| OUTER FOLD", outer_test_trial_index + 1)
        print("Untouched outer test trial:", outer_test_trial_index + 1)
        print("Development trials:", [trial_index + 1 for trial_index in development_trial_indices])
        print("=" * 70)

        #Electrode selection uses only the five development trials
        selection_history = run_greedy_selection(
            subject_data,
            development_trial_indices,
            decision_window_seconds=30,
            max_channels=max(target_channel_counts)
        )

        fold_result = {"outer_test_trial": outer_test_trial_index, "development_trial_indices": development_trial_indices, "selection_history": selection_history, "target_results": {}}

        print()
        print("OUTER-TEST EVALUATION")
        print("60-s windows untouched trial", outer_test_trial_index + 1)
        for n_channels in target_channel_counts:
            selected_configurations = (
                selection_history[n_channels]["best_configurations"]
            )

            candidate_results = (
                selection_history[n_channels]["candidate_results"]
            )

            #Default: one configuration uniquely won by inner-CV accuracy
            selection_method = "unique_inner_cv_accuracy"
            tie_break_seed = None

            print()
            print(n_channels, "channels")

            #If multiple configurations have the same best inner-CV accuracy,
            #resolve the target-size tie using mean attended-minus-unattended
            #correlation margin from the same held-out inner-validation windows
            if len(selected_configurations) > 1:

                candidate_results = (
                    selection_history[n_channels]["candidate_results"]
                )

                tied_results = [
                    result
                    for result in candidate_results
                    if result["channels"] in selected_configurations
                ]

                print(
                    "Inner-CV accuracy tie:",
                    len(selected_configurations),
                    "configurations remain"
                )

                for result in tied_results:
                    print(
                        "   tied configuration:",
                        result["channels"],
                        "| mean attended-minus-unattended margin:",
                        result["mean_correlation_margin"]
                    )
                best_margin = max(
                    result["mean_correlation_margin"]
                    for result in tied_results
                )

                margin_winners = [
                    result for result in tied_results if np.isclose(
                        result["mean_correlation_margin"],
                        best_margin,
                        rtol = 1e-9,
                        atol = 1e-12
                    )
                ]

                #Correlation margin successfully resolves the accuracy tie
                if len(margin_winners) == 1:
                    selection_method = "inner_cv_correlation_margin"

                    selected_configuration = (
                        margin_winners[0]["channels"]
                    )

                    print(
                        "   Accuracy tie resolved by inner-CV correlation margin"
                    )

                    print(
                        "   selected configuration:",
                        selected_configuration
                    )

                    print(
                        "   winning mean margin:",
                        best_margin
                    )

                else:
                    #If configurations remain tied even after the inner-CV margin, choose one reproducibly without using any outer-test information
                    selection_method = "seeded_random_after_exact_inner_cv_tie"

                    remaining_configurations = [
                        result["channels"]
                        for result in margin_winners
                    ]
                    tie_break_seed = (
                        2026
                        + subject_number * 1000
                        + outer_test_trial_index * 100
                        + n_channels
                    )

                    rng = np.random.default_rng(
                        tie_break_seed
                    )

                    selected_index = rng.integers(
                        len(remaining_configurations)
                    )

                    selected_configuration = (
                        remaining_configurations[selected_index]
                    )

                    print("   Accuracy and correlation-margin tie remained")

                    print("   Tie resolved using fixed seeded random choice")

                    print(
                        "   selected configuration:",
                        selected_configuration
                    )

                    print(
                        "   tie-break seed:",
                        tie_break_seed
                    )
            else:
                #Only one configuration had the highest inner-CV accuracy
                selected_configuration = (
                    selected_configurations[0]
                )
            #Retrieve the inner-CV result associated with the final selected montage
            selected_candidate_result = next(
                result
                for result in candidate_results
                if result["channels"] == selected_configuration
            )
            
            (outer_accuracy, outer_correct_predictions) = evaluate_outer_fold(subject_data, outer_test_trial_index, selected_configuration, decision_window_seconds = 60)

            #Each 10-minute outer trial produces ten 60-second decisions
            assert len(outer_correct_predictions) == 10

            #Add this fold's 10 outer-test decisions to the subject-level pool
            outer_predictions_by_size[n_channels].extend(outer_correct_predictions)

            #Store detailed information about this specific outer fold
            fold_result["target_results"][n_channels] = {
                "status": "evaluated",
                "selected_configuration": selected_configuration,
                "selection_method": selection_method,
                "inner_cv_selection_accuracy":
                    selected_candidate_result["accuracy"],
                "selected_mean_correlation_margin":
                    selected_candidate_result["mean_correlation_margin"],
                "tie_break_seed": tie_break_seed,
                "outer_accuracy": outer_accuracy,
                "outer_correct_predictions": outer_correct_predictions
            }

            print("   selected configuration:", selected_configuration)

            print("   60-s OUTER-TEST accuracy:", round(outer_accuracy * 100, 2), "%")

        outer_fold_results.append(fold_result)

    #Combine the six untouched outer trials into one subject-level accuracy
    subject_nested_accuracies = {}

    for n_channels in target_channel_counts:
        tied_folds = tied_outer_folds_by_size[n_channels]

        if len(tied_folds) > 0:
            subject_nested_accuracies[n_channels] = None
        else:
            combined_predictions = (outer_predictions_by_size[n_channels])

            #6 outer trials × 10 decisions/trial = 60 unbiased decisions
            assert len(combined_predictions) == 60

            subject_nested_accuracies[n_channels] = float(np.mean(combined_predictions))

    return (outer_fold_results, outer_predictions_by_size, subject_nested_accuracies, tied_outer_folds_by_size)
def save_greedy_nested_cv_results(results_rows, output_path):

    fieldnames = [
        "result_level",
        "subject",
        "outer_fold",
        "development_trials",
        "electrode_count",
        "selected_channels",
        "selection_method",
        "inner_cv_selection_accuracy",
        "inner_cv_selection_accuracy_percent",
        "selected_mean_correlation_margin",
        "tie_break_seed",
        "selection_window_seconds",
        "evaluation_window_seconds",
        "aad_accuracy",
        "aad_accuracy_percent",
        "n_evaluation_decisions",
        "outer_correct_predictions"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results_rows)

if __name__ == "__main__":

    target_channel_counts = [
        19,
        12,
        8,
        6,
        4,
        2
    ]

    # Confirm that all 19 requested around-ear electrodes exist in the dataset.
    first_subject_data = load_subject(1)
    available_channels = set(first_subject_data["channels"])
    missing_channels = [
        channel for channel in AROUND_EAR_NAMES
        if channel not in available_channels
    ]

    if missing_channels:
        raise ValueError(
            f"Missing around-ear channels in dataset: {missing_channels}"
        )

    print("Verified all 19 around-ear channels.")
    print("Starting exhaustive 2-channel search: 171 candidate pairs.")

    #One results file containing both detailed outer-fold results
    #and graph-ready subject-level summaries
    output_directory = Path(
        "results/greedy_selection"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory
        / "around_ear_linear_aad_greedy_nested_cv_results.csv"
    )

    results_rows = []

    #Run complete around-ear nested CV independently for all 15 participants
    for subject_number in range(1, 16):

        print()
        print("#" * 80)
        print("STARTING SUBJECT", subject_number)
        print("#" * 80)

        (
            outer_fold_results,
            outer_predictions_by_size,
            subject_nested_accuracies,
            tied_outer_folds_by_size
        ) = run_subject_nested_cv(
            subject_number,
            target_channel_counts=target_channel_counts
        )

        #----------------------------------------------------------
        #SAVE DETAILED OUTER-FOLD RESULTS
        #----------------------------------------------------------

        for fold_result in outer_fold_results:

            outer_fold_number = (
                fold_result["outer_test_trial"] + 1
            )

            development_trials = ";".join(
                str(trial_index + 1)
                for trial_index
                in fold_result["development_trial_indices"]
            )

            for n_channels in target_channel_counts:

                target_result = (
                    fold_result[
                        "target_results"
                    ][n_channels]
                )

                outer_predictions = (
                    target_result[
                        "outer_correct_predictions"
                    ]
                )

                assert len(outer_predictions) == 10

                results_rows.append({
                    "result_level": "outer_fold",
                    "subject": subject_number,
                    "outer_fold": outer_fold_number,
                    "development_trials": development_trials,
                    "electrode_count": n_channels,
                    "selected_channels": ";".join(
                        target_result[
                            "selected_configuration"
                        ]
                    ),
                    "selection_method":
                        target_result[
                            "selection_method"
                        ],
                    "inner_cv_selection_accuracy":
                        target_result[
                            "inner_cv_selection_accuracy"
                        ],
                    "inner_cv_selection_accuracy_percent":
                        target_result[
                            "inner_cv_selection_accuracy"
                        ] * 100,
                    "selected_mean_correlation_margin":
                        target_result[
                            "selected_mean_correlation_margin"
                        ],
                    "tie_break_seed":
                        target_result[
                            "tie_break_seed"
                        ],
                    "selection_window_seconds": 30,
                    "evaluation_window_seconds": 60,
                    "aad_accuracy":
                        target_result[
                            "outer_accuracy"
                        ],
                    "aad_accuracy_percent":
                        target_result[
                            "outer_accuracy"
                        ] * 100,
                    "n_evaluation_decisions":
                        len(outer_predictions),
                    "outer_correct_predictions":
                        ";".join(
                            "1" if prediction else "0"
                            for prediction
                            in outer_predictions
                        )
                })

        #----------------------------------------------------------
        #SAVE GRAPH-READY SUBJECT-LEVEL RESULTS
        #----------------------------------------------------------

        print()
        print("=" * 70)
        print(
            "SUBJECT",
            subject_number,
            "FINAL NESTED-CV SUMMARY"
        )
        print("=" * 70)

        for n_channels in target_channel_counts:

            accuracy = (
                subject_nested_accuracies[n_channels]
            )

            n_decisions = len(
                outer_predictions_by_size[n_channels]
            )

            #Six outer folds × ten 60-s decisions
            assert accuracy is not None
            assert n_decisions == 60

            print()
            print(n_channels, "channels")

            print(
                "   Subject-level nested-CV accuracy:",
                round(accuracy * 100, 2),
                "%"
            )

            print(
                "   Number of unbiased outer-test decisions:",
                n_decisions
            )

            results_rows.append({
                "result_level": "subject_summary",
                "subject": subject_number,
                "outer_fold": "",
                "development_trials": "",
                "electrode_count": n_channels,
                "selected_channels": "",
                "selection_method": "",
                "inner_cv_selection_accuracy": "",
                "inner_cv_selection_accuracy_percent": "",
                "selected_mean_correlation_margin": "",
                "tie_break_seed": "",
                "selection_window_seconds": 30,
                "evaluation_window_seconds": 60,
                "aad_accuracy": accuracy,
                "aad_accuracy_percent": accuracy * 100,
                "n_evaluation_decisions": n_decisions,
                "outer_correct_predictions": ""
            })

        # ----------------------------------------------------------
        # SAVE RESULTS AFTER EACH SUBJECT
        # ----------------------------------------------------------

        save_greedy_nested_cv_results(
            results_rows,
            output_path
        )

        print(f"\nResults saved to: {output_path}")