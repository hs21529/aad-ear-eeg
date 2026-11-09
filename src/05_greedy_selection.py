import numpy as np
from itertools import combinations

from ear_aad_utils import (
    IN_EAR_NAMES,
    load_subject,
    N_TRIALS
)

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

    #Evaluate SAME candidate configuration five times; each development trial becomes inner validation trial once
    for inner_test_index in range(len(prepared_trials)):
        (fold_accuracy, correct_predictions) = evaluate_fold(prepared_trials, inner_test_index, fs, decision_window_seconds = decision_window_seconds)

        all_correct_predictions.extend(correct_predictions)

    #Combine all inner-validation decisions into one score for this candidate configuration
    candidate_accuracy = np.mean(all_correct_predictions)

    if decision_window_seconds == 30:
        assert len(all_correct_predictions) == 100

    return candidate_accuracy, all_correct_predictions

#Evaluate every possible 2-electrode starting pair using the same inner CV
#Return pair with highest development-set accuracy
def select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=30):
    #Generate all possible 2-electrode combinations combinations from the 12 in-ear electrodes
    candidate_pairs = list(combinations(IN_EAR_NAMES, 2))

    #12 choose 2 = 66 possible pairs
    assert len(candidate_pairs) == 66

    best_pairs = []
    best_accuracy = -1.0
    candidate_results = []

    for pair_index, candidate_pair in enumerate(candidate_pairs):
        #Convert tuple returned by combinations() into channel-name list expected by decoder
        candidate_pair = list(candidate_pair)

        candidate_accuracy, correct_predictions = score_candidate_inner_cv(subject_data, development_trial_indices, candidate_pair, decision_window_seconds=decision_window_seconds)

        candidate_results.append({"channels":candidate_pair, "accuracy": candidate_accuracy, "correct_predictions": correct_predictions})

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
        remaining_channels = [channel for channel in IN_EAR_NAMES if channel not in selected_channels]

        for new_channel in remaining_channels:
            candidate_config = selected_channels + [new_channel]
            #Put channels into fixed canonical order so the same configuration reached through different paths is recognized as identical
            candidate_config = [channel for channel in IN_EAR_NAMES if channel in candidate_config]

            if candidate_config not in candidate_configurations:
                candidate_configurations.append(candidate_config)

    best_configurations = []
    best_accuracy = -1.0
    candidate_results = []

    for candidate_index, candidate_config in enumerate(candidate_configurations):
        candidate_accuracy, correct_predictions = score_candidate_inner_cv(subject_data, development_trial_indices, candidate_config, decision_window_seconds=decision_window_seconds)

        candidate_results.append({"channels": candidate_config, "accuracy": candidate_accuracy, "correct_predictions": correct_predictions})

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

def run_greedy_selection(subject_data, development_trial_indices, decision_window_seconds = 30):
    selection_history = {}

    #Exhaustively evaluate every possible 2-electrode pair
    (best_configurations, best_accuracy, candidate_results) = select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=decision_window_seconds)

    selection_history[2] = {"best_configurations": best_configurations, "best_accuracy": best_accuracy, "candidate_results": candidate_results}

    print()
    print("Selected", 2, "channels:", best_configurations, "->", round(best_accuracy * 100, 2), "%")

    #Add one electrode at a time
    for n_channels in range(3, len(IN_EAR_NAMES) + 1):
        print()
        print("Selecting best", n_channels,"-channel configuration(s)...")

        (best_configurations, best_accuracy, candidate_results) = select_best_next_electrode(subject_data, development_trial_indices, best_configurations, decision_window_seconds=decision_window_seconds)

        selection_history[n_channels] = {"best_configurations": best_configurations, "best_accuracy": best_accuracy, "candidate_results": candidate_results}

        print("Selected", n_channels, "channels:", best_configurations, "->", round(best_accuracy * 100, 2), "%")

    return selection_history

if __name__ == "__main__":
    #Test nested inner CV for Subject 1, outer fold 1
    subject_number = 1
    subject_data = load_subject(subject_number)

    #Python index 0 = Trial 1
    outer_test_trial_index = 0

    #Use every trial except untouched outer test trial as development data
    development_trial_indices = [trial_index for trial_index in range(N_TRIALS) if trial_index != outer_test_trial_index]

    print("Outer test trial:", outer_test_trial_index + 1)

    print("Development trials:", [trial_index + 1 for trial_index in development_trial_indices])

    selection_history = run_greedy_selection(subject_data, development_trial_indices, decision_window_seconds=30)

    print()
    print("GREEDY SELECTION")

    for n_channels in range(2, len(IN_EAR_NAMES) + 1):
        result = selection_history[n_channels]

        print()
        print(n_channels, "channels ->", round(result["best_accuracy"] * 100, 2), "%")

        for configuration in result["best_configurations"]:
            print("   ", configuration)

    # print()
    # print("Prediction-vector comparison:")

    # for configuration, predictions in best_three_prediction_vectors:
    #     compare_config_predictions("Best 2-channel", best_pair_predictions, "3-channel " + str(configuration), predictions)

    # compare_config_predictions("Best 2-channel", best_pair_predictions, "Best 4-channel", best_four_predictions)

    # print()
    # print("Correlation-margin comparison:")

    # best_pair_margins = get_inner_cv_margins(
    #     subject_data,
    #     development_trial_indices,
    #     best_pairs[0],
    #     decision_window_seconds=30
    # )

    # for configuration in best_three_configurations:
    #     three_channel_margins = get_inner_cv_margins(
    #         subject_data,
    #         development_trial_indices,
    #         configuration,
    #         decision_window_seconds=30
    #     )

    #     compare_margin_vectors(
    #         "Best 2-channel",
    #         best_pair_margins,
    #         "3-channel " + str(configuration),
    #         three_channel_margins
    #     )

    # best_four_margins = get_inner_cv_margins(
    #     subject_data,
    #     development_trial_indices,
    #     best_four_configurations[0],
    #     decision_window_seconds=30
    # )

    # compare_margin_vectors(
    #     "Best 2-channel",
    #     best_pair_margins,
    #     "Best 4-channel",
    #     best_four_margins
    # )

        