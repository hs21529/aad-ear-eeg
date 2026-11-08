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

    return candidate_accuracy

#Evaluate every possible 2-electrode starting pair using the same inner CV
#Return pair with highest development-set accuracy
def select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=30):
    #Generate all possible 2-electrode combinations combinations from the 12 in-ear electrodes
    candidate_pairs = list(combinations(IN_EAR_NAMES, 2))

    #12 choose 2 = 66 possible pairs
    assert len(candidate_pairs) == 66

    best_pair = None
    best_accuracy = -1.0
    candidate_results = []

    for pair_index, candidate_pair in enumerate(candidate_pairs):
        #Convert tuple returned by combinations() into channel-name list expected by decoder
        candidate_pair = list(candidate_pair)

        candidate_accuracy = score_candidate_inner_cv(subject_data, development_trial_indices, candidate_pair, decision_window_seconds=decision_window_seconds)

        candidate_results.append({"channels":candidate_pair, "accuracy": candidate_accuracy})

        print("Pair", pair_index + 1, "of", len(candidate_pairs), candidate_pair, "->", round(candidate_accuracy * 100, 2), "%")

        #Only compare configurations AFTER this candidate completed all five inner folds
        if candidate_accuracy > best_accuracy: 
            best_accuracy = candidate_accuracy
            best_pair = candidate_pair

    return best_pair, best_accuracy, candidate_accuracy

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

    best_pair, best_pair_accuracy, pair_results = select_best_starting_pair(subject_data, development_trial_indices, decision_window_seconds=30)

    print()
    print("Best starting pair:", best_pair)

    print("Best pair inner-CV accuracy:", round(best_pair_accuracy * 100, 2), "%")