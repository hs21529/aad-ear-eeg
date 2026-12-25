import numpy as np

from src.dataset_utils import (
    load_subject,
    AROUND_EAR_NAMES,
    N_TRIALS
)

from src.linear_aad import (
    prepare_trial,
    reconstruct_fold,
    evaluate_fold
)

from src.evaluation_utils import (
    evaluate_multiple_windows
)

from src.experiment_utils import (
    BASELINE_EVALUATION_WINDOWS_S
)


# Load Subject 1
subject_data = load_subject(1)

fs = subject_data["fs"]

# Prepare all six trials using all 19 electrodes
prepared_trials = []

for trial_index in range(N_TRIALS):

    X, envelopes, attended_column, lags = (
        prepare_trial(
            subject_data,
            trial_index,
            AROUND_EAR_NAMES
        )
    )

    prepared_trials.append(
        (X, envelopes, attended_column)
    )


# Test the first outer fold
test_trial_index = 0

(
    reconstructed_envelope,
    test_speech_envelopes,
    true_attended_column
) = reconstruct_fold(
    prepared_trials,
    test_trial_index
)


# Check reconstructed signal dimensions
assert reconstructed_envelope.shape == (12000,)

assert test_speech_envelopes.shape == (
    12000, 2
)

assert true_attended_column in (0, 1)

assert np.isfinite(
    reconstructed_envelope
).all()


# Evaluate multiple decision windows
results = evaluate_multiple_windows(
    reconstructed_envelope,
    test_speech_envelopes,
    true_attended_column,
    fs,
    BASELINE_EVALUATION_WINDOWS_S
)


# Print results
for window, window_results in results.items():

    accuracy = (
        window_results["accuracy"] * 100
    )

    n_decisions = window_results["n_decisions"]

    n_invalid = sum(
        not valid
        for valid in
        window_results["valid_predictions"]
    )

    print(
        f"{window} s | "
        f"Accuracy: {accuracy:.2f}% | "
        f"Decisions: {n_decisions} | "
        f"Invalid: {n_invalid}"
    )


# Compare the wrapper with direct evaluation
wrapper_accuracy, wrapper_predictions = (
    evaluate_fold(
        prepared_trials,
        test_trial_index,
        fs,
        decision_window_seconds=2
    )
)

assert np.isclose(
    wrapper_accuracy,
    results[2]["accuracy"]
)

assert wrapper_predictions == (
    results[2]["correct_predictions"]
)

print("Wrapper equivalence test passed.")