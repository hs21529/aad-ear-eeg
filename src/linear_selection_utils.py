import numpy as np

from src.dataset_utils import (
    N_TRIALS,
    SAMPLING_RATE_HZ
)

from src.experiment_utils import (
    LINEAR_LAG_START_MS,
    LINEAR_LAG_END_MS,
    GREEDY_SELECTION_WINDOW_S,
    GREEDY_EVALUATION_WINDOWS_S
)

from src.linear_aad import (
    prepare_trial,
    fit_prepared_trials,
    reconstruct_fold
)

from src.evaluation_utils import (
    evaluate_reconstruction,
    evaluate_multiple_windows
)

def prepare_trials_for_montage(
    subject_data,
    selected_channel_names,
    trial_indices
):

    prepared_trials = []

    for trial_index in trial_indices:

        X_trial, envelopes_trial, attended_column, lags = (
            prepare_trial(
                subject_data,
                trial_index,
                selected_channel_names=selected_channel_names,
                lag_start_ms=LINEAR_LAG_START_MS,
                lag_end_ms=LINEAR_LAG_END_MS
            )
        )

        prepared_trials.append(
            (X_trial, envelopes_trial, attended_column)
        )

    assert len(prepared_trials) == len(trial_indices)

    return prepared_trials

def score_candidate_inner_cv(
    subject_data,
    development_trial_indices,
    selected_channel_names,
    weight_cache
):

    fs = int(subject_data["fs"])

    assert fs == SAMPLING_RATE_HZ

    assert len(development_trial_indices) == N_TRIALS - 1

    selected_channel_names = tuple(
        selected_channel_names
    )

    development_trial_indices = tuple(
        sorted(development_trial_indices)
    )

    prepared_trials = prepare_trials_for_montage(
        subject_data,
        selected_channel_names,
        development_trial_indices
    )

    prepared_by_index = dict(
        zip(development_trial_indices, prepared_trials)
    )

    all_correct_predictions = []
    all_correlation_margins = []

    for inner_validation_index in development_trial_indices:

        training_trial_indices = tuple(
            trial_index
            for trial_index in development_trial_indices
            if trial_index != inner_validation_index
        )

        cache_key = (
            selected_channel_names,
            training_trial_indices
        )

        if cache_key not in weight_cache:

            training_trials = [
                prepared_by_index[trial_index]
                for trial_index in training_trial_indices
            ]

            weight_cache[cache_key] = fit_prepared_trials(
                training_trials
            )

        decoder_weights = weight_cache[cache_key]

        X_validation, envelopes_validation, attended_column = (
            prepared_by_index[inner_validation_index]
        )

        reconstructed_envelope = (
            X_validation @ decoder_weights
        )

        results = evaluate_reconstruction(
            reconstructed_envelope,
            envelopes_validation,
            attended_column,
            fs,
            decision_window_seconds=GREEDY_SELECTION_WINDOW_S,
            legacy_behavior=False
        )

        all_correct_predictions.extend(
            results["correct_predictions"]
        )

        all_correlation_margins.extend(
            results["correlation_margins"]
        )

    margins = np.asarray(
        all_correlation_margins,
        dtype=float
    )

    margins = np.where(
        np.isfinite(margins),
        margins,
        0.0
    )

    n_decisions = len(all_correct_predictions)

    expected_decisions = sum(
        trial[0].shape[0]
        // int(GREEDY_SELECTION_WINDOW_S * fs)
        for trial in prepared_trials
    )

    assert n_decisions == expected_decisions
    assert len(margins) == n_decisions

    correct_decisions = int(
        np.sum(all_correct_predictions)
    )

    return {
        "channels": selected_channel_names,
        "accuracy": correct_decisions / n_decisions,
        "correct_decisions": correct_decisions,
        "total_decisions": n_decisions,
        "mean_correlation_margin": float(
            np.mean(margins)
        )
    }

def evaluate_outer_fold(
    prepared_trials,
    outer_test_trial_index,
    fs,
    decision_windows_seconds=GREEDY_EVALUATION_WINDOWS_S
):

    assert len(prepared_trials) == N_TRIALS

    (
        reconstructed_envelope,
        test_speech_envelopes,
        true_attended_column
    ) = reconstruct_fold(
        prepared_trials,
        outer_test_trial_index
    )

    results_by_window = evaluate_multiple_windows(
        reconstructed_envelope,
        test_speech_envelopes,
        true_attended_column,
        fs,
        decision_windows_seconds,
        legacy_behavior=False
    )

    return results_by_window

def get_fold_metrics(results):

    correct_predictions = np.asarray(
        results["correct_predictions"],
        dtype=bool
    )

    predicted_speakers = np.asarray(
        results["predicted_speakers"]
    )

    n_decisions = len(correct_predictions)

    assert len(predicted_speakers) == n_decisions
    assert n_decisions > 0

    correct_decisions = int(
        np.sum(correct_predictions)
    )

    return {
        "correct_decisions": correct_decisions,
        "total_decisions": n_decisions,
        "undecided_decisions": int(
            np.sum(predicted_speakers == -1)
        ),
        "accuracy": correct_decisions / n_decisions
    }