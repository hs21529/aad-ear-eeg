import numpy as np

from src.dataset_utils import (
    load_subject,
    AROUND_EAR_NAMES,
    N_TRIALS
)

from src import linear_aad as new_decoder

from tests import legacy_linear_aad as old_decoder

subject_data = load_subject(1)

fs = subject_data["fs"]

test_trial_index = 0

test_montages = {
    "19 electrodes": AROUND_EAR_NAMES,
    "2 electrodes": AROUND_EAR_NAMES[:2]
}

for montage_name, channels in test_montages.items():

    print("\nTesting:", montage_name)

    old_prepared_trials = []
    new_prepared_trials = []

    for trial_index in range(N_TRIALS):

        old_X, old_env, old_att, old_lags = (
            old_decoder.prepare_trial(
                subject_data,
                trial_index,
                channels
            )
        )

        new_X, new_env, new_att, new_lags = (
            new_decoder.prepare_trial(
                subject_data,
                trial_index,
                channels
            )
        )

        # Verify preprocessing and feature construction
        np.testing.assert_allclose(old_X, new_X)

        np.testing.assert_allclose(old_env, new_env)

        np.testing.assert_array_equal(
            old_lags,
            new_lags
        )

        assert old_att == new_att

        old_prepared_trials.append(
            (old_X, old_env, old_att)
        )

        new_prepared_trials.append(
            (new_X, new_env, new_att)
        )

    print("Preprocessing equivalence: PASSED")

    training_indices = [
        i for i in range(N_TRIALS)
        if i != test_trial_index
    ]

    training_X = np.vstack([
        new_prepared_trials[i][0]
        for i in training_indices
    ])

    training_y = np.concatenate([
        new_prepared_trials[i][1][
            :, new_prepared_trials[i][2]
        ]
        for i in training_indices
    ])

    old_weights = old_decoder.train_linear_decoder(
        training_X,
        training_y
    )

    new_weights = new_decoder.train_linear_decoder(
        training_X,
        training_y
    )

    np.testing.assert_allclose(
        old_weights,
        new_weights,
        rtol=1e-7,
        atol=1e-10
    )

    print("Decoder weight equivalence: PASSED")

    training_indices = [
        i for i in range(N_TRIALS)
        if i != test_trial_index
    ]

    training_X = np.vstack([
        new_prepared_trials[i][0]
        for i in training_indices
    ])

    training_y = np.concatenate([
        new_prepared_trials[i][1][
            :, new_prepared_trials[i][2]
        ]
        for i in training_indices
    ])

    old_weights = old_decoder.train_linear_decoder(
        training_X,
        training_y
    )

    new_weights = new_decoder.train_linear_decoder(
        training_X,
        training_y
    )

    np.testing.assert_allclose(
        old_weights,
        new_weights,
        rtol=1e-7,
        atol=1e-10
    )

    print("Decoder weight equivalence: PASSED")

    old_accuracy, old_predictions, old_margins = (
        old_decoder.evaluate_fold(
            old_prepared_trials,
            test_trial_index,
            fs,
            decision_window_seconds=60,
            return_margins=True
        )
    )

    new_accuracy, new_predictions, new_margins = (
        new_decoder.evaluate_fold(
            new_prepared_trials,
            test_trial_index,
            fs,
            decision_window_seconds=60,
            return_margins=True,
            legacy_behavior=True
        )
    )

    # Compare accuracy
    np.testing.assert_allclose(
        old_accuracy,
        new_accuracy
    )

    # Compare every individual prediction
    np.testing.assert_array_equal(
        old_predictions,
        new_predictions
    )

    # Compare every correlation margin
    np.testing.assert_allclose(
        old_margins,
        new_margins,
        rtol=1e-7,
        atol=1e-10,
        equal_nan=True
    )

    print("Accuracy equivalence: PASSED")
    print("Prediction equivalence: PASSED")
    print("Correlation margin equivalence: PASSED")

    print(f"Old accuracy: {old_accuracy * 100:.2f}%")
    print(f"New accuracy: {new_accuracy * 100:.2f}%")

    strict_accuracy, strict_predictions, strict_margins = (
        new_decoder.evaluate_fold(
            new_prepared_trials,
            test_trial_index,
            fs,
            decision_window_seconds=60,
            return_margins=True,
            legacy_behavior=False
        )
    )

    changed_decisions = np.sum(
        np.asarray(new_predictions)
        != np.asarray(strict_predictions)
    )

    print(
        f"Updated evaluation accuracy: "
        f"{strict_accuracy * 100:.2f}%"
    )

    print(
        "Decisions changed by updated policy:",
        changed_decisions
    )

print("\nALL HISTORICAL REGRESSION CHECKS PASSED.")