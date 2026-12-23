# Reproduces the published 19-channel around-ear Ear-SAAD linear AAD baseline
# using participant-specific leave-one-trial-out cross-validation.
# Saves 60-second decoding accuracy results in:
# results/baseline/around_ear_linear_aad.csv
#
# Note: sklearn.covariance.LedoitWolf is used as an approximation
# of the published decoder's regularization procedure.

from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


# ---------------------------------------------------------
# AROUND-EAR ELECTRODE CONFIGURATION
# ---------------------------------------------------------

# IMPORTANT: Replace these with the exact 19 around-ear
# channel labels stored in the MATLAB dataset.
#
# There are 9 electrodes around the left ear and 10
# around the right ear.

AROUND_EAR_NAMES = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5",
    "cEL6", "cEL7", "cEL8", "cEL9",
    "cER1", "cER2", "cER3", "cER4", "cER5",
    "cER6", "cER7", "cER8", "cER9", "cER10"
]


# ---------------------------------------------------------
# LOAD PARTICIPANT DATA
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# BUILD LAGGED EEG MATRIX
# ---------------------------------------------------------

def build_lagged_matrix(eeg, lags):

    n_samples = eeg.shape[0]
    n_channels = eeg.shape[1]
    n_lags = len(lags)

    n_features = n_channels * n_lags

    X = np.zeros(
        (n_samples, n_features),
        dtype=eeg.dtype
    )

    # Build matrix channel-by-channel
    for channel_index in range(n_channels):

        for lag_index, lag in enumerate(lags):

            column_index = (
                channel_index * n_lags
                + lag_index
            )

            if lag == 0:

                X[:, column_index] = eeg[:, channel_index]

            else:

                X[:-lag, column_index] = eeg[lag:, channel_index]

    return X


# ---------------------------------------------------------
# PREPARE INDIVIDUAL TRIAL
# ---------------------------------------------------------

def prepare_trial(
    subject_data,
    trial_index,
    selected_channel_names,
    lag_start_ms=0,
    lag_end_ms=400
):

    fs = subject_data["fs"]
    channels = subject_data["channels"]
    eeg_trials = subject_data["eegTrials"]
    envelopes = subject_data["envelopes"]
    att_speaker = subject_data["attSpeaker"]

    # Map channel names to column positions
    channel_to_index = {
        channel: i
        for i, channel in enumerate(channels)
    }

    # Verify all requested channels exist
    missing_channels = [
        channel
        for channel in selected_channel_names
        if channel not in channel_to_index
    ]

    if missing_channels:
        raise ValueError(
            f"Missing around-ear channels: {missing_channels}"
        )

    # Select channels in requested order
    selected_channel_indices = [
        channel_to_index[channel]
        for channel in selected_channel_names
    ]

    # Extract EEG from selected electrodes
    trial_eeg = eeg_trials[trial_index]

    selected_eeg = trial_eeg[
        :,
        selected_channel_indices
    ]

    # Replace rejected samples with zero
    selected_eeg_clean = np.nan_to_num(
        selected_eeg,
        nan=0.0
    )

    # Convert lag range to samples
    lag_start_samples = int(lag_start_ms / 1000 * fs)
    lag_end_samples = int(lag_end_ms / 1000 * fs)

    lags = np.arange(
        lag_start_samples,
        lag_end_samples + 1
    )

    # Construct lagged EEG matrix
    X = build_lagged_matrix(
        selected_eeg_clean,
        lags
    )

    # Get competing speech envelopes
    trial_envelopes = envelopes[trial_index]

    # Identify attended speaker
    attended_column = int(
        att_speaker[trial_index]
    ) - 1

    # Sanity checks
    assert attended_column in [0, 1]

    assert X.shape[0] == trial_envelopes.shape[0]

    assert X.shape[1] == (
        len(selected_channel_names) * len(lags)
    )

    assert not np.isnan(X).any()

    assert not np.isnan(trial_envelopes).any()

    return (
        X,
        trial_envelopes,
        attended_column,
        lags
    )


# ---------------------------------------------------------
# TRAIN LINEAR STIMULUS RECONSTRUCTION DECODER
# ---------------------------------------------------------

def train_linear_decoder(
    training_eeg_matrix,
    training_attended_envelope
):

    n_training_samples = training_eeg_matrix.shape[0]

    # Estimate regularized EEG feature covariance
    covariance_estimator = LedoitWolf(
        assume_centered=False,
        store_precision=False
    )

    covariance_estimator.fit(training_eeg_matrix)

    eeg_feature_covariance = (
        covariance_estimator.covariance_
    )

    # Calculate EEG-speech cross-covariance
    eeg_speech_cross_covariance = (
        training_eeg_matrix.T
        @ training_attended_envelope
    ) / n_training_samples

    # Calculate decoder weights
    decoder_weights = np.linalg.solve(
        eeg_feature_covariance,
        eeg_speech_cross_covariance
    )

    return decoder_weights


# ---------------------------------------------------------
# EVALUATE ONE LEAVE-ONE-TRIAL-OUT FOLD
# ---------------------------------------------------------

def evaluate_fold(
    prepared_trials,
    test_trial_index,
    fs,
    decision_window_seconds=60
):

    n_trials = len(prepared_trials)

    # All trials except held-out trial
    training_trial_indices = [
        trial_index
        for trial_index in range(n_trials)
        if trial_index != test_trial_index
    ]

    # Combine training EEG matrices
    training_eeg_matrix = np.vstack([
        prepared_trials[trial_index][0]
        for trial_index in training_trial_indices
    ])

    # Extract attended speech envelopes
    training_attended_envelopes = []

    for trial_index in training_trial_indices:

        trial_envelopes = prepared_trials[trial_index][1]

        attended_column = prepared_trials[trial_index][2]

        attended_envelope = trial_envelopes[
            :, attended_column
        ]

        training_attended_envelopes.append(
            attended_envelope
        )

    training_attended_envelope = np.concatenate(
        training_attended_envelopes
    )

    # Train decoder
    decoder_weights = train_linear_decoder(
        training_eeg_matrix,
        training_attended_envelope
    )

    # Retrieve held-out trial
    test_eeg_matrix = prepared_trials[test_trial_index][0]

    test_speech_envelopes = prepared_trials[test_trial_index][1]

    true_attended_column = prepared_trials[test_trial_index][2]

    # Reconstruct speech envelope
    reconstructed_envelope = (
        test_eeg_matrix @ decoder_weights
    )

    # Determine decision window size
    samples_per_window = int(
        decision_window_seconds * fs
    )

    n_decision_windows = (
        len(reconstructed_envelope) // samples_per_window
    )

    correct_predictions = []

    for window_index in range(n_decision_windows):

        window_start = (
            window_index * samples_per_window
        )

        window_end = (
            window_start + samples_per_window
        )

        reconstructed_window = reconstructed_envelope[
            window_start:window_end
        ]

        speaker_1_window = test_speech_envelopes[
            window_start:window_end, 0
        ]

        speaker_2_window = test_speech_envelopes[
            window_start:window_end, 1
        ]

        # Calculate Pearson correlations
        speaker_1_correlation = np.corrcoef(
            reconstructed_window,
            speaker_1_window
        )[0, 1]

        speaker_2_correlation = np.corrcoef(
            reconstructed_window,
            speaker_2_window
        )[0, 1]

        # Predict attended speaker
        if speaker_1_correlation > speaker_2_correlation:

            predicted_attended_column = 0

        else:

            predicted_attended_column = 1

        prediction_correct = (
            predicted_attended_column == true_attended_column
        )

        correct_predictions.append(prediction_correct)

    fold_accuracy = np.mean(correct_predictions)

    return fold_accuracy, correct_predictions


# ---------------------------------------------------------
# EVALUATE ONE PARTICIPANT
# ---------------------------------------------------------

def evaluate_subject(
    project_root,
    subject_number,
    selected_channel_names,
    decision_window_seconds=60
):

    subject_data = load_subject(
        project_root,
        subject_number
    )

    fs = subject_data["fs"]
    n_trials = len(subject_data["eegTrials"])

    assert fs == 20
    assert n_trials == 6

    # Prepare all six trials
    prepared_trials = []

    for trial_index in range(n_trials):

        X_trial, envelopes_trial, attended_column, lags = (
            prepare_trial(
                subject_data,
                trial_index,
                selected_channel_names=selected_channel_names
            )
        )

        prepared_trials.append(
            (X_trial, envelopes_trial, attended_column)
        )

    fold_accuracies = []
    all_correct_predictions = []

    # Six leave-one-trial-out folds
    for test_trial_index in range(n_trials):

        fold_accuracy, correct_predictions = evaluate_fold(
            prepared_trials,
            test_trial_index,
            fs,
            decision_window_seconds=decision_window_seconds
        )

        fold_accuracies.append(fold_accuracy)

        all_correct_predictions.extend(correct_predictions)

    # Six trials x ten 60-second windows = 60 decisions
    assert len(all_correct_predictions) == 60

    subject_accuracy = np.mean(
        all_correct_predictions
    )

    return (
        subject_accuracy,
        fold_accuracies,
        all_correct_predictions
    )


# ---------------------------------------------------------
# RUN FULL 19-CHANNEL AROUND-EAR BASELINE
# ---------------------------------------------------------

project_root = Path(__file__).resolve().parents[1]

# Verify electrode configuration
if len(AROUND_EAR_NAMES) != 19:
    raise ValueError(
        "AROUND_EAR_NAMES must contain exactly 19 channel labels."
    )

# Store participant accuracies
subject_accuracies = []

baseline_results = []

for subject_number in range(1, 16):

    subject_accuracy, fold_accuracies, correct_predictions = (
        evaluate_subject(
            project_root,
            subject_number,
            selected_channel_names=AROUND_EAR_NAMES,
            decision_window_seconds=60
        )
    )

    subject_accuracies.append(subject_accuracy)

    baseline_results.append(
        {
            "subject": subject_number,
            "model": "linear",
            "montage": "full around ear",
            "channel_count": len(AROUND_EAR_NAMES),
            "decision_window_s": 60,
            "preprocessing": "published_preprocessed",
            "correct_decisions": sum(correct_predictions),
            "total_decisions": len(correct_predictions),
            "accuracy": subject_accuracy
        }
    )

    print(
        "Subject",
        subject_number,
        "60-second AAD accuracy:",
        round(subject_accuracy * 100, 2),
        "%"
    )


# ---------------------------------------------------------
# SAVE BASELINE RESULTS
# ---------------------------------------------------------

baseline_results_df = pd.DataFrame(
    baseline_results
)

baseline_results_path = (
    project_root
    / "results"
    / "baseline"
    / "around_ear_linear_aad.csv"
)

baseline_results_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

baseline_results_df.to_csv(
    baseline_results_path,
    index=False
)

print(
    "Baseline results saved to:",
    baseline_results_path
)

print()

# Calculate group accuracy
group_accuracy = baseline_results_df["accuracy"].mean()

print(
    "Mean 19-channel around-ear 60-second AAD accuracy:",
    round(group_accuracy * 100, 2),
    "%"
)

print()

print("Geirnaert et al. (2025) published around-ear accuracy: 67.22%")

print(
    "Difference from published result:",
    round(group_accuracy * 100 - 67.22, 2),
    "percentage points"
)

baseline_results_df = pd.DataFrame(baseline_results)

baseline_results_path = (
    project_root
    / "results"
    / "baseline"
    / "around_ear_linear_aad.csv"
)

baseline_results_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

baseline_results_df.to_csv(
    baseline_results_path,
    index=False
)

print("Baseline results saved to:", baseline_results_path)