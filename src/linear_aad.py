#Reusable linear auditory attention decoding functions (including CAR, Frobenius normalization, NaN-to-zero, 0-400 ms lags) for Ear-SAAD analyses
#Contains validated preprocessing-to-decoder pipeline used by both 12-channel in-ear baseline reproduction and selected reduced-electrode configurations
#Designed to keep decoder logic identical across experiments and avoid duplicating code that could introduce methodological differences

import numpy as np
from sklearn.covariance import LedoitWolf
from src.montage_preprocessing import preprocess_montage
from src.evaluation_utils import evaluate_reconstruction

#Reusable function that can be used to create a lagged EEG matrix for any trial
def build_lagged_matrix(eeg, lags):
    n_samples = eeg.shape[0]
    n_channels = eeg.shape[1]
    n_lags = len(lags)

    n_features = n_channels * n_lags

    #Create matrix of zeros so future EEG lag values that extend beyond the trial remain zero-padded
    X = np.zeros(
        (n_samples, n_features),
        dtype=eeg.dtype
    )

    #Build X channel-by-channel
    #Column order: channel 1 at all lags | channel 2 at all lags | ...
    for channel_index in range(n_channels):
        for lag_index, lag in enumerate(lags):
            column_index = (
                channel_index * n_lags
                + lag_index
            )

            if lag == 0:
                #At 0 ms, no shifting is needed
                X[:, column_index] = eeg[:, channel_index]

            else:
                #For a positive lag, use EEG occurring AFTER the corresponding speech-envelope time point
                X[:-lag, column_index] = eeg[lag:, channel_index]

    return X


#Reusable function that can be used to prepare data for linear decoding for any participant/trial
#Returns lagged EEG matrix, two speech envelopes, attended envelope column, and lag sample offsets
def prepare_trial(
    subject_data,
    trial_index,
    selected_channel_names,
    lag_start_ms=0,
    lag_end_ms=400
):
    #Get variables belonging to this participant
    fs = subject_data["fs"]
    channels = subject_data["channels"]
    eeg_trials = subject_data["eegTrials"]
    envelopes = subject_data["envelopes"]
    att_speaker = subject_data["attSpeaker"]

    #Map channel names to their column positions
    channel_to_index = {
        channel: i
        for i, channel in enumerate(channels)
    }

    #Select channels in exactly the order requested
    selected_channel_indices = [
        channel_to_index[channel]
        for channel in selected_channel_names
    ]

    #Get EEG for this trial and selected electrode set
    trial_eeg = eeg_trials[trial_index]

    selected_eeg = trial_eeg[
        :,
        selected_channel_indices
    ]

    #Apply montage-specific CAR, trial-wise Frobenius normalization, and final NaN-to-zero conversion before decoding
    selected_eeg_preprocessed = preprocess_montage(selected_eeg)

    assert not np.isnan(selected_eeg_preprocessed).any()

    preprocessed_frobenius_norm = np.sqrt(np.sum(selected_eeg_preprocessed ** 2))

    assert (np.isclose(preprocessed_frobenius_norm, 1.0) or np.isclose(preprocessed_frobenius_norm, 0.0))

    #Convert lag range in milliseconds to sample offsets
    lag_start_samples = int(
        lag_start_ms / 1000 * fs
    )

    lag_end_samples = int(
        lag_end_ms / 1000 * fs
    )

    lags = np.arange(
        lag_start_samples,
        lag_end_samples + 1
    )

    #Construct block-Hankel EEG matrix
    X = build_lagged_matrix(
        selected_eeg_preprocessed,
        lags
    )

    #Get the two competing speech envelopes
    trial_envelopes = envelopes[
        trial_index
    ]

    #Ear-SAAD stores speaker labels as 1 or 2
    #Python columns are 0 or 1
    attended_column = int(
        att_speaker[trial_index]
    ) - 1

    #Sanity checks
    assert attended_column in [0, 1]

    assert X.shape[0] == trial_envelopes.shape[0]

    assert X.shape[1] == len(selected_channel_names) * len(lags)

    assert not np.isnan(X).any()

    assert not np.isnan(trial_envelopes).any()

    return (
        X,
        trial_envelopes,
        attended_column,
        lags
    )

#Train Ear-SAAD linear stimulus reconstruction decoder
def train_linear_decoder(training_eeg_matrix, training_attended_envelope):
    n_training_samples = training_eeg_matrix.shape[0]

    #Estimate regularized EEG feature covariance
    covariance_estimator = LedoitWolf(assume_centered = False, store_precision = False)

    covariance_estimator.fit(training_eeg_matrix)

    eeg_feature_covariance = (covariance_estimator.covariance_)

    #Calculate EEG-speech cross covariance
    eeg_speech_cross_covariance = (training_eeg_matrix.T @ training_attended_envelope) / n_training_samples

    #Solve for decoder weights
    try: 
        decoder_weights = np.linalg.solve(eeg_feature_covariance, eeg_speech_cross_covariance)
    except np.linalg.LinAlgError:
        #Handle singular covariance matrices
        decoder_weights = (np.linalg.pinv(eeg_feature_covariance) @ eeg_speech_cross_covariance)

    return decoder_weights

#train on development trials and reconstruct speech from the held-out trial
def reconstruct_fold(prepared_trials, test_trial_index):
    n_trials = len(prepared_trials)

    assert n_trials >= 2
    assert 0 <= test_trial_index < n_trials

    #Identify all training trials
    training_trial_indices = [trial_index for trial_index in range(n_trials) if trial_index != test_trial_index]

    #Combine EEG matrices from the training trials
    training_eeg_matrix = np.vstack([prepared_trials[trial_index][0] for trial_index in training_trial_indices])

    #Collect attended speech envelopes
    training_attended_envelopes = []

    for trial_index in training_trial_indices:
        trial_envelopes = (prepared_trials[trial_index][1])
        attended_column = (prepared_trials[trial_index][2])
        attended_envelope = (trial_envelopes[:, attended_column])
        training_attended_envelopes.append(attended_envelope)

    #Combine training speech envelopes
    training_attended_envelope = np.concatenate(training_attended_envelopes)

    assert len(training_attended_envelopes) == len(training_trial_indices)
    assert training_eeg_matrix.shape[0] == (training_attended_envelope.shape[0]), "EEG and speech training sample counts do not match"

    #Train the decoder
    decoder_weights = train_linear_decoder(training_eeg_matrix, training_attended_envelope)

    #Retrieve the held-out trial
    test_eeg_matrix = (prepared_trials[test_trial_index][0])

    test_speech_envelopes = (prepared_trials[test_trial_index][1])

    true_attended_column = (prepared_trials[test_trial_index][2])

    #Reconstruct the attended speech envelope
    reconstructed_envelope = (test_eeg_matrix @ decoder_weights)

    return (reconstructed_envelope, test_speech_envelopes, true_attended_column)

#Compatibility wrapper for existing linear decoding experiment scripts
def evaluate_fold(prepared_trials, test_trial_index, fs, decision_window_seconds = 60, return_margins = False, legacy_behavior = False):
    #train and reconstruct the held-out trial
    (reconstructed_envelope, test_speech_envelopes, true_attended_column) = reconstruct_fold(prepared_trials, test_trial_index) 

    #Evaluate the reconstructed envelope
    results = evaluate_reconstruction(reconstructed_envelope, test_speech_envelopes, true_attended_column, fs, decision_window_seconds, legacy_behavior = legacy_behavior)

    #Preserve the original function return format
    if return_margins:
        return (results["accuracy"], results["correct_predictions"], results["correlation_margins"])

    return (results["accuracy"], results["correct_predictions"])
