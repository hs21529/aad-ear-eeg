from pathlib import Path
from scipy.io import loadmat
import numpy as np
from sklearn.covariance import LedoitWolf

#Upper case variable name indicates values will be constant
IN_EAR_NAMES = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT",
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT"
]

#Reusable subject loader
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


#Working code below packaged into reusable function so that it can be used to create a lagged EEG matrix for any trial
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


#Working code below packaged into reusable function so that it can be used to
#prepare data for linear decoding for any participant/trial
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

    #Ear-SAAD marks rejected samples as NaN;
    #use zero for decoder input
    selected_eeg_clean = np.nan_to_num(
        selected_eeg,
        nan=0.0
    )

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
        selected_eeg_clean,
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

    #Estimate regularized EEG feature covariance using analytical Ledoit-Wolf estimator described by Ear-SAAD
    covariance_estimator = LedoitWolf(assume_centered = False, store_precision = False)

    covariance_estimator.fit(training_eeg_matrix)

    eeg_feature_covariance = covariance_estimator.covariance_

    #Calculate the relationship between each EEG feature and the attended speech envelope
    eeg_speech_cross_covariance = (training_eeg_matrix.T @ training_attended_envelope) / n_training_samples

    #Solve for the decoder weights that map EEG features to the reconstructed attended speech envelope
    decoder_weights = np.linalg.solve(eeg_feature_covariance, eeg_speech_cross_covariance)

    return decoder_weights

project_root = Path(__file__).resolve().parents[1]

#Start with Subject 1 only
subject_number = 1

#Load Subject 1 using reusable subject loader
subject_data = load_subject(
    project_root,
    subject_number
)

#Store sampling rate for later decoder evaluation
fs = subject_data["fs"]

#Get number of trials directly from dataset instead of hard-coding 6
n_trials = len(
    subject_data["eegTrials"]
)

print("Subject:", subject_number)
print("Sampling rate:", fs)
print("Number of trials:", n_trials)

print()

#Prepare all trials for Subject 1
prepared_trials = []

for trial_index in range(n_trials):

    X_trial, envelopes_trial, attended_column, lags = prepare_trial(
        subject_data,
        trial_index,
        selected_channel_names=IN_EAR_NAMES
    )

    #Store the information needed later for training/testing
    prepared_trials.append(
        (
            X_trial,
            envelopes_trial,
            attended_column
        )
    )

    print(
        "Trial",
        trial_index + 1,
        "| X:",
        X_trial.shape,
        "| envelopes:",
        envelopes_trial.shape,
        "| attended column:",
        attended_column
    )

print()

#Check expected Ear-SAAD in-ear decoder dimensions
#20 Hz + 0-400 ms lags --> 9 lags
#12 in-ear channels x 9 lags --> 108 EEG features
assert len(lags) == 9

for X_trial, envelopes_trial, attended_column in prepared_trials:
    assert X_trial.shape == (12000, 108)
    assert envelopes_trial.shape == (12000, 2)
    assert attended_column in [0, 1]

print("All Subject 1 trials prepared successfully")

print()

#Six-fold leave-one-trial-out cross validation
#Start with one fold (trials 1-5 for training, trial 6 for testing)
test_trial_index = 5

training_trial_indices = [
    i for i in range(n_trials)
    if i != test_trial_index
]

print("Training trials: ", [i + 1 for i in training_trial_indices])
print("Test trial: ", test_trial_index + 1)

#Combine lagged EEG matrices from all training trials
training_eeg_matrix = np.vstack(
    [
        prepared_trials[trial_index][0] for trial_index in training_trial_indices
    ]
)

print(
    "Training EEG matrix shape:",
    training_eeg_matrix.shape
)

#Store attended speech envelope from each training trial
training_attended_envelopes = []

for trial_index in training_trial_indices:
    #Get the two competing speech envelopes for this trial
    trial_envelopes = prepared_trials[trial_index][1]
    #Get which envelope column (0 or 1) was attended during this trial
    attended_column = prepared_trials[trial_index][2]
    #Take all speech envelope time points from the attended speaker
    attended_envelope = trial_envelopes[:, attended_column]

    training_attended_envelopes.append(attended_envelope)

#Combine attended envelopes from all training trials into one vector
training_attended_envelope = np.concatenate(training_attended_envelopes)

print("Training attended envelope shape:", training_attended_envelope.shape)

print()

#Check that every EEG training row has one matching speech-envelope target
assert (training_eeg_matrix.shape[0] == training_attended_envelope.shape[0])
#Check that training data contain no NaN values
assert not np.isnan(training_eeg_matrix).any()
assert not np.isnan(training_attended_envelope).any()

print("Training data checks passed")

print()

#Train linear decoder using trials 1-5
decoder_weights = train_linear_decoder(training_eeg_matrix, training_attended_envelope)
print("Decoder weights shape:", decoder_weights.shape)

#12 channels x 9 lags = 108 decoder weights
assert decoder_weights.shape == (108,)
#Check training didn't produce invalid values
assert not np.isnan(decoder_weights).any()

#Get completely held-out test trial 6
test_eeg_matrix = prepared_trials[test_trial_index][0] #Trial 6 lagged EEG matrix
test_speech_envelopes = prepared_trials[test_trial_index][1] #Trial 6's two actual competing speech envelopes
true_attended_column = prepared_trials[test_trial_index][2] #Which of those two speakers Subject 1 was actually attending

print()

print("Test EEG matrix shape:", test_eeg_matrix.shape)
print("Test speech envelope shape:", test_speech_envelopes.shape)
print("Test attended speaker:", true_attended_column + 1)

#Check expected test data dimensions
assert test_eeg_matrix.shape == (12000, 108)
assert test_speech_envelopes.shape == (12000, 2)
assert true_attended_column in [0, 1]
print("Trial 6 data dimensions check passed")

print()

#Use trained deocder to reconstruct speech envelope from held-out EEG
reconstructed_envelope = (test_eeg_matrix @ decoder_weights)
print("Reconstructed envelope shape:", reconstructed_envelope.shape)

#There should be one reconstructed speech_envelope value for every EEG time point
assert reconstructed_envelope.shape == (12000,)
assert not np.isnan(reconstructed_envelope).any()

print("Held-out trial 6 speech envelope reconstructed successfully")

print()

#Use 60-second decision windows for Ear-SAAD baseline reproduction
decision_window_seconds = 60

#@ 20 Hz, each 60-second window contains 1200 samples
samples_per_window = int(decision_window_seconds * fs)

#A 10-minute trial contains ten 60-second windows
n_decision_windows = (len(reconstructed_envelope) // samples_per_window)

print("Samples per decision window:", samples_per_window)
print("Number of decision windows:", n_decision_windows)

assert samples_per_window == 1200
assert n_decision_windows == 10

window_predictions = []

for window_index in range(n_decision_windows):
    #Find start and end sample of this 60-second window
    window_start = (window_index * samples_per_window)
    window_end = (window_start + samples_per_window)

    #Get reconstructed speech envelope for this window
    reconstructed_window = reconstructed_envelope[window_start:window_end]

    #Get actual speech envelope from speaker 1
    speaker_1_window = test_speech_envelopes[window_start:window_end, 0]

    #Get actual speech envelope from speaker 2 
    speaker_2_window = test_speech_envelopes[window_start:window_end, 1]

    #Calculate Pearson correlation between reconstructed envelope and each competing speech envelope
    speaker_1_correlation = np.corrcoef(reconstructed_window, speaker_1_window)[0, 1]
    speaker_2_correlation = np.corrcoef(reconstructed_window, speaker_2_window)[0, 1]

    #Check both correlations are valid numbers
    assert np.isfinite(speaker_1_correlation)
    assert np.isfinite(speaker_2_correlation)

    #Predict whichever speaker has the higher correlation
    if speaker_1_correlation > speaker_2_correlation:
        predicted_attended_column = 0
    else: 
        predicted_attended_column = 1

    window_predictions.append(predicted_attended_column)

    print(f"Window {window_index + 1} | Speaker 1 correlation: {round(speaker_1_correlation, 4)} | Speaker 2 correlation: {round(speaker_2_correlation, 4)} | Predicted speaker: {predicted_attended_column + 1} | Correct: {predicted_attended_column == true_attended_column}")

#Check which window predictions matched true attended speaker
correct_predictions = [prediction == true_attended_column for prediction in window_predictions]

#Calculate proportion of correctly classified decision windows
fold_accuracy = np.mean(correct_predictions)

print()

print("Correct decisions:", sum(correct_predictions), "out of", n_decision_windows)

print("Held-out trial", test_trial_index + 1, "60-second AAD accuracy:", round(fold_accuracy * 100, 2), "%")


