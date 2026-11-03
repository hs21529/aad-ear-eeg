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