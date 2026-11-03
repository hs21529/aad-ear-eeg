from pathlib import Path
from scipy.io import loadmat
import numpy as np

project_root = Path(__file__).resolve().parents[1]

#Start with Subject 1 only - store path to Subject 1 file within project folder
subject1_file = (
    project_root
    / "data"
    / "published_preprocessed"
    / "preprocessedData"
    / "dataSubject1.mat"
)

#store Subject 1 data
subject1_data = loadmat(
    subject1_file,
    squeeze_me = True,
    struct_as_record = False
)

#Store the Subject 1 variables needed for the decoder: sampling rate, channel names, EEG trials, and competing speech envelopes
fs = subject1_data["fs"] #sampling rate: 20 samples/second --> one sample lasts 1/20 = 0.05 s = 50 ms
s1_channels = subject1_data["channels"]
s1_eeg_trials = subject1_data["eegTrials"]
s1_envelopes = subject1_data["envelopes"]
s1_att_speaker = subject1_data["attSpeaker"]

#Store in-ear EEG channel names
in_ear_names = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT",
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT"
]

#Go through list of all channels used in study and store them in in_ear_indices if one corresponds to a channel name in in_ear_names
in_ear_indices = [
    i for i, s1_channel in enumerate(s1_channels)
    if s1_channel in in_ear_names
]

#Start with Subject 1 Trial 1 only
s1_trial1_index = 0

trial_eeg = s1_eeg_trials[s1_trial1_index]

#Keep all time samples, but select only the 12 in-ear EEG electrodes
in_ear_eeg = trial_eeg[:, in_ear_indices]

#Ear-SAAD marks rejected bad EEG samples as NaN, then converts them to zeros for decoding
in_ear_eeg_clean = np.nan_to_num(
    in_ear_eeg,
    nan=0.0
)

print(
    "NaNs before zero replacement:",
    np.isnan(in_ear_eeg).sum()
)
print(
    "NaNs after zero replacement:",
    np.isnan(in_ear_eeg_clean).sum() #should be zero
)

print()

print("All-channel EEG shape (in-ear, around-ear, scalp EEG, and shared Fp1-cr): ", trial_eeg.shape)
print("In-ear EEG shape: ", in_ear_eeg_clean.shape)

#Linear decoder uses EEG responses from 0 to 400 ms after each speech-envelope sample
lag_start_ms = 0
lag_end_ms = 400

#Convert lag times from milliseconds to sample offsets; @ 20 Hz, 0-400 ms corresponds to sample offsets 0-8 
lag_start_samples = int(lag_start_ms / 1000 * fs)
lag_end_samples = int(lag_end_ms / 1000 * fs)

print()

lags = np.arange(lag_start_samples, lag_end_samples + 1) #Create all integer sample offsets from 0 to 8, inclusive
print("Lag samples: ", lags)

print("Lag times in ms: ", lags / fs * 1000) #Print neural response lags as ms (0-400)

# Number of time samples, in-ear EEG channels, and time lags
n_samples = in_ear_eeg_clean.shape[0] #12000
n_channels = in_ear_eeg_clean.shape[1] #12
n_lags = len(lags) #9

# Each EEG channel contributes one feature for every lag --> 12 channels x 9 lags = 108 total EEG features for each row
n_features = n_channels * n_lags

print()

print("Number of samples:", n_samples)
print("Number of in-ear channels:", n_channels)
print("Number of lags:", n_lags)
print("Number of EEG features per speech envelope time point:", n_features)

print()

# Create the lagged EEG design matrix X, 
# where rows = speech-envelope time points & columns = EEG channel x neural-response lag

#For speech-envelope time points near the end of the trial, 
#some future EEG lag values don't exist --> those values remain zero-padded, as per Ear-SAAD
X = np.zeros(
    (n_samples, n_features),
    dtype=in_ear_eeg_clean.dtype
)


# Build X channel-by-channel

# Column order will be:
# ELA at 0, 50, ..., 400 ms | ELB at 0, 50, ..., 400 ms | ELC at 0, 50, ..., 400 ms | ... 

for channel_index in range(n_channels):
    for lag_index, lag in enumerate(lags):
        # Find which column of X corresponds to this
        # channel-lag combination
        column_index = (
            channel_index * n_lags
            + lag_index
        )
        if lag == 0:
            # At 0 ms, no shifting is needed
            X[:, column_index] = in_ear_eeg_clean[
                :,
                channel_index
            ]
        else:
            # For a positive lag, use EEG occurring AFTER the corresponding speech-envelope time point
            # e.g., lag = 1 -> EEG 50 ms later; lag = 8 -> EEG 400 ms later
            X[:-lag, column_index] = in_ear_eeg_clean[
                lag:,
                channel_index
            ]


print("Lagged EEG design matrix shape:", X.shape)

print()

#Check matrix dimensions
assert X.shape == (
    n_samples,
    n_channels * n_lags
)

#First feature should be ELA @ 0ms
assert np.allclose(
    X[:, 0],
    in_ear_eeg_clean[:, 0]
)

#Column 8 should be ELA @ +400ms
ela_400ms_column = n_lags - 1

assert np.allclose(
    X[:-lags[-1], ela_400ms_column],
    in_ear_eeg_clean[lags[-1]:, 0]
)

#Final 8 values of +400 ms ELA column should be 0 bc those EEG samples extend beyond trial end
assert np.allclose(
    X[-lags[-1]:, ela_400ms_column],
    0
)

print("Lagged EEG matrix checks passed")

print()

#Store attended speaker for Subject 1 trial 1
trial_att_speaker = int(
    s1_att_speaker[s1_trial1_index]
)

print("Trial 1 attended speaker label:", trial_att_speaker)

#Store speech envelope time point & attended speaker matrix for trial 1
trial_envelopes = s1_envelopes[s1_trial1_index]

print("Trial speech envelope shape:", trial_envelopes.shape)

assert X.shape[0] == trial_envelopes.shape[0]
print("EEG design matrix and speech envelopes have matching time points")

print()