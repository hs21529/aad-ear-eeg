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

##Keep all time samples, but select only the 12 in-ear EEG electrodes
in_ear_eeg = trial_eeg[:, in_ear_indices]

print("Full EEG shape (in-ear, around-ear & scalp EEG): ", trial_eeg.shape)
print("In-ear EEG shape: ", in_ear_eeg.shape)

#Linear decoder uses EEG responses from 0 to 400 ms after each speech-envelope sample
lag_start_ms = 0
lag_end_ms = 400

#Convert lag times from milliseconds to sample offsets; @ 20 Hz, 0-400 ms corresponds to sample offsets 0-8 
lag_start_samples = int(lag_start_ms / 1000 * fs) 
lag_end_samples = int(lag_end_ms / 1000 * fs)

lags = np.arange(lag_start_samples, lag_end_samples + 1) #Create all integer sample offsets from 0 to 8, inclusive
print("Lag samples: ", lags)

print("Lag times in ms: ", lags / fs * 1000) #Print neural response lags as ms (0-400)

#Since each speech-envelope time point needs EEG data through +400 ms, the last 8 possible 
#starting points cannot be used because their full future EEG response window would extend beyond the end of the trial
max_lag = lags[-1]

n_samples = in_ear_eeg.shape[0]
n_valid_samples = n_samples - max_lag

print("Original number of samples: ", n_samples)
print("Valid prediction samples: ", n_valid_samples)

#lagged_blocks = []
#for lag in lags: