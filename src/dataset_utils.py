#Dataset configuration and tools

from pathlib import Path
import numpy as np
from scipy.io import loadmat

#PROJECT PATHS
#src/ is one level below the repository root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

PUBLISHED_DATA_DIR = (
    PROJECT_ROOT / "data"
    / "published_preprocessed"
    / "preprocessedData"
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"

#EAR-SAAD DATASET CONSTANTS
N_SUBJECTS = 15
N_TRIALS = 6

SAMPLING_RATE_HZ = 20

TRIAL_DURATION_SECONDS = 600
TRIAL_DURATION_MINUTES = 10

EXPECTED_SAMPLES_PER_TRIAL = (
    SAMPLING_RATE_HZ
    * TRIAL_DURATION_SECONDS
)

#CHANNEL DEFINITIONS
IN_EAR_NAMES = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT",
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT"
]


AROUND_EAR_NAMES = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5",
    "cEL6", "cEL7", "cEL8", "cEL9",

    "cER1", "cER2", "cER3", "cER4", "cER5",
    "cER6", "cER7", "cER8", "cER9", "cER10"
]


SCALP_NAMES = [
    "O1", "Pz", "P3", "P7", "CP1", "CP5", "M1",
    "Cz", "C3", "T7", "FC1", "FC5", "F3", "F7",
    "Fp1",

    "O2", "P4", "P8", "CP2", "CP6", "M2", "C4",
    "T8", "FC2", "FC6", "Fz", "F4", "F8", "Fp2"
]


SHARED_REFERENCE_NAME = "Fp1-cr"

#Use when a script wants to loop through standard montages
MONTAGES = {
    "in_ear": IN_EAR_NAMES,
    "around_ear": AROUND_EAR_NAMES,
    "scalp": SCALP_NAMES
}

#DATA LOADING
def load_subject(subject_number):
    assert 1 <= subject_number <= N_SUBJECTS

    subject_file = (PUBLISHED_DATA_DIR / f"dataSubject{subject_number}.mat")

    assert subject_file.exists(), (f"Subject file not found: {subject_file}")

    subject_data = loadmat(subject_file, squeeze_me=True, struct_as_record=False)

    return subject_data

#CHANNEL HELPERS
def get_channel_indices(channels, channel_names):
    channel_to_index = {str(channel): i for i, channel in enumerate(channels)}

    missing_channels = [channel_name for channel_name in channel_names if channel_name not in channel_to_index]

    assert not missing_channels, (f"Missing channels: {missing_channels}")

    # Preserve the exact order requested in channel_names
    return [channel_to_index[channel_name] for channel_name in channel_names]


def select_channels(trial_eeg, channels, channel_names):
    channel_indices = get_channel_indices(channels, channel_names)

    selected_eeg = trial_eeg[:, channel_indices]

    return selected_eeg

#BASIC DATASET VALIDATION
def validate_subject_structure(subject_data):
    fs = subject_data["fs"]
    channels = subject_data["channels"]
    eeg_trials = subject_data["eegTrials"]
    envelopes = subject_data["envelopes"]

    assert fs == SAMPLING_RATE_HZ
    assert len(eeg_trials) == N_TRIALS
    assert len(envelopes) == N_TRIALS

    assert len(subject_data["attSpeaker"]) == N_TRIALS
    assert len(subject_data["attendedEar"]) == N_TRIALS
    assert len(subject_data["videoCondition"]) == N_TRIALS

    assert len(channels) == 61

    for eeg, envelope in zip(
        eeg_trials,
        envelopes
    ):
        assert eeg.shape[0] == EXPECTED_SAMPLES_PER_TRIAL
        assert eeg.shape[1] == len(channels)

        assert envelope.shape[0] == eeg.shape[0]
        assert envelope.shape[1] == 2