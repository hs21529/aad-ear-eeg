# the purpose of this is to determine which envelope column corresponds to each attSpeaker value.
'''
non destructive 
--> only reads existing MATLAB dataset
--> does not modify or overwrite dataset files
--> does not modify 02_linear_baseline.py
--> does not create additional output files
'''

#importing libraries
from pathlib import Path

import numpy as np
from scipy.io import loadmat

#automatically determine project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "published_preprocessed"

#find MATLAB file containing subject 1
#search recursively in case dataset is stored inside an additional nested folder
def find_subject1_file():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory '{DATA_DIR}' does not exist.")
    possible_names = {"datasubject01.mat", "datasubject1.mat"}
    matches = [
        file for file in DATA_DIR.rglob('*.mat') if file.name.lower() in possible_names
    ]
    if len(matches) == 0:
        raise FileNotFoundError(f"No MATLAB file found for subject 1 in '{DATA_DIR}'.")
    if len(matches) > 1:
        raise RuntimeError("Multiple subject 1 files were found:\n" + "\n".join(str(file) for file in matches))
    return matches[0]

def main():

    print("=" * 60)
    print("EAR-SAAD: SUBJECT 1 INVESTIGATION")
    print("=" * 60)

    # Find Subject 1's MATLAB file.
    subject_file = find_subject1_file()

    print("\nSubject 1 file found:")
    print(subject_file)

    # Load the MATLAB file.
    data = loadmat(
        subject_file,
        squeeze_me=False,
        struct_as_record=False
    )

    # Print the available MATLAB variables.
    print("\nAvailable MATLAB variables:")

    for key, value in data.items():

        if not key.startswith("__"):
            print(f"{key}: shape = {np.asarray(value).shape}")

    # Check that the two required variables exist.
    if "attSpeaker" not in data:
        raise KeyError("attSpeaker was not found in the MATLAB file.")

    if "envelopes" not in data:
        raise KeyError("envelopes was not found in the MATLAB file.")

    # --------------------------------------------------------
    # Inspect attSpeaker
    # --------------------------------------------------------

    att_speaker = np.asarray(data["attSpeaker"])

    print("\n" + "=" * 60)
    print("ATTENDED-SPEAKER LABELS")
    print("=" * 60)

    print("Original shape:", att_speaker.shape)

    labels = att_speaker.reshape(-1, order="F")

    print("attSpeaker values:", labels)
    print("Unique values:", np.unique(labels))
    print("Number of trials:", len(labels))

    # --------------------------------------------------------
    # Inspect envelopes
    # --------------------------------------------------------

    envelopes = np.asarray(data["envelopes"])

    print("\n" + "=" * 60)
    print("SPEECH ENVELOPES")
    print("=" * 60)

    print("Original shape:", envelopes.shape)
    print("Data type:", envelopes.dtype)

    # MATLAB cell arrays are usually loaded as NumPy object arrays.
    if envelopes.dtype == object:

        envelope_trials = envelopes.reshape(-1, order="F")

        print("Number of envelope trials:", len(envelope_trials))

        for trial_number, envelope in enumerate(
            envelope_trials, start=1
        ):

            envelope = np.asarray(envelope)

            print(
                f"Trial {trial_number}: "
                f"shape = {envelope.shape}"
            )

    else:
        print(
            "WARNING: Envelopes were not loaded as an object array. "
            "Further inspection is needed."
        )

    # --------------------------------------------------------
    # Expected mapping from MATLAB source code
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EXPECTED SPEAKER-ENVELOPE MAPPING")
    print("=" * 60)

    print("attSpeaker = 1 --> envelopes[:, 0]")
    print("attSpeaker = 2 --> envelopes[:, 1]")

    print(
        "\nThis mapping is based on the authors' MATLAB "
        "preprocessing logic and must be checked against "
        "the actual stimulus-file ordering."
    )

    print("\nInvestigation complete!")


# ============================================================
# 4. RUN THE SCRIPT
# ============================================================

if __name__ == "__main__":
    main()