#Validates that published Ear-SAAD .mat files have not undergone common average referencing (CAR) and Frobenius normalization before proceeding with reduced electrode selection

import numpy as np
import pandas as pd

from ear_aad_utils import(
    RESULTS_DIR,
    N_SUBJECTS,
    N_TRIALS,
    IN_EAR_NAMES,
    AROUND_EAR_NAMES,
    SCALP_NAMES,
    SHARED_REFERENCE_NAME,
    load_subject,
    select_channels,
    validate_subject_structure
)

#Plausible channel groups that could potentially have been used for referencing or normalization before published data were saved
VALIDATION_MONTAGES = {
    "in_ear_12": IN_EAR_NAMES,
    "around_ear_19": AROUND_EAR_NAMES,
    "ear_combined_31": (IN_EAR_NAMES + AROUND_EAR_NAMES),
    "ear_plus_shared_32": (IN_EAR_NAMES + AROUND_EAR_NAMES + [SHARED_REFERENCE_NAME]),
    "scalp_29": SCALP_NAMES
}

def calculate_preprocessing_metrics(eeg):
    #Ignore time points where every channel in this montage is NaN
    valid_timepoints = np.any(~np.isnan(eeg), axis=1)
    eeg_valid = eeg[valid_timepoints, :]

    assert eeg_valid.shape[0] > 0 

    #CAR CHECK
    #If CAR was alr applied across this exact montage, the mean across available channels at each time point should be extremely close to zero
    samplewise_channel_mean = np.nanmean(eeg_valid, axis=1)
    mean_absolute_channel_mean = np.mean(np.abs(samplewise_channel_mean))
    max_absolute_channel_mean = np.max(np.abs(samplewise_channel_mean))

    #Measure typical EEG magnitude so the CAR residual can be interpreted relative to signal scale
    mean_absolute_signal = np.nanmean(np.abs(eeg_valid))

    if mean_absolute_signal > 0:
        car_residual_ratio = (mean_absolute_channel_mean / mean_absolute_signal)
    else:
        car_residual_ratio = np.nan

    #FROBENIUS NORMALIZATION CHECK
    #If unit Frobenius normalization was alr applied to this montage/trial, this should be approx. 1
    frobenius_norm = np.sqrt(np.nansum(eeg_valid ** 2))

    #MISSING DATA CHECK
    nan_fraction = np.mean(np.isnan(eeg))

    return{
        "mean_abs_channel_mean": mean_absolute_channel_mean,
        "max_abs_channel_mean": max_absolute_channel_mean,
        "mean_abs_signal": mean_absolute_signal,
        "car_residual_ratio": car_residual_ratio,
        "frobenius_norm": frobenius_norm,
        "nan_fraction": nan_fraction
    }

preprocessing_rows = []
channel_quality_rows = []

for subject_number in range(1, N_SUBJECTS + 1):
    subject_data = load_subject(subject_number)

    validate_subject_structure(
        subject_data
    )

    channels = subject_data["channels"]
    eeg_trials = subject_data["eegTrials"]

    for trial_index in range(N_TRIALS):
        trial_eeg = eeg_trials[trial_index]

        in_ear_eeg = select_channels(
        trial_eeg,
        channels,
        IN_EAR_NAMES
        )

        for channel_index, channel_name in enumerate(
            IN_EAR_NAMES
        ):
            channel_eeg = in_ear_eeg[
                :,
                channel_index
            ]

            channel_quality_rows.append(
                {
                    "subject": subject_number,
                    "trial": trial_index + 1,
                    "channel": channel_name,
                    "nan_fraction": np.mean(
                        np.isnan(channel_eeg)
                    ),
                    "completely_rejected": np.all(
                        np.isnan(channel_eeg)
                    )
                }
            )

        # Test each plausible montage
        for montage_name, channel_names in VALIDATION_MONTAGES.items():
            montage_eeg = select_channels(
                trial_eeg,
                channels,
                channel_names
            )

            metrics = calculate_preprocessing_metrics(
                montage_eeg
            )

            preprocessing_rows.append(
                {
                    "subject": subject_number,
                    "trial": trial_index + 1,
                    "montage": montage_name,
                    "channel_count": len(channel_names),
                    **metrics
                }
            )

        # Also test all saved EEG channels together
        all_channel_metrics = calculate_preprocessing_metrics(
            trial_eeg
        )

        preprocessing_rows.append(
            {
                "subject": subject_number,
                "trial": trial_index + 1,
                "montage": "all_saved_channels",
                "channel_count": trial_eeg.shape[1],
                **all_channel_metrics
            }
        )

preprocessing_df = pd.DataFrame(
    preprocessing_rows
)

expected_rows = (
    N_SUBJECTS
    * N_TRIALS
    * (
        len(VALIDATION_MONTAGES)
        + 1
    )
)

assert len(preprocessing_df) == expected_rows

print(
    "\nPreprocessing checks completed:",
    len(preprocessing_df),
    "montage-trial combinations"
)

validation_results_dir = (
    RESULTS_DIR
    / "validation"
)

validation_results_dir.mkdir(
    parents=True,
    exist_ok=True
)

preprocessing_results_path = (
    validation_results_dir
    / "preprocessing_state.csv"
)

preprocessing_df.to_csv(
    preprocessing_results_path,
    index=False
)

print(
    "Saved preprocessing-state results to:",
    preprocessing_results_path
)

print(
    "\nPREPROCESSING STATE SUMMARY"
)

for montage_name in preprocessing_df["montage"].unique():
    montage_results = preprocessing_df[
        preprocessing_df["montage"]
        == montage_name
    ]

    print(f"{montage_name}")

    print(
        "CAR residual ratio "
        "(min / median / max):",
        montage_results["car_residual_ratio"].min(),
        montage_results["car_residual_ratio"].median(),
        montage_results["car_residual_ratio"].max()
    )

    print(
        "Frobenius norm "
        "(min / median / max):",
        montage_results["frobenius_norm"].min(),
        montage_results["frobenius_norm"].median(),
        montage_results["frobenius_norm"].max()
    )

in_ear_results = preprocessing_df[
    preprocessing_df["montage"]
    == "in_ear_12"
]

print(
    "\n12-CHANNEL IN-EAR AUDIT"
)

print(
    "Trials checked:",
    len(in_ear_results)
)

print(
    "CAR residual ratio "
    "(min / median / max):",
    in_ear_results["car_residual_ratio"].min(),
    in_ear_results["car_residual_ratio"].median(),
    in_ear_results["car_residual_ratio"].max()
)

print(
    "Frobenius norm "
    "(min / median / max):",
    in_ear_results["frobenius_norm"].min(),
    in_ear_results["frobenius_norm"].median(),
    in_ear_results["frobenius_norm"].max()
)

# IN-EAR CHANNEL QUALITY CHECK
channel_quality_df = pd.DataFrame(
    channel_quality_rows
)

expected_channel_quality_rows = (
    N_SUBJECTS
    * N_TRIALS
    * len(IN_EAR_NAMES)
)

assert len(channel_quality_df) == expected_channel_quality_rows

print(
    "\nIn-ear channel-quality checks completed:",
    len(channel_quality_df),
    "channel-trial combinations"
)

channel_quality_results_path = (
    validation_results_dir
    / "in_ear_channel_quality.csv"
)

channel_quality_df.to_csv(
    channel_quality_results_path,
    index=False
)

print(
    "Saved in-ear channel-quality results to:",
    channel_quality_results_path
)

channel_quality_summary = (
    channel_quality_df
    .groupby("channel")
    .agg(
        mean_nan_fraction=(
            "nan_fraction",
            "mean"
        ),
        median_nan_fraction=(
            "nan_fraction",
            "median"
        ),
        max_nan_fraction=(
            "nan_fraction",
            "max"
        ),
        completely_rejected_trials=(
            "completely_rejected",
            "sum"
        )
    )
    .reset_index()
)

print(
    "\nIN-EAR CHANNEL QUALITY SUMMARY"
)

print(
    channel_quality_summary.to_string(
        index=False
    )
)

channel_quality_summary_path = (
    validation_results_dir
    / "in_ear_channel_quality_summary.csv"
)

channel_quality_summary.to_csv(
    channel_quality_summary_path,
    index=False
)

print(
    "\nSaved channel-quality summary to:",
    channel_quality_summary_path
)