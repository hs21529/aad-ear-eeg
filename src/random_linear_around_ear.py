import argparse

from itertools import combinations

import numpy as np
import pandas as pd

from src.dataset_utils import (
    AROUND_EAR_NAMES,
    N_SUBJECTS,
    N_TRIALS,
    RESULTS_DIR,
    load_subject
)

from src.experiment_utils import (
    REDUCED_ELECTRODE_COUNTS,
    N_RANDOM_CONFIGURATIONS,
    RANDOM_SEED,
    PRIMARY_WINDOW_S
)

from src.linear_selection_utils import (
    prepare_trials_for_montage,
    evaluate_outer_fold,
    get_fold_metrics
)

def generate_random_configurations(
    n_channels,
    n_configurations=N_RANDOM_CONFIGURATIONS
):

    possible_configurations = list(
        combinations(AROUND_EAR_NAMES, n_channels)
    )

    n_to_sample = min(
        n_configurations,
        len(possible_configurations)
    )

    rng = np.random.default_rng(
        RANDOM_SEED + n_channels
    )

    selected_indices = rng.choice(
        len(possible_configurations),
        size=n_to_sample,
        replace=False
    )

    return [
        possible_configurations[index]
        for index in sorted(selected_indices)
    ]

def evaluate_random_configuration(
    subject_data,
    subject_number,
    configuration,
    configuration_id
):

    fs = int(subject_data["fs"])

    prepared_trials = prepare_trials_for_montage(
        subject_data,
        configuration,
        list(range(N_TRIALS))
    )

    rows = []

    for outer_test_trial_index in range(N_TRIALS):

        results_by_window = evaluate_outer_fold(
            prepared_trials,
            outer_test_trial_index,
            fs,
            decision_windows_seconds=(PRIMARY_WINDOW_S,)
        )

        metrics = get_fold_metrics(
            results_by_window[PRIMARY_WINDOW_S]
        )

        rows.append({
            "subject": subject_number,
            "outer_fold": outer_test_trial_index + 1,
            "model": "linear",
            "montage": "random_around_ear",
            "channel_count": len(configuration),
            "configuration_id": configuration_id,
            "selected_channels": ";".join(configuration),
            "decision_window_s": PRIMARY_WINDOW_S,
            **metrics
        })

    return rows

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        type=int,
        choices=range(1, N_SUBJECTS + 1),
        default=None
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    if args.pilot and args.subject is None:
        parser.error("--pilot requires --subject")

    n_configurations = (
        10 if args.pilot
        else N_RANDOM_CONFIGURATIONS
    )

    output_dir = (
        RESULTS_DIR
        / "random_selection"
        / ("pilot" if args.pilot else "selection_2s_v1")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    subject_numbers = (
        range(1, N_SUBJECTS + 1)
        if args.subject is None
        else [args.subject]
    )

    batch_size = 25

    for subject_number in subject_numbers:

        subject_data = load_subject(subject_number)

        for n_channels in REDUCED_ELECTRODE_COUNTS:

            configurations = generate_random_configurations(
                n_channels,
                n_configurations
            )

            for batch_start in range(
                0,
                len(configurations),
                batch_size
            ):

                batch_end = min(
                    batch_start + batch_size,
                    len(configurations)
                )

                output_path = (
                    output_dir
                    / (
                        f"subject_{subject_number:02d}_"
                        f"channels_{n_channels:02d}_"
                        f"batch_{batch_start:04d}.csv"
                    )
                )

                if output_path.exists():
                    continue

                rows = []

                for configuration_id in range(
                    batch_start,
                    batch_end
                ):

                    configuration = configurations[
                        configuration_id
                    ]

                    rows.extend(
                        evaluate_random_configuration(
                            subject_data,
                            subject_number,
                            configuration,
                            configuration_id
                        )
                    )

                batch_df = pd.DataFrame(rows)

                assert len(batch_df) == (
                    (batch_end - batch_start) * N_TRIALS
                )

                temporary_path = output_path.with_suffix(
                    ".tmp"
                )

                batch_df.to_csv(
                    temporary_path,
                    index=False
                )

                temporary_path.replace(output_path)

                print(
                    f"Subject {subject_number} | "
                    f"{n_channels} electrodes | "
                    f"{batch_end}/{len(configurations)} "
                    f"completed",
                    flush=True
                )


if __name__ == "__main__":
    main()
