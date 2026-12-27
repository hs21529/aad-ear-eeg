import numpy as np
from itertools import combinations
from src.experiment_utils import RANDOM_SEED

def canonicalize_configuration(channels, available_channels):
    return tuple(channel for channel in available_channels if channel in channels)

def rank_candidates(candidate_configurations, score_candidate):
    candidate_results = []

    for configuration in candidate_configurations:
        result = score_candidate(configuration)
        candidate_results.append(result)

    assert len(candidate_results) > 0

    decision_counts = {result["total_decisions"] for result in candidate_results}

    assert len(decision_counts) == 1

    best_correct_count = max(result["correct_decisions"] for result in candidate_results)
    winners = [result for result in candidate_results if result["correct_decisions"] == best_correct_count]

    return {
        "best_configurations": [
            result["channels"]
            for result in winners
        ],
        "best_accuracy": winners[0]["accuracy"],
        "tied_results": winners,
        "n_candidates": len(candidate_results)
    }

def select_best_starting_pair(available_channels, score_candidate):
    candidate_pairs = list(combinations(available_channels, 2))

    return rank_candidates(candidate_pairs, score_candidate)

def select_best_next_electrode(available_channels, selected_configurations, score_candidate):
    candidate_configurations = set()

    for selected_channels in selected_configurations:
        for new_channel in available_channels:
            if new_channel in selected_channels:
                continue
            expanded_configuration = (tuple(selected_channels) + (new_channel,))
            canonical_configuration = (canonicalize_configuration(expanded_configuration, available_channels))
            candidate_configurations.add(canonical_configuration)

    candidate_configurations = sorted(candidate_configurations)

    return rank_candidates(candidate_configurations, score_candidate)

def run_greedy_selection(available_channels, score_candidate, max_channel_count):
    assert 2 <= max_channel_count <= len(available_channels)

    selection_history = {}
    selection_history[2] = select_best_starting_pair(available_channels, score_candidate)

    for n_channels in range(2, max_channel_count + 1):
        if n_channels > 2:
            selection_history[n_channels] = (
                select_best_next_electrode(
                    available_channels,
                    selection_history[n_channels - 1][
                        "best_configurations"
                    ],
                    score_candidate
                )
            )

        result = selection_history[n_channels]

        print(
            f"{n_channels} electrodes | "
            f"Candidates: {result['n_candidates']} | "
            f"Best inner-CV accuracy: "
            f"{result['best_accuracy'] * 100:.2f}% | "
            f"Tied winners: "
            f"{len(result['best_configurations'])}",
            flush=True
        )

    return selection_history

def resolve_target_size_tie(
    selection_result,
    subject_number,
    outer_test_trial_index,
    n_channels
):

    tied_results = selection_result["tied_results"]

    if len(tied_results) == 1:

        return (
            tied_results[0],
            "unique_inner_cv_accuracy",
            None
        )

    best_margin = max(
        result["mean_correlation_margin"]
        for result in tied_results
    )

    margin_winners = [
        result
        for result in tied_results
        if np.isclose(
            result["mean_correlation_margin"],
            best_margin,
            rtol=1e-9,
            atol=1e-12
        )
    ]

    if len(margin_winners) == 1:

        return (
            margin_winners[0],
            "inner_cv_correlation_margin",
            None
        )

    margin_winners = sorted(
        margin_winners,
        key=lambda result: result["channels"]
    )

    tie_break_seed = (
        RANDOM_SEED
        + subject_number * 1000
        + outer_test_trial_index * 100
        + n_channels
    )

    rng = np.random.default_rng(tie_break_seed)

    selected_index = rng.integers(
        len(margin_winners)
    )

    return (
        margin_winners[selected_index],
        "seeded_random_after_exact_inner_cv_tie",
        tie_break_seed
    )
