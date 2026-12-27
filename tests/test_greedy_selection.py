import unittest

from src.greedy_selection_utils import (
    run_greedy_selection,
    resolve_target_size_tie
)


class TestGreedySelection(unittest.TestCase):

    def test_tied_paths_preserved(self):

        def fake_score(channels):

            scores = {
                ("A", "B"): 8,
                ("A", "C"): 8,
                ("A", "D"): 5,
                ("B", "C"): 6,
                ("B", "D"): 5,
                ("C", "D"): 5,
                ("A", "B", "C"): 8,
                ("A", "B", "D"): 8,
                ("A", "C", "D"): 9
            }

            correct = scores[tuple(channels)]

            return {
                "channels": tuple(channels),
                "correct_decisions": correct,
                "total_decisions": 10,
                "accuracy": correct / 10,
                "mean_correlation_margin": 0.1
            }

        history = run_greedy_selection(
            available_channels=("A", "B", "C", "D"),
            score_candidate=fake_score,
            max_channel_count=3
        )

        self.assertEqual(
            len(history[2]["best_configurations"]),
            2
        )

        self.assertEqual(
            history[3]["best_configurations"],
            [("A", "C", "D")]
        )

        self.assertEqual(
            history[3]["n_candidates"],
            3
        )

    def test_margin_tie_breaking(self):

        tied_results = [
            {
                "channels": ("A", "B"),
                "accuracy": 0.6,
                "mean_correlation_margin": 0.02
            },
            {
                "channels": ("A", "C"),
                "accuracy": 0.6,
                "mean_correlation_margin": 0.05
            }
        ]

        selection_result = {
            "tied_results": tied_results
        }

        selected, method, seed = resolve_target_size_tie(
            selection_result,
            subject_number=1,
            outer_test_trial_index=0,
            n_channels=2
        )

        self.assertEqual(
            selected["channels"],
            ("A", "C")
        )

        self.assertEqual(
            method,
            "inner_cv_correlation_margin"
        )

    def test_seeded_random_reproducibility(self):

        selection_result = {
            "tied_results": [
                {
                    "channels": ("A", "B"),
                    "mean_correlation_margin": 0.05
                },
                {
                    "channels": ("A", "C"),
                    "mean_correlation_margin": 0.05
                }
            ]
        }

        result_1 = resolve_target_size_tie(
            selection_result, 1, 0, 2
        )

        result_2 = resolve_target_size_tie(
            selection_result, 1, 0, 2
        )

        self.assertEqual(result_1, result_2)


if __name__ == "__main__":
    unittest.main()