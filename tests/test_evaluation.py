import unittest
import numpy as np

from src.evaluation_utils import (evaluate_reconstruction, evaluate_multiple_windows)


class TestEvaluation(unittest.TestCase):

    def setUp(self):

        self.fs = 20

        rng = np.random.default_rng(2026)

        # Generate two artificial speech envelopes
        self.speaker_1 = rng.normal(size=12000)
        self.speaker_2 = rng.normal(size=12000)

        self.envelopes = np.column_stack([
            self.speaker_1,
            self.speaker_2
        ])

    def test_correct_reconstruction(self):

        results = evaluate_reconstruction(
            self.speaker_1,
            self.envelopes,
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertEqual(results["accuracy"], 1.0)

        self.assertTrue(
            all(results["correct_predictions"])
        )

    def test_incorrect_reconstruction(self):

        results = evaluate_reconstruction(
            self.speaker_2,
            self.envelopes,
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertEqual(results["accuracy"], 0.0)

    def test_constant_reconstruction(self):

        reconstruction = np.zeros(12000)

        results = evaluate_reconstruction(
            reconstruction,
            self.envelopes,
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertEqual(results["accuracy"], 0.0)

        self.assertFalse(
            any(results["valid_predictions"])
        )

        self.assertTrue(
            all(
                prediction == -1
                for prediction in
                results["predicted_speakers"]
            )
        )

    def test_decision_counts(self):

        expected_counts = {
            1: 600,
            2: 300,
            5: 120,
            10: 60,
            30: 20,
            60: 10
        }

        results = evaluate_multiple_windows(
            self.speaker_1,
            self.envelopes,
            attended_column=0,
            fs=self.fs,
            windows_seconds=tuple(expected_counts)
        )

        for window, expected in expected_counts.items():

            self.assertEqual(
                results[window]["n_decisions"],
                expected
            )

    def test_exact_correlation_tie(self):

        identical_envelopes = np.column_stack([
            self.speaker_1,
            self.speaker_1
        ])

        results = evaluate_reconstruction(
            self.speaker_1,
            identical_envelopes,
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertFalse(
            any(results["valid_predictions"])
        )

        self.assertTrue(
            all(
                prediction == -1
                for prediction in
                results["predicted_speakers"]
            )
        )

    def test_constant_speaker_envelope(self):

        envelopes = np.column_stack([
            self.speaker_1,
            np.zeros(12000)
        ])

        results = evaluate_reconstruction(
            self.speaker_1,
            envelopes,
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertFalse(
            any(results["valid_predictions"])
        )

    def test_incomplete_final_window(self):

        results = evaluate_reconstruction(
            self.speaker_1[:105],
            self.envelopes[:105],
            attended_column=0,
            fs=self.fs,
            decision_window_seconds=2
        )

        # 105 samples = two complete windows
        # of 40 samples, plus 25 unused samples
        self.assertEqual(results["n_decisions"], 2)

    def test_multi_window_equivalence(self):

        multi_results = evaluate_multiple_windows(
            self.speaker_1,
            self.envelopes,
            attended_column=0,
            fs=self.fs,
            windows_seconds=(1, 2, 5, 10)
        )

        for window in (1, 2, 5, 10):

            single_result = evaluate_reconstruction(
                self.speaker_1,
                self.envelopes,
                attended_column=0,
                fs=self.fs,
                decision_window_seconds=window
            )

            self.assertEqual(
                multi_results[window]["accuracy"],
                single_result["accuracy"]
            )

            np.testing.assert_array_equal(
                multi_results[window]["correct_predictions"],
                single_result["correct_predictions"]
            )


    def test_correct_reconstruction_speaker_2(self):

        results = evaluate_reconstruction(
            self.speaker_2,
            self.envelopes,
            attended_column=1,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertEqual(results["accuracy"], 1.0)

    def test_incorrect_reconstruction_speaker_2(self):

        results = evaluate_reconstruction(
            self.speaker_1,
            self.envelopes,
            attended_column=1,
            fs=self.fs,
            decision_window_seconds=2
        )

        self.assertEqual(results["accuracy"], 0.0)

if __name__ == "__main__":
    unittest.main()