"""Check paired synthetic noise and reference-centered feature perturbation."""

import unittest

import numpy as np

from beat_features import extract_beat_windows, waveform_features
from classifier_noise_study import noise_transition_counts, recompute_features
from compare_detectors import add_noise


class ClassifierNoiseTests(unittest.TestCase):
    def test_noise_is_repeatable_and_clean_is_identity(self):
        ecg = np.linspace(-1, 1, 1000)
        np.testing.assert_array_equal(add_noise(ecg, 360, "clean", 17), ecg)
        a = add_noise(ecg, 360, "combined", 17)
        b = add_noise(ecg, 360, "combined", 17)
        c = add_noise(ecg, 360, "combined", 29)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_error_transitions_account_for_accuracy_change(self):
        truth = ["N", "S", "S", "V"]
        clean = ["N", "N", "N", "V"]
        noisy = ["S", "S", "V", "V"]
        result = noise_transition_counts(truth, clean, noisy)
        self.assertEqual(result["new_errors_from_clean_correct"], 1)
        self.assertEqual(result["corrected_clean_errors"], 1)
        self.assertEqual(result["prediction_change_rate"], 0.75)

    def test_clean_feature_recomputation_preserves_alignment_and_rr(self):
        ecg = np.sin(np.arange(300) / 10)
        samples = np.array([50, 150, 250])
        windows = extract_beat_windows(ecg, samples, 100)
        expected = waveform_features(windows["windows_mv"], 100, 20)
        source = [{"window_index": "1", "reference_sample": "150",
                   "previous_rr_seconds": "1.0", "next_rr_seconds": "1.0"}]
        changed = recompute_features(ecg, 100, samples, source)
        self.assertEqual(changed[0]["previous_rr_seconds"], "1.0")
        self.assertEqual(changed[0]["next_rr_seconds"], "1.0")
        for name in expected:
            self.assertAlmostEqual(float(changed[0][name]), expected[name][1])
        self.assertNotIn("baseline_mv", source[0])

    def test_wrong_reference_alignment_is_rejected(self):
        with self.assertRaises(AssertionError):
            recompute_features(np.zeros(300), 100, np.array([50, 150, 250]),
                               [{"window_index": "1", "reference_sample": "151"}])


if __name__ == "__main__":
    unittest.main()
