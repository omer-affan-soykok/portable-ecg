"""Check window alignment, edge exclusion and feature measurements."""

import unittest

import numpy as np

from beat_features import extract_beat_windows, waveform_features, rr_context


class BeatWindowTests(unittest.TestCase):
    def test_exact_boundaries_and_row_alignment(self):
        result = extract_beat_windows(np.arange(10), [1, 2, 7, 8], 10, 0.2, 0.3)
        np.testing.assert_array_equal(result["kept_positions"], [1, 2])
        np.testing.assert_array_equal(result["dropped_positions"], [0, 3])
        np.testing.assert_array_equal(result["windows_mv"], [np.arange(5), np.arange(5, 10)])
        np.testing.assert_allclose(result["relative_time_seconds"], [-0.2, -0.1, 0, 0.1, 0.2])
        np.testing.assert_array_equal(result["windows_mv"][:, result["before_samples"]], [2, 7])

    def test_empty_dataset_has_correct_shape(self):
        result = extract_beat_windows(np.zeros(1000), [], 360)
        self.assertEqual(result["windows_mv"].shape, (0, 216))
        features = waveform_features(result["windows_mv"], 360, 72)
        self.assertTrue(all(values.shape == (0,) for values in features.values()))

    def test_invalid_positions(self):
        for positions in [[2, 2], [4, 2], [-1], [10], [2.5]]:
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                extract_beat_windows(np.zeros(10), positions, 10)


class FeatureTests(unittest.TestCase):
    def test_known_pulse_and_baseline(self):
        windows = np.full((2, 216), 2.0)
        windows[0, 72] += 3
        windows[1, 72] -= 3
        features = waveform_features(windows, 360, 72)
        np.testing.assert_allclose(features["baseline_mv"], [2, 2])
        np.testing.assert_allclose(features["central_dominant_amplitude_mv"], [3, -3])
        np.testing.assert_allclose(features["central_dominant_offset_ms"], [0, 0])
        np.testing.assert_allclose(features["window_peak_to_peak_mv"], [3, 3])
        np.testing.assert_allclose(features["window_rms_mv"], 3 / np.sqrt(216))
        np.testing.assert_allclose(features["window_abs_area_mv_seconds"], 3 / 360)
        np.testing.assert_allclose(features["window_max_abs_slope_mv_per_second"], 1080)

    def test_constant_offset_changes_only_baseline(self):
        rng = np.random.default_rng(17)
        windows = rng.normal(size=(3, 216))
        original = waveform_features(windows, 360, 72)
        shifted = waveform_features(windows + 5, 360, 72)
        for name in original:
            np.testing.assert_allclose(shifted[name], original[name] + (5 if name == "baseline_mv" else 0),
                                       atol=1e-10)

    def test_rr_context_uses_adjacent_events(self):
        previous, following = rr_context([100, 200, 350], 100)
        np.testing.assert_allclose(previous, [np.nan, 1, 1.5], equal_nan=True)
        np.testing.assert_allclose(following, [1, 1.5, np.nan], equal_nan=True)
        self.assertEqual(rr_context([], 360)[0].size, 0)


if __name__ == "__main__":
    unittest.main()
