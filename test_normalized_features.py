"""Check normalization invariance and past-only RR context."""

import unittest

import numpy as np

from normalized_features import normalize_windows, past_rr_ratios


class NormalizedFeatureTests(unittest.TestCase):
    def test_gain_offset_and_polarity_invariance(self):
        time = np.arange(216)
        original = np.exp(-0.5 * ((time - 72) / 4) ** 2)[None, :]
        reference, valid = normalize_windows(original, 360, 72)
        changed, changed_valid = normalize_windows(-3 * original + 7, 360, 72)
        np.testing.assert_allclose(changed, reference, atol=1e-12)
        self.assertTrue(valid[0] and changed_valid[0])

    def test_flat_windows_are_flagged_and_finite(self):
        normalized, valid = normalize_windows(np.ones((2, 216)), 360, 72)
        np.testing.assert_array_equal(valid, [False, False])
        np.testing.assert_array_equal(normalized, np.zeros((2, 216)))

    def test_current_interval_does_not_change_its_own_denominator(self):
        previous, following = past_rr_ratios([np.nan, 1, 1, 0.5], [1, 1, 0.5, 2])
        self.assertTrue(np.isnan(previous[0]) and np.isnan(previous[1]))
        np.testing.assert_allclose(previous[2:], [1, 0.5])
        self.assertEqual(following[-1], 2)

    def test_future_intervals_cannot_change_earlier_previous_ratios(self):
        original, _ = past_rr_ratios([np.nan, 1, 0.8, 1.2, 1], [1, 0.8, 1.2, 1, np.nan])
        changed, _ = past_rr_ratios([np.nan, 1, 0.8, 99, 100], [9, 8, 7, 6, 5])
        np.testing.assert_allclose(original[:3], changed[:3], equal_nan=True)

    def test_invalid_windows(self):
        with self.assertRaises(ValueError):
            normalize_windows([[1, float("nan"), 2]], 360, 1)


if __name__ == "__main__":
    unittest.main()
