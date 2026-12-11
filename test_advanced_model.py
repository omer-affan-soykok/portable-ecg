"""Feature invariants and subject/preprocessing separation for model development."""
import unittest
import numpy as np
from advanced_features import FEATURE_NAMES, rich_features, rhythm_context
from optimize_classifier import CANDIDATES, group_folds, make_pipeline


class AdvancedModelTests(unittest.TestCase):
    def test_shape_gain_offset_polarity_invariance(self):
        wave = np.exp(-0.5 * ((np.arange(216) - 72) / 4) ** 2)[None, :]
        original = rich_features(wave, 360, 72, [1], [0.8])
        changed = rich_features(-3 * wave + 7, 360, 72, [1], [0.8])
        self.assertEqual(original.shape, (1, len(FEATURE_NAMES)))
        np.testing.assert_allclose(original[:, :-1], changed[:, :-1], atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(changed[:, -1], original[:, -1] * 3)

    def test_rr_history_uses_prior_intervals(self):
        first = rhythm_context([np.nan, 1, 1, 0.5], [1, 1, 0.5, 2])
        self.assertEqual(first[-1, 2], 0.5)
        changed = rhythm_context([np.nan, 1, 1, 99], [9, 9, 9, 9])
        np.testing.assert_allclose(first[:3, 2], changed[:3, 2], equal_nan=True)

    def test_invalid_waveform_rejected(self):
        with self.assertRaises(ValueError):
            rich_features(np.full((1, 216), np.nan), 360, 72, [1], [1])
        with self.assertRaises(ValueError):
            rich_features(np.zeros((1, 100)), 360, 72, [1], [1])

    def test_subject_folds_cover_each_row_once(self):
        groups = np.repeat(np.arange(6).astype(str), 6)
        y = np.tile(['N', 'S', 'V'], 12)
        x = np.zeros((36, len(FEATURE_NAMES)))
        folds, _ = group_folds(x, y, groups)
        visits = np.zeros(36, int)
        for fit, held in folds:
            self.assertFalse(set(groups[fit]) & set(groups[held]))
            self.assertEqual(set(y[fit]), {'N', 'S', 'V'})
            visits[held] += 1
        np.testing.assert_array_equal(visits, np.ones(36))

    def test_validation_prediction_does_not_refit_scaler_or_pca(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(36, len(FEATURE_NAMES)))
        model = make_pipeline(next(c for c in CANDIDATES if c['name'] == 'svm_pca_C1'))
        model.fit(train, np.tile(['N', 'S', 'V'], 12))
        shape = model.named_steps['prepare'].named_transformers_['shape']
        mean = shape.named_steps['scale'].mean_.copy()
        components = shape.named_steps['pca'].components_.copy()
        model.predict(np.full((3, len(FEATURE_NAMES)), 1000.0))
        np.testing.assert_array_equal(mean, shape.named_steps['scale'].mean_)
        np.testing.assert_array_equal(components, shape.named_steps['pca'].components_)
        np.testing.assert_allclose(mean, train[:, :64].mean(axis=0))


if __name__ == '__main__':
    unittest.main()
