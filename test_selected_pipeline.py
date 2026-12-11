"""Guard frozen model provenance and detection-history feature alignment."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from advanced_features import rhythm_context
from evaluate_selected_pipeline import detected_features, verify_selection


class SelectedPipelineTests(unittest.TestCase):
    def test_edge_window_exclusion_preserves_rr_history(self):
        previous = np.array([np.nan, 1., 0.5, 0.8])
        following = np.array([1., 0.5, 0.8, np.nan])
        wave = np.exp(-0.5 * ((np.arange(216) - 72) / 4) ** 2)
        windows = dict(kept_positions=np.array([1, 2]), windows_mv=np.tile(wave, (2, 1)), before_samples=72)
        result = detected_features(windows, 360, previous, following)
        np.testing.assert_allclose(result[:, 64:71], rhythm_context(previous, following)[[1, 2]], equal_nan=True)
        self.assertEqual(result[1, 66], 0.5)

    def test_no_complete_windows(self):
        result = detected_features(dict(kept_positions=np.array([], int)), 360,
                                   np.array([np.nan]), np.array([np.nan]))
        self.assertEqual(result.shape, (0, 76))

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'recipe.py').write_text('changed')
            (root/'selection.json').write_text(json.dumps(dict(source_sha256={'recipe.py': 'wrong'},
                feature_table_sha256='unused', window_files_sha256={})))
            with self.assertRaisesRegex(ValueError, 'recipe.py'):
                verify_selection(root, root)


if __name__ == '__main__':
    unittest.main()
