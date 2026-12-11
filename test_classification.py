"""Check label handling, feature guards and training-only preprocessing."""

from pathlib import Path
import unittest

import numpy as np

from classification_data import map_symbol, feature_matrix, load_development_table, FEATURE_SETS
from train_baselines import make_model


class ClassificationTests(unittest.TestCase):
    def test_explicit_mapping_and_exclusions(self):
        for symbol in ["N", "L", "R", "e", "j"]:
            self.assertEqual(map_symbol(symbol), "N")
        for symbol in ["A", "a", "J", "S"]:
            self.assertEqual(map_symbol(symbol), "S")
        for symbol in ["V", "E"]:
            self.assertEqual(map_symbol(symbol), "V")
        for symbol in ["F", "/", "f", "Q"]:
            self.assertIsNone(map_symbol(symbol))
        with self.assertRaises(ValueError):
            map_symbol("unexpected")

    def test_metadata_cannot_enter_feature_matrix(self):
        with self.assertRaises(ValueError):
            feature_matrix([{"record_id": "100"}], ["record_id"])
        values = feature_matrix([{"previous_rr_seconds": ""}], ["previous_rr_seconds"])
        self.assertTrue(np.isnan(values[0, 0]))

    def test_validation_transform_does_not_refit_training_statistics(self):
        model = make_model("svm_rbf")
        x = np.array([[1, 1], [2, np.nan], [3, 3], [4, 4], [5, 5], [6, 6]])
        model.fit(x, ["N", "N", "S", "S", "V", "V"])
        medians = model.named_steps["imputer"].statistics_.copy()
        means = model.named_steps["scaler"].mean_.copy()
        model.predict([[1000, np.nan], [-1000, 500]])
        np.testing.assert_array_equal(model.named_steps["imputer"].statistics_, medians)
        np.testing.assert_array_equal(model.named_steps["scaler"].mean_, means)
        np.testing.assert_allclose(means, [3.5, 23 / 6])

    def test_prepared_partitions_and_class_counts(self):
        rows, excluded = load_development_table(Path(__file__).resolve().parent)
        self.assertGreaterEqual(len(excluded), 11)
        self.assertGreater(len(rows), 15171)
        train = [row for row in rows if row["partition"] == "train"]
        val = [row for row in rows if row["partition"] == "validation"]
        self.assertFalse({r["subject_group"] for r in train} & {r["subject_group"] for r in val})
        self.assertGreater(sum(r["target_class"] == "S" for r in train), 68)
        self.assertEqual({r["record_id"] for r in train},
                         {"100", "101", "103", "106", "200", "118", "209", "222", "232"})
        self.assertEqual(sum(r["target_class"] == "S" for r in val), 4)
        for names in FEATURE_SETS.values():
            self.assertEqual(feature_matrix(train, names).shape, (len(train), len(names)))


if __name__ == "__main__":
    unittest.main()
