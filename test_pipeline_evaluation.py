"""Joint scoring includes missed detections, unavailable windows and wrong labels."""

import unittest

from evaluate_pipeline import joint_counts


class JointPipelineTests(unittest.TestCase):
    def test_wrong_labels_missing_windows_and_excluded_references(self):
        result = joint_counts(
            {100: "N", 200: "S", 300: "V", 400: None, 500: "N"},
            {100: "N", 200: "V", 300: None, 400: "S", 600: "S"},
            [(100, 100), (200, 200), (300, 300), (400, 400)],
        )
        self.assertEqual(result["N"], {"tp": 1, "fp": 0, "fn": 1, "support": 2})
        self.assertEqual(result["S"], {"tp": 0, "fp": 1, "fn": 1, "support": 1})
        self.assertEqual(result["V"], {"tp": 0, "fp": 1, "fn": 1, "support": 1})

    def test_no_detections_retains_all_reference_failures(self):
        result = joint_counts({100: "N", 200: "S", 300: "V"}, {}, [])
        for label in ["N", "S", "V"]:
            self.assertEqual(result[label], {"tp": 0, "fp": 0, "fn": 1, "support": 1})

    def test_unclassified_unmatched_event_does_not_assert_a_class(self):
        result = joint_counts({}, {100: None, 200: "V"}, [])
        self.assertEqual(result["V"]["fp"], 1)
        self.assertEqual(result["N"]["fp"], 0)
        self.assertEqual(result["S"]["fp"], 0)


if __name__ == "__main__":
    unittest.main()
