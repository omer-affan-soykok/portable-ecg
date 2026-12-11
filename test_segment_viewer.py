"""Exercise viewer controls without opening GUI windows."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from inspect_segment import SegmentViewer


class ViewerTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_reload_and_detector_switch(self):
        viewer = SegmentViewer(1517, 4)
        segment, detector, _, result, _ = viewer.state
        self.assertEqual(segment["start_sample"], 1517 * 360)
        self.assertEqual(detector, "slope_energy")
        self.assertEqual((result["fp"], result["fn"]), (0, 0))
        viewer.detector_choice.set_active(1)
        viewer.reload()
        self.assertEqual(viewer.state[1], "positive_peak")
        self.assertEqual((viewer.state[3]["fp"], viewer.state[3]["fn"]), (1, 1))
        viewer.start_box.set_val("30")
        viewer.duration_box.set_val("10")
        viewer.reload()
        self.assertEqual(viewer.state[0]["start_sample"], 10800)

    def test_invalid_time_preserves_last_loaded_state(self):
        viewer = SegmentViewer()
        previous = viewer.state
        for value in ["invalid", "nan", "-1", "999999"]:
            viewer.start_box.set_val(value)
            viewer.reload()
            self.assertIs(viewer.state, previous)
            self.assertIn("Could not load", viewer.status.get_text())


if __name__ == "__main__":
    unittest.main()
