"""Recording integrity checks distinguish corruption, loss and unclean close."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from live_stream import Packet, SessionRecorder
from review_live_session import review_session


class SessionReviewTests(unittest.TestCase):
    def make_session(self, root):
        recorder = SessionRecorder(root, "simulation")
        recorder.write(Packet("test", 0, 100, 250, "a.u.", (0.1, 0.2)), 1)
        recorder.write(Packet("test", 2, 104, 250, "a.u.", (0.3, 0.4), True), 2)
        recorder.close({"received_samples": 1000})  # Lifetime counters need not equal file counts.
        return recorder.folder

    def test_consistent_loss_and_lead_off(self):
        with tempfile.TemporaryDirectory() as root:
            report = review_session(self.make_session(root))
            self.assertEqual(report["received_samples"], 4)
            self.assertEqual(report["missing_samples"], 2)
            self.assertEqual(report["missing_packets"], 1)
            self.assertEqual(report["lead_off_samples"], 2)
            self.assertTrue(report["clean_close_verified"])
            self.assertAlmostEqual(report["observable_sample_delivery_fraction"], 4 / 6)

    def test_changed_csv_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.make_session(root)
            path = folder / "samples.csv"
            with path.open() as handle:
                reader = csv.DictReader(handle)
                rows, fields = list(reader), reader.fieldnames
            rows[0]["value"] = "999"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                review_session(folder)

    def test_unclean_close_is_reported_without_inventing_counts(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.make_session(root)
            path = folder / "metadata.json"
            data = json.loads(path.read_text())
            data.update(status="recording", recorded_samples=0, recorded_packets=0)
            path.write_text(json.dumps(data))
            report = review_session(folder)
            self.assertFalse(report["clean_close_verified"])
            self.assertEqual(report["received_samples"], 4)

    def test_closed_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.make_session(root)
            path = folder / "metadata.json"
            data = json.loads(path.read_text())
            data["recorded_samples"] = 999
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "counts disagree"):
                review_session(folder)

    def test_missing_csv_columns_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.make_session(root)
            (folder / "samples.csv").write_text("value\n0.1\n")
            with self.assertRaisesRegex(ValueError, "header"):
                review_session(folder)


if __name__ == "__main__":
    unittest.main()
