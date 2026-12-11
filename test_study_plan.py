"""Check subject-disjoint planning and local download preflight behavior."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import requests

from prepare_study import validate_plan, ensure_record


class StudyPlanTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parent / "study_config.json").read_text())

    def test_default_partitions_are_disjoint(self):
        plan = validate_plan(self.config)
        self.assertEqual(len(plan), 13)
        self.assertEqual(plan["100"][0], "train")
        self.assertEqual({record for record, (part, _) in plan.items()
                          if part == "reserved_test"}, {"208", "223"})
        self.assertEqual(len({group for _, group in plan.values()}), 13)
        self.assertTrue({"118", "209", "222", "232"} <= set(self.config["train_records"]))

    def test_shared_subject_cannot_cross_partitions(self):
        self.config["train_records"].append("201")
        self.config["validation_records"].append("202")
        with self.assertRaisesRegex(ValueError, "crosses study partitions"):
            validate_plan(self.config)

    def test_shared_subject_is_allowed_within_partition(self):
        self.config["train_records"] += ["201", "202"]
        plan = validate_plan(self.config)
        self.assertEqual(plan["201"], plan["202"])

    def test_duplicate_and_inspected_test_record_are_rejected(self):
        duplicate = copy.deepcopy(self.config)
        duplicate["validation_records"].append("100")
        with self.assertRaises(ValueError):
            validate_plan(duplicate)
        self.config["train_records"].remove("100")
        self.config["reserved_test_records"].append("100")
        with self.assertRaisesRegex(ValueError, "development data"):
            validate_plan(self.config)

    def test_missing_files_do_not_trigger_network_without_flag(self):
        with tempfile.TemporaryDirectory() as folder, patch("prepare_study.requests.get") as download:
            with self.assertRaises(FileNotFoundError):
                ensure_record(Path(folder), "101", False)
            download.assert_not_called()

    def test_cached_files_are_hashed_without_network(self):
        with tempfile.TemporaryDirectory() as folder, patch("prepare_study.requests.get") as download:
            for extension in ["hea", "dat", "atr"]:
                (Path(folder) / f"101.{extension}").write_bytes(b"fixture")
            hashes = ensure_record(Path(folder), "101", False)
            self.assertEqual(len(hashes), 3)
            self.assertTrue(all(len(value) == 64 for value in hashes.values()))
            download.assert_not_called()

    def test_incomplete_response_is_not_committed(self):
        with tempfile.TemporaryDirectory() as folder, patch("prepare_study.requests.get") as get:
            for extension in ["hea", "atr"]:
                (Path(folder) / f"101.{extension}").write_bytes(b"fixture")
            response = get.return_value.__enter__.return_value
            response.headers = {"Content-Length": "10"}
            response.iter_content.return_value = [b"short"]
            with self.assertRaisesRegex(ValueError, "Incomplete download"):
                ensure_record(Path(folder), "101", True)
            self.assertFalse((Path(folder) / "101.dat").exists())

    def test_complete_response_is_committed(self):
        with tempfile.TemporaryDirectory() as folder, patch("prepare_study.requests.get") as get:
            for extension in ["hea", "atr"]:
                (Path(folder) / f"101.{extension}").write_bytes(b"fixture")
            response = get.return_value.__enter__.return_value
            response.headers = {"Content-Length": "7"}
            response.iter_content.return_value = [b"fixture"]
            ensure_record(Path(folder), "101", True)
            self.assertEqual((Path(folder) / "101.dat").read_bytes(), b"fixture")
            self.assertFalse((Path(folder) / "101.dat.part").exists())

    def test_partial_transfer_resumes_at_expected_byte(self):
        with tempfile.TemporaryDirectory() as folder, patch("prepare_study.requests.get") as get:
            for extension in ["hea", "atr"]:
                (Path(folder) / f"101.{extension}").write_bytes(b"fixture")
            (Path(folder) / "101.dat.part").write_bytes(b"fix")
            response = get.return_value.__enter__.return_value
            response.status_code = 206
            response.headers = {"Content-Length": "4", "Content-Range": "bytes 3-6/7"}
            response.iter_content.return_value = [b"ture"]
            ensure_record(Path(folder), "101", True)
            self.assertEqual(get.call_args.kwargs["headers"], {"Range": "bytes=3-"})
            self.assertEqual((Path(folder) / "101.dat").read_bytes(), b"fixture")

    def test_network_interruption_retries_without_losing_progress(self):
        with patch("prepare_study._ensure_record_once") as attempt:
            attempt.side_effect = [requests.ConnectionError("interrupted"), {"hash": "ok"}]
            self.assertEqual(ensure_record(Path("/unused"), "101", True), {"hash": "ok"})
            self.assertEqual(attempt.call_count, 2)


if __name__ == "__main__":
    unittest.main()
