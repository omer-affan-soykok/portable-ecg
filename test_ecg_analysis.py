"""Regression checks: run with .venv/bin/python -m unittest -v."""

from pathlib import Path
import unittest

import numpy as np
import wfdb

from ecg_analysis import detect_peaks, detect_qrs_energy, evaluate_detections, load_segment


class DetectionTests(unittest.TestCase):
    def test_empty_matching_and_unmatched_tails(self):
        result = evaluate_detections([100, 200], [], 360)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 2))
        self.assertTrue(np.isnan(result["precision"]))
        result = evaluate_detections([], [100, 200], 360)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 2, 0))

    def test_one_to_one_and_tolerance_boundary(self):
        result = evaluate_detections([100, 300], [82, 100, 319], 360)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 2, 1))
        self.assertEqual(result["matched_pairs"].tolist(), [[100, 82]])

    def test_separation_keeps_taller_peak_and_accepts_exact_gap(self):
        signal = np.zeros(300)
        signal[[50, 100, 190]] = [1, 2, 1]
        candidates, detected = detect_peaks(signal, 360, 0.5, 0.250)
        self.assertEqual(candidates.tolist(), [50, 100, 190])
        self.assertEqual(detected.tolist(), [100, 190])

    def test_short_signal(self):
        for signal in [[], [1], [1, 2]]:
            self.assertEqual(detect_peaks(signal, 360)[1].size, 0)


class LocalRecordTests(unittest.TestCase):
    record_path = Path(__file__).resolve().parent / "data/raw/mitdb/100"

    def test_original_threshold_results(self):
        segment = load_segment(self.record_path)
        for threshold, expected in [(-0.3, (13, 170, 0)),
                                    (0.5, (13, 0, 0)), (0.9, (4, 0, 9))]:
            with self.subTest(threshold=threshold):
                _, detected = detect_peaks(segment["ecg"], 360, threshold, 0)
                result = evaluate_detections(segment["beat_samples"], detected, 360)
                self.assertEqual(tuple(result[k] for k in ["tp", "fp", "fn"]), expected)

    def test_nonzero_offset_alignment(self):
        segment = load_segment(self.record_path, 30, 10)
        absolute = wfdb.rdann(str(self.record_path), "atr", sampfrom=10800, sampto=14400)
        mask = np.isin(absolute.symbol, segment["beat_symbols"])
        np.testing.assert_array_equal(
            segment["beat_samples"] + segment["start_sample"], absolute.sample[mask]
        )
        full = wfdb.rdrecord(str(self.record_path), sampto=14400, channel_names=["MLII"])
        np.testing.assert_array_equal(segment["ecg"], full.p_signal[10800:14400, 0])

    def test_energy_detects_known_negative_beat(self):
        segment = load_segment(self.record_path, 1515, 10)
        detected = detect_qrs_energy(segment["ecg"], 360)["detected_samples"]
        result = evaluate_detections(segment["beat_samples"], detected, 360)
        self.assertEqual(result["fn"], 0)
        self.assertEqual(result["fp"], 0)
        v_samples = segment["beat_samples"][segment["beat_symbols"] == "V"]
        self.assertEqual(v_samples.size, 1)
        self.assertTrue(np.isin(v_samples[0], result["matched_pairs"][:, 0]))


class EnergyDetectorTests(unittest.TestCase):
    def test_pulses_close_to_segment_edges(self):
        time = np.arange(1000)
        for positions in [[360, 720, 990], [9, 360, 720]]:
            signal = sum(np.exp(-0.5 * ((time - center) / 3) ** 2) for center in positions)
            detected = detect_qrs_energy(signal, 360)["detected_samples"]
            np.testing.assert_array_equal(detected, positions)

    def test_polarity_and_constant_offset_invariance(self):
        positions = np.array([360, 720, 1080, 1440])
        time = np.arange(1800)
        signal = sum(np.exp(-0.5 * ((time - center) / 3) ** 2) for center in positions)
        original = detect_qrs_energy(signal, 360)["detected_samples"]
        inverted = detect_qrs_energy(-signal, 360)["detected_samples"]
        shifted = detect_qrs_energy(signal + 2, 360)["detected_samples"]
        np.testing.assert_array_equal(original, positions)
        np.testing.assert_array_equal(inverted, original)
        np.testing.assert_array_equal(shifted, original)

    def test_flat_and_short_signals(self):
        for signal in [[], [0], [0, 0], np.zeros(1000), np.ones(1000)]:
            result = detect_qrs_energy(signal, 360)
            self.assertEqual(result["detected_samples"].size, 0)
            self.assertEqual(result["energy"].size, len(signal))

    def test_invalid_inputs(self):
        for signal in [[float("nan"), 0, 1], [[1, 2], [3, 4]]]:
            with self.assertRaises(ValueError):
                detect_qrs_energy(signal, 360)
        with self.assertRaises(ValueError):
            detect_qrs_energy([0, 1, 0], 0)


if __name__ == "__main__":
    unittest.main()
