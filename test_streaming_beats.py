"""Causal tracker tests on illustrative signals; not hardware validation."""

import unittest
from unittest.mock import patch

import numpy as np

from live_stream import Packet
from simulate_device import synthetic_ecg
from streaming_beats import StreamingBeatTracker


def feed(signal, fs=250, chunk=25):
    tracker = StreamingBeatTracker()
    for sequence, start in enumerate(range(0, len(signal), chunk)):
        tracker.process(Packet("test", sequence, start, fs, "a.u.", tuple(signal[start:start + chunk])))
    return tracker


class StreamingBeatTests(unittest.TestCase):
    def test_synthetic_rate_at_two_sampling_rates(self):
        for fs in [250, 360]:
            tracker = feed(synthetic_ecg(np.arange(20 * fs), fs), fs)
            bpm, _ = tracker.estimate()
            self.assertIsNotNone(bpm)
            self.assertAlmostEqual(bpm, 72, delta=0.5)

    def test_packet_boundaries_do_not_change_candidates(self):
        signal = synthetic_ecg(np.arange(5000))
        a, b = feed(signal, chunk=1), feed(signal, chunk=250)
        self.assertEqual(list(a.beats), list(b.beats))
        self.assertEqual(a.estimate(), b.estimate())

    def test_inverted_signal_keeps_candidate_times(self):
        signal = synthetic_ecg(np.arange(5000))
        a, b = feed(signal), feed(-signal)
        self.assertEqual([sample for sample, _ in a.beats], [sample for sample, _ in b.beats])

    def test_gap_and_lead_off_clear_interval_history(self):
        tracker = feed(synthetic_ecg(np.arange(5000)))
        self.assertIsNotNone(tracker.estimate()[0])
        tracker.process(Packet("test", 300, 5100, 250, "a.u.", (0.0,) * 25))
        self.assertIsNone(tracker.estimate()[0])
        self.assertEqual(len(tracker.intervals), 0)
        tracker.process(Packet("test", 301, 5125, 250, "a.u.", (0.0,) * 25, True))
        self.assertEqual(tracker.estimate(), (None, "lead off"))

    def test_flat_signal_and_warmup_do_not_produce_rate(self):
        tracker = feed(np.zeros(5000))
        self.assertEqual(len(tracker.beats), 0)
        self.assertIsNone(tracker.estimate()[0])
        short = feed(synthetic_ecg(np.arange(250)))
        self.assertEqual(len(short.beats), 0)
        self.assertIsNone(short.estimate()[0])

    def test_long_quiet_period_invalidates_old_rate(self):
        signal = np.r_[synthetic_ecg(np.arange(5000)), np.zeros(2000)]
        tracker = feed(signal)
        self.assertIsNone(tracker.estimate()[0])

    def test_monitor_hides_rate_after_host_stall(self):
        import matplotlib.pyplot as plt
        from live_monitor import Monitor
        from simulate_device import SimulatedDevice
        monitor = Monitor()
        device = SimulatedDevice()
        try:
            for _ in range(200):
                monitor.accept_packet(device.next_packet(), 0)
            self.assertIsNotNone(monitor.tracker.estimate()[0])
            with patch.object(monitor, "poll"), patch("live_monitor.time.monotonic", return_value=10):
                monitor.update()
            self.assertIsNone(monitor.tracker.estimate()[0])
            self.assertIn("no current data", monitor.rate_text.get_text())
        finally:
            monitor.close()
            plt.close(monitor.figure)


if __name__ == "__main__":
    unittest.main()
