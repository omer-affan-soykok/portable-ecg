"""Packet validation, delivery accounting, logging and monitor lifecycle."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from live_stream import Packet, parse_packet, StreamState, SessionRecorder
from live_monitor import Monitor
from replay_session import ReplayMonitor
from simulate_device import SimulatedDevice


class LiveStreamTests(unittest.TestCase):
    def packet(self, sequence=0, start=0, session="test", lead=None):
        return Packet(session, sequence, start, 250, "a.u.", (0.1, 0.2, 0.3), lead)

    def test_round_trip_and_invalid_payloads(self):
        packet = self.packet()
        self.assertEqual(parse_packet(packet.to_bytes()), packet)
        data = json.loads(packet.to_bytes())
        for key, value in [("sequence", True), ("samples", [float("nan")]),
                           ("samples", [10 ** 400]),
                           ("samples", []), ("sample_rate_hz", 0), ("units", "volts?"),
                           ("session_id", "../invalid"), ("lead_off", "false")]:
            changed = dict(data)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse_packet(json.dumps(changed).encode())
        with self.assertRaises(ValueError):
            parse_packet(b"x" * 16001)
        with self.assertRaises(ValueError):
            parse_packet(("[" * 1500 + "]" * 1500).encode())

    def test_losses_reordering_and_session_lock(self):
        state = StreamState()
        self.assertTrue(state.accept(self.packet(), 0))
        self.assertTrue(state.accept(self.packet(2, 6), 1))
        self.assertEqual(state.missing_samples, 3)
        self.assertEqual(state.missing_packets, 1)
        self.assertTrue(np.isnan(list(state.values)[3]))
        self.assertFalse(state.accept(self.packet(1, 3), 2))
        self.assertFalse(state.accept(self.packet(3, 9, "other"), 2))
        self.assertEqual(state.rejected_packets, 2)
        self.assertEqual(state.received_samples, 6)

    def test_midstream_join_and_lead_off(self):
        state = StreamState()
        state.accept(self.packet(500, 10000, lead=True), 0)
        self.assertEqual(state.missing_samples, 0)
        self.assertTrue(all(np.isnan(value) for value in state.values))
        self.assertEqual(state.received_samples, 3)

    def test_recording_preserves_raw_values_and_closes(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = SessionRecorder(root, "simulation")
            recorder.write(self.packet(lead=True), 10)
            recorder.close({"missing_samples": 0})
            recorder.close({})
            with (recorder.folder / "samples.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[0]["value"]), 0.1)
            metadata = json.loads((recorder.folder / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "closed")
            self.assertEqual(metadata["recorded_samples"], 3)

    def test_simulated_loss_accounting(self):
        device, state = SimulatedDevice(drop_every=4), StreamState()
        for _ in range(10):
            packet = device.next_packet()
            if packet:
                state.accept(parse_packet(packet.to_bytes()), 0)
        self.assertEqual(state.received_samples, 200)
        self.assertEqual(state.missing_samples, 50)
        self.assertEqual(state.missing_packets, 2)

    def test_display_buffer_is_bounded(self):
        state = StreamState(window_seconds=1)
        device = SimulatedDevice()
        for _ in range(100):
            state.accept(device.next_packet(), 0)
        self.assertLessEqual(len(state.values), 251)
        self.assertEqual(state.received_samples, 2500)

    def test_monitor_pause_does_not_stop_acquisition(self):
        monitor = Monitor()
        try:
            monitor.poll(monitor.next_due)
            initial = monitor.state.received_samples
            monitor.toggle_pause()
            monitor.poll(monitor.next_due)
            self.assertGreater(monitor.state.received_samples, initial)
            monitor.reset()
            self.assertEqual(monitor.state.received_samples, 0)
        finally:
            monitor.close()
            plt.close(monitor.figure)

    def test_replay_preserves_loss_and_sample_positions(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = SessionRecorder(root, "simulation")
            recorder.write(self.packet(), 0)
            recorder.write(self.packet(2, 6), 1)
            recorder.close({})
            monitor = ReplayMonitor(recorder.folder)
            try:
                monitor.poll(monitor.origin + 10)
                self.assertEqual(monitor.state.received_samples, 6)
                self.assertEqual(monitor.state.missing_samples, 3)
                monitor.reset()
                self.assertEqual(monitor.index, 0)
            finally:
                monitor.close()
                plt.close(monitor.figure)


if __name__ == "__main__":
    unittest.main()
