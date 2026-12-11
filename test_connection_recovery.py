"""Sender restart, stale recovery and recording boundaries without socket access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
from live_monitor import Monitor
from live_stream import Packet, SessionRecorder


def packet(session='a', sequence=0, start=0):
    return Packet(session, sequence, start, 250, 'mV', (0.1,) * 25)


class RecoveryTests(unittest.TestCase):
    def monitor(self, automatic=False):
        monitor = Monitor()
        monitor.source = 'udp'
        monitor.reconnect_after = 3 if automatic else None
        self.addCleanup(plt.close, monitor.figure)
        self.addCleanup(monitor.close)
        return monitor

    def test_manual_default_rejects_restart_even_after_timeout(self):
        m = self.monitor()
        m.accept_packet(packet(), 0)
        self.assertFalse(m.accept_packet(packet('b'), 20))
        self.assertEqual(m.state.session_id, 'a')
        m.reset()
        self.assertTrue(m.accept_packet(packet('b'), 21))

    def test_automatic_requires_timeout_and_blocks_retired_session(self):
        m = self.monitor(True)
        m.accept_packet(packet(), 0)
        self.assertFalse(m.accept_packet(packet('b'), 1))
        self.assertTrue(m.accept_packet(packet('b'), 3))
        self.assertEqual(m.state.session_id, 'b')
        self.assertFalse(m.accept_packet(packet('a', 1, 25), 20))
        self.assertEqual(m.state.received_samples, 25)

    def test_contiguous_resume_clears_rhythm_history(self):
        m = self.monitor()
        m.accept_packet(packet(), 0)
        m.tracker.intervals.extend([1, 1, 1])
        self.assertTrue(m.accept_packet(packet(sequence=1, start=25), 5))
        self.assertEqual(len(m.tracker.intervals), 0)
        self.assertEqual(m.tracker.count, 25)

    def test_duplicate_and_reordering_do_not_advance_accepted_time(self):
        m = self.monitor(True)
        m.accept_packet(packet(), 0)
        m.accept_packet(packet(sequence=2, start=50), 1)
        self.assertFalse(m.accept_packet(packet(sequence=1, start=25), 2))
        self.assertEqual(m.state.last_received, 1)
        self.assertEqual(m.state.missing_samples, 25)
        self.assertTrue(m.accept_packet(packet('b'), 4))

    def test_restart_rotates_recordings_with_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            m = self.monitor(True)
            with patch('live_monitor.SessionRecorder', side_effect=lambda _, source: SessionRecorder(root, source)):
                m.toggle_recording()
                old = m.recorder.folder
                m.accept_packet(packet(), 0)
                m.accept_packet(packet('b'), 4)
                new = m.recorder.folder
                self.assertNotEqual(old, new)
                self.assertEqual(json.loads((old/'metadata.json').read_text())['status'], 'closed')
                self.assertEqual(m.recorder.metadata['reconnect']['previous_session_id'], 'a')
                m.close()
                self.assertEqual(json.loads((new/'metadata.json').read_text())['recorded_samples'], 25)


if __name__ == '__main__':
    unittest.main()
