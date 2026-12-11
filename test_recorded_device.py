"""Packet completeness, explicit faults and protected record access."""
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from live_stream import StreamState, parse_packet
from recorded_device import RecordedDevice, load_recorded_source


class RecordedDeviceTests(unittest.TestCase):
    def test_partial_last_packet_and_exact_round_trip(self):
        source = RecordedDevice(np.arange(63) / 100)
        packets = []
        while not source.finished:
            packets.append(parse_packet(source.next_packet().to_bytes()))
        self.assertEqual([len(p.samples) for p in packets], [25, 25, 13])
        np.testing.assert_array_equal(np.concatenate([p.samples for p in packets]), np.arange(63) / 100)
        with self.assertRaises(StopIteration):
            source.next_packet()

    def test_drops_create_visible_gaps_and_lead_off_preserves_raw(self):
        source = RecordedDevice(np.ones(125), drop_every=3, lead_off_every=2)
        state = StreamState()
        packets = [source.next_packet() for _ in range(5)]
        for packet in packets:
            if packet:
                state.accept(parse_packet(packet.to_bytes()))
        self.assertEqual(state.missing_samples, 25)
        self.assertEqual(state.missing_packets, 1)
        self.assertTrue(packets[1].lead_off)
        self.assertEqual(packets[1].samples[0], 1.)
        self.assertTrue(any(np.isnan(value) for value in state.values))

    def test_reset_starts_new_session(self):
        source = RecordedDevice(np.ones(100))
        first = source.next_packet()
        source.reset()
        self.assertNotEqual(first.session_id, source.session_id)
        self.assertEqual((source.sequence, source.first_sample), (0, 0))

    def test_reserved_record_rejected_before_waveform_access(self):
        project = Path(__file__).resolve().parent
        with patch('recorded_device.wfdb.rdheader') as reader:
            with self.assertRaisesRegex(ValueError, 'reserved'):
                load_recorded_source(project, '208')
            reader.assert_not_called()

    def test_monitor_pacing_end_and_reset(self):
        import matplotlib.pyplot as plt
        from recorded_monitor import RecordedMonitor
        monitor = RecordedMonitor(np.ones(63), {'record_id': '100'})
        try:
            monitor.poll(monitor.started)
            self.assertEqual(monitor.state.received_samples, 25)
            monitor.poll(monitor.started + .099)
            self.assertEqual(monitor.state.received_samples, 25)
            monitor.poll(monitor.started + .21)
            self.assertEqual(monitor.state.received_samples, 63)
            monitor.poll(monitor.started + 5)
            self.assertEqual(monitor.state.received_samples, 63)
            old_session = monitor.state.session_id
            monitor.reset()
            monitor.poll(monitor.started)
            self.assertEqual(monitor.state.received_samples, 25)
            self.assertNotEqual(old_session, monitor.state.session_id)
        finally:
            monitor.close()
            plt.close(monitor.figure)

    def test_invalid_parameters(self):
        for kwargs in [dict(rate=True), dict(packet_samples=251), dict(drop_every=-1)]:
            with self.assertRaises(ValueError):
                RecordedDevice([1., 2.], **kwargs)
        with self.assertRaises(ValueError):
            RecordedDevice([np.nan])


if __name__ == '__main__':
    unittest.main()
