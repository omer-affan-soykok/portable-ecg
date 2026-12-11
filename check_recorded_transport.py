"""Localhost real-waveform packet/recording integration check; no hardware."""
import json
from pathlib import Path
import socket
import threading
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from live_monitor import Monitor
from recorded_device import RecordedDevice, load_recorded_source
from review_live_session import review_session


def main():
    project = Path(__file__).resolve().parent
    signal, provenance = load_recorded_source(project, duration=3.012)
    source = RecordedDevice(signal, drop_every=4, lead_off_every=3)
    packets = []
    while not source.finished:
        packet = source.next_packet()
        if packet:
            packets.append(packet)
    monitor = Monitor(source='udp', port=0)
    errors = []
    port = monitor.socket.getsockname()[1]
    monitor.toggle_recording()
    folder = monitor.recorder.folder
    monitor.recorder.metadata['recorded_source'] = provenance
    monitor.recorder.metadata['integration_test'] = 'Recorded simulation over localhost, injected duplicate and malformed packet'
    monitor.recorder._save_metadata()

    def send():
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                for packet in packets:
                    sender.sendto(packet.to_bytes(), ('127.0.0.1', port))
                    time.sleep(.005)
                sender.sendto(packets[-1].to_bytes(), ('127.0.0.1', port))
                sender.sendto(b'not valid JSON', ('127.0.0.1', port))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=send, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            monitor.update()
            if monitor.state.invalid_packets and monitor.state.rejected_packets:
                break
            time.sleep(.005)
        thread.join(timeout=1)
        if thread.is_alive():
            raise RuntimeError('Sender did not finish.')
        if errors:
            raise errors[0]
        expected = sum(len(p.samples) for p in packets)
        assert monitor.state.received_samples == expected, monitor.state.statistics()
        assert monitor.state.invalid_packets == monitor.state.rejected_packets == 1
        assert monitor.state.missing_samples == len(signal) - expected
        monitor.figure.savefig(folder / 'waveform.png', dpi=150)
    finally:
        monitor.close()
        plt.close(monitor.figure)
    report = review_session(folder)
    assert report['clean_close_verified']
    assert report['lead_off_samples'] == sum(len(p.samples) for p in packets if p.lead_off)
    with (folder / 'packets.jsonl').open() as handle:
        recorded = [json.loads(line) for line in handle]
    np.testing.assert_array_equal(np.concatenate([p['samples'] for p in recorded]),
                                  np.concatenate([p.samples for p in packets]))
    (folder / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Recorded waveform UDP round trip passed:', monitor.state.statistics())
    print('CSV/JSONL values, lead-off accounting and clean close verified:', folder)


if __name__ == '__main__':
    main()
