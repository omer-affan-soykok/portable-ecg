"""Display a 250 Hz recorded ECG simulation through the existing live monitor."""
import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt

from live_monitor import Monitor
from recorded_device import RecordedDevice, load_recorded_source


class RecordedMonitor(Monitor):
    def __init__(self, signal, provenance, drop_every=0, lead_off_every=0):
        self.provenance = provenance
        self.recorded_device = RecordedDevice(signal, drop_every=drop_every, lead_off_every=lead_off_every)
        super().__init__(source='recorded_mitdb_simulation')
        self.axis.set_title(f"Recorded MIT-BIH {provenance['record_id']} — 250 Hz simulation")
        self.note.set_text('Recorded dataset replay, not hardware acquisition. No live classification.')

    def toggle_recording(self, event=None):
        super().toggle_recording(event)
        if self.recorder:
            self.recorder.metadata['recorded_source'] = self.provenance
            self.recorder.metadata['injected_faults'] = dict(drop_every=self.recorded_device.drop_every,
                                                             lead_off_every=self.recorded_device.lead_off_every)
            self.recorder._save_metadata()

    def reset(self, event=None):
        super().reset(event)
        self.recorded_device.reset()
        self.started = self.next_due = time.monotonic()
        self.last_message = 'Recorded simulation restarted at excerpt start with a new session.'

    def poll(self, now):
        for _ in range(20):
            if self.recorded_device.finished:
                self.last_message = 'Recorded source finished. Reset stream restarts the excerpt.'
                break
            due = self.started + self.recorded_device.first_sample / self.recorded_device.rate
            if now < due:
                break
            packet = self.recorded_device.next_packet()
            if packet is not None:
                from live_stream import parse_packet
                self.accept_packet(parse_packet(packet.to_bytes()), now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', default='100')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--duration', type=float, default=30)
    parser.add_argument('--drop-every', type=int, default=0)
    parser.add_argument('--lead-off-every', type=int, default=0)
    parser.add_argument('--save-preview', action='store_true', help='Process without pacing; record and save a preview.')
    args = parser.parse_args()
    signal, provenance = load_recorded_source(Path(__file__).resolve().parent, args.record, args.start, args.duration)
    monitor = RecordedMonitor(signal, provenance, args.drop_every, args.lead_off_every)
    if args.save_preview:
        monitor.toggle_recording()
        folder = monitor.recorder.folder
        try:
            while not monitor.recorded_device.finished:
                monitor.poll(monitor.started + monitor.recorded_device.first_sample / 250)
            # Draw without resetting the source or replacing actual recorded samples.
            monitor.update()
            monitor.figure.savefig(folder / 'waveform.png', dpi=150)
        finally:
            monitor.close()
            plt.close(monitor.figure)
        print('Saved recorded-source preview:', folder)
    else:
        monitor.run()


if __name__ == '__main__':
    main()
