"""MIT-BIH waveform packet source for laptop integration; no hardware or labels."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import time
import uuid

import numpy as np
import wfdb

from live_stream import Packet
from prepare_study import validate_plan
from sampling_rate_study import resample_signal


class RecordedDevice:
    def __init__(self, signal, rate=250, packet_samples=25, drop_every=0, lead_off_every=0):
        self.signal = np.asarray(signal, float).copy()
        if self.signal.ndim != 1 or not len(self.signal) or not np.all(np.isfinite(self.signal)):
            raise ValueError('Expected a nonempty finite waveform.')
        for value, minimum, maximum in [(rate, 100, 1000), (packet_samples, 1, 250),
                                         (drop_every, 0, 1000000), (lead_off_every, 0, 1000000)]:
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError('Invalid packet source parameters.')
        self.rate, self.packet_samples = rate, packet_samples
        self.drop_every, self.lead_off_every = drop_every, lead_off_every
        self.reset()

    def reset(self):
        self.session_id = 'mitdb_' + uuid.uuid4().hex[:16]
        self.sequence = self.first_sample = 0

    @property
    def finished(self):
        return self.first_sample >= len(self.signal)

    def next_packet(self):
        if self.finished:
            raise StopIteration
        start = self.first_sample
        stop = min(start + self.packet_samples, len(self.signal))
        number = self.sequence + 1
        packet = Packet(self.session_id, self.sequence, start, self.rate, 'mV',
                        tuple(self.signal[start:stop]),
                        bool(self.lead_off_every and number % self.lead_off_every == 0))
        self.first_sample = stop
        self.sequence += 1
        if self.drop_every and number % self.drop_every == 0:
            return None
        return packet


def load_recorded_source(project, record='100', start=0., duration=30.):
    config = json.loads((project / 'study_config.json').read_text())
    validate_plan(config)
    allowed = config['train_records'] + config['validation_records']
    if record not in allowed:
        raise ValueError('Choose a configured training/validation record; reserved test access is disabled.')
    if not np.isfinite(start) or start < 0 or not np.isfinite(duration) or not 0 < duration <= 1800:
        raise ValueError('Use nonnegative start and duration in (0, 1800] seconds.')
    path = project / 'data/raw/mitdb' / record
    header = wfdb.rdheader(str(path))
    first = int(round(start * header.fs))
    last = first + int(round(duration * header.fs))
    if last <= first or last > header.sig_len:
        raise ValueError('Requested excerpt extends beyond the recording or is empty.')
    data = wfdb.rdrecord(str(path), sampfrom=first, sampto=last, channel_names=['MLII'])
    if data.units != ['mV']:
        raise ValueError('Expected an explicitly calibrated mV source.')
    signal = resample_signal(data.p_signal[:, 0], header.fs, 250)
    metadata = dict(kind='recorded_mitdb_simulation', record_id=record,
                    original_rate_hz=header.fs, source_start_sample=first,
                    source_stop_sample=last, packet_rate_hz=250,
                    packet_clock_origin='Zero at selected excerpt start',
                    resampling='Offline polyphase rate conversion; not causal acquisition',
                    annotation_data_used=False,
                    raw_sha256={file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                for file in [path.with_suffix('.hea'), path.with_suffix('.dat')]})
    return signal, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', default='100')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--duration', type=float, default=30)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--drop-every', type=int, default=0)
    parser.add_argument('--lead-off-every', type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Invalid UDP port.')
    signal, metadata = load_recorded_source(Path(__file__).resolve().parent, args.record, args.start, args.duration)
    device = RecordedDevice(signal, drop_every=args.drop_every, lead_off_every=args.lead_off_every)
    print(json.dumps(metadata, indent=2))
    print(f'Sending recorded ECG simulation to {args.host}:{args.port}; not hardware data.')
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        started = time.monotonic()
        while not device.finished:
            due = started + device.first_sample / device.rate
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            packet = device.next_packet()
            if packet is not None:
                sender.sendto(packet.to_bytes(), (args.host, args.port))
    print('Recorded source finished. Loss at the end cannot be inferred without a later packet.')


if __name__ == '__main__':
    main()
