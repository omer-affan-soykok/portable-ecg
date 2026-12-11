"""Synthetic 250 Hz packet source; optional UDP sender for laptop testing."""

import argparse
import math
import socket
import time
import uuid

import numpy as np

from live_stream import Packet


def synthetic_ecg(indices, sample_rate=250):
    # Illustrative Gaussian pulse combination, not a physiological/diagnostic model.
    t = np.asarray(indices) / sample_rate
    phase = np.mod(t, 60 / 72)
    signal = 0.025 * np.sin(2 * np.pi * 0.3 * t)
    for center, width, amplitude in [(0.15, 0.025, 0.1), (0.29, 0.008, -0.15),
                                      (0.31, 0.009, 1.0), (0.34, 0.012, -0.22),
                                      (0.53, 0.05, 0.2)]:
        signal += amplitude * np.exp(-0.5 * ((phase - center) / width) ** 2)
    return signal


class SimulatedDevice:
    def __init__(self, drop_every=0):
        self.session_id = "sim_" + uuid.uuid4().hex[:16]
        self.sequence = 0
        self.first_sample = 0
        self.drop_every = drop_every

    def next_packet(self):
        values = synthetic_ecg(np.arange(self.first_sample, self.first_sample + 25))
        packet = Packet(self.session_id, self.sequence, self.first_sample, 250, "a.u.", tuple(values))
        self.sequence += 1
        self.first_sample += 25
        if self.drop_every and self.sequence % self.drop_every == 0:
            return None
        return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--drop-every", type=int, default=0)
    args = parser.parse_args()
    if (not math.isfinite(args.duration) or args.duration <= 0
            or args.drop_every < 0 or not 1 <= args.port <= 65535):
        parser.error("Use positive duration, valid port and nonnegative drop interval.")
    device = SimulatedDevice(args.drop_every)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        start = time.monotonic()
        print(f"Sending synthetic a.u. packets to {args.host}:{args.port} for {args.duration}s")
        while time.monotonic() - start < args.duration:
            packet = device.next_packet()
            if packet is not None:
                sender.sendto(packet.to_bytes(), (args.host, args.port))
            delay = start + device.sequence * 0.1 - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.1))
    print("Simulator finished.")


if __name__ == "__main__":
    main()
