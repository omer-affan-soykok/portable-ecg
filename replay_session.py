"""Replay a saved packet session at sender sample-clock speed."""

import argparse
import json
from pathlib import Path
import time

from live_monitor import Monitor
from live_stream import parse_packet


class ReplayMonitor(Monitor):
    def __init__(self, folder, speed=1):
        path = Path(folder) / "packets.jsonl"
        if path.stat().st_size > 50_000_000:
            raise ValueError("Replay file exceeds the 50 MB interactive limit.")
        self.packets = [parse_packet(line.encode()) for line in path.read_text().splitlines() if line.strip()]
        if not self.packets:
            raise ValueError("No recorded packets.")
        self.speed = speed
        self.index = 0
        self.origin = time.monotonic()
        self.first_time = self.packets[0].first_sample / self.packets[0].sample_rate_hz
        super().__init__(source="replay")
        self.stale_after_seconds = max(2, 2 / speed)
        metadata = json.loads((Path(folder) / "metadata.json").read_text())
        self.axis.set_title(f"Recorded replay — original source: {metadata.get('source', 'unknown')} | {speed}×")
        self.last_message = "Replaying sample-clock timing. Reset restarts playback."
        self.origin = time.monotonic()

    def poll(self, now):
        for _ in range(200):
            if self.index >= len(self.packets):
                self.last_message = "Replay complete. Reset stream to replay again; close to finish."
                break
            packet = self.packets[self.index]
            due = (packet.first_sample / packet.sample_rate_hz - self.first_time) / self.speed
            if now - self.origin < due:
                break
            self.accept_packet(packet, now)
            self.index += 1

    def reset(self, event=None):
        super().reset(event)
        self.index = 0
        self.origin = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--speed", type=float, default=1)
    args = parser.parse_args()
    if not 0 < args.speed <= 20:
        parser.error("Speed must be greater than zero and at most 20.")
    folder = args.folder
    if folder is None:
        root = Path(__file__).resolve().parent / "results/live_sessions"
        available = sorted(root.glob("*/packets.jsonl"))
        if not available:
            parser.error("No sessions yet. Run live_monitor.py and record a session first.")
        folder = available[-1].parent
    monitor = ReplayMonitor(folder, args.speed)
    monitor.run()


if __name__ == "__main__":
    main()
