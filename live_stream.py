"""Versioned packet parsing, bounded display state and loss-aware session logging."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import re
import time
import uuid


@dataclass(frozen=True)
class Packet:
    session_id: str
    sequence: int
    first_sample: int
    sample_rate_hz: int
    units: str
    samples: tuple
    lead_off: bool | None = None

    def to_bytes(self):
        return json.dumps({"version": 1, "session_id": self.session_id,
                           "sequence": self.sequence, "first_sample": self.first_sample,
                           "sample_rate_hz": self.sample_rate_hz, "units": self.units,
                           "samples": self.samples, "lead_off": self.lead_off}, allow_nan=False).encode()


def parse_packet(raw):
    if len(raw) > 16000:
        raise ValueError("Packet exceeds 16,000 bytes.")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("Invalid JSON packet.") from error
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected protocol version 1.")
    session = data.get("session_id")
    if not isinstance(session, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session) is None:
        raise ValueError("Invalid session ID.")
    for name in ["sequence", "first_sample", "sample_rate_hz"]:
        value = data.get(name)
        if type(value) is not int or not 0 <= value <= 2 ** 53:
            raise ValueError(f"Invalid integer field: {name}")
    if not 100 <= data["sample_rate_hz"] <= 1000:
        raise ValueError("Sampling rate must be 100–1000 Hz.")
    if data.get("units") not in ["a.u.", "adc_counts", "mV"]:
        raise ValueError("Unsupported units; do not infer mV from ADC counts.")
    values = data.get("samples")
    if not isinstance(values, list) or not 1 <= len(values) <= 250:
        raise ValueError("Expected 1–250 samples.")
    if any(type(value) not in [int, float] or abs(value) > 1e9 or not math.isfinite(value) for value in values):
        raise ValueError("Samples must be finite numeric values.")
    if data["first_sample"] + len(values) > 2 ** 53:
        raise ValueError("Sample range exceeds the protocol limit.")
    if data.get("lead_off") is not None and type(data["lead_off"]) is not bool:
        raise ValueError("lead_off must be boolean or null.")
    return Packet(session, data["sequence"], data["first_sample"], data["sample_rate_hz"],
                  data["units"], tuple(values), data.get("lead_off"))


class StreamState:
    def __init__(self, window_seconds=10):
        self.window_seconds = window_seconds
        self.session_id = None
        self.sample_rate_hz = None
        self.units = None
        self.next_sample = None
        self.last_sequence = None
        self.times = deque(maxlen=12000)
        self.values = deque(maxlen=12000)
        self.received_samples = self.received_packets = 0
        self.missing_samples = self.missing_packets = 0
        self.rejected_packets = self.invalid_packets = 0
        self.last_received = None
        self.lead_off = None

    def accept(self, packet, now=None):
        if self.session_id is not None:
            if (packet.session_id != self.session_id or packet.units != self.units
                    or packet.sample_rate_hz != self.sample_rate_hz
                    or packet.first_sample < self.next_sample or packet.sequence <= self.last_sequence):
                self.rejected_packets += 1
                return False
        else:
            self.session_id, self.units = packet.session_id, packet.units
            self.sample_rate_hz = packet.sample_rate_hz
        if self.next_sample is not None:
            gap = packet.first_sample - self.next_sample
            self.missing_samples += gap
            self.missing_packets += max(0, packet.sequence - self.last_sequence - 1)
            if gap:
                self.times.append(self.next_sample / packet.sample_rate_hz)
                self.values.append(float("nan"))  # Never draw a line across lost data.
        for index, value in enumerate(packet.samples, packet.first_sample):
            self.times.append(index / packet.sample_rate_hz)
            self.values.append(float("nan") if packet.lead_off else value)
        self.next_sample = packet.first_sample + len(packet.samples)
        self.last_sequence = packet.sequence
        self.received_packets += 1
        self.received_samples += len(packet.samples)
        self.last_received = time.monotonic() if now is None else now
        self.lead_off = packet.lead_off
        cutoff = self.times[-1] - self.window_seconds
        while self.times and self.times[0] < cutoff:
            self.times.popleft()
            self.values.popleft()
        return True

    def statistics(self):
        return {name: getattr(self, name) for name in [
            "session_id", "sample_rate_hz", "units", "received_samples", "received_packets",
            "missing_samples", "missing_packets", "rejected_packets", "invalid_packets",
        ]}


class SessionRecorder:
    def __init__(self, root, source):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.folder = Path(root) / f"{stamp}_{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.csv_handle = (self.folder / "samples.csv").open("w", newline="")
        self.packet_handle = (self.folder / "packets.jsonl").open("w")
        self.writer = csv.writer(self.csv_handle)
        self.writer.writerow(["session_id", "sequence", "sample_index", "device_seconds",
                              "sample_rate_hz", "units", "value", "lead_off", "received_monotonic_seconds"])
        self.metadata = {"source": source, "created_utc": stamp, "protocol_version": 1,
                         "clock": "Sample-index time uses sender's nominal rate; host timestamps are monotonic",
                         "classification": "No arrhythmia classification",
                         "processing": "Raw samples only; experimental displayed rate is not a clinical measurement",
                         "status": "recording", "recorded_packets": 0, "recorded_samples": 0}
        self.closed = False
        self._save_metadata()

    def _save_metadata(self):
        (self.folder / "metadata.json").write_text(json.dumps(self.metadata, indent=2) + "\n")

    def write(self, packet, received_time):
        if self.closed:
            raise ValueError("Recorder is closed.")
        self.packet_handle.write(packet.to_bytes().decode() + "\n")
        for index, value in enumerate(packet.samples, packet.first_sample):
            self.writer.writerow([packet.session_id, packet.sequence, index,
                                  index / packet.sample_rate_hz, packet.sample_rate_hz,
                                  packet.units, value, packet.lead_off, received_time])
        self.csv_handle.flush()
        self.packet_handle.flush()
        self.metadata["recorded_packets"] += 1
        self.metadata["recorded_samples"] += len(packet.samples)

    def close(self, statistics):
        if self.closed:
            return
        self.csv_handle.close()
        self.packet_handle.close()
        self.metadata.update(status="closed", stream_statistics=statistics)
        self._save_metadata()
        self.closed = True
