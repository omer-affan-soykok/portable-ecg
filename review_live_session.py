"""Check recorded packet/CSV integrity and summarize delivery; no signal diagnosis."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from live_stream import StreamState, parse_packet


def review_session(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")
    if type(metadata.get("protocol_version")) is not int or metadata["protocol_version"] != 1:
        raise ValueError("Unsupported metadata protocol version.")
    state = StreamState()
    first_sample = None
    first_arrival = last_arrival = None
    lead_off_samples = 0
    with (folder / "packets.jsonl").open("rb") as packets, (folder / "samples.csv").open() as samples:
        rows = csv.DictReader(samples)
        required = {"session_id", "sequence", "sample_index", "sample_rate_hz", "units",
                    "lead_off", "value", "device_seconds", "received_monotonic_seconds"}
        if not required <= set(rows.fieldnames or []):
            raise ValueError("CSV header is missing required session columns.")
        while True:
            line = packets.readline(16002)
            if not line:
                break
            packet = parse_packet(line.strip())
            if not state.accept(packet, 0):
                raise ValueError("Recorded packets overlap, change session/configuration, or arrive out of order.")
            if first_sample is None:
                first_sample = packet.first_sample
            if packet.lead_off:
                lead_off_samples += len(packet.samples)
            packet_arrival = None
            for index, value in enumerate(packet.samples, packet.first_sample):
                row = next(rows, None)
                if row is None:
                    raise ValueError("CSV ends before the recorded packets.")
                expected = {"session_id": packet.session_id, "sequence": str(packet.sequence),
                            "sample_index": str(index), "sample_rate_hz": str(packet.sample_rate_hz),
                            "units": packet.units, "lead_off": "" if packet.lead_off is None else str(packet.lead_off)}
                if any(row.get(key) != expected_value for key, expected_value in expected.items()):
                    raise ValueError(f"CSV identity/position/flag mismatch at sample {index}.")
                actual_value = float(row["value"])
                actual_time = float(row["device_seconds"])
                if (not math.isfinite(actual_value) or not math.isfinite(actual_time)
                        or not math.isclose(actual_value, value, rel_tol=1e-12, abs_tol=1e-12)
                        or not math.isclose(actual_time, index / packet.sample_rate_hz, rel_tol=1e-12, abs_tol=1e-12)):
                    raise ValueError(f"CSV value/time mismatch at sample {index}.")
                arrival = float(row["received_monotonic_seconds"])
                if not math.isfinite(arrival) or arrival < 0 or (last_arrival is not None and arrival < last_arrival):
                    raise ValueError("Host arrival times must be finite, nonnegative and nondecreasing.")
                if packet_arrival is not None and arrival != packet_arrival:
                    raise ValueError("CSV rows within a packet disagree on arrival time.")
                packet_arrival = arrival
                if first_arrival is None:
                    first_arrival = arrival
                last_arrival = arrival
        if next(rows, None) is not None:
            raise ValueError("CSV contains extra rows absent from the packet log.")
    closed = metadata.get("status") == "closed"
    if closed and any(type(metadata.get(name)) is not int or metadata[name] < 0
                      for name in ["recorded_samples", "recorded_packets"]):
        raise ValueError("Invalid closed-session metadata counts.")
    if closed and (metadata.get("recorded_samples") != state.received_samples
                   or metadata.get("recorded_packets") != state.received_packets):
        raise ValueError("Closed-session metadata counts disagree with the raw files.")
    fs = state.sample_rate_hz
    span = state.next_sample - first_sample if first_sample is not None else 0
    return {
        "source": metadata.get("source", "unknown"), "files_consistent": True,
        "clean_close_verified": closed, "empty_recording": state.received_samples == 0,
        **state.statistics(), "lead_off_samples": lead_off_samples,
        "sender_sample_span_seconds": span / fs if fs else 0,
        "received_sample_duration_seconds": state.received_samples / fs if fs else 0,
        "observable_gap_seconds": state.missing_samples / fs if fs else 0,
        "observable_sample_delivery_fraction": state.received_samples / span if span else None,
        "host_arrival_span_seconds": last_arrival - first_arrival if first_arrival is not None else 0,
        "raw_file_sha256": {name: file_hash(folder / name)
                            for name in ["metadata.json", "packets.jsonl", "samples.csv"]},
        "interpretation": "Recording integrity and transport summary only; no physiological quality assessment",
        "limitations": ["Unobserved packets before recording or after its end are not inferred",
                        "Host arrival span is not proof of ADC sampling accuracy",
                        "Monitor lifetime counters in metadata may include pre-recording traffic"],
    }


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    folder = args.folder
    if folder is None:
        root = Path(__file__).resolve().parent / "results/live_sessions"
        sessions = sorted(root.glob("*/packets.jsonl"))
        if not sessions:
            parser.error("No recorded sessions. Record one using live_monitor.py first.")
        folder = sessions[-1].parent
    try:
        report = review_session(folder)
    except (ValueError, OSError, KeyError, UnicodeError) as error:
        parser.exit(1, f"Session review failed: {error}\n")
    (folder / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Session:", folder)
    print("Source:", report["source"])
    print("Files consistent; clean close:", report["clean_close_verified"])
    print("Recorded samples:", report["received_samples"])
    print("Observable missing samples:", report["missing_samples"])
    print("Lead-off samples:", report["lead_off_samples"])
    print("Saved:", folder / "review.json")
    if not report["clean_close_verified"]:
        parser.exit(2, "Files agree, but a clean recording close was not verified.\n")


if __name__ == "__main__":
    main()
