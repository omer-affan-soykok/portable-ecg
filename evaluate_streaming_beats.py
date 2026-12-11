"""Feed native-rate MIT-BIH data causally; evaluate with reference beats separately."""

from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from ecg_analysis import load_segment, evaluate_detections
from live_stream import Packet
from streaming_beats import StreamingBeatTracker
from train_baselines import write_csv


def main():
    project = Path(__file__).resolve().parent
    output = project / "results/streaming_beats"
    output.mkdir(parents=True, exist_ok=True)
    summaries, events = [], []
    for record in ["100", "105", "108"]:
        path = project / "data/raw/mitdb" / record
        header = wfdb.rdheader(str(path))
        segment = load_segment(path, 0, header.sig_len / header.fs)
        fs, ecg = int(segment["sampling_rate"]), segment["ecg"]
        tracker = StreamingBeatTracker()
        detected = []
        last_seen = -1
        for sequence, start in enumerate(range(0, len(ecg), 25)):
            tracker.process(Packet(record, sequence, start, fs, "mV", tuple(ecg[start:start + 25])))
            # Save emitted candidates before the display deque eventually trims them.
            for sample, _ in tracker.beats:
                if sample > last_seen:
                    detected.append(sample)
                    last_seen = sample
        result = evaluate_detections(segment["beat_samples"], np.array(detected, dtype=int), fs)
        summaries.append({
            "record_id": record, "sample_rate_hz": fs,
            "reference_beats": segment["beat_samples"].size,
            "warmup_reference_beats_included_in_scoring": int(np.count_nonzero(segment["beat_samples"] < 2 * fs)),
            **{key: result[key] for key in ["tp", "fp", "fn", "precision", "recall", "f1", "mae_ms"]},
        })
        for status, samples in [("FP", result["extra_samples"]), ("FN", result["missed_samples"])]:
            for sample in samples:
                events.append({"record_id": record, "status": status,
                               "sample": sample, "record_seconds": sample / fs})
        print(f"{record}: TP {result['tp']} FP {result['fp']} FN {result['fn']} | "
              f"F1 {result['f1']:.3f}", flush=True)
    write_csv(output / "native_rate_metrics.csv", summaries)
    write_csv(output / "unmatched_events.csv", events, ["record_id", "status", "sample", "record_seconds"])
    manifest = {
        "records": ["100", "105", "108"], "reserved_test_evaluated": False,
        "protocol": "Causal native-rate samples, no dropped packets, full-record warmup included in scoring",
        "parameters": {"warmup_seconds": 2, "history_seconds": 2, "percentile": 99,
                       "threshold_fraction": 0.60, "refractory_seconds": 0.250,
                       "rate_minimum_intervals": 3, "rate_median_intervals": 5,
                       "no_candidate_timeout_seconds": 3},
        "source_sha256": hashlib.sha256((project / "streaming_beats.py").read_bytes()).hexdigest(),
        "scope": "Development beat detection only; not hardware or rate-accuracy validation",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar([row["record_id"] for row in summaries], [row["f1"] for row in summaries])
    axis.set(ylim=(0, 1), ylabel="Beat detection F1", xlabel="Development recording",
             title="Experimental causal tracker on native 360 Hz data; warmup included")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "native_rate_comparison.png", dpi=160)
    print("Saved:", output)
    print("No resampling, hardware validation or instantaneous-rate accuracy claim.")
    plt.show()


if __name__ == "__main__":
    main()
