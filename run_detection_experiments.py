"""Run local offline development experiments; save CSV and a summary plot."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from ecg_analysis import load_segment, detect_peaks, evaluate_detections


def main():
    project = Path(__file__).resolve().parent
    record_path = project / "data" / "raw" / "mitdb" / "100"
    output = project / "results" / "detection"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    event_rows = []

    # Compare settings only on the original development excerpt.
    experiments = [
        ("development_sweep", 0, 10, threshold, separation)
        for threshold in [-0.3, 0.5, 0.9]
        for separation in [0.0, 0.250]
    ]
    # Freeze the current setting before inspecting later segments.
    # Same-record checks are not patient-disjoint or held-out test results.
    experiments += [
        ("same_record_check", start, 10, 0.5, 0.250)
        for start in [10, 30, 60]
    ]
    cache = {}
    for role, start, duration, threshold, separation in experiments:
        key = (start, duration)
        if key not in cache:
            cache[key] = load_segment(record_path, start, duration)
        segment = cache[key]
        fs = segment["sampling_rate"]
        candidates, detected = detect_peaks(
            segment["ecg"], fs, threshold, separation
        )
        result = evaluate_detections(segment["beat_samples"], detected, fs)
        row = {
            "role": role, "record": "100", "channel": "MLII",
            "start_seconds": start, "duration_seconds": duration,
            "sampling_rate_hz": fs, "threshold_mv": threshold,
            "separation_seconds": separation, "tolerance_seconds": 0.050,
            "reference_beats": segment["beat_samples"].size,
            "candidates": candidates.size, "detections": detected.size,
            **{name: result[name] for name in
               ["tp", "fp", "fn", "precision", "recall", "f1", "mae_ms"]},
        }
        rows.append(row)
        print(
            f"{role:19s} {start:3d}-{start + duration:3d}s | "
            f"threshold {threshold:4.1f}, separation {separation:.3f}s | "
            f"TP {result['tp']:2d} FP {result['fp']:3d} FN {result['fn']:2d} | "
            f"precision {result['precision']:.1%}, recall {result['recall']:.1%}"
        )
        # Export event locations for later inspection. Both coordinate systems
        # are explicit: segment-relative samples and absolute record time.
        events = [("TP", int(r), int(d)) for r, d in result["matched_pairs"]]
        events += [("FP", None, int(d)) for d in result["extra_samples"]]
        events += [("FN", int(r), None) for r in result["missed_samples"]]
        for status, reference, detection in events:
            event_rows.append({
                "role": role, "start_seconds": start,
                "threshold_mv": threshold, "separation_seconds": separation,
                "status": status,
                "reference_segment_sample": reference,
                "detected_segment_sample": detection,
                "reference_record_seconds": (
                    (segment["start_sample"] + reference) / fs
                    if reference is not None else None
                ),
                "detected_record_seconds": (
                    (segment["start_sample"] + detection) / fs
                    if detection is not None else None
                ),
                "signed_error_ms": (
                    (detection - reference) / fs * 1000
                    if reference is not None and detection is not None else None
                ),
            })

    for filename, records in [("summary.csv", rows), ("events.csv", event_rows)]:
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    sweep = [row for row in rows if row["role"] == "development_sweep"]
    labels = [f"{r['threshold_mv']} mV\n{r['separation_seconds']} s" for r in sweep]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric in zip(axes, ["precision", "recall"]):
        axis.bar(labels, [100 * r[metric] for r in sweep])
        axis.set_ylim(0, 105)
        axis.set_ylabel(f"{metric.capitalize()} (%)")
        axis.set_xlabel("Threshold / minimum separation")
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Record 100, 0–10 s: development parameter comparison")
    figure.tight_layout()
    figure.savefig(output / "development_comparison.png", dpi=160)
    print("\nSaved summary.csv, events.csv, and development_comparison.png to:")
    print(output)
    print("These are development and same-record checks, not held-out validation.")
    print("Rerunning this script replaces these generated results.")
    plt.show()


if __name__ == "__main__":
    main()
