"""Inspect the fixed detector on all of local record 100 (development only)."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from ecg_analysis import load_segment, detect_peaks, evaluate_detections


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    project = Path(__file__).resolve().parent
    record_path = project / "data/raw/mitdb/100"
    output = project / "results/detection/full_record"
    output.mkdir(parents=True, exist_ok=True)
    header = wfdb.rdheader(str(record_path))
    duration = header.sig_len / header.fs
    segment = load_segment(record_path, 0, duration)
    ecg, fs = segment["ecg"], segment["sampling_rate"]
    references = segment["beat_samples"]
    threshold, separation, tolerance = 0.5, 0.250, 0.050
    print("Checking all of record 100 with fixed settings...", flush=True)
    candidates, detected = detect_peaks(ecg, fs, threshold, separation)
    result = evaluate_detections(references, detected, fs, tolerance)
    pairs = result["matched_pairs"]
    extra, missed = result["extra_samples"], result["missed_samples"]
    summary = {
        "record": "100", "channel": "MLII", "sampling_rate_hz": fs,
        "duration_seconds": duration, "threshold_mv": threshold,
        "separation_seconds": separation, "tolerance_seconds": tolerance,
        "reference_beats": references.size, "candidates": candidates.size,
        "detections": detected.size,
        **{key: result[key] for key in
           ["tp", "fp", "fn", "precision", "recall", "f1", "mae_ms"]},
    }
    write_csv(output / "summary.csv", [summary])
    print(f"Duration: {duration:.3f} s | reference beats: {references.size}")
    print("Excluded annotation symbols:", segment["excluded_symbols"])
    print(f"Candidates: {candidates.size} | retained: {detected.size}")
    print(f"TP: {result['tp']} | FP: {result['fp']} | FN: {result['fn']}")
    print(f"Precision: {result['precision']:.2%} | recall: {result['recall']:.2%}")
    print(f"Matched-beat mean absolute timing error: {result['mae_ms']:.2f} ms")

    events = [("TP", int(r), int(d)) for r, d in pairs]
    events += [("FP", None, int(d)) for d in extra]
    events += [("FN", int(r), None) for r in missed]
    events.sort(key=lambda event: event[1] if event[1] is not None else event[2])
    labels = dict(zip(references.tolist(), segment["beat_symbols"].tolist()))
    # These are detection recalls grouped by reference labels, not classifier scores.
    symbol_rows = []
    for symbol in np.unique(segment["beat_symbols"]):
        symbol_samples = references[segment["beat_symbols"] == symbol]
        matched_count = int(np.count_nonzero(np.isin(symbol_samples, pairs[:, 0])))
        symbol_rows.append({
            "reference_symbol": symbol, "reference_beats": symbol_samples.size,
            "matched_beats": matched_count,
            "missed_beats": symbol_samples.size - matched_count,
            "detection_recall": matched_count / symbol_samples.size,
        })
    write_csv(output / "recall_by_reference_symbol.csv", symbol_rows)
    print("Detection recall by reference symbol (not classification):")
    for row in symbol_rows:
        print(f"  {row['reference_symbol']}: {row['matched_beats']}/"
              f"{row['reference_beats']} ({row['detection_recall']:.1%})")
    write_csv(output / "events.csv", [{
        "status": status, "reference_symbol": labels.get(r, ""),
        "reference_sample": r, "detected_sample": d,
        "reference_seconds": r / fs if r is not None else None,
        "detected_seconds": d / fs if d is not None else None,
        "signed_error_ms": (d - r) / fs * 1000
        if r is not None and d is not None else None,
    } for status, r, d in events])

    # Match once over the full recording. Bin those outcomes afterward so
    # minute boundaries cannot turn a valid match into an FP/FN pair.
    minute_rows = []
    for start in range(0, int(np.ceil(duration)), 60):
        end = min(start + 60, duration)
        count = lambda samples: int(np.count_nonzero(
            (samples / fs >= start) & (samples / fs < end)
        ))
        minute_rows.append({
            "start_seconds": start, "end_seconds": end,
            "tp_by_reference_time": count(pairs[:, 0]),
            "fp_by_detection_time": count(extra),
            "fn_by_reference_time": count(missed),
        })
    assert sum(row["tp_by_reference_time"] for row in minute_rows) == result["tp"]
    assert sum(row["fp_by_detection_time"] for row in minute_rows) == result["fp"]
    assert sum(row["fn_by_reference_time"] for row in minute_rows) == result["fn"]
    write_csv(output / "minute_counts.csv", minute_rows)
    figure, axis = plt.subplots(figsize=(12, 4))
    minutes = [row["start_seconds"] / 60 for row in minute_rows]
    axis.bar(minutes, [row["fp_by_detection_time"] for row in minute_rows],
             width=0.4, align="edge", color="darkorange", label="FP")
    axis.bar(np.array(minutes) + 0.4,
             [row["fn_by_reference_time"] for row in minute_rows],
             width=0.4, align="edge", color="purple", label="FN")
    axis.set(title="Record 100: errors by minute, fixed detector settings",
             xlabel="Record time (minutes); final bin may be shorter",
             ylabel="Event count")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "errors_by_minute.png", dpi=160)

    # Select examples by evaluation outcome, never to modify detections.
    examples = []
    for status, samples in [("FP", extra), ("FN", missed)]:
        for sample in samples:
            if all(abs(int(sample) - previous) > 3 * fs
                   for _, previous in examples):
                examples.append((status, int(sample)))
                if sum(kind == status for kind, _ in examples) >= 2:
                    break
    if examples:
        figure, axes = plt.subplots(len(examples), 1,
                                    figsize=(12, 3 * len(examples)), squeeze=False)
        for axis, (status, center) in zip(axes[:, 0], examples):
            left, right = max(0, center - int(2 * fs)), min(ecg.size, center + int(2 * fs))
            axis.plot(np.arange(left, right) / fs, ecg[left:right], linewidth=0.8)
            for samples, color, marker, label in [
                (references, "red", "o", "Reference"),
                (detected, "green", "x", "Detection"),
                (extra, "darkorange", "x", "FP"),
                (missed, "purple", "s", "FN"),
            ]:
                visible = samples[(samples >= left) & (samples < right)]
                axis.scatter(visible / fs, ecg[visible], color=color,
                             marker=marker, label=label, zorder=3, s=40)
            axis.axhline(threshold, linestyle="--", color="gray", linewidth=0.8)
            axis.axvline(center / fs, linestyle=":", color="black", linewidth=0.8)
            axis.set(title=f"{status} example at {center / fs:.3f} s",
                     xlabel="Record time (seconds)", ylabel="MLII (mV)")
            axis.legend(loc="upper right", ncol=4)
            axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(output / "error_examples.png", dpi=160)
    else:
        print("No FP/FN examples for these settings.")

    print("Saved results to:", output)
    print("Same-record development audit; not held-out or patient-disjoint validation.")
    print("Full-record detection is offline; segment boundaries may change separation outcomes.")
    print("Rerunning replaces the generated files. Close all graph windows to finish.")
    plt.show()


if __name__ == "__main__":
    main()
