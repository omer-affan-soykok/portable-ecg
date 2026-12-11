"""Audit both detectors on development records, without opening reserved data."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from compare_detectors import DETECTORS, run_detector, METRICS
from ecg_analysis import load_segment, evaluate_detections
from prepare_study import validate_plan, ensure_record


def main():
    project = Path(__file__).resolve().parent
    config = json.loads((project / "study_config.json").read_text())
    plan = validate_plan(config)
    records = [record for record, (partition, _) in plan.items() if partition != "reserved_test"]
    raw = project / "data/raw/mitdb"
    for record in records:
        ensure_record(raw, record, False)
    output = project / "results/multi_record_study/detection"
    output.mkdir(parents=True, exist_ok=True)
    rows, symbol_rows, errors = [], [], []
    for record in records:
        header = wfdb.rdheader(str(raw / record))
        segment = load_segment(raw / record, 0, header.sig_len / header.fs)
        fs = segment["sampling_rate"]
        references = segment["beat_samples"]
        symbol_lookup = dict(zip(references.tolist(), segment["beat_symbols"].tolist()))
        for detector in DETECTORS:
            detected = run_detector(detector, segment["ecg"], fs)
            result = evaluate_detections(references, detected, fs)
            rows.append({
                "record_id": record, "partition": plan[record][0],
                "subject_group": plan[record][1], "detector": detector,
                "reference_beats": references.size,
                **{metric: result[metric] for metric in METRICS},
            })
            for symbol in np.unique(segment["beat_symbols"]):
                samples = references[segment["beat_symbols"] == symbol]
                count = int(np.count_nonzero(np.isin(samples, result["matched_pairs"][:, 0])))
                symbol_rows.append({
                    "record_id": record, "detector": detector, "reference_symbol": symbol,
                    "reference_beats": samples.size, "matched": count,
                    "detection_recall": count / samples.size,
                })
            for status, samples in [("FP", result["extra_samples"]), ("FN", result["missed_samples"])]:
                for sample in samples:
                    errors.append({
                        "record_id": record, "detector": detector, "status": status,
                        "record_sample": sample, "record_seconds": sample / fs,
                        "reference_symbol": symbol_lookup.get(int(sample), "") if status == "FN" else "",
                    })
            print(f"{record} {detector:13s}: TP {result['tp']:4d} FP {result['fp']:4d} "
                  f"FN {result['fn']:4d} | F1 {result['f1']:.2%}", flush=True)
    for filename, values, fields in [
        ("record_metrics.csv", rows, list(rows[0])),
        ("recall_by_symbol.csv", symbol_rows, list(symbol_rows[0])),
        ("unmatched_events.csv", errors,
         ["record_id", "detector", "status", "record_sample", "record_seconds", "reference_symbol"]),
    ]:
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    # Report pooled event counts alongside per-record metrics; avoid averaging percentages.
    pooled = []
    for partition in ["train", "validation"]:
        for detector in DETECTORS:
            selected = [row for row in rows if row["partition"] == partition and row["detector"] == detector]
            tp, fp, fn = [sum(row[name] for row in selected) for name in ["tp", "fp", "fn"]]
            pooled.append({
                "partition": partition, "detector": detector, "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "recall": tp / (tp + fn) if tp + fn else float("nan"),
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
            })
    with (output / "pooled_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pooled[0]))
        writer.writeheader()
        writer.writerows(pooled)
    figure, axis = plt.subplots(figsize=(12, 4))
    x = np.arange(len(records))
    for offset, detector in zip([-0.18, 0.18], DETECTORS):
        selected = [row for row in rows if row["detector"] == detector]
        axis.bar(x + offset, [100 * row["f1"] for row in selected], width=0.36, label=detector)
    axis.set_xticks(x, [f"{record}\n{plan[record][0]}" for record in records])
    axis.set(ylabel="Detection F1 (%)", ylim=(0, 105),
             title="Fixed detector settings across development subjects; reserved test untouched")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "record_comparison.png", dpi=160)
    print("Saved development audit to:", output)
    print("Detection metrics only. No arrhythmia classifier or reserved-test evaluation.")
    plt.show()


if __name__ == "__main__":
    main()
