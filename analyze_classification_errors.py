"""Inspect errors from the fixed original Random Forest + previous-RR baseline."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from classification_data import CLASSES, load_development_table
from train_baselines import write_csv


def main():
    project = Path(__file__).resolve().parent
    rows, _ = load_development_table(project)
    validation = [row for row in rows if row["partition"] == "validation"]
    source_lookup = {(row["record_id"], row["reference_sample"]): row for row in validation}
    baseline = project / "results/classification_baselines"
    with (baseline / "validation_predictions.csv").open() as handle:
        predictions = [row for row in csv.DictReader(handle)
                       if row["model"] == "random_forest" and row["feature_set"] == "waveform_previous_rr"]
    if len(predictions) != len(validation):
        raise ValueError("Baseline prediction count differs from the current development table; rerun baseline.")
    for row in predictions:
        source = source_lookup.get((row["record_id"], row["reference_sample"]))
        if source is None or source["target_class"] != row["true_class"]:
            raise ValueError("Baseline predictions do not match the current table.")
    output = project / "results/classification_error_analysis"
    output.mkdir(parents=True, exist_ok=True)
    records = sorted({row["record_id"] for row in predictions})
    summary = []
    for record in records:
        for truth in CLASSES:
            for predicted in CLASSES:
                count = sum(row["record_id"] == record and row["true_class"] == truth
                            and row["predicted_class"] == predicted for row in predictions)
                summary.append({"record_id": record, "true_class": truth,
                                "predicted_class": predicted, "count": count})
    write_csv(output / "confusion_by_record.csv", summary)
    # Retain all rare S validation cases, whether correctly classified or not.
    s_cases = []
    for row in predictions:
        if row["true_class"] == "S":
            source = source_lookup[(row["record_id"], row["reference_sample"])]
            s_cases.append({**row, "previous_rr_seconds": source["previous_rr_seconds"],
                            "next_rr_seconds": source["next_rr_seconds"]})
    write_csv(output / "all_validation_S_cases.csv", s_cases,
              [*predictions[0], "previous_rr_seconds", "next_rr_seconds"])
    figure, axes = plt.subplots(3, len(records), figsize=(6 * len(records), 9), squeeze=False)
    selections = []
    for column, record in enumerate(records):
        with np.load(project / f"results/multi_record_study/{record}_windows.npz", allow_pickle=False) as data:
            windows, time = data["windows_mv"], data["relative_time_seconds"] * 1000
        for index, truth in enumerate(CLASSES):
            axis = axes[index, column]
            eligible = [row for row in predictions if row["record_id"] == record
                        and row["true_class"] == truth and row["predicted_class"] != truth]
            axis.set(xlabel="Time relative to reference center (ms)", ylabel="MLII (mV)")
            axis.grid(alpha=0.3)
            if not eligible:
                support = sum(row["record_id"] == record and row["true_class"] == truth
                              for row in predictions)
                axis.set_axis_off()
                axis.text(0.5, 0.5, f"Record {record}: {support} {truth} cases, 0 errors",
                          ha="center", va="center", transform=axis.transAxes)
                continue
            # Deterministic first chronological error, not a handpicked best/worst example.
            example = min(eligible, key=lambda row: int(row["reference_sample"]))
            source = source_lookup[(record, example["reference_sample"])]
            window = windows[int(source["window_index"])]
            axis.plot(time, window, linewidth=1)
            axis.axvline(0, linestyle="--", color="gray")
            axis.set_title(f"{record} at {float(source['reference_seconds']):.3f}s: "
                           f"true {truth} → predicted {example['predicted_class']}")
            selections.append(example)
    write_csv(output / "plotted_error_examples.csv", selections, list(predictions[0]))
    figure.suptitle("Original RF + previous RR: first error per class and validation record")
    figure.tight_layout()
    figure.savefig(output / "error_waveforms.png", dpi=160)
    print("Saved baseline error inspection to:", output)
    print("All four validation S cases are exported; reference-centered development results only.")
    plt.show()


if __name__ == "__main__":
    main()
