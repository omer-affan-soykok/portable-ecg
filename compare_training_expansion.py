"""Compare fixed-model validation before/after more training subjects."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from train_baselines import write_csv


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main():
    project = Path(__file__).resolve().parent
    archives = sorted((project / "results/training_archives").glob("*/classification_baselines/validation_metrics.csv"))
    if not archives:
        raise ValueError("No previous training checkpoint found.")
    previous_folder = archives[-1].parent
    current_folder = project / "results/classification_baselines"
    old_predictions = read_csv(previous_folder / "validation_predictions.csv")
    new_predictions = read_csv(current_folder / "validation_predictions.csv")
    identity = lambda row: (row["feature_set"], row["model"], row["record_id"],
                            row["reference_sample"], row["true_class"])
    if {identity(row) for row in old_predictions} != {identity(row) for row in new_predictions}:
        raise ValueError("Validation cases changed; this would not isolate training expansion.")
    previous_archive = previous_folder.parent
    old_features = [row for row in read_csv(previous_archive / "multi_record_study/features.csv")
                    if row["partition"] == "validation"]
    new_features = [row for row in read_csv(project / "results/multi_record_study/features.csv")
                    if row["partition"] == "validation"]
    if old_features != new_features:
        raise ValueError("Validation features changed; comparison would not isolate training expansion.")
    old_manifest = json.loads((previous_folder / "run_manifest.json").read_text())
    new_manifest = json.loads((current_folder / "run_manifest.json").read_text())
    if old_manifest["hyperparameters"] != new_manifest["hyperparameters"]:
        raise ValueError("Model settings changed between checkpoints.")
    old = {(row["feature_set"], row["model"]): row for row in read_csv(previous_folder / "validation_metrics.csv")}
    rows = []
    for current in read_csv(current_folder / "validation_metrics.csv"):
        key = current["feature_set"], current["model"]
        previous = old[key]
        result = {"feature_set": key[0], "model": key[1]}
        for metric in ["accuracy", "macro_f1", "s_recall", "v_recall"]:
            before, after = float(previous[metric]), float(current[metric])
            result.update({f"previous_{metric}": before, f"expanded_{metric}": after,
                           f"change_{metric}": after - before})
        rows.append(result)
        print(f"{key[0]:27s} {key[1]:13s} | macro F1 "
              f"{result['previous_macro_f1']:.3f} → {result['expanded_macro_f1']:.3f}")
    output = project / "results/training_expansion"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_comparison.csv", rows)
    old_counts = read_csv(previous_folder / "class_counts.csv")
    new_counts = read_csv(current_folder / "class_counts.csv")
    write_csv(output / "class_count_comparison.csv", [
        {"checkpoint": checkpoint, **row} for checkpoint, values in [("original", old_counts), ("expanded", new_counts)]
        for row in values
    ])
    metadata = {
        "previous_checkpoint": str(previous_folder.parent),
        "validation_cases_identical": True,
        "validation_features_identical": True, "model_parameters_identical": True,
        "reserved_test_evaluated": False,
        "previous_run": json.loads((previous_folder / "run_manifest.json").read_text()),
        "expanded_run": json.loads((current_folder / "run_manifest.json").read_text()),
        "scope": "More training subjects, same model/feature definitions, same observed validation cases; not final test",
    }
    (output / "comparison_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for axis, model in zip(axes, ["random_forest", "svm_rbf"]):
        selected = [row for row in rows if row["model"] == model]
        x = np.arange(len(selected))
        axis.bar(x - 0.18, [row["previous_macro_f1"] for row in selected], width=0.36, label="Original training")
        axis.bar(x + 0.18, [row["expanded_macro_f1"] for row in selected], width=0.36, label="Expanded training")
        axis.set_xticks(x, ["Waveform", "+ previous RR", "+ both RR (offline)"])
        axis.set(title=model, ylabel="Validation macro F1", ylim=(0, 1))
        axis.grid(axis="y", alpha=0.3)
        axis.legend()
    figure.suptitle("Training expansion; identical observed validation cases")
    figure.tight_layout()
    figure.savefig(output / "training_expansion.png", dpi=160)
    print("Saved:", output)
    plt.show()


if __name__ == "__main__":
    main()
