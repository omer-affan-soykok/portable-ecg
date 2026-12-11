"""Offline detector-to-classifier validation with explicit joint event accounting."""

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from beat_features import extract_beat_windows, waveform_features, rr_context
from classification_data import CLASSES, map_symbol, feature_matrix, load_development_table
from ecg_analysis import load_segment, detect_qrs_energy, evaluate_detections
from train_baselines import write_csv


def joint_counts(reference_classes, predicted_classes, matched_pairs):
    """Count joint outcomes; None reference classes explicitly exclude F/Q/pacing.

    `predicted_classes` includes every detection; None means no complete window.
    Wrong labels count as FN for the reference class and FP for the prediction.
    """
    counts = {label: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for label in CLASSES}
    for label in reference_classes.values():
        if label is not None:
            counts[label]["support"] += 1
    matched_references, matched_detections = set(), set()
    for reference, detection in matched_pairs:
        reference, detection = int(reference), int(detection)
        matched_references.add(reference)
        matched_detections.add(detection)
        truth, predicted = reference_classes[reference], predicted_classes[detection]
        if truth is None:
            continue
        if predicted == truth:
            counts[truth]["tp"] += 1
        else:
            counts[truth]["fn"] += 1
            if predicted is not None:
                counts[predicted]["fp"] += 1
    for reference, truth in reference_classes.items():
        if reference not in matched_references and truth is not None:
            counts[truth]["fn"] += 1
    for detection, predicted in predicted_classes.items():
        if detection not in matched_detections and predicted is not None:
            counts[predicted]["fp"] += 1
    return counts


def main():
    project = Path(__file__).resolve().parent
    source_rows, _ = load_development_table(project)
    records = sorted({row["record_id"] for row in source_rows if row["partition"] == "validation"})
    baseline_folder = project / "results/classification_baselines"
    baseline_manifest = json.loads((baseline_folder / "run_manifest.json").read_text())
    feature_hash = hashlib.sha256((project / "results/multi_record_study/features.csv").read_bytes()).hexdigest()
    if baseline_manifest["feature_table_sha256"] != feature_hash:
        raise ValueError("Frozen classifier inputs are stale; rerun baseline training.")
    models = {name: joblib.load(baseline_folder / f"waveform_previous_rr_{name}.joblib")
              for name in ["random_forest", "svm_rbf"]}
    output = project / "results/offline_pipeline"
    output.mkdir(parents=True, exist_ok=True)
    detection_rows, class_rows, event_rows, summaries = [], [], [], []
    pooled = {name: {label: {key: 0 for key in ["tp", "fp", "fn", "support"]}
                     for label in CLASSES} for name in models}
    for record in records:
        path = project / "data/raw/mitdb" / record
        header = wfdb.rdheader(str(path))
        segment = load_segment(path, 0, header.sig_len / header.fs)
        ecg, fs = segment["ecg"], segment["sampling_rate"]
        references = segment["beat_samples"]
        reference_symbols = dict(zip(references.tolist(), segment["beat_symbols"].tolist()))
        reference_classes = {sample: map_symbol(symbol) for sample, symbol in reference_symbols.items()}
        detected = detect_qrs_energy(ecg, fs)["detected_samples"]
        detection = evaluate_detections(references, detected, fs)
        pairs = detection["matched_pairs"]
        detection_rows.append({"record_id": record, **{
            key: detection[key] for key in ["tp", "fp", "fn", "precision", "recall", "f1", "mae_ms"]
        }})
        windows = extract_beat_windows(ecg, detected, fs)
        kept = windows["kept_positions"]
        features = waveform_features(windows["windows_mv"], fs, windows["before_samples"])
        previous, following = rr_context(detected, fs)
        # Feature construction receives only waveform/detection-derived information.
        feature_rows = [{
            **{name: str(values[index]) for name, values in features.items()},
            "previous_rr_seconds": str(previous[position]),
            "next_rr_seconds": str(following[position]),
        } for index, position in enumerate(kept)]
        matched = {int(d): int(r) for r, d in pairs}
        matched_reference_set = set(matched.values())
        for name, bundle in models.items():
            predicted = (bundle["pipeline"].predict(feature_matrix(feature_rows, bundle["feature_names"]))
                         if feature_rows else np.array([], dtype=str))
            predictions = dict.fromkeys(detected.tolist(), None)
            predictions.update(zip(detected[kept].tolist(), predicted.tolist()))
            counts = joint_counts(reference_classes, predictions, pairs)
            for label in CLASSES:
                for key, value in counts[label].items():
                    pooled[name][label][key] += value
                class_rows.append({"record_id": record, "model": name, "class": label, **counts[label]})
            no_window = len(detected) - len(kept)
            summaries.append({"record_id": record, "model": name,
                              "detections": len(detected), "complete_windows": len(kept),
                              "unavailable_windows": no_window,
                              "N_S_V_references": sum(label is not None for label in reference_classes.values()),
                              "correctly_detected_and_classified": sum(counts[c]["tp"] for c in CLASSES)})
            for sample, prediction in predictions.items():
                reference = matched.get(sample)
                truth = reference_classes[reference] if reference is not None else None
                if reference is None:
                    status = "unmatched_detection" if prediction is not None else "unmatched_detection_no_window"
                elif truth is None:
                    status = "excluded_reference_class"
                elif prediction is None:
                    status = "matched_no_window"
                else:
                    status = "correct_class" if prediction == truth else "wrong_class"
                event_rows.append({
                    "record_id": record, "model": name, "status": status,
                    "reference_sample": reference, "detected_sample": sample,
                    "reference_symbol": reference_symbols.get(reference, ""),
                    "true_class": truth, "predicted_class": prediction,
                    "record_seconds": sample / fs,
                })
            for reference in references:
                if int(reference) not in matched_reference_set:
                    event_rows.append({
                        "record_id": record, "model": name, "status": "missed_detection",
                        "reference_sample": int(reference), "detected_sample": None,
                        "reference_symbol": reference_symbols[int(reference)],
                        "true_class": reference_classes[int(reference)], "predicted_class": None,
                        "record_seconds": reference / fs,
                    })
            print(f"{record} {name}: {len(detected)} detections, {no_window} incomplete windows, "
                  f"{sum(counts[c]['tp'] for c in CLASSES)} correctly detected and classified", flush=True)
    pooled_rows = []
    for name in models:
        for label in CLASSES:
            counts = pooled[name][label]
            tp, fp, fn = [counts[key] for key in ["tp", "fp", "fn"]]
            pooled_rows.append({
                "model": name, "class": label, **counts,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            })
    for filename, values in [("detection_metrics.csv", detection_rows), ("record_class_counts.csv", class_rows),
                             ("record_summary.csv", summaries), ("events.csv", event_rows),
                             ("joint_class_metrics.csv", pooled_rows)]:
        write_csv(output / filename, values)
    manifest = {
        "records": records, "detector": "slope_energy, region-based candidates",
        "classifier_features": "original waveform + detection-derived previous RR",
        "matching": "Chronological one-to-one, 50 ms exercise tolerance, all reference beat symbols",
        "excluded_classification_symbols": ["F", "/", "f", "Q"],
        "incomplete_window_policy": "Matched N/S/V references without a complete detected window count as joint FN",
        "unmatched_detection_policy": "A classified unmatched detection adds FP to its predicted class",
        "wrong_class_policy": "FN for reference class and FP for predicted class",
        "reserved_test_evaluated": False, "refitting_performed": False,
        "limitations": ["Offline; future waveform context and global energy threshold",
                        "Observed validation data; not held-out test",
                        "Custom exercise metric, not a claim of standard-compliant benchmark evaluation",
                        "Only four S validation reference beats"],
        "model_sha256": {name: hashlib.sha256((baseline_folder / f"waveform_previous_rr_{name}.joblib").read_bytes()).hexdigest()
                         for name in models},
        "feature_table_sha256": feature_hash,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, name in zip(axes, models):
        selected = [row for row in pooled_rows if row["model"] == name]
        x = np.arange(3)
        for offset, metric in zip([-0.25, 0, 0.25], ["precision", "recall", "f1"]):
            axis.bar(x + offset, [row[metric] for row in selected], width=0.25, label=metric)
        axis.set_xticks(x, CLASSES)
        axis.set(title=name, ylim=(0, 1.05), ylabel="Joint event score")
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Offline detector → frozen classifier: validation event accounting")
    figure.tight_layout()
    figure.savefig(output / "joint_classification.png", dpi=160)
    print("Saved joint offline validation reports to:", output)
    print("Reference annotations enter matching/scoring only, not detection or classifier features.")
    plt.show()


if __name__ == "__main__":
    main()
