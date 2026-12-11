"""Synthetic-noise sensitivity of frozen classifiers at reference beat centers."""

import csv
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from beat_features import extract_beat_windows, waveform_features
from classification_data import load_development_table, feature_matrix, WAVEFORM_FEATURES
from compare_detectors import CONDITIONS, add_noise
from ecg_analysis import load_segment
from run_grouped_experiments import scores
from train_baselines import write_csv


SEEDS = [17, 29, 43]
MODELS = ["random_forest", "svm_rbf"]


def noise_transition_counts(truth, clean, noisy):
    truth, clean, noisy = map(np.asarray, [truth, clean, noisy])
    if truth.shape != clean.shape or truth.shape != noisy.shape or truth.ndim != 1:
        raise ValueError("Truth, clean and noisy predictions must be aligned 1-D arrays.")
    return {
        "prediction_change_rate": float(np.mean(clean != noisy)),
        "new_errors_from_clean_correct": int(np.count_nonzero((clean == truth) & (noisy != truth))),
        "corrected_clean_errors": int(np.count_nonzero((clean != truth) & (noisy == truth))),
    }


def recompute_features(noisy, fs, reference_samples, source_rows):
    windows = extract_beat_windows(noisy, reference_samples, fs)
    kept_samples = reference_samples[windows["kept_positions"]]
    indices = np.array([int(row["window_index"]) for row in source_rows])
    np.testing.assert_array_equal(kept_samples[indices], [int(row["reference_sample"]) for row in source_rows])
    values = waveform_features(windows["windows_mv"][indices], fs, windows["before_samples"])
    # RR values and reference locations remain fixed: no detection is rerun.
    updated = [dict(row) for row in source_rows]
    for index, row in enumerate(updated):
        for name, array in values.items():
            row[name] = str(array[index])
    return updated


def main():
    project = Path(__file__).resolve().parent
    rows, _ = load_development_table(project)
    training = [row for row in rows if row["partition"] == "train"]
    validation = [row for row in rows if row["partition"] == "validation"]
    model_folder = project / "results/classification_baselines"
    manifest = json.loads((model_folder / "run_manifest.json").read_text())
    feature_path = project / "results/multi_record_study/features.csv"
    feature_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    if manifest["feature_table_sha256"] != feature_hash:
        raise ValueError("Saved baselines do not match this feature table; rerun train_baselines.py.")
    bundles = {name: joblib.load(model_folder / f"waveform_previous_rr_{name}.joblib") for name in MODELS}
    with (model_folder / "validation_predictions.csv").open() as handle:
        original_predictions = {
            (row["model"], row["record_id"], row["reference_sample"]): row["predicted_class"]
            for row in csv.DictReader(handle) if row["feature_set"] == "waveform_previous_rr"
        }
    output = project / "results/classifier_noise"
    output.mkdir(parents=True, exist_ok=True)
    trials, feature_changes = [], []
    pooled = {}
    model_hashes = {name: hashlib.sha256((model_folder / f"waveform_previous_rr_{name}.joblib").read_bytes()).hexdigest()
                    for name in MODELS}
    feature_scales = {}
    for name in WAVEFORM_FEATURES:
        values = np.array([float(row[name]) for row in training])
        feature_scales[name] = float(np.percentile(values, 75) - np.percentile(values, 25))
    example = None
    for record in sorted({row["record_id"] for row in validation}):
        source = [row for row in validation if row["record_id"] == record]
        truth = np.array([row["target_class"] for row in source])
        path = project / "data/raw/mitdb" / record
        header = wfdb.rdheader(str(path))
        segment = load_segment(path, 0, header.sig_len / header.fs)
        fs, ecg = segment["sampling_rate"], segment["ecg"]
        clean_predictions = {
            name: bundle["pipeline"].predict(feature_matrix(source, bundle["feature_names"]))
            for name, bundle in bundles.items()
        }
        for name in MODELS:
            np.testing.assert_array_equal(clean_predictions[name], [
                original_predictions[(name, record, row["reference_sample"])] for row in source
            ])
        for condition in CONDITIONS:
            for seed in ([17] if condition == "clean" else SEEDS):
                actual_seed = int(record) * 1000 + seed
                noisy = add_noise(ecg, fs, condition, actual_seed)
                changed = recompute_features(noisy, fs, segment["beat_samples"], source)
                if condition == "clean":
                    np.testing.assert_allclose(
                        feature_matrix(changed, bundles[MODELS[0]]["feature_names"]),
                        feature_matrix(source, bundles[MODELS[0]]["feature_names"]),
                        rtol=1e-10, atol=1e-10, equal_nan=True,
                    )
                if condition == "combined" and seed == SEEDS[0] and example is None:
                    example = (record, fs, ecg[:int(3 * fs)].copy(), noisy[:int(3 * fs)].copy())
                noise_rms = float(np.sqrt(np.mean((noisy - ecg) ** 2)))
                for feature in WAVEFORM_FEATURES:
                    difference = np.array([float(a[feature]) - float(b[feature]) for a, b in zip(changed, source)])
                    mae = float(np.mean(np.abs(difference)))
                    scale = feature_scales[feature]
                    feature_changes.append({
                        "record_id": record, "condition": condition, "seed": seed,
                        "feature": feature, "mean_absolute_change": mae,
                        "mean_signed_change": float(np.mean(difference)),
                        "mean_absolute_change_in_training_iqr": mae / scale if scale > 0 else "",
                    })
                for name, bundle in bundles.items():
                    predicted = bundle["pipeline"].predict(feature_matrix(changed, bundle["feature_names"]))
                    if condition == "clean":
                        np.testing.assert_array_equal(predicted, clean_predictions[name])
                    trials.append({
                        "record_id": record, "condition": condition, "seed": seed,
                        "actual_record_seed": actual_seed, "model": name,
                        "added_noise_rms_mv": noise_rms,
                        **scores(truth, predicted),
                        **noise_transition_counts(truth, clean_predictions[name], predicted),
                    })
                    pooled.setdefault((condition, seed, name), []).append((truth, clean_predictions[name], predicted))
            print(f"Finished {record}: {condition}", flush=True)
    pooled_rows = []
    for (condition, seed, model), blocks in pooled.items():
        truth, clean, predicted = [np.concatenate([block[index] for block in blocks]) for index in range(3)]
        pooled_rows.append({"condition": condition, "seed": seed, "model": model,
                            **scores(truth, predicted), **noise_transition_counts(truth, clean, predicted)})
    summary = []
    for condition in CONDITIONS:
        for model in MODELS:
            selected = [row for row in pooled_rows if row["condition"] == condition and row["model"] == model]
            summary.append({
                "condition": condition, "model": model, "seed_count": len(selected),
                **{f"{metric}_{stat}": float(function([row[metric] for row in selected]))
                   for metric in ["macro_f1_fixed_NSV", "S_recall", "V_recall", "prediction_change_rate"]
                   for stat, function in [("mean", np.mean), ("std", np.std)]},
            })
    for filename, values in [("record_trials.csv", trials), ("pooled_trials.csv", pooled_rows),
                             ("noise_summary.csv", summary), ("feature_changes.csv", feature_changes)]:
        write_csv(output / filename, values)
    metadata = {
        "models": model_hashes, "feature_table_sha256": feature_hash,
        "conditions": CONDITIONS, "base_seeds": SEEDS,
        "record_seed_rule": "int(record_id) * 1000 + base_seed",
        "records": sorted({row["record_id"] for row in validation}),
        "reference_centers_fixed": True, "rr_features_fixed": True,
        "refitting_performed": False, "reserved_test_evaluated": False,
        "noise_units": "white Gaussian SD and sinusoidal peak amplitude in mV",
        "drift_hz": 0.33, "mains_hz": 50,
        "source_sha256": {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                          for name in ["classifier_noise_study.py", "compare_detectors.py", "beat_features.py"]},
        "limitations": ["Existing validation subjects, not held-out test",
                        "Reference centering and fixed reference RR isolate waveform feature sensitivity",
                        "Synthetic additions, not real hardware noise", "Only four S validation beats",
                        "Improved noisy scores do not establish a beneficial preprocessing method"],
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(len(CONDITIONS))
    for axis, metric, title in [(axes[0], "macro_f1_fixed_NSV", "Macro F1"),
                                (axes[1], "prediction_change_rate", "Prediction change from original ECG")]:
        for name in MODELS:
            selected = [row for row in summary if row["model"] == name]
            axis.errorbar(x, [row[f"{metric}_mean"] for row in selected],
                           yerr=[row[f"{metric}_std"] for row in selected], marker="o", capsize=3, label=name)
        axis.set_xticks(x, list(CONDITIONS), rotation=20)
        axis.set(title=title, ylim=(0, 1))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
    figure.suptitle("Frozen classifiers, fixed reference locations: synthetic waveform-noise sensitivity")
    figure.tight_layout()
    figure.savefig(output / "classifier_noise_comparison.png", dpi=160)
    if example is not None:
        record, fs, clean, noisy = example
        figure, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, sharey=True)
        for axis, signal, label in zip(axes, [clean, noisy], ["Original ECG", "Combined synthetic additions"]):
            axis.plot(np.arange(signal.size) / fs, signal, linewidth=0.8)
            axis.set(title=f"Record {record}: {label}", ylabel="MLII (mV)")
            axis.grid(alpha=0.3)
        axes[-1].set_xlabel("Record time (seconds)")
        figure.tight_layout()
        figure.savefig(output / "noise_example.png", dpi=160)
    print(f"Saved {len(trials)} per-record and {len(pooled_rows)} pooled classifier trials to {output}")
    print("No detector rerun, model refit, denoising recommendation or reserved-test evaluation.")
    plt.show()


if __name__ == "__main__":
    main()
