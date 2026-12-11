"""Fit fixed offline N/S/V baselines on training subjects; report validation only."""

import csv
import hashlib
import json
from pathlib import Path
import platform

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from classification_data import CLASSES, SYMBOL_TO_CLASS, FEATURE_SETS, load_development_table, feature_matrix


def make_model(name):
    if name == "majority":
        classifier = DummyClassifier(strategy="most_frequent")
    elif name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=42, n_jobs=2,
        )
    elif name == "svm_rbf":
        classifier = SVC(C=1.0, gamma="scale", kernel="rbf", class_weight="balanced", cache_size=256)
    else:
        raise ValueError(f"Unknown model: {name}")
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if name == "svm_rbf":
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("classifier", classifier)])


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    project = Path(__file__).resolve().parent
    rows, excluded = load_development_table(project)
    training = [row for row in rows if row["partition"] == "train"]
    validation = [row for row in rows if row["partition"] == "validation"]
    if {row["subject_group"] for row in training} & {row["subject_group"] for row in validation}:
        raise ValueError("Subject overlap detected.")
    y_train = np.array([row["target_class"] for row in training])
    y_validation = np.array([row["target_class"] for row in validation])
    if set(y_train) != set(CLASSES) or set(y_validation) != set(CLASSES):
        raise ValueError("All three classes must be represented in both development partitions.")
    output = project / "results/classification_baselines"
    output.mkdir(parents=True, exist_ok=True)
    counts = [{"partition": partition, "class": label,
               "count": int(np.count_nonzero(values == label))}
              for partition, values in [("train", y_train), ("validation", y_validation)]
              for label in CLASSES]
    write_csv(output / "class_counts.csv", counts)
    write_csv(output / "excluded_beats.csv", [
        {key: row[key] for key in ["record_id", "partition", "reference_sample", "reference_symbol"]}
        for row in excluded
    ], ["record_id", "partition", "reference_sample", "reference_symbol"])
    print("Training counts:", {c: int(np.count_nonzero(y_train == c)) for c in CLASSES})
    print("Validation counts:", {c: int(np.count_nonzero(y_validation == c)) for c in CLASSES})
    metrics, class_metrics, predictions, per_record = [], [], [], []
    figure, axes = plt.subplots(3, 3, figsize=(12, 11))
    parameters = {}
    for column, (feature_set, names) in enumerate(FEATURE_SETS.items()):
        x_train = feature_matrix(training, names)
        x_validation = feature_matrix(validation, names)
        if np.any(np.all(np.isnan(x_train), axis=0)):
            raise ValueError("An entire training feature column is missing.")
        for index, name in enumerate(["majority", "random_forest", "svm_rbf"]):
            model = make_model(name)
            model.fit(x_train, y_train)  # Validation never enters fit or fit_transform.
            predicted = model.predict(x_validation)
            report = classification_report(y_validation, predicted, labels=CLASSES,
                                           output_dict=True, zero_division=0)
            matrix = confusion_matrix(y_validation, predicted, labels=CLASSES)
            row = {
                "feature_set": feature_set, "model": name,
                "accuracy": accuracy_score(y_validation, predicted),
                "macro_f1": f1_score(y_validation, predicted, labels=CLASSES, average="macro", zero_division=0),
                "weighted_f1": report["weighted avg"]["f1-score"],
                "macro_recall": report["macro avg"]["recall"],
                "s_recall": report["S"]["recall"], "v_recall": report["V"]["recall"],
            }
            metrics.append(row)
            print(f"{feature_set:27s} {name:13s} | accuracy {row['accuracy']:.2%} "
                  f"macro F1 {row['macro_f1']:.3f} S recall {row['s_recall']:.2%}", flush=True)
            for label in CLASSES:
                class_metrics.append({"feature_set": feature_set, "model": name,
                                      "class": label, **report[label]})
            for record in sorted({row["record_id"] for row in validation}):
                mask = np.array([row["record_id"] == record for row in validation])
                per_record.append({
                    "feature_set": feature_set, "model": name, "record_id": record,
                    "support": int(mask.sum()),
                    "accuracy": accuracy_score(y_validation[mask], predicted[mask]),
                    "macro_f1_fixed_NSV": f1_score(y_validation[mask], predicted[mask], labels=CLASSES,
                                                   average="macro", zero_division=0),
                })
            for source, truth, prediction in zip(validation, y_validation, predicted):
                predictions.append({
                    "feature_set": feature_set, "model": name,
                    "record_id": source["record_id"], "subject_group": source["subject_group"],
                    "reference_sample": source["reference_sample"],
                    "reference_symbol": source["reference_symbol"],
                    "true_class": truth, "predicted_class": prediction,
                })
            stem = f"{feature_set}_{name}"
            joblib.dump({"pipeline": model, "feature_names": names,
                         "class_order": CLASSES, "symbol_mapping": SYMBOL_TO_CLASS}, output / f"{stem}.joblib")
            parameters[stem] = {key: value for key, value in model.get_params().items()
                                if key not in ["steps", "imputer", "scaler", "classifier"]}
            np.savetxt(output / f"{stem}_confusion.csv", matrix, fmt="%d", delimiter=",",
                       header=",".join(CLASSES), comments="")
            axis = axes[index, column]
            normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True),
                                   out=np.zeros_like(matrix, dtype=float), where=matrix.sum(axis=1, keepdims=True) != 0)
            axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            for r in range(3):
                for c in range(3):
                    axis.text(c, r, str(matrix[r, c]), ha="center", va="center",
                              color="white" if normalized[r, c] > 0.5 else "black")
            axis.set_xticks(range(3), CLASSES)
            axis.set_yticks(range(3), CLASSES)
            axis.set(xlabel="Predicted", ylabel="Reference",
                     title=f"{name}\n{feature_set}")
    write_csv(output / "validation_metrics.csv", metrics)
    write_csv(output / "validation_per_class.csv", class_metrics)
    write_csv(output / "validation_per_record.csv", per_record)
    write_csv(output / "validation_predictions.csv", predictions)
    figure.suptitle("N/S/V validation: reference-centered windows, subject-disjoint custom subset")
    figure.tight_layout()
    figure.savefig(output / "validation_confusion_matrices.png", dpi=160)
    metadata = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
        "feature_sets": FEATURE_SETS, "mapping": SYMBOL_TO_CLASS,
        "mapping_source": "https://doi.org/10.3389/fphys.2022.850951",
        "excluded_symbols": ["F", "/", "f", "Q"], "excluded_rows": len(excluded),
        "training_rows": len(training), "validation_rows": len(validation),
        "feature_table_sha256": hashlib.sha256((project / "results/multi_record_study/features.csv").read_bytes()).hexdigest(),
        "study_configuration_sha256": hashlib.sha256((project / "study_config.json").read_bytes()).hexdigest(),
        "hyperparameters": parameters,
        "protocol": "Fixed baselines and feature ablations, no search or automatic model selection",
        "reserved_test_evaluated": False,
        "scope": "Offline reference-centered classification, not end-to-end detection or clinical validation",
    }
    (output / "run_manifest.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    print("Saved model pipelines and validation reports to:", output)
    print("Validation has only four S beats. Reserved test data remain untouched.")
    print("No selected winner, held-out test result, or end-to-end classifier claim.")
    plt.show()


if __name__ == "__main__":
    main()
