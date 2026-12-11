"""Training-subject CV and fixed normalized-feature development comparisons."""

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from classification_data import CLASSES, load_development_table
from normalized_features import enhanced_matrices, EXPERIMENT_FEATURES
from train_baselines import make_model, write_csv


def scores(truth, predicted):
    report = classification_report(truth, predicted, labels=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1_fixed_NSV": f1_score(truth, predicted, labels=CLASSES, average="macro", zero_division=0),
        **{f"{label}_recall": report[label]["recall"] for label in CLASSES},
        **{f"{label}_support": report[label]["support"] for label in CLASSES},
    }


def main():
    project = Path(__file__).resolve().parent
    rows, _ = load_development_table(project)
    matrices, quality = enhanced_matrices(project, rows)
    training = np.array([row["partition"] == "train" for row in rows])
    validation = ~training
    labels = np.array([row["target_class"] for row in rows])
    groups = np.array([row["subject_group"] for row in rows])
    records = np.array([row["record_id"] for row in rows])
    training_indices = np.flatnonzero(training)
    validation_indices = np.flatnonzero(validation)
    folds = list(LeaveOneGroupOut().split(training_indices, labels[training], groups[training]))
    output = project / "results/grouped_experiments"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "window_quality.csv", quality)
    fold_metrics, overall, predictions, class_metrics, shift_rows = [], [], [], [], []
    fold_plan = []
    for fold, (fit_local, held_local) in enumerate(folds):
        fit, held = training_indices[fit_local], training_indices[held_local]
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Cross-validation subject leakage.")
        if set(labels[fit]) != set(CLASSES):
            raise ValueError("A CV fitting partition lacks an N/S/V class.")
        fold_plan.append({"fold": fold, "fit_records": sorted(set(records[fit])),
                          "held_records": sorted(set(records[held])),
                          "held_groups": sorted(set(groups[held]))})
    for feature_set, matrix in matrices.items():
        names = EXPERIMENT_FEATURES[feature_set]
        for index, name in enumerate(names):
            train_values = matrix[training, index]
            val_values = matrix[validation, index]
            train_values = train_values[np.isfinite(train_values)]
            val_values = val_values[np.isfinite(val_values)]
            q1, median, q3 = np.percentile(train_values, [25, 50, 75])
            low, high = np.percentile(train_values, [1, 99])
            shift_rows.append({
                "feature_set": feature_set, "feature": name,
                "train_median": median, "validation_median": np.median(val_values),
                "train_iqr": q3 - q1,
                "median_shift_in_train_iqr": (np.median(val_values) - median) / (q3 - q1)
                if q3 > q1 else "",
                "validation_fraction_outside_train_1_99_percentiles":
                    float(np.mean((val_values < low) | (val_values > high))),
            })
        for model_name in ["random_forest", "svm_rbf"]:
            oof = np.full(training_indices.size, "", dtype="U1")
            for fold, (fit_local, held_local) in enumerate(folds):
                fit, held = training_indices[fit_local], training_indices[held_local]
                model = make_model(model_name)
                model.fit(matrix[fit], labels[fit])
                predicted = model.predict(matrix[held])
                oof[held_local] = predicted
                fold_metrics.append({"feature_set": feature_set, "model": model_name,
                                     "fold": fold, "held_records": " ".join(sorted(set(records[held]))),
                                     **scores(labels[held], predicted)})
            if np.any(oof == ""):
                raise ValueError("Missing out-of-fold prediction.")
            model = make_model(model_name)
            model.fit(matrix[training], labels[training])
            in_sample = model.predict(matrix[training])
            val_predicted = model.predict(matrix[validation])
            for partition, truth, predicted, indices in [
                ("training_in_sample", labels[training], in_sample, training_indices),
                ("training_subject_oof", labels[training], oof, training_indices),
                ("validation", labels[validation], val_predicted, validation_indices),
            ]:
                metric = scores(truth, predicted)
                overall.append({"feature_set": feature_set, "model": model_name,
                                "evaluation": partition, **metric})
                report = classification_report(truth, predicted, labels=CLASSES, output_dict=True, zero_division=0)
                for label in CLASSES:
                    class_metrics.append({"feature_set": feature_set, "model": model_name,
                                          "evaluation": partition, "class": label, **report[label]})
                if partition != "training_in_sample":
                    for source_index, prediction in zip(indices, predicted):
                        source = rows[source_index]
                        predictions.append({
                            "feature_set": feature_set, "model": model_name, "evaluation": partition,
                            "record_id": source["record_id"], "subject_group": source["subject_group"],
                            "reference_sample": source["reference_sample"],
                            "true_class": source["target_class"], "predicted_class": prediction,
                        })
            cv_metric = scores(labels[training], oof)
            val_metric = scores(labels[validation], val_predicted)
            print(f"{feature_set:35s} {model_name:13s} | "
                  f"subject-OOF macro F1 {cv_metric['macro_f1_fixed_NSV']:.3f} | "
                  f"validation macro F1 {val_metric['macro_f1_fixed_NSV']:.3f}", flush=True)
            joblib.dump({"pipeline": model, "feature_names": names,
                         "feature_recipe": "normalized_features.py", "classes": CLASSES},
                        output / f"{feature_set}_{model_name}.joblib")
    for filename, values in [
        ("fold_metrics.csv", fold_metrics), ("overall_metrics.csv", overall),
        ("per_class_metrics.csv", class_metrics), ("predictions.csv", predictions),
        ("feature_shift.csv", shift_rows),
    ]:
        write_csv(output / filename, values)
    manifest = {
        "software_versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "feature_sets": EXPERIMENT_FEATURES, "cv_folds": fold_plan,
        "cv_scope": "Training subjects only; fresh imputation, scaling and model fit per fold",
        "recipe": "Within-window baseline/polarity/PTP normalization; past 10 prior RR median",
        "normalization_fit": "No population statistics; each window and prior RR history processed independently",
        "validation_status": "Already observed development subjects, not an unbiased final test",
        "hyperparameters": "Same fixed RF/SVM settings as train_baselines.py; no tuning or winner selection",
        "reserved_test_evaluated": False,
        "source_sha256": {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                          for name in ["normalized_features.py", "run_grouped_experiments.py", "train_baselines.py"]},
        "feature_table_sha256": hashlib.sha256((project / "results/multi_record_study/features.csv").read_bytes()).hexdigest(),
        "window_files_sha256": {
            record: hashlib.sha256((project / f"results/multi_record_study/{record}_windows.npz").read_bytes()).hexdigest()
            for record in sorted(set(records))
        },
        "limitations": ["Reference-centered offline windows", f"Only {len(folds)} training subject groups",
                        "Fixed N/S/V macro F1 assigns zero to absent fold classes",
                        "Feature ideas were designed after initial validation inspection; CV is developmental",
                        "Normalization can discard useful amplitude/polarity information"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    x = np.arange(len(EXPERIMENT_FEATURES))
    for axis, model_name in zip(axes, ["random_forest", "svm_rbf"]):
        for offset, evaluation in zip([-0.25, 0, 0.25],
                                      ["training_in_sample", "training_subject_oof", "validation"]):
            selected = [row for row in overall if row["model"] == model_name and row["evaluation"] == evaluation]
            axis.bar(x + offset, [row["macro_f1_fixed_NSV"] for row in selected], width=0.25, label=evaluation)
        axis.set_xticks(x, ["original\nprevious RR", "normalized\nshape", "shape +\nrelative previous RR",
                            "shape + both\nrelative RR (offline)"], fontsize=8)
        axis.set(title=model_name, ylabel="Fixed N/S/V macro F1", ylim=(0, 1.05))
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Training-subject cross-validation and observed validation: development experiments")
    figure.tight_layout()
    figure.savefig(output / "generalization_comparison.png", dpi=160)
    print("Saved grouped experiments to:", output)
    print("Reserved test untouched. No automatic model selection or test evaluation.")
    plt.show()


if __name__ == "__main__":
    main()
