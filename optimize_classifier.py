"""Training-only grouped model selection with nested CV and one validation report."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from advanced_features import FEATURE_NAMES, SHAPE_POINTS, load_rich_matrix
from classification_data import CLASSES, SYMBOL_TO_CLASS, load_development_table
from run_grouped_experiments import scores
from train_baselines import write_csv


CANDIDATES = [
    {"name": "majority", "kind": "dummy", "pca": False},
    {"name": "rf_shape", "kind": "rf", "pca": False, "weight": None},
    {"name": "rf_shape_balanced", "kind": "rf", "pca": False, "weight": "balanced_subsample"},
    {"name": "rf_pca_balanced", "kind": "rf", "pca": True, "weight": "balanced_subsample"},
    {"name": "svm_pca_C1", "kind": "svm", "pca": True, "C": 1.0, "weight": None},
    {"name": "svm_pca_C1_balanced", "kind": "svm", "pca": True, "C": 1.0, "weight": "balanced"},
    {"name": "svm_pca_C10", "kind": "svm", "pca": True, "C": 10.0, "weight": None},
    {"name": "svm_pca_C10_balanced", "kind": "svm", "pca": True, "C": 10.0, "weight": "balanced"},
]


def make_pipeline(config):
    if config["pca"]:
        shape = Pipeline([("scale", StandardScaler()),
                          ("pca", PCA(n_components=12, svd_solver="full")),
                          ("component_scale", StandardScaler())])
        context = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scale", StandardScaler())])
        preparation = ColumnTransformer([
            ("shape", shape, list(range(SHAPE_POINTS))),
            ("context", context, list(range(SHAPE_POINTS, len(FEATURE_NAMES)))),
        ])
    else:
        preparation = SimpleImputer(strategy="median", keep_empty_features=True)
    if config["kind"] == "rf":
        classifier = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                             class_weight=config["weight"], random_state=42, n_jobs=2)
    elif config["kind"] == "svm":
        classifier = SVC(C=config["C"], kernel="rbf", gamma="scale", class_weight=config["weight"], cache_size=256)
    elif config["kind"] == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    else:
        raise ValueError("Unknown model kind.")
    return Pipeline([("prepare", preparation), ("classifier", classifier)])


def group_folds(x, y, groups):
    if len(np.unique(groups)) < 3:
        raise ValueError("At least three subject groups are required.")
    # Choose the first seed with full fitting-class coverage, never by model score.
    for seed in range(42, 142):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = list(splitter.split(x, y, groups))
        if all(set(y[fit]) == set(CLASSES) for fit, _ in folds):
            for fit, held in folds:
                if set(groups[fit]) & set(groups[held]):
                    raise ValueError("Subject overlap within CV.")
            return folds, seed
    raise ValueError("Could not form three fitting-class-complete subject folds.")


def select_candidate(x, y, groups, candidates=CANDIDATES, label="training"):
    folds, seed = group_folds(x, y, groups)
    candidate_rows, fold_rows = [], []
    for config in candidates:
        predicted = np.full(len(y), "", dtype="U1")
        for fold, (fit, held) in enumerate(folds):
            pipeline = make_pipeline(config)
            pipeline.fit(x[fit], y[fit])
            predicted[held] = pipeline.predict(x[held])
            fold_rows.append({"scope": label, "candidate": config["name"], "fold": fold,
                              "fit_groups": " ".join(sorted(set(groups[fit]))),
                              "held_groups": " ".join(sorted(set(groups[held]))),
                              **scores(y[held], predicted[held])})
        if np.any(predicted == ""):
            raise ValueError("Incomplete CV predictions.")
        macro = f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)
        candidate_rows.append({"scope": label, "candidate": config["name"], "pooled_macro_f1": macro})
        print(f"{label}: {config['name']:24s} grouped macro F1 {macro:.3f}", flush=True)
    # Stable candidate-list order resolves exact ties; validation is not an input.
    best_index = max(range(len(candidate_rows)), key=lambda index: candidate_rows[index]["pooled_macro_f1"])
    return candidates[best_index], candidate_rows, fold_rows, seed


def main():
    project = Path(__file__).resolve().parent
    rows, excluded = load_development_table(project)
    x = load_rich_matrix(project, rows)
    train_mask = np.array([row["partition"] == "train" for row in rows])
    val_mask = ~train_mask
    y = np.array([row["target_class"] for row in rows])
    groups = np.array([row["subject_group"] for row in rows])
    if set(groups[train_mask]) & set(groups[val_mask]):
        raise ValueError("Training/validation subject overlap.")
    xt, yt, gt = x[train_mask], y[train_mask], groups[train_mask]
    training_rows = [row for row in rows if row["partition"] == "train"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    root = project / "results/model_development"
    output = root / stamp
    output.mkdir(parents=True, exist_ok=False)
    outer_folds, outer_seed = group_folds(xt, yt, gt)
    nested_predictions = np.full(len(yt), "", dtype="U1")
    nested_rows, search_rows, search_fold_rows, fold_plan = [], [], [], []
    print(f"Rich features: {x.shape[1]} columns; {len(yt)} training beats. Starting nested subject CV.", flush=True)
    with threadpool_limits(limits=2):
        for fold, (fit, held) in enumerate(outer_folds):
            config, candidate_rows, fold_rows, inner_seed = select_candidate(
                xt[fit], yt[fit], gt[fit], label=f"outer_{fold}_inner")
            search_rows.extend(candidate_rows)
            search_fold_rows.extend(fold_rows)
            pipeline = make_pipeline(config)
            pipeline.fit(xt[fit], yt[fit])
            nested_predictions[held] = pipeline.predict(xt[held])
            nested_rows.append({"outer_fold": fold, "chosen_candidate": config["name"],
                                **scores(yt[held], nested_predictions[held])})
            fold_plan.append({"outer_fold": fold, "fit_groups": sorted(set(gt[fit])),
                              "held_groups": sorted(set(gt[held])), "inner_seed": inner_seed})
            print(f"Outer fold {fold} complete; selected {config['name']}", flush=True)
        if np.any(nested_predictions == ""):
            raise ValueError("Incomplete nested predictions.")
        selected, candidate_rows, fold_rows, final_seed = select_candidate(xt, yt, gt, label="all_training_selection")
        search_rows.extend(candidate_rows)
        search_fold_rows.extend(fold_rows)
        selection = {
            "selected_candidate": selected, "selection_metric": "Pooled inner subject-CV N/S/V macro F1",
            "validation_used_for_selection": False, "reserved_test_evaluated": False,
            "outer_seed": outer_seed, "final_inner_seed": final_seed, "fold_plan": fold_plan,
            "feature_names": FEATURE_NAMES, "candidate_space": CANDIDATES,
            "training_subjects": sorted(set(gt)), "training_rows": len(yt),
            "excluded_non_NSV_rows": len(excluded), "feature_recipe": "advanced_features.py",
            "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
            "source_sha256": {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                              for name in ["advanced_features.py", "optimize_classifier.py"]},
            "feature_table_sha256": hashlib.sha256((project / "results/multi_record_study/features.csv").read_bytes()).hexdigest(),
            "window_files_sha256": {record: hashlib.sha256((project / f"results/multi_record_study/{record}_windows.npz").read_bytes()).hexdigest()
                                    for record in sorted({row["record_id"] for row in rows})},
            "scope": "Offline reference-centered development; feature design followed previous validation inspection",
        }
        # Freeze the choice before fitting the final model or calculating validation scores.
        (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        final_model = make_pipeline(selected)
        final_model.fit(xt, yt)
        joblib.dump({"pipeline": final_model, "feature_names": FEATURE_NAMES,
                     "recipe_version": 1, "class_order": CLASSES, "symbol_mapping": SYMBOL_TO_CLASS,
                     "candidate": selected}, output / "selected_model.joblib")
        validation_predictions = final_model.predict(x[val_mask])
    validation_rows = [row for row in rows if row["partition"] == "validation"]
    summary = {"nested_training": scores(yt, nested_predictions),
               "validation": scores(y[val_mask], validation_predictions),
               "selected_candidate": selected["name"], "reserved_test_evaluated": False}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for filename, values in [("candidate_scores.csv", search_rows), ("search_folds.csv", search_fold_rows),
                             ("nested_outer_metrics.csv", nested_rows)]:
        write_csv(output / filename, values)
    for filename, source, predictions in [("nested_predictions.csv", training_rows, nested_predictions),
                                          ("validation_predictions.csv", validation_rows, validation_predictions)]:
        write_csv(output / filename, [{"record_id": row["record_id"], "subject_group": row["subject_group"],
                                      "reference_sample": row["reference_sample"],
                                      "true_class": row["target_class"], "predicted_class": prediction}
                                     for row, prediction in zip(source, predictions)])
    report = classification_report(y[val_mask], validation_predictions, labels=CLASSES, output_dict=True, zero_division=0)
    (output / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, truth, predicted, title in [(axes[0], yt, nested_predictions, "Nested training-subject CV"),
                                          (axes[1], y[val_mask], validation_predictions, "Observed validation subjects")]:
        matrix = confusion_matrix(truth, predicted, labels=CLASSES)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for r in range(3):
            for c in range(3):
                axis.text(c, r, str(matrix[r, c]), ha="center", va="center",
                          color="white" if normalized[r, c] > 0.5 else "black")
        axis.set_xticks(range(3), CLASSES)
        axis.set_yticks(range(3), CLASSES)
        axis.set(title=title, xlabel="Predicted", ylabel="Reference")
    figure.suptitle(f"Training-selected model: {selected['name']}")
    figure.tight_layout()
    figure.savefig(output / "selected_model_report.png", dpi=160)
    (root / "latest.json").write_text(json.dumps({"run": stamp}, indent=2) + "\n")
    print("Selected:", selected["name"])
    print("Nested training macro F1:", summary["nested_training"]["macro_f1_fixed_NSV"])
    print("Validation macro F1:", summary["validation"]["macro_f1_fixed_NSV"])
    print("Saved:", output)
    plt.show()


if __name__ == "__main__":
    main()
