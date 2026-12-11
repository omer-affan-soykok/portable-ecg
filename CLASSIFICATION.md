# First offline N/S/V baselines

Run `train_baselines.py` using the usual VS Code **Run Python File in Terminal**
menu. It fits fixed models on training subjects, evaluates validation subjects,
saves reports and model pipelines, then opens a confusion-matrix figure.
Reserved test recordings are not accessed.

## Explicit labels

`classification_data.py` applies this three-class grouping:

| Study class | Included raw reference symbols |
| --- | --- |
| N | N, L, R, e, j |
| S | A, a, J, S |
| V | V, E |

This follows the PhysioBank-label mapping in Table 1 of
[Generalizable Beat-by-Beat Arrhythmia Detection by Using Weakly Supervised Deep Learning](https://doi.org/10.3389/fphys.2022.850951).
Here N is a grouped non-ectopic category, not a claim that every included beat
is a physiologically normal beat. `F`, `/`, `f`, and `Q` are explicitly excluded
from this N/S/V-only experiment and logged in `excluded_beats.csv`. Any other
unmapped symbol raises an error instead of silently becoming N.

The original five-training-subject complete-window checkpoint had:

| Partition | N | S | V |
| --- | ---: | ---: | ---: |
| Training | 9428 | 68 | 1347 |
| Validation | 4266 | 4 | 58 |

Eleven F/Q windows are excluded from classification only. They remain in the
source feature table and detection evaluations. There are only four validation
S beats: one changed outcome moves S recall by 25 percentage points. This is a
small custom subject-disjoint subset, not the standard full MIT-BIH benchmark.

Training has since expanded to nine subjects (adding 118, 209, 222 and 232).
The original checkpoint is archived under `results/training_archives/`.
Current counts are written to `results/classification_baselines/class_counts.csv`;
the validation counts remain identical to the table above. Current excluded
row counts can differ because the added training records also contain other
reference symbols. The original eleven exclusions are not a fixed global rule.

The expanded training counts are N=16,884, S=2,138 and V=1,364. See
[TRAINING_EXPANSION.md](TRAINING_EXPANSION.md) for the controlled before/after
comparison and the archived original checkpoint.

## Models and feature comparisons

For each of three feature sets, the script fits:

- A majority-class dummy model to expose the effect of imbalance.
- A Random Forest with 200 trees, minimum leaf size 2, balanced subsample class
  weights, and random seed 42.
- An RBF SVM with C=1, gamma=`scale`, and balanced class weights.

Feature sets are waveform descriptors alone, waveform plus previous RR, and
waveform plus previous/next RR. The estimated baseline voltage is omitted
from predictive features. Metadata, record IDs, subject IDs, reference symbols,
timestamps and evaluation status cannot enter the numeric feature matrix.

Each model is a scikit-learn pipeline: median imputation, then a classifier;
the SVM additionally uses standard scaling. Each pipeline's `fit` receives
training rows only. Validation rows enter `predict`, never `fit_transform`.
This follows the leakage-prevention pattern in the
[scikit-learn pipeline documentation](https://scikit-learn.org/stable/modules/compose.html).
No resampling, hyperparameter search, automatic winning-model selection or
training-plus-validation refit is performed.

All waveform windows contain post-center samples, and next RR explicitly uses
future timing. These experiments are offline even when next RR is omitted.
Centering and RR values come from reference annotations, so the reports do not
measure detector-plus-classifier performance on acquired ECG.

## Outputs

`results/classification_baselines/` contains:

- `validation_metrics.csv`: accuracy, macro/weighted F1, macro recall and S/V recall.
- `validation_per_class.csv`: class precision, recall, F1 and support.
- `validation_per_record.csv`: results for each validation recording; fixed-class
  macro F1 includes all N/S/V classes and assigns zero to unsupported classes.
- `validation_predictions.csv`: every validation prediction with source location.
- `class_counts.csv` and `excluded_beats.csv`: included/excluded row accounting.
- Nine `.joblib` model bundles: fitted pipelines, exact feature order and mapping.
- Nine confusion CSVs: rows are reference N/S/V; columns are predicted N/S/V.
- `validation_confusion_matrices.png`: counts, with colors normalized per reference row.
- `run_manifest.json`: feature sets, parameters, versions and input hashes.

Rerunning replaces these files. Accuracy alone is insufficient: predicting N
for every validation beat already yields approximately 98.57% accuracy while
missing every S and V beat. Read the per-class metrics and confusion matrices.
These remain development validation results; the reserved test stays untouched.

The first run produced poor transfer to validation subjects. The Random Forest
with both RR features obtained macro F1 about 0.424 and correctly identified
none of the four S beats. Its 94.34% accuracy is lower than the all-N dummy's
98.57%, while its macro F1 is higher than the dummy's approximately 0.331.
The SVM variants also made many errors. These results are retained as the first
baseline; no settings were tuned after viewing them. Detection accuracy on
record 100 did not establish classification performance on other subjects.

Install the additional dependency if recreating the environment:

```sh
.venv/bin/python -m pip install scikit-learn
```

`requirements.txt` records the installed versions of the four direct project
dependencies for recreating this checkpoint. The model run manifest separately
records the versions used for the saved models.

Tests cover label grouping, explicit exclusions, feature-column guards,
partition integrity and preservation of training imputation/scaling statistics
when predicting on extreme validation values:

```sh
.venv/bin/python -m unittest -v test_classification
```

The follow-up grouped cross-validation, normalized-feature experiments and
error-inspection tools are described in [GROUPED_EXPERIMENTS.md](GROUPED_EXPERIMENTS.md).
Their results are stored separately so these first baselines remain available.

Two further fixed-model evaluations are now available:
[synthetic classifier noise sensitivity](CLASSIFIER_NOISE.md) and the
[offline detector-to-classifier pipeline](OFFLINE_PIPELINE.md). Neither
reopens the reserved test set or refits the saved baselines.
