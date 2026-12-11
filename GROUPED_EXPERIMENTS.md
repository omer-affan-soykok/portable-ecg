# Grouped cross-validation and feature experiments

Run `run_grouped_experiments.py` through the usual VS Code menu. It makes
80 model fits: four feature sets × two models × (nine training-subject CV
folds plus one final training fit). It then opens a comparison figure.

The original baseline files remain under `results/classification_baselines/`.
The new results are under `results/grouped_experiments/`.

## Evaluation protocol

Only the nine training groups in `study_config.json` enter cross-validation. Each
fold leaves one subject group out. A fresh imputer, scaler (for SVM), and
classifier are fitted on the other training groups. Every training beat gets
exactly one out-of-subject prediction. No validation subject enters those fits.

For each feature/model combination, the script separately fits all training
rows and evaluates the already-observed validation subjects 105 and 108. It
also reports the optimistic training-in-sample score for comparison. Reserved
test subjects remain untouched. No hyperparameter search or automatic winning
model selection occurs.

These feature ideas were developed after viewing initial validation results.
Therefore both the new CV exercise and validation comparisons are development
work, not an unbiased final assessment. They are not nested cross-validation.

## Feature recipes

The first feature set repeats the original waveform-plus-previous-RR baseline.
The other three use normalized waveform shape alone, shape plus relative
previous RR, and shape plus relative previous/next RR.

For each window independently:

1. Subtract the median of the first 40 ms.
2. Find the strongest absolute deflection within ±80 ms of the reference center.
3. Flip the entire window if that deflection is negative.
4. Divide by the complete window's peak-to-peak amplitude.
5. Calculate the existing descriptive waveform features on this normalized window.

This deliberately removes amplitude and polarity. It can remove useful class
information as well as subject-specific variation. Near-flat windows are
flagged and represented by zeros, not silently excluded. Shape amplitudes and
RMS are dimensionless; shape area has units of seconds, shape slope has units
of 1/s, and dominant timing offsets remain milliseconds. The `shape_` feature
names omit the original mV suffixes.

Relative RR divides a current interval by the median of up to ten earlier
positive previous-RR values in the same recording. The current interval is
added to history only after its ratios are calculated. Early ratios without
history are missing and imputed using the fitting partition only. History uses
all complete-window reference events, including explicitly excluded F/Q rows,
before selecting N/S/V targets. Missing boundary windows are not in that
history; the underlying previous/next intervals retain their source meanings.
Next RR still requires future data. No labels enter waveform normalization or
RR normalization. All centered waveform experiments remain offline.

## Outputs

- `fold_metrics.csv`: each held-out training subject's metrics and class supports.
- `overall_metrics.csv`: in-sample, pooled subject-OOF and validation scores.
- `per_class_metrics.csv`: precision, recall, F1 and support.
- `predictions.csv`: every subject-OOF and validation prediction with source location.
- `feature_shift.csv`: train/validation feature medians, training IQR and the
  validation fraction outside training 1st–99th percentile limits.
- `window_quality.csv`: near-flat normalization flags by recording.
- Eight model bundles and `generalization_comparison.png`.
- `manifest.json`: fold membership, feature recipes, input/code hashes and limitations.

Fixed N/S/V macro F1 assigns zero to a missing class in individual fold metrics;
inspect class supports before comparing such folds. Pooled OOF metrics are
computed from all training out-of-subject predictions, not mean fold F1.
Feature-shift summaries are descriptive: different class mixtures can also
change pooled feature distributions. They do not prove a causal failure mode.

## Original five-subject results (archived)

| Feature/model | Subject-OOF macro F1 | Validation macro F1 |
| --- | ---: | ---: |
| Original + previous RR, RF | 0.661 | 0.422 |
| Original + previous RR, SVM | 0.709 | 0.194 |
| Normalized + relative previous RR, RF | 0.684 | 0.266 |
| Normalized + relative previous RR, SVM | 0.732 | 0.207 |
| Normalized + both relative RR, RF | 0.792 | 0.281 |
| Normalized + both relative RR, SVM | 0.855 | 0.220 |

At the original checkpoint, normalization did not improve validation transfer. Higher CV scores on five
training subjects do not establish generalization to other subjects. The
validation subset still has only four S beats. No model is ready for clinical
use or claimed as a successful end-to-end prototype.

The original result files are preserved under `results/training_archives/`.
After training expansion, use the current `results/grouped_experiments/` CSVs
for nine-subject CV results; do not combine fold scores across checkpoints.

## Expanded nine-subject results

| Feature/model | Subject-OOF macro F1 | Validation macro F1 |
| --- | ---: | ---: |
| Original + previous RR, RF | 0.497 | 0.441 |
| Original + previous RR, SVM | 0.438 | 0.190 |
| Normalized + relative previous RR, RF | 0.545 | 0.312 |
| Normalized + relative previous RR, SVM | 0.506 | 0.166 |
| Normalized + both relative RR, RF | 0.559 | 0.366 |
| Normalized + both relative RR, SVM | 0.517 | 0.217 |

The expanded CV population contains substantially more S beats and subjects.
Its pooled scores can therefore be lower even when a fixed validation score
improves. This is not a like-for-like comparison of old/new CV percentages;
the same-case validation comparison is in `TRAINING_EXPANSION.md`.

## Error inspection

Run `analyze_classification_errors.py` to inspect the fixed original RF +
previous-RR baseline. It saves counts by true/predicted class and validation
record, every validation S case, and the first chronological error for each
class/record. The choice of baseline and example rule is explicit; examples
are not selected for appearance. It does not refit a classifier.

Outputs are under `results/classification_error_analysis/`.

Tests for amplitude/polarity/offset invariance, flat-window handling, and
past-only RR normalization are in `test_normalized_features.py`.
