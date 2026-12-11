# Offline detector-to-classifier evaluation

Run `evaluate_pipeline.py` through the usual VS Code menu. It evaluates the
fixed energy detector followed by each saved original RF/SVM + previous-RR
classifier on validation recordings 105 and 108. No model is retrained and
reserved test recordings are not opened.

Unlike the earlier reference-centered classification reports:

- Window centers come from waveform-only detections.
- Previous RR comes from all retained detections, including false detections.
- Reference annotations enter only separate matching and scoring.

The workflow remains offline: the energy threshold uses the input segment,
centered processing uses future samples, and beat windows require 400 ms of
post-center waveform. It does not implement ESP32 firmware, acquisition,
wireless transport, clinical diagnosis or a real-time classifier.

## Two levels of accounting

The detector is first matched to **all appropriate reference beat events**
using the existing chronological one-to-one, 50 ms exercise tolerance. This
produces ordinary detection TP/FP/FN counts regardless of N/S/V study class.

Joint classification then uses the explicit N/S/V grouping already documented
in `CLASSIFICATION.md`. F, Q and paced categories are excluded from this
three-class score but remain in detection evaluation and event logs.

For each N/S/V class:

- Correctly matched and correctly classified event: TP for its class.
- Correct match with wrong class: FN for the reference class and FP for the
  predicted class.
- Missed reference beat: FN for its reference class.
- Matched reference beat without a complete detected-centered window: FN for
  its reference class; the event is explicitly labeled `matched_no_window`.
- Classified unmatched detection: FP for its predicted class.

A detection matched to an excluded reference class is not counted in the
three-class classification score. An unmatched detection without a complete
window asserts no class and does not enter class precision, but remains an FP
in the detector report and is logged as `unmatched_detection_no_window`.

Thus detection errors and unavailable windows are not silently removed by
evaluating only successfully classified matched beats. The joint precision,
recall and F1 are custom exercise metrics; this code does not claim compliance
with a clinical or standard benchmark evaluation procedure.

## Saved reports

Under `results/offline_pipeline/`:

- `detection_metrics.csv`: all-beat detection scores by validation recording.
- `record_summary.csv`: detections, complete/incomplete windows, N/S/V reference
  counts and correctly detected-and-classified counts.
- `record_class_counts.csv`: TP/FP/FN/support per recording/model/class.
- `joint_class_metrics.csv`: pooled per-class counts, precision, recall and F1.
- `events.csv`: every detection and missed reference with its outcome and location.
- `manifest.json`: exact policies, model/input hashes and limitations.
- `joint_classification.png`: pooled joint precision/recall/F1.

Counts are pooled across the validation recordings before percentages are
calculated. Zero-denominator class metrics are reported as zero. There are
only four validation S beats. These are development results, and the weak
frozen classifiers remain weak baselines rather than a deployable solution.

`test_pipeline_evaluation.py` checks wrong-class accounting, explicit exclusions,
unavailable windows, missing detections and unclassified extra events.
