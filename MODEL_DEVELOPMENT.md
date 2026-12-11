# Training-only model selection

Run `view_model_report.py` to open the latest completed report without retraining.
Run `optimize_classifier.py` to create another timestamped development run.
Use the project `.venv`; in VS Code right-click the editor and choose
**Run Python → Run Python File in Terminal**. Close the report window to finish.

## What changed

`advanced_features.py` builds 76 features from each reference-centered beat:
64 interpolated waveform points, seven rhythm/context values, and five
morphology/amplitude values. Each window is baseline-corrected, aligned to the
strongest deflection within 40 ms of its supplied center, oriented positive and
scaled locally. The waveform grid spans 120 ms before to 200 ms after that
aligned deflection. Original dominant amplitude remains an explicit feature.
RR normalization uses the preceding ten available intervals from the same
record; excluded-class beats remain in that temporal context.

The contiguous half-height width is a descriptive feature, **not a validated
QRS duration**. Flat windows have zero dominant amplitude and an uninformative
one-sample width; this recipe does not establish signal quality. Windows and
next-RR features require future data. This classifier is an offline study and
is not connected to the live monitor.

`optimize_classifier.py` compares eight fixed candidates: a majority baseline,
three Random Forest configurations, and four RBF SVM configurations. PCA
candidates reduce the waveform to 12 components and retain the context values.
Imputation, scaling, PCA and classifiers are fitted inside each training fold.
No validation rows are used to fit these transformations.

Three outer subject folds estimate the selection procedure. Each outer fitting
subset runs its own three-fold subject search, then predicts the untouched outer
subjects. A final three-fold search on all nine training subjects selects the
saved model by pooled N/S/V macro F1. First eligible seeds ensure fitting folds
contain all classes; seeds are not selected by performance. This is 100 fits in
total. The candidate selection is saved before the final fit and validation
prediction. Equal scores use fixed candidate-list order.

Feature design follows earlier inspection of validation results, so the whole
project is still development work. Nested CV does not erase that history.
Reserved test recordings 208 and 223 remain unread and are not part of this run.
Do not tune further against their results without explicitly changing the study
protocol. No extra dataset was downloaded during this update.

## Completed run

Run `20261022T151359Z_3e9bd2` used 20,386 training beats from nine subjects and
4,328 validation beats from two different subjects. The selected configuration
was `rf_pca_balanced`.

| Measurement | Nested training subjects | Validation subjects |
| --- | ---: | ---: |
| N/S/V macro F1 | 0.528 | 0.554 |
| N recall | 85.1% | 98.8% |
| S recall | 13.1% | 0.0% |
| V recall | 89.5% | 98.3% |

Validation has only four S beats; all were missed. V precision is 50.4%, despite
high V recall. These limitations rule out claiming a successful three-class
classifier. The earlier expanded baseline's best observed validation macro F1
was 0.511, but that comparison is descriptive, not a new independent test or a
reason to choose the current candidate over training-CV selection.

Every run saves the model, feature names, candidate settings, source/data
hashes, subject fold memberships, individual predictions, per-class validation
report and confusion-matrix image under `results/model_development/<run>/`.
`latest.json` is updated only after outputs are written. Older runs and the
previous baseline checkpoints remain available. Reproduce runs with the same
source, data and Python package versions; numerical/library differences can
change results.

Verification: 70 unit tests pass, including feature invariance, RR history,
subject separation and confirmation that prediction does not refit PCA/scaling.

## Evaluation with detected beats

Run `evaluate_selected_pipeline.py` to use the frozen selected model after the
offline slope-energy detector. This does not retrain or choose a model. It checks
source and feature-input hashes and evaluates only the configured validation
records. Reports are stored in separate timestamped `detected_pipeline/` folders
inside the selected model run.

Classifier features use detected centers and detection-derived RR intervals.
Rhythm history includes detections whose edge windows are unavailable. Reference
annotations enter matching/scoring after predictions are fixed. Wrong labels
count as a false negative for the reference class and a false positive for the
predicted class. Missed N/S/V references and matched detections without complete
windows count as false negatives. Classified unmatched detections count as false
positives. Matched excluded symbols do not contribute to class scores; their
detection outcomes remain in detection metrics.

On validation records 105 and 108, this evaluation gives:

| Class | Joint precision | Joint recall | Joint F1 |
| --- | ---: | ---: | ---: |
| N | 98.7% | 94.1% | 0.964 |
| S | 0.0% | 0.0% | 0.000 |
| V | 26.3% | 98.3% | 0.415 |

Joint macro F1 is **0.459**, versus 0.554 with reference-centered windows.
Detection counts are TP=2522, FP=83, FN=50 for record 105 and TP=1655, FP=41,
FN=108 for record 108. The reports expose missed beats, false detections and
classification errors together. They are custom development metrics, not a
clinical benchmark or evidence of real-time performance. The script retains
both unmatched detections and unavailable windows in its event-level audit.

## Browse individual errors

Open `inspect_pipeline_errors.py` and use **Run Python → Run Python File in
Terminal**. It opens the newest saved detected-pipeline audit for the latest
selected model. Use **Next** / **Previous** to browse, choose an error category
on the right, and click **Save view** to export a PNG alongside that audit.
Red circles show reference annotation symbols; green crosses show predicted
N/S/V classes. The orange vertical line identifies the selected event. Times
are absolute record times, including when reading a short segment at an offset.

The viewer reads saved events, checks raw-record hashes, restricts access to
configured validation records, and does not rerun detection, predict, or train.
It exports `error_breakdown.csv` with counts by record, outcome, true class and
predicted class. The current audit has 124 unmatched detections, 158 missed
beats, 98 wrong labels, 4,073 correct joint events and six matched references
excluded from class scoring. The **all_errors** category contains 380 events;
excluded reference classes are not included in that error total. A no-window
category is available even when empty. `--headless` saves the first error view
without opening a GUI.

These inspected validation cases can inform future development, but subsequent
changes must be assessed through training-subject splits; repeatedly improving
the displayed validation cases would not establish independent generalization.
