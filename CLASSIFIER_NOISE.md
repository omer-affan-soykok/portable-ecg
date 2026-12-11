# Frozen-classifier noise sensitivity

Run `classifier_noise_study.py` through the usual VS Code menu. It loads the
already-fitted original Random Forest and SVM pipelines using waveform plus
previous-RR features. It does not fit a model, change an imputer/scaler,
select hyperparameters or load the reserved test recordings.

The script uses complete validation recordings 105 and 108, with the same
N/S/V rows as the first classifier baseline. Reference beat locations and
previous RR values stay fixed. Noise is added to the full waveform before
extracting windows and recalculating waveform features. The two models see
identical noisy signals in each paired trial.

This isolates sensitivity of waveform features and frozen decision rules.
It is not an end-to-end detector-plus-classifier experiment: real noise can
also change which beats are detected and the RR intervals that follow.

## Conditions

The original stored ECG is labeled `clean` for comparison, but it already
contains real recording noise. Synthetic additions are:

| Condition | Addition |
| --- | --- |
| `white_0.05` | White Gaussian noise, SD 0.05 mV |
| `white_0.15` | White Gaussian noise, SD 0.15 mV |
| `drift_0.30` | 0.33 Hz sinusoid, peak amplitude 0.30 mV |
| `mains_0.10` | 50 Hz sinusoid, peak amplitude 0.10 mV |
| `combined` | 0.05 mV white SD plus the two sinusoids above |

Noisy conditions use base seeds 17, 29 and 43. The actual seed is
`int(record_id) * 1000 + base_seed`, making noise distinct between recordings
but exactly repeatable. The original-signal condition runs once. There are
64 record/model trials and 32 pooled model/seed trials.

These amplitudes are controlled experimental choices, not measured hardware
noise levels. Three seeds and two observed validation subjects are a small
development study, not a general robustness benchmark.

## Outputs

Files under `results/classifier_noise/`:

- `record_trials.csv`: metrics and added-noise RMS for each recording/model/trial.
- `pooled_trials.csv`: metrics from concatenated predictions across validation
  recordings, not averaged per-record percentages.
- `noise_summary.csv`: mean and population SD across seeds. These are not
  confidence intervals; the original-signal condition has one seed and zero SD.
- `feature_changes.csv`: mean absolute and signed feature changes, in native
  units and normalized by training-feature IQR when nonzero. RR is unchanged.
- `classifier_noise_comparison.png`: macro F1 and prediction changes.
- `noise_example.png`: original versus combined additions for a fixed example.
- `manifest.json`: model/input hashes, seeds, conditions and limitations.

The original condition must reproduce the saved baseline predictions exactly;
the script checks that. Feature recomputation must reproduce the original
numeric features within floating-point tolerance. The model files are unchanged.

Read both `new_errors_from_clean_correct` and `corrected_clean_errors`.
Some added noise can change a previously wrong decision into a correct one,
especially for a weak baseline. A higher noisy score does not establish that
adding noise is beneficial or justify a preprocessing recommendation.

All four validation S beats are still included. Their small number makes
S recall highly variable. No reserved-test result or deployment claim is made.

In the first run, combined additions changed about 4.1% of RF predictions and
36.5% of SVM predictions. RF macro F1 changed from approximately 0.422 to 0.389;
SVM changed from approximately 0.194 to 0.240. The latter is an incidental
improvement of a weak baseline, not evidence for adding noise to ECG data.

## Tests

`test_classifier_noise.py` checks repeatable paired noise, original-signal
identity, error transition accounting, waveform/row alignment and fixed RR
values. Use:

```sh
.venv/bin/python -m unittest -v test_classifier_noise
```
