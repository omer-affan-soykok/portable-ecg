# Software sampling-rate compatibility study

Open `sampling_rate_study.py`, right-click the editor and choose **Run Python →
Run Python File in Terminal**. The script runs a frozen-model comparison and
opens a summary chart. Close the chart to finish. Each run creates a separate
folder under `results/model_development/<model-run>/sampling_rate/`.

The selected classifier was trained on 360 Hz MIT-BIH windows. Planned hardware
acquisition is 250 Hz. This experiment checks whether this software can process
rate-converted ECG without changing the model or pretending a 360 Hz signal was
sampled at another rate.

The study loads only configured validation records 105 and 108. It keeps one
native copy and converts another from 360 to 250 Hz with SciPy polyphase
resampling: ratio 25/36, Kaiser window beta 5, line padding. This applies a
resampling filter rather than merely dropping samples. Raw recordings and the
saved model are unchanged. SciPy is now pinned as a direct dependency.

Both versions run in two modes:

- **Reference-centered:** centers are rounded to the nearest target sample for
  window extraction; RR intervals retain original annotation times. Incomplete
  windows count as joint false negatives rather than disappearing.
- **Detected pipeline:** detector centers, complete windows and RR intervals
  come from the processed waveform. Reference annotations are used for scoring.

Detection matching uses an exact common integer clock: 9,000 ticks/second for
360 versus 250 Hz. Original reference positions are not rounded for scoring.
Chronological one-to-one matching uses the same 50 ms exercise tolerance.
The original joint class accounting includes missed beats, wrong labels and
classified false detections. Matched excluded F, /, f and Q symbols do not
contribute to class scores.

## Completed comparison

| Mode | Native 360 Hz macro F1 | Resampled 250 Hz macro F1 |
| --- | ---: | ---: |
| Reference-centered classification | 0.554 | 0.556 |
| Detector followed by classification | 0.459 | 0.464 |

The native results reproduce the earlier frozen-model reports. These small
changes describe two already-observed validation subjects; they do not establish
that one rate is better. S classification remains unsuccessful. No model was
fitted, selected or tuned during this comparison; reserved test records remain
untouched.

Outputs include per-record detection metrics, per-record and pooled class
metrics, individual predictions, paired rate summaries, a chart, and a manifest
with model/source/raw-input hashes and package versions. Predictions use the
saved integer clock and include its frequency so tick values can be interpreted.
Missed reference events contribute to metrics but are not prediction rows.

This is an offline software experiment with future waveform and next-RR
features. It does not reproduce electrodes, the AD8232 analog response, ADC
calibration, timing drift, wireless loss or ESP32 acquisition. Actual hardware
integration and supervised testing are still required. The classifier remains
separate from live monitoring.
