# Offline detection checkpoint

## Running in VS Code

Open a script, right-click in its editor, and choose **Run Python → Run Python
File in Terminal**. Use the project's `.venv` interpreter.

- `detect_ecg.py`: two detailed plots for the original 0–10 second excerpt.
- `run_detection_experiments.py`: six parameter combinations on the original
  excerpt and three later 10-second checks. Saves into `results/detection/`.
- `audit_record.py`: fixed settings on all of record 100. Saves into
  `results/detection/full_record/` and opens error-count and error-example plots.

Close every graph window for the script to finish. Rerunning an experiment
replaces its generated CSV and PNG files.

## How the code fits together

`ecg_analysis.py` contains three reusable functions:

1. `load_segment`: loads local MLII samples and reference beat annotations.
   `shift_samps=True` makes annotation indices relative to the loaded segment.
2. `detect_peaks`: finds above-threshold local maxima and applies offline
   tallest-first minimum separation. It receives no reference annotations.
3. `evaluate_detections`: matches chronological detection/reference sequences
   one to one within 50 ms. It takes the earliest available match, rather than
   minimizing timing error across alternative matches.

The full-record audit matches once across the entire signal, then counts
outcomes in minute bins. It does not rematch independently at minute boundaries.
Matched events are binned by reference time, FP by detection time, and FN by
reference time. The last minute bin is shorter than 60 seconds.

## Results and their limits

At 0.5 mV threshold and 250 ms separation, the complete record has 2,273
reference beats: 2,272 matched, one extra detection, and one missed beat.
The 2,274 annotation entries include one non-beat rhythm annotation (`+`).

The missed beat is reference symbol `V`, sample 546792 (1518.867 s).
The extra detection is sample 546890 (1519.139 s). The waveform shows a deep
negative beat deflection followed by a positive peak. The current detector
only selects positive local maxima above 0.5 mV.

`recall_by_reference_symbol.csv` measures detection recall within each reference
symbol. It is not an N/S/V classifier evaluation. Overall recall can conceal
poor detection of rare beat shapes.

All inspected portions of record 100 are now development data. These results
are neither patient-disjoint nor held-out validation. No classifier has been
trained, and no hardware acquisition has been implemented.

Tallest-first selection uses the complete input segment. Changing segment
boundaries can change selection near the edges. The first and last samples
cannot be local-maximum candidates because they lack both neighbors.

## Verification

From the project terminal:

```sh
.venv/bin/python -m unittest -v test_ecg_analysis
```

The checks cover matching tolerance and one-to-one behavior, empty detections,
minimum separation, short signals, original threshold results, and nonzero
segment alignment against the full recording.

## Experimental slope-energy comparison

Run `compare_detectors.py` through the same VS Code menu. It opens three
figures and saves its outputs under `results/detector_comparison/`:

- `full_record_summary.csv`: both detectors on all of record 100.
- `recall_by_symbol.csv`: detection recall grouped by reference beat symbol.
- `unmatched_events.csv`: locations of remaining FP and FN events.
- `noise_trials.csv`: individual seeded noise trials.
- `noise_summary.csv`: per-window, per-condition mean and population SD of
  trial precision, recall, and F1. These are not confidence intervals.
- `configuration.json`: detector settings, windows, noise amplitudes and seeds.
- `noise_comparison.png`, `V_beat_detail.png`, `record_end_detail.png`.

`detect_qrs_energy` is a separate experimental function in `ecg_analysis.py`.
The original detector remains the baseline in the earlier scripts.

The new processing sequence is:

1. Subtract a centered 600 ms moving average to estimate baseline removal.
2. Smooth over approximately 15 ms.
3. Calculate slope in mV/s, square it, and average over 100 ms.
   Squaring responds to either slope direction.
4. Select the maximum in each contiguous energy region above a whole-segment threshold:
   median + 0.25 × (95th percentile − median).
5. Apply 250 ms separation, refine each energy peak to the largest absolute
   baseline-corrected deflection within ±100 ms, then reapply separation.

The windows are rounded to sample counts at the input sampling rate. Centered
averages use repeated edge values for padding. This processing and the global
percentile make the method offline; it is not firmware or a streaming detector.
The threshold formula is an experimental heuristic, not a validated algorithm.

Full-record results:

| Detector | TP | FP | FN |
| --- | ---: | ---: | ---: |
| Positive peak | 2272 | 1 | 1 |
| Slope energy, region-based candidates | 2273 | 0 | 0 |

The initial energy implementation found the `V` beat but missed the last `N`
beat, sample 649991 (1805.531 s), because its energy rose to the edge without
an interior local maximum. The current implementation selects one maximum per
above-threshold region, including regions that reach an input edge. It now
finds that last beat as well. No annotations were removed from evaluation.
Edge regions can also be incomplete events or artifacts: retaining them does
not guarantee correctness on other recordings. The end-detail figure shows
actual full-record processing rather than reprocessing a crop.

Noise trials use the first 60 seconds and the previously inspected 1515–1525 s
region. Additions are white Gaussian noise (SD 0.05 or 0.15 mV), a 0.33 Hz sine
drift (peak amplitude 0.30 mV), a 50 Hz sine (peak amplitude 0.10 mV), and a
combination of 0.05 mV white noise plus those two sinusoids. Noisy conditions
use seeds 17, 29, and 43; clean data run once. The two detectors receive the
same noisy waveform for each paired trial. The existing ECG is not noise-free;
these are synthetic additions, not measured hardware artifacts or a complete
noise benchmark. Three seeds and two windows are a small development exercise.

The expanded tests also check polarity and constant-offset invariance on
synthetic pulses, flat signals, invalid input, and the known V-beat region.

## Interactive segment viewer

Open `inspect_segment.py` and run it from VS Code. In the graph window:

1. Enter **Start (s)** and **Duration (s)**, measured from the recording start.
2. Select **slope_energy** or **positive_peak**.
3. Click **Load segment** to process the chosen data and update all three plots.
4. Click **Save view + events** to save a PNG, event CSV, and summary JSON under
   `results/segment_views/`. Same-named files are replaced.

For the downward beat, use start `1517` and duration `4`. Switch between
detectors and click Load segment each time. Invalid inputs show an error and
leave the last successfully loaded view available. Editing fields alone does
not change which data are saved; saving always uses the loaded view.

The graph shows the waveform and evaluation markers, energy processing, and
reference/detected intervals. A positive-peak view labels energy as a diagnostic
because that detector does not use it. Plot times are absolute recording times;
sample indices in computations are relative to the selected segment. References
remain restricted to that segment. Processing a segment separately can differ
from cropping a full-record result, especially near boundaries and because the
energy threshold uses the whole input segment's distribution.

The detailed viewer accepts at most 120 seconds; use the audit/comparison
scripts for full-record evaluation. A terminal alternative is:

```sh
.venv/bin/python inspect_segment.py --start 1517 --duration 4 --detector slope_energy
```

For a saved figure without a GUI window, set `MPLBACKEND=Agg` and add `--no-show`.
To run both analysis and viewer tests without opening windows:

```sh
.venv/bin/python -m unittest -v test_ecg_analysis test_segment_viewer
```

## Beat-window and feature stage

`build_beat_dataset.py` exports reference-centered and energy-detector-centered
windows with descriptive waveform features and RR context. It does not train
a model. See [BEAT_FEATURES.md](BEAT_FEATURES.md) for the output files, exact
window/feature definitions, excluded-window accounting and leakage precautions.
