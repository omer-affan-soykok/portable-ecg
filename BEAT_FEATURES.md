# Beat windows and descriptive features

Run `build_beat_dataset.py` using **right-click → Run Python → Run Python File
in Terminal**. It creates two datasets and opens waveform/feature inspection
figures. Close both windows to finish.

## Files

Outputs are under `results/beat_dataset/`:

- `reference_centered/`: windows centered at reference annotation samples.
- `detector_centered/`: windows centered at experimental energy-detector samples.
- `reference_waveforms.png`: up to 20 waveform overlays per raw reference symbol,
  plus the median waveform of every available window with that symbol.
- `feature_scatter.png`: two descriptive feature comparisons.

Each dataset folder contains:

- `features.csv`: one row per exported window, including provenance and features.
- `windows.npz`: compressed NumPy arrays containing physical ECG samples in mV,
  relative sample times, center samples, matched reference samples and symbols.
- `dropped_windows.csv`: events without sufficient surrounding samples.
- `manifest.json`: settings, counts, feature names and interpretation limits.

Rerunning replaces these generated files.

## Window alignment

Windows start 200 ms before the center and end just before 400 ms after it.
At 360 Hz this is 72 samples before and 144 after: 216 samples per window.
The center occupies column 72. The right edge is excluded, so the last sample
is at approximately +397.2 ms. No padding or interpolation is used.

Both datasets currently contain 2,272 complete windows: 2,238 `N`, 33 `A` and
one `V`. The final `N` beat is detected correctly but lacks 400 ms of following
signal, so its feature window is excluded and logged. It remains included in
the full-record detection evaluation. These are two separate accounting tasks.

Reference-centered windows are useful for inspecting feature behavior without
detector alignment errors. Detector-centered windows show the effect of actual
detected locations. A detector event receives a reference symbol only through
the separate 50 ms one-to-one matching; an unmatched event has blank reference
metadata and `FP` status. Missed reference events have no detector window; they
remain visible in detection-evaluation reports.

## Feature definitions

For each window, a baseline is estimated as the median of its first 40 ms.
Except `baseline_mv`, waveform features use the window minus this value.
This is a simple baseline convention, not a measured physiological zero.

| Column | Meaning |
| --- | --- |
| `baseline_mv` | Estimated window baseline; useful for inspecting drift |
| `window_min_mv`, `window_max_mv` | Minimum and maximum corrected voltage |
| `window_peak_to_peak_mv` | Maximum minus minimum |
| `window_mean_mv`, `window_std_mv` | Mean and population standard deviation |
| `window_rms_mv` | Square root of mean squared corrected voltage |
| `window_abs_area_mv_seconds` | Trapezoidal integral of absolute corrected voltage |
| `window_max_abs_slope_mv_per_second` | Largest absolute difference between neighbors, multiplied by sampling rate |
| `central_dominant_amplitude_mv` | Signed voltage at the strongest absolute deflection within ±80 ms of center |
| `central_dominant_offset_ms` | Time of that deflection relative to the supplied center |
| `central_rms_mv` | RMS within the same central region |
| `previous_rr_seconds` | Interval from the previous event to the current event |
| `next_rr_seconds` | Interval from the current event to the next event |

The central region is rounded to sample counts and includes both ends. The
dominant deflection is not assumed to be positive. These are descriptive
measurements; they do not estimate validated QRS duration, QT or other clinical
intervals. Slope and amplitude features can change with noise, sampling rate,
lead, baseline choice and window alignment.

RR context is computed from the complete event sequence before incomplete
waveform windows are removed. For reference-centered data it uses reference
beats; for detector-centered data it uses all retained detections. This makes
the source of timing information explicit. Missing endpoint RR values are
blank in CSV. `next_rr_seconds` and post-center waveform samples require future
information and are suitable only for offline processing or a delayed system.

## Reading the arrays

```python
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent / "results/beat_dataset/reference_centered"
data = np.load(folder / "windows.npz", allow_pickle=False)
print(data["windows_mv"].shape)  # (2272, 216)
print(data["reference_symbols"][:10])
```

CSV `window_index` is the row index in `windows_mv`. Waveform arrays contain
original physical samples; baseline subtraction is applied during feature
calculation and plotting, not permanently to the exported waveform arrays.

## Before classification

No classifier, N/S/V label mapping or train/test split is created here. Raw
reference symbols remain intact. There is only one `V` example, and every row
comes from record 100. Feature scatter plots cannot establish classification
performance. Future patient-disjoint work needs more recordings and verified
patient grouping; `record_id` is provenance, not a verified patient identifier.

The manifest separates candidate numeric features from metadata. Reference
symbols, evaluation status, reference samples, row indices and record IDs must
not accidentally become predictive feature columns. Do not randomly split
these beats and report the result as patient-disjoint evaluation. Any future
scaling, imputation, feature selection or balancing must be fitted using the
training partition only.

Run all current checks with:

```sh
.venv/bin/python -m unittest -v test_ecg_analysis test_segment_viewer test_beat_features
```
