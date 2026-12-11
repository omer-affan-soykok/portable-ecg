"""Fixed beat windows and descriptive features for offline inspection.

No annotation labels are used to calculate waveform features. These are
exploratory measurements, not validated clinical ECG intervals.
"""

import numpy as np


def extract_beat_windows(ecg, samples, sampling_rate, before_seconds=0.200,
                         after_seconds=0.400):
    """Return complete windows; report incomplete windows instead of padding.

    A window is [sample - before, sample + after), with its center at index
    `before_samples`. Returned positions index the original samples array.
    """
    ecg = np.asarray(ecg, dtype=float)
    raw_samples = np.asarray(samples)
    if ecg.ndim != 1 or not np.all(np.isfinite(ecg)):
        raise ValueError("ECG must be a finite one-dimensional array.")
    if (raw_samples.ndim != 1 or not np.all(np.isfinite(raw_samples))
            or np.any(raw_samples != np.floor(raw_samples))):
        raise ValueError("Beat positions must be a one-dimensional integer array.")
    samples = raw_samples.astype(int)
    if (np.any(samples < 0) or np.any(samples >= ecg.size)
            or np.any(np.diff(samples) <= 0)):
        raise ValueError("Beat positions must increase strictly within the signal.")
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not np.isfinite(before_seconds) or before_seconds <= 0
            or not np.isfinite(after_seconds) or after_seconds <= 0):
        raise ValueError("Sampling rate and window durations must be positive and finite.")
    before = int(round(before_seconds * sampling_rate))
    after = int(round(after_seconds * sampling_rate))
    if min(before, after) < 1:
        raise ValueError("Each side of a beat window must contain at least one sample.")
    complete = (samples >= before) & (samples + after <= ecg.size)
    positions = np.flatnonzero(complete)
    windows = np.array([ecg[sample - before:sample + after]
                        for sample in samples[complete]], dtype=float).reshape(-1, before + after)
    return {
        "windows_mv": windows, "kept_positions": positions,
        "dropped_positions": np.flatnonzero(~complete),
        "before_samples": before, "after_samples": after,
        "relative_time_seconds": np.arange(-before, after) / sampling_rate,
    }


def waveform_features(windows_mv, sampling_rate, center_index):
    """Calculate descriptive features per row, without labels or RR values.

    Baseline = median of the first 40 ms of each window, capped before center.
    Central measurements use ±80 ms around the supplied center.
    """
    windows = np.asarray(windows_mv, dtype=float)
    if (windows.ndim != 2 or windows.shape[1] < 3
            or not np.all(np.isfinite(windows))):
        raise ValueError("Windows must be a finite 2-D array with at least three columns.")
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not isinstance(center_index, (int, np.integer))
            or not 0 < center_index < windows.shape[1]):
        raise ValueError("Invalid sampling rate or center index.")
    baseline_count = min(center_index, max(1, int(round(0.040 * sampling_rate))))
    baseline = np.median(windows[:, :baseline_count], axis=1)
    corrected = windows - baseline[:, None]
    radius = max(1, int(round(0.080 * sampling_rate)))
    left = max(0, center_index - radius)
    right = min(windows.shape[1], center_index + radius + 1)
    central = corrected[:, left:right]
    dominant_indices = np.argmax(np.abs(central), axis=1)
    dominant = central[np.arange(windows.shape[0]), dominant_indices]
    return {
        "baseline_mv": baseline,
        "window_min_mv": np.min(corrected, axis=1),
        "window_max_mv": np.max(corrected, axis=1),
        "window_peak_to_peak_mv": np.ptp(corrected, axis=1),
        "window_mean_mv": np.mean(corrected, axis=1),
        "window_std_mv": np.std(corrected, axis=1),
        "window_rms_mv": np.sqrt(np.mean(corrected ** 2, axis=1)),
        "window_abs_area_mv_seconds": np.trapezoid(np.abs(corrected), dx=1 / sampling_rate, axis=1),
        "window_max_abs_slope_mv_per_second": np.max(np.abs(np.diff(corrected, axis=1)), axis=1) * sampling_rate,
        "central_dominant_amplitude_mv": dominant,
        "central_dominant_offset_ms": (dominant_indices + left - center_index) / sampling_rate * 1000,
        "central_rms_mv": np.sqrt(np.mean(central ** 2, axis=1)),
    }


def rr_context(samples, sampling_rate):
    """Previous and next intervals; next RR uses future information offline."""
    samples = np.asarray(samples, dtype=int)
    if samples.ndim != 1 or np.any(np.diff(samples) <= 0):
        raise ValueError("Beat samples must be strictly increasing and one-dimensional.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    previous = np.full(samples.size, np.nan)
    following = np.full(samples.size, np.nan)
    intervals = np.diff(samples) / sampling_rate
    previous[1:] = intervals
    following[:-1] = intervals
    return previous, following
