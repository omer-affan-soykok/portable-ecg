"""Exploratory per-window shape normalization and past-only rhythm context."""

import csv

import numpy as np

from beat_features import waveform_features
from classification_data import feature_matrix, WAVEFORM_FEATURES


SHAPE_NAMES = ["shape_" + name.replace("_mv", "") for name in WAVEFORM_FEATURES
               if name != "window_peak_to_peak_mv"]
EXPERIMENT_FEATURES = {
    "original_previous_rr": WAVEFORM_FEATURES + ["previous_rr_seconds"],
    "normalized_shape": SHAPE_NAMES,
    "normalized_shape_relative_rr": SHAPE_NAMES + ["previous_rr_relative"],
    "normalized_shape_both_rr_offline": SHAPE_NAMES + ["previous_rr_relative", "next_rr_relative"],
}


def normalize_windows(windows, fs, center):
    """Baseline-remove, orient the strongest central deflection upward, scale by PTP.

    This intentionally discards polarity/amplitude, which may discard useful
    class information too. A near-flat window returns zeros and a quality flag.
    """
    windows = np.asarray(windows, dtype=float)
    if (windows.ndim != 2 or not np.all(np.isfinite(windows))
            or not np.isfinite(fs) or fs <= 0
            or not isinstance(center, (int, np.integer)) or not 0 < center < windows.shape[1]):
        raise ValueError("Expected finite 2-D windows, positive sampling rate and valid center.")
    baseline_count = min(center, max(1, int(round(0.040 * fs))))
    corrected = windows - np.median(windows[:, :baseline_count], axis=1)[:, None]
    radius = max(1, int(round(0.080 * fs)))
    central = corrected[:, max(0, center - radius):min(windows.shape[1], center + radius + 1)]
    strongest = central[np.arange(len(windows)), np.argmax(np.abs(central), axis=1)]
    orientation = np.where(strongest < 0, -1.0, 1.0)
    scale = np.ptp(corrected, axis=1)
    valid = scale > 1e-8
    normalized = np.divide(corrected * orientation[:, None], scale[:, None],
                           out=np.zeros_like(corrected), where=valid[:, None])
    return normalized, valid


def past_rr_ratios(previous, following, history_size=10):
    """Normalize current intervals using only earlier positive previous-RR values."""
    previous = np.asarray(previous, dtype=float)
    following = np.asarray(following, dtype=float)
    if previous.shape != following.shape or previous.ndim != 1 or history_size < 1:
        raise ValueError("RR arrays must align; history size must be positive.")
    previous_ratio = np.full(previous.size, np.nan)
    next_ratio = np.full(previous.size, np.nan)
    history = []
    for index, interval in enumerate(previous):
        if history:
            denominator = float(np.median(history[-history_size:]))
            if np.isfinite(interval) and interval > 0:
                previous_ratio[index] = interval / denominator
            if np.isfinite(following[index]) and following[index] > 0:
                next_ratio[index] = following[index] / denominator
        if np.isfinite(interval) and interval > 0:
            history.append(float(interval))
    return previous_ratio, next_ratio


def enhanced_matrices(project, eligible_rows):
    folder = project / "results/multi_record_study"
    allowed_records = {row["record_id"] for row in eligible_rows}
    with (folder / "features.csv").open() as handle:
        all_rows = [row for row in csv.DictReader(handle) if row["record_id"] in allowed_records]
    engineered = {}
    quality = []
    for record in sorted(allowed_records):
        source = [row for row in all_rows if row["record_id"] == record]
        source.sort(key=lambda row: int(row["window_index"]))
        with np.load(folder / f"{record}_windows.npz", allow_pickle=False) as data:
            windows = data["windows_mv"]
            fs, center = float(data["sampling_rate_hz"]), int(data["center_index"])
            np.testing.assert_array_equal(data["reference_samples"], [int(row["reference_sample"]) for row in source])
            normalized, valid = normalize_windows(windows, fs, center)
        features = waveform_features(normalized, fs, center)
        previous = np.array([float(row["previous_rr_seconds"]) if row["previous_rr_seconds"] else np.nan for row in source])
        following = np.array([float(row["next_rr_seconds"]) if row["next_rr_seconds"] else np.nan for row in source])
        prev_ratio, next_ratio = past_rr_ratios(previous, following)
        for index, row in enumerate(source):
            values = {"shape_" + name.replace("_mv", ""): features[name][index] for name in WAVEFORM_FEATURES
                      if name != "window_peak_to_peak_mv"}
            values.update(previous_rr_relative=prev_ratio[index], next_rr_relative=next_ratio[index])
            engineered[(record, int(row["window_index"]))] = values
        quality.append({"record_id": record, "windows": len(source), "near_flat_windows": int(np.count_nonzero(~valid))})
    matrices = {}
    for feature_set, names in EXPERIMENT_FEATURES.items():
        if feature_set == "original_previous_rr":
            matrices[feature_set] = feature_matrix(eligible_rows, names)
        else:
            matrices[feature_set] = np.array([
                [engineered[(row["record_id"], int(row["window_index"]))][name] for name in names]
                for row in eligible_rows
            ])
    return matrices, quality
