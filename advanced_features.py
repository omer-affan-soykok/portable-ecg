"""Offline morphology vectors plus explicit rhythm context; no labels enter features."""

import csv

import numpy as np


SHAPE_POINTS = 64
CONTEXT_NAMES = [
    "previous_rr_seconds", "next_rr_seconds", "previous_rr_relative", "next_rr_relative",
    "next_over_previous_rr", "rr_pair_relative", "prior_rr_variability",
    "half_height_width_seconds", "pre_peak_abs_area_seconds", "post_peak_abs_area_seconds",
    "central_negative_fraction", "original_dominant_abs_mv",
]
FEATURE_NAMES = [f"shape_{index:02d}" for index in range(SHAPE_POINTS)] + CONTEXT_NAMES


def rhythm_context(previous, following):
    previous, following = np.asarray(previous, float), np.asarray(following, float)
    if previous.ndim != 1 or previous.shape != following.shape:
        raise ValueError("RR arrays must be aligned one-dimensional arrays.")
    values = np.full((len(previous), 7), np.nan)
    history = []
    for index, (prev, nxt) in enumerate(zip(previous, following)):
        valid_prev, valid_next = np.isfinite(prev) and prev > 0, np.isfinite(nxt) and nxt > 0
        if valid_prev:
            values[index, 0] = prev
        if valid_next:
            values[index, 1] = nxt
        if valid_prev and valid_next:
            values[index, 4] = nxt / prev
        if history:
            recent = np.array(history[-10:])
            baseline = float(np.median(recent))
            if valid_prev:
                values[index, 2] = prev / baseline
            if valid_next:
                values[index, 3] = nxt / baseline
            if valid_prev and valid_next:
                values[index, 5] = (prev + nxt) / baseline
            values[index, 6] = float(np.std(recent) / baseline)
        if valid_prev:
            history.append(float(prev))
    return values


def rich_features(windows, fs, center, previous, following):
    windows = np.asarray(windows, dtype=float)
    if (windows.ndim != 2 or not np.all(np.isfinite(windows))
            or not np.isfinite(fs) or fs <= 0 or not 0 < center < windows.shape[1]
            or len(previous) != len(windows) or len(following) != len(windows)):
        raise ValueError("Invalid waveform windows, sampling rate or interval alignment.")
    relative = (np.arange(windows.shape[1]) - center) / fs
    # Baseline and alignment are local to each already-extracted offline window.
    baseline_count = min(center, max(1, int(round(0.040 * fs))))
    corrected = windows - np.median(windows[:, :baseline_count], axis=1)[:, None]
    radius = max(1, int(round(0.040 * fs)))
    left, right = max(0, center - radius), min(windows.shape[1], center + radius + 1)
    peak_indices = left + np.argmax(np.abs(corrected[:, left:right]), axis=1)
    dominant = corrected[np.arange(len(windows)), peak_indices]
    scale = np.maximum(np.abs(dominant), 1e-8)
    oriented = corrected * np.where(dominant < 0, -1, 1)[:, None] / scale[:, None]
    grid = np.linspace(-0.120, 0.200, SHAPE_POINTS)
    shapes = np.zeros((len(windows), SHAPE_POINTS))
    morphology = np.zeros((len(windows), 5))
    for index, peak in enumerate(peak_indices):
        aligned_time = relative - relative[peak]
        if grid[0] < aligned_time[0] or grid[-1] > aligned_time[-1]:
            raise ValueError("Window is too short for the fixed morphology grid.")
        shapes[index] = np.clip(np.interp(grid, aligned_time, oriented[index]), -3, 3)
        start = stop = int(peak)
        while start > 0 and oriented[index, start - 1] >= 0.5:
            start -= 1
        while stop + 1 < windows.shape[1] and oriented[index, stop + 1] >= 0.5:
            stop += 1
        before, after = (aligned_time >= -0.120) & (aligned_time < 0), (aligned_time >= 0) & (aligned_time <= 0.200)
        central = oriented[index, (aligned_time >= -0.080) & (aligned_time <= 0.080)]
        morphology[index] = [
            (stop - start + 1) / fs,
            np.sum(np.abs(oriented[index, before])) / fs,
            np.sum(np.abs(oriented[index, after])) / fs,
            float(np.sum(np.abs(np.minimum(central, 0))) / max(np.sum(np.abs(central)), 1e-8)),
            abs(dominant[index]),
        ]
    context = rhythm_context(previous, following)
    return np.column_stack([shapes, context, morphology])


def load_rich_matrix(project, eligible_rows):
    folder = project / "results/multi_record_study"
    records = {row["record_id"] for row in eligible_rows}
    with (folder / "features.csv").open() as handle:
        all_rows = [row for row in csv.DictReader(handle) if row["record_id"] in records]
    lookup = {}
    for record in sorted(records):
        source = sorted([row for row in all_rows if row["record_id"] == record], key=lambda row: int(row["window_index"]))
        with np.load(folder / f"{record}_windows.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["reference_samples"], [int(row["reference_sample"]) for row in source])
            previous = [float(row["previous_rr_seconds"]) if row["previous_rr_seconds"] else np.nan for row in source]
            following = [float(row["next_rr_seconds"]) if row["next_rr_seconds"] else np.nan for row in source]
            matrix = rich_features(data["windows_mv"], float(data["sampling_rate_hz"]),
                                   int(data["center_index"]), previous, following)
        for row, vector in zip(source, matrix):
            lookup[(record, int(row["window_index"]))] = vector
    return np.array([lookup[(row["record_id"], int(row["window_index"]))] for row in eligible_rows])
