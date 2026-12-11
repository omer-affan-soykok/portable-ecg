"""Offline waveform detection and separate annotation-based evaluation."""

import numpy as np
import wfdb


# Beat events, not an N/S/V classification mapping.
REFERENCE_BEAT_SYMBOLS = (
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r", "F",
    "e", "j", "n", "E", "/", "f", "Q",
)


def load_segment(record_path, start_seconds=0, duration_seconds=10):
    """Read local MLII data; return annotations relative to this segment."""
    header = wfdb.rdheader(str(record_path))
    fs = header.fs
    if (not np.isfinite(start_seconds) or not np.isfinite(duration_seconds)
            or start_seconds < 0 or duration_seconds <= 0):
        raise ValueError("Start must be nonnegative and duration must be positive.")
    start_sample = int(round(start_seconds * fs))
    stop_sample = start_sample + int(round(duration_seconds * fs))
    if stop_sample > header.sig_len or stop_sample <= start_sample:
        raise ValueError("Requested segment is empty or extends beyond the recording.")
    record = wfdb.rdrecord(
        str(record_path), sampfrom=start_sample, sampto=stop_sample,
        channel_names=["MLII"],
    )
    annotations = wfdb.rdann(
        str(record_path), "atr", sampfrom=start_sample, sampto=stop_sample,
        shift_samps=True,
    )
    symbols = np.array(annotations.symbol)
    beat_mask = np.isin(symbols, REFERENCE_BEAT_SYMBOLS)
    return {
        "ecg": record.p_signal[:, 0], "sampling_rate": fs,
        "start_sample": start_sample, "units": record.units[0],
        "beat_samples": annotations.sample[beat_mask],
        "beat_symbols": symbols[beat_mask],
        "excluded_symbols": np.unique(symbols[~beat_mask]),
    }


def detect_peaks(ecg, sampling_rate, threshold_mv=0.5,
                 minimum_separation_seconds=0.250):
    """Find local maxima, then apply offline tallest-first separation.

    No reference annotations enter this function. Segment endpoints cannot
    be candidates because the local-maximum rule needs two neighbors.
    """
    ecg = np.asarray(ecg, dtype=float)
    if ecg.ndim != 1 or not np.all(np.isfinite(ecg)):
        raise ValueError("ECG must be a finite one-dimensional signal.")
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not np.isfinite(threshold_mv)
            or not np.isfinite(minimum_separation_seconds)
            or minimum_separation_seconds < 0):
        raise ValueError("Invalid sampling rate, threshold, or separation.")
    middle = ecg[1:-1]
    mask = ((middle > ecg[:-2]) & (middle >= ecg[2:])
            & (middle > threshold_mv))
    candidates = np.flatnonzero(mask) + 1
    separation = int(np.ceil(minimum_separation_seconds * sampling_rate))
    retained = []
    for index in np.argsort(ecg[candidates])[::-1]:
        sample = int(candidates[index])
        if all(abs(sample - previous) >= separation for previous in retained):
            retained.append(sample)
    return candidates, np.array(sorted(retained), dtype=int)


def moving_average(signal, window_samples):
    """Centered, edge-padded average with the same length as the input."""
    signal = np.asarray(signal, dtype=float)
    if signal.size == 0:
        return signal.copy()
    width = max(1, int(window_samples))
    left = (width - 1) // 2
    padded = np.pad(signal, (left, width - 1 - left), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def detect_qrs_energy(ecg, sampling_rate, minimum_separation_seconds=0.250,
                      threshold_fraction=0.25):
    """Experimental offline slope-energy detector, independent of polarity.

    Centered smoothing and a whole-segment percentile use future samples.
    The threshold is a development heuristic, not a validated QRS algorithm.
    Returns detections plus intermediate signals for inspection.
    """
    ecg = np.asarray(ecg, dtype=float)
    if ecg.ndim != 1 or not np.all(np.isfinite(ecg)):
        raise ValueError("ECG must be a finite one-dimensional signal.")
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not np.isfinite(minimum_separation_seconds)
            or minimum_separation_seconds < 0
            or not np.isfinite(threshold_fraction) or not 0 < threshold_fraction < 1):
        raise ValueError("Invalid sampling rate, separation, or threshold fraction.")
    baseline = moving_average(ecg, round(0.600 * sampling_rate))
    centered = ecg - baseline
    smoothed = moving_average(centered, round(0.015 * sampling_rate))
    slope = np.diff(smoothed, prepend=smoothed[:1]) * sampling_rate
    energy = moving_average(slope ** 2, round(0.100 * sampling_rate))
    floor = float(np.median(energy)) if energy.size else 0.0
    high = float(np.percentile(energy, 95)) if energy.size else 0.0
    threshold = floor + threshold_fraction * (high - floor)
    if ecg.size < 3 or high <= np.finfo(float).eps:
        detected = np.array([], dtype=int)
        candidates = detected.copy()
    else:
        # Use one maximum per above-threshold region. A region reaching an
        # input edge remains eligible even without an interior local maximum.
        # This is an offline edge policy, not evidence of a complete QRS.
        above = energy > threshold
        transitions = np.diff(np.r_[False, above, False].astype(int))
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        candidates = np.array([
            start + int(np.argmax(energy[start:stop]))
            for start, stop in zip(starts, stops)
        ], dtype=int)
        gap = int(np.ceil(minimum_separation_seconds * sampling_rate))
        energy_peaks = []
        for index in np.argsort(energy[candidates])[::-1]:
            sample = int(candidates[index])
            if all(abs(sample - previous) >= gap for previous in energy_peaks):
                energy_peaks.append(sample)
        # Refine to the strongest absolute baseline-corrected deflection.
        # This can select a negative beat, unlike the positive-only baseline.
        radius = max(1, int(round(0.100 * sampling_rate)))
        refined = []
        for peak in energy_peaks:
            left, right = max(0, peak - radius), min(ecg.size, peak + radius + 1)
            refined.append(left + int(np.argmax(np.abs(centered[left:right]))))
        refined = np.unique(refined).astype(int)
        # Refinement can move nearby peaks together; enforce separation again.
        retained = []
        for index in np.argsort(np.abs(centered[refined]))[::-1]:
            sample = int(refined[index])
            if all(abs(sample - previous) >= gap for previous in retained):
                retained.append(sample)
        detected = np.array(sorted(retained), dtype=int)
    return {
        "detected_samples": detected, "candidate_samples": candidates,
        "baseline": baseline, "centered": centered,
        "energy": energy, "energy_threshold": threshold,
    }


def evaluate_detections(reference_samples, detected_samples, sampling_rate,
                        tolerance_seconds=0.050):
    """Chronological one-to-one matching within the exercise tolerance.

    This takes the earliest available match, not the nearest-error match.
    """
    reference = np.asarray(reference_samples, dtype=int)
    detected = np.asarray(detected_samples, dtype=int)
    if (reference.ndim != 1 or detected.ndim != 1
            or np.any(np.diff(reference) <= 0)
            or np.any(np.diff(detected) <= 0)):
        raise ValueError("Sample positions must be strictly increasing 1-D arrays.")
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not np.isfinite(tolerance_seconds) or tolerance_seconds < 0):
        raise ValueError("Invalid sampling rate or matching tolerance.")
    tolerance = int(round(tolerance_seconds * sampling_rate))
    ri = di = 0
    matches, missed, extra = [], [], []
    while ri < reference.size and di < detected.size:
        difference = int(detected[di] - reference[ri])
        if abs(difference) <= tolerance:
            matches.append((int(reference[ri]), int(detected[di])))
            ri += 1
            di += 1
        elif difference < -tolerance:
            extra.append(int(detected[di]))
            di += 1
        else:
            missed.append(int(reference[ri]))
            ri += 1
    missed.extend(reference[ri:].tolist())
    extra.extend(detected[di:].tolist())
    pairs = np.array(matches, dtype=int).reshape(-1, 2)
    errors_ms = (pairs[:, 1] - pairs[:, 0]) / sampling_rate * 1000
    tp, fp, fn = len(matches), len(extra), len(missed)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
        "mae_ms": float(np.mean(np.abs(errors_ms))) if tp else float("nan"),
        "errors_ms": errors_ms, "matched_pairs": pairs,
        "extra_samples": np.array(extra, dtype=int),
        "missed_samples": np.array(missed, dtype=int),
        "tolerance_samples": tolerance,
    }
