"""Compare two offline detectors and run seeded synthetic-noise experiments."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from ecg_analysis import (
    detect_peaks, detect_qrs_energy, evaluate_detections, load_segment,
)


DETECTORS = ("positive_peak", "slope_energy")
METRICS = ("tp", "fp", "fn", "precision", "recall", "f1", "mae_ms")
CONDITIONS = {
    "clean": (0, 0, 0),
    "white_0.05": (0.05, 0, 0),
    "white_0.15": (0.15, 0, 0),
    "drift_0.30": (0, 0.30, 0),
    "mains_0.10": (0, 0, 0.10),
    "combined": (0.05, 0.30, 0.10),
}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_detector(name, ecg, fs):
    if name == "positive_peak":
        return detect_peaks(ecg, fs, 0.5, 0.250)[1]
    if name == "slope_energy":
        return detect_qrs_energy(ecg, fs, 0.250, 0.25)["detected_samples"]
    raise ValueError(f"Unknown detector: {name}")


def add_noise(ecg, fs, condition, seed):
    """Synthetic additions in mV: white SD, drift peak, mains peak."""
    white_sd, drift_amplitude, mains_amplitude = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    time = np.arange(ecg.size) / fs
    noise = rng.normal(0, white_sd, ecg.size)
    noise += drift_amplitude * np.sin(2 * np.pi * 0.33 * time + rng.uniform(0, 2 * np.pi))
    noise += mains_amplitude * np.sin(2 * np.pi * 50 * time + rng.uniform(0, 2 * np.pi))
    return ecg + noise


def plot_diagnostics(segment, output, start, end, name):
    ecg, fs = segment["ecg"], segment["sampling_rate"]
    left, right = int(start * fs), min(ecg.size, int(np.ceil(end * fs)))
    # Processing the complete record here preserves full-record edge behavior.
    energy_result = detect_qrs_energy(ecg, fs)
    figure, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    time = np.arange(left, right) / fs
    axes[0].plot(time, ecg[left:right], linewidth=0.8, label="MLII")
    references = segment["beat_samples"]
    visible = references[(references >= left) & (references < right)]
    axes[0].scatter(visible / fs, ecg[visible], color="red", label="Reference", zorder=4)
    symbols = dict(zip(references.tolist(), segment["beat_symbols"].tolist()))
    for sample in visible:
        axes[0].annotate(symbols[sample], (sample / fs, ecg[sample]),
                         xytext=(0, 9), textcoords="offset points", color="red")
    for detector, color, marker in [("positive_peak", "darkorange", "x"),
                                     ("slope_energy", "green", "+")]:
        samples = run_detector(detector, ecg, fs)
        visible = samples[(samples >= left) & (samples < right)]
        axes[0].scatter(visible / fs, ecg[visible], color=color, marker=marker,
                        label=detector, zorder=5, s=85)
    axes[0].set_ylabel("ECG (mV)")
    axes[0].legend(loc="upper right", ncol=4)
    axes[1].plot(time, energy_result["centered"][left:right], linewidth=0.8)
    axes[1].set_ylabel("Baseline removed\n(mV)")
    axes[2].plot(time, energy_result["energy"][left:right], linewidth=0.8)
    axes[2].axhline(energy_result["energy_threshold"], linestyle="--", color="gray",
                    label="Whole-record energy threshold")
    axes[2].set(ylabel="Slope energy\n(mV/s)²", xlabel="Record time (seconds)")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.suptitle(f"Record 100: {name} (same-record development inspection)")
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=160)


def main():
    project = Path(__file__).resolve().parent
    record_path = project / "data/raw/mitdb/100"
    output = project / "results/detector_comparison"
    output.mkdir(parents=True, exist_ok=True)
    header = wfdb.rdheader(str(record_path))
    full = load_segment(record_path, 0, header.sig_len / header.fs)
    fs = full["sampling_rate"]
    rows, event_rows, symbol_rows = [], [], []
    for name in DETECTORS:
        detected = run_detector(name, full["ecg"], fs)
        result = evaluate_detections(full["beat_samples"], detected, fs)
        rows.append({"detector": name, "reference_beats": full["beat_samples"].size,
                     **{key: result[key] for key in METRICS}})
        print(f"{name}: TP {result['tp']}, FP {result['fp']}, FN {result['fn']}, "
              f"precision {result['precision']:.2%}, recall {result['recall']:.2%}",
              flush=True)
        for symbol in np.unique(full["beat_symbols"]):
            samples = full["beat_samples"][full["beat_symbols"] == symbol]
            matches = int(np.count_nonzero(np.isin(samples, result["matched_pairs"][:, 0])))
            symbol_rows.append({"detector": name, "reference_symbol": symbol,
                                "reference_beats": samples.size, "matched": matches,
                                "detection_recall": matches / samples.size})
        for status, samples in [("FP", result["extra_samples"]),
                                ("FN", result["missed_samples"])]:
            for sample in samples:
                event_rows.append({"detector": name, "status": status,
                                   "record_sample": sample, "record_seconds": sample / fs})
    write_csv(output / "full_record_summary.csv", rows)
    write_csv(output / "recall_by_symbol.csv", symbol_rows)
    # Always write headers, even if a future detector comparison has no errors.
    with (output / "unmatched_events.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "detector", "status", "record_sample", "record_seconds"])
        writer.writeheader()
        writer.writerows(event_rows)

    trials = []
    # Includes the previously inspected V-beat region, explicitly development data.
    windows = [("first_minute", 0, 60), ("V_region", 1515, 10)]
    seeds = [17, 29, 43]
    print("Running synthetic-noise comparisons...", flush=True)
    for window, start, duration in windows:
        segment = load_segment(record_path, start, duration)
        for condition in CONDITIONS:
            for seed in ([17] if condition == "clean" else seeds):
                noisy = add_noise(segment["ecg"], fs, condition, seed)
                # Both detectors see exactly the same noise realization.
                for name in DETECTORS:
                    detected = run_detector(name, noisy, fs)
                    result = evaluate_detections(segment["beat_samples"], detected, fs)
                    trials.append({
                        "window": window, "start_seconds": start,
                        "duration_seconds": duration, "condition": condition,
                        "seed": seed, "detector": name,
                        **{key: result[key] for key in METRICS},
                    })
    write_csv(output / "noise_trials.csv", trials)
    groups = []
    for window, _, _ in windows:
        for condition in CONDITIONS:
            for detector in DETECTORS:
                selected = [row for row in trials if row["window"] == window
                            and row["condition"] == condition and row["detector"] == detector]
                group = {"window": window, "condition": condition, "detector": detector,
                         "trial_count": len(selected)}
                for metric in ["precision", "recall", "f1"]:
                    values = np.array([row[metric] for row in selected])
                    group[f"{metric}_mean"] = float(np.mean(values))
                    group[f"{metric}_std"] = float(np.std(values))
                groups.append(group)
    write_csv(output / "noise_summary.csv", groups)
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    x = np.arange(len(CONDITIONS))
    for axis, (window, _, _) in zip(axes, windows):
        for offset, detector in zip([-0.18, 0.18], DETECTORS):
            selected = [row for row in groups if row["window"] == window
                        and row["detector"] == detector]
            axis.bar(x + offset, [100 * row["f1_mean"] for row in selected],
                     width=0.36, yerr=[100 * row["f1_std"] for row in selected],
                     capsize=3, label=detector)
        axis.set(title=window, ylabel="F1 (%)", ylim=(0, 105))
        axis.grid(axis="y", alpha=0.3)
        axis.legend()
    axes[-1].set_xticks(x, list(CONDITIONS))
    axes[-1].set_xlabel("Synthetic additions; error bars = SD across noise seeds")
    figure.suptitle("Record 100 development noise experiments (not clinical validation)")
    figure.tight_layout()
    figure.savefig(output / "noise_comparison.png", dpi=160)
    plot_diagnostics(full, output, 1517, 1521, "V_beat_detail")
    plot_diagnostics(full, output, (full["ecg"].size / fs) - 4,
                     full["ecg"].size / fs, "record_end_detail")
    config = {
        "record": "100", "channel": "MLII", "sampling_rate_hz": fs,
        "evaluation_tolerance_seconds": 0.050,
        "positive_peak": {"threshold_mv": 0.5, "separation_seconds": 0.250},
        "slope_energy": {"baseline_window_seconds": 0.600,
                         "smoothing_seconds": 0.015, "energy_window_seconds": 0.100,
                         "energy_percentile": 95, "threshold_fraction": 0.25,
                         "refinement_radius_seconds": 0.100, "separation_seconds": 0.250,
                         "candidate_policy": "maximum per above-threshold region, including edge regions"},
        "noise_units": "mV; white is SD, drift/mains are peak amplitudes",
        "noise_conditions": CONDITIONS, "drift_hz": 0.33, "mains_hz": 50,
        "seeds": seeds, "windows": windows,
        "scope": "Same-record development; synthetic noise; no classifier or held-out test",
    }
    (output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {len(trials)} noise trials, full-record reports and three figures to {output}")
    print("All results are development experiments. Rerunning replaces generated files.")
    print("Close all three graph windows to finish.")
    plt.show()


if __name__ == "__main__":
    main()
