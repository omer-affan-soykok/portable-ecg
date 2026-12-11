"""Export reference-centered and detector-centered beat windows, without training."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from beat_features import extract_beat_windows, waveform_features, rr_context
from ecg_analysis import load_segment, detect_qrs_energy, evaluate_detections


def csv_value(value):
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    return value


def export_source(output, source, ecg, fs, samples, symbols, statuses, reference_samples):
    folder = output / source
    folder.mkdir(parents=True, exist_ok=True)
    data = extract_beat_windows(ecg, samples, fs)
    kept = data["kept_positions"]
    features = waveform_features(data["windows_mv"], fs, data["before_samples"])
    previous, following = rr_context(samples, fs)
    feature_names = list(features)
    # Feature columns are listed explicitly in the manifest: metadata are not features.
    with (folder / "features.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "window_index", "record_id", "source", "center_sample", "center_seconds",
            "reference_sample", "reference_symbol", "evaluation_status",
            "previous_rr_seconds", "next_rr_seconds", *feature_names,
        ])
        for row_index, position in enumerate(kept):
            writer.writerow([
                row_index, "100", source, samples[position], samples[position] / fs,
                reference_samples[position] if reference_samples[position] >= 0 else "",
                symbols[position], statuses[position],
                csv_value(previous[position]), csv_value(following[position]),
                *[features[name][row_index] for name in feature_names],
            ])
    with (folder / "dropped_windows.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["center_sample", "center_seconds", "reference_symbol", "reason"])
        for position in data["dropped_positions"]:
            sample = samples[position]
            reason = "insufficient_before" if sample < data["before_samples"] else "insufficient_after"
            writer.writerow([sample, sample / fs, symbols[position], reason])
    np.savez_compressed(
        folder / "windows.npz", windows_mv=data["windows_mv"],
        relative_time_seconds=data["relative_time_seconds"],
        center_samples=samples[kept], reference_samples=reference_samples[kept],
        reference_symbols=symbols[kept], evaluation_status=statuses[kept],
        sampling_rate_hz=np.array(fs), center_index=np.array(data["before_samples"]),
    )
    manifest = {
        "record_id": "100", "channel": "MLII", "source": source,
        "sampling_rate_hz": fs, "input_events": samples.size,
        "exported_windows": kept.size, "dropped_windows": data["dropped_positions"].size,
        "window_before_samples": data["before_samples"],
        "window_after_samples": data["after_samples"],
        "waveform_features": feature_names,
        "rr_features": ["previous_rr_seconds", "next_rr_seconds"],
        "baseline_rule": "median of first 40 ms, capped before center",
        "central_region_seconds": [-0.080, 0.080],
        "reference_symbol_counts": {str(symbol): int(np.count_nonzero(symbols[kept] == symbol))
                                    for symbol in np.unique(symbols[kept])},
        "missing_rr": "blank in CSV; first previous RR and last next RR unavailable",
        "future_information": "next RR and the post-center waveform require future samples",
        "scope": "Single-record development dataset; no classifier, N/S/V mapping or patient split",
        "patient_group": "Unassigned; record_id is provenance, not a verified patient ID",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{source}: {samples.size} events, {kept.size} windows saved, "
          f"{data['dropped_positions'].size} incomplete windows excluded")
    return data, features, symbols[kept]


def main():
    project = Path(__file__).resolve().parent
    record_path = project / "data/raw/mitdb/100"
    output = project / "results/beat_dataset"
    output.mkdir(parents=True, exist_ok=True)
    header = wfdb.rdheader(str(record_path))
    segment = load_segment(record_path, 0, header.sig_len / header.fs)
    ecg, fs = segment["ecg"], segment["sampling_rate"]
    reference = segment["beat_samples"]
    detected = detect_qrs_energy(ecg, fs)["detected_samples"]
    evaluation = evaluate_detections(reference, detected, fs)
    # Annotation-centered windows isolate feature work from detector timing.
    reference_data, reference_features, kept_symbols = export_source(
        output, "reference_centered", ecg, fs, reference,
        segment["beat_symbols"], np.full(reference.size, "reference"), reference,
    )
    symbol_lookup = dict(zip(reference.tolist(), segment["beat_symbols"].tolist()))
    matched_lookup = {int(d): int(r) for r, d in evaluation["matched_pairs"]}
    matched_reference = np.array([matched_lookup.get(int(d), -1) for d in detected])
    detector_symbols = np.array([symbol_lookup.get(int(r), "") for r in matched_reference])
    export_source(
        output, "detector_centered", ecg, fs, detected, detector_symbols,
        np.where(matched_reference >= 0, "TP", "FP"), matched_reference,
    )

    # Keep unequal counts visible; overlays are descriptive, not class evidence.
    unique_symbols = np.unique(kept_symbols)
    figure, axes = plt.subplots(len(unique_symbols), 1,
                                figsize=(11, 3 * len(unique_symbols)), squeeze=False)
    baseline = reference_features["baseline_mv"]
    corrected = reference_data["windows_mv"] - baseline[:, None]
    time_ms = reference_data["relative_time_seconds"] * 1000
    for axis, symbol in zip(axes[:, 0], unique_symbols):
        positions = np.flatnonzero(kept_symbols == symbol)
        for position in positions[:20]:
            axis.plot(time_ms, corrected[position], color="steelblue", alpha=0.25, linewidth=0.8)
        axis.plot(time_ms, np.median(corrected[positions], axis=0), color="black", linewidth=1.5,
                  label="Median of all available windows")
        axis.axvline(0, color="gray", linestyle="--")
        axis.set(title=f"Reference symbol {symbol}: {positions.size} windows; first up to 20 shown",
                 xlabel="Time relative to reference annotation (ms)", ylabel="Baseline-corrected mV")
        axis.grid(alpha=0.3)
        axis.legend(loc="upper right", fontsize=8)
    figure.suptitle("Record 100: reference-centered beat windows (development inspection)")
    figure.tight_layout()
    figure.savefig(output / "reference_waveforms.png", dpi=160)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.get_cmap("tab10")
    for index, symbol in enumerate(unique_symbols):
        mask = kept_symbols == symbol
        for axis, x_name, y_name in [
            (axes[0], "central_dominant_amplitude_mv", "window_peak_to_peak_mv"),
            (axes[1], "window_max_abs_slope_mv_per_second", "window_rms_mv"),
        ]:
            axis.scatter(reference_features[x_name][mask], reference_features[y_name][mask],
                         s=14 if symbol == "N" else 36, alpha=0.5 if symbol == "N" else 0.9,
                         color=colors(index), label=f"{symbol} (n={np.count_nonzero(mask)})")
            axis.set(xlabel=x_name, ylabel=y_name)
            axis.grid(alpha=0.3)
    for axis in axes:
        axis.legend()
    figure.suptitle("Descriptive features by reference symbol; single record, no trained classifier")
    figure.tight_layout()
    figure.savefig(output / "feature_scatter.png", dpi=160)
    print("Saved datasets and two inspection figures to:", output)
    print("Raw reference symbols are preserved. No N/S/V mapping or model training performed.")
    print("Incomplete windows are reported; they are not removed from detection evaluation.")
    print("Rerunning replaces generated files. Close both graph windows to finish.")
    plt.show()


if __name__ == "__main__":
    main()
