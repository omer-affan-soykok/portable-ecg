"""Interactive local ECG segment viewer; run directly from VS Code."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, TextBox
import numpy as np

from ecg_analysis import load_segment, detect_peaks, detect_qrs_energy, evaluate_detections


class SegmentViewer:
    def __init__(self, start=0, duration=10, detector="slope_energy"):
        self.project = Path(__file__).resolve().parent
        self.record_path = self.project / "data/raw/mitdb/100"
        self.state = None
        self.figure = plt.figure(figsize=(13, 9))
        grid = self.figure.add_gridspec(3, 1, left=0.08, right=0.97,
                                        bottom=0.34, top=0.90, hspace=0.45)
        self.axes = [self.figure.add_subplot(grid[i]) for i in range(3)]
        self.start_box = TextBox(self.figure.add_axes([0.15, 0.17, 0.14, 0.04]),
                                 "Start (s) ", initial=str(start))
        self.duration_box = TextBox(self.figure.add_axes([0.45, 0.17, 0.12, 0.04]),
                                    "Duration (s) ", initial=str(duration))
        self.detector_choice = RadioButtons(
            self.figure.add_axes([0.68, 0.12, 0.27, 0.11]),
            ["slope_energy", "positive_peak"],
            active=0 if detector == "slope_energy" else 1,
        )
        self.load_button = Button(self.figure.add_axes([0.15, 0.10, 0.14, 0.045]), "Load segment")
        self.save_button = Button(self.figure.add_axes([0.43, 0.10, 0.18, 0.045]), "Save view + events")
        self.status = self.figure.text(0.08, 0.035, "", fontsize=9)
        self.figure.text(0.08, 0.26,
                         "Edit times, choose detector, then click Load segment. "
                         "Times on graphs are absolute record times.", fontsize=9)
        self.load_button.on_clicked(self.reload)
        self.save_button.on_clicked(self.save)
        self.reload()

    def reload(self, event=None):
        try:
            start = float(self.start_box.text)
            duration = float(self.duration_box.text)
            if not np.isfinite(start) or not np.isfinite(duration):
                raise ValueError("Enter finite numeric times.")
            # Limit the detailed view so hundreds of labels cannot freeze the UI.
            if duration > 120:
                raise ValueError("Use at most 120 seconds here; audit_record.py handles full records.")
            segment = load_segment(self.record_path, start, duration)
            fs, ecg = segment["sampling_rate"], segment["ecg"]
            energy = detect_qrs_energy(ecg, fs)
            detector = self.detector_choice.value_selected
            detected = (energy["detected_samples"] if detector == "slope_energy"
                        else detect_peaks(ecg, fs, 0.5, 0.250)[1])
            result = evaluate_detections(segment["beat_samples"], detected, fs)
        except (ValueError, OSError) as error:
            self.status.set_text(f"Could not load: {error}")
            self.status.set_color("firebrick")
            self.figure.canvas.draw_idle()
            return

        self.state = (segment, detector, detected, result, energy)
        offset = segment["start_sample"] / fs
        time = offset + np.arange(ecg.size) / fs
        references = segment["beat_samples"]
        for axis in self.axes:
            axis.clear()
            axis.grid(alpha=0.3)
            axis.set_xlim(time[0], time[-1])
        waveform, energy_axis, rr_axis = self.axes
        waveform.plot(time, ecg, linewidth=0.8)
        for samples, color, marker, label in [
            (references, "red", "o", "Reference"),
            (detected, "green", "x", "Detected"),
            (result["extra_samples"], "darkorange", "x", "FP"),
            (result["missed_samples"], "purple", "s", "FN"),
        ]:
            if samples.size:
                waveform.scatter(offset + samples / fs, ecg[samples], color=color,
                                  marker=marker, label=label, s=38, zorder=4)
        if references.size <= 80:
            for sample, symbol in zip(references, segment["beat_symbols"]):
                waveform.annotate(symbol, (offset + sample / fs, ecg[sample]),
                                   xytext=(0, 7), textcoords="offset points", fontsize=8)
        if detector == "positive_peak":
            waveform.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        waveform.set_ylabel("MLII (mV)")
        waveform.legend(loc="upper right", ncol=4, fontsize=8)
        energy_axis.plot(time, energy["energy"], linewidth=0.8)
        energy_axis.axhline(energy["energy_threshold"], color="gray", linestyle="--")
        energy_axis.set_ylabel("Slope energy\n(mV/s)²")
        energy_axis.set_title(
            "Energy detector input" if detector == "slope_energy"
            else "Energy diagnostic (not used by positive-peak detector)", fontsize=9)
        rr_axis.plot(offset + references[1:] / fs, np.diff(references) / fs,
                      "o-", markersize=3, label="Reference RR")
        rr_axis.plot(offset + detected[1:] / fs, np.diff(detected) / fs,
                      "x--", markersize=3, label="Detected intervals")
        rr_axis.set(xlabel="Record time (seconds)", ylabel="Interval (s)")
        rr_axis.legend(loc="upper right", fontsize=8)
        self.figure.suptitle(
            f"Record 100 | {offset:.3f}–{offset + ecg.size / fs:.3f} s | {detector}\n"
            f"TP {result['tp']}   FP {result['fp']}   FN {result['fn']}   "
            f"precision {result['precision']:.1%}   recall {result['recall']:.1%}",
            fontsize=12,
        )
        self.status.set_text("Loaded. Offline segment processing; edge results can differ from the full-record run.")
        self.status.set_color("black")
        self.figure.canvas.draw_idle()

    def save(self, event=None):
        if self.state is None:
            return
        # Save the successfully loaded state, even if text fields were edited later.
        segment, detector, detected, result, energy = self.state
        fs = segment["sampling_rate"]
        offset = segment["start_sample"]
        output = self.project / "results/segment_views"
        output.mkdir(parents=True, exist_ok=True)
        stem = f"100_{offset}_{offset + segment['ecg'].size}_{detector}"
        events = [("TP", int(r), int(d)) for r, d in result["matched_pairs"]]
        events += [("FP", None, int(d)) for d in result["extra_samples"]]
        events += [("FN", int(r), None) for r in result["missed_samples"]]
        events.sort(key=lambda row: row[1] if row[1] is not None else row[2])
        symbols = dict(zip(segment["beat_samples"].tolist(), segment["beat_symbols"].tolist()))
        with (output / f"{stem}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["status", "reference_symbol", "reference_segment_sample",
                             "detected_segment_sample", "reference_record_seconds",
                             "detected_record_seconds", "signed_error_ms"])
            for status, reference, detection in events:
                writer.writerow([
                    status, symbols.get(reference, ""), reference, detection,
                    (offset + reference) / fs if reference is not None else None,
                    (offset + detection) / fs if detection is not None else None,
                    (detection - reference) / fs * 1000
                    if reference is not None and detection is not None else None,
                ])
        metadata = {
            "record": "100", "channel": "MLII", "detector": detector,
            "start_sample": offset, "sample_count": segment["ecg"].size,
            "sampling_rate_hz": fs, "separation_seconds": 0.250,
            "tolerance_seconds": 0.050,
            "energy_threshold": energy["energy_threshold"] if detector == "slope_energy" else None,
            "amplitude_threshold_mv": 0.5 if detector == "positive_peak" else None,
            **{key: result[key] if np.isfinite(result[key]) else None
               for key in ["tp", "fp", "fn", "precision", "recall", "f1", "mae_ms"]},
        }
        (output / f"{stem}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        self.status.set_text(f"Saved PNG, CSV and JSON: results/segment_views/{stem} (replaces same-name files)")
        self.status.set_color("black")
        self.figure.savefig(output / f"{stem}.png", dpi=160)
        self.figure.canvas.draw_idle()
        print("Saved segment view:", output / stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--detector", choices=["slope_energy", "positive_peak"], default="slope_energy")
    parser.add_argument("--no-show", action="store_true", help="Save the initial view and exit.")
    args = parser.parse_args()
    viewer = SegmentViewer(args.start, args.duration, args.detector)
    if viewer.state is None:
        parser.exit(1, "Could not load the requested segment. Check times and local data.\n")
    if args.no_show:
        viewer.save()
        plt.close(viewer.figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
