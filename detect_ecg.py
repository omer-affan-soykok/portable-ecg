from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from ecg_analysis import REFERENCE_BEAT_SYMBOLS, detect_peaks, evaluate_detections

# Read the recording's metadata.
# Build the path to our downloaded recording.
project_folder = Path(__file__).resolve().parent
record_path = str(project_folder / "data" / "raw" / "mitdb" / "100")

print("Reading local recording:", record_path)
header = wfdb.rdheader(record_path)

sampling_rate = header.fs
duration_seconds = 10
number_of_samples = int(sampling_rate * duration_seconds)

print("Available channels:", header.sig_name)
print("Sampling rate:", sampling_rate, "Hz")

# Read the first 10 seconds of the MLII channel.
print("Loading ECG samples...")

record = wfdb.rdrecord(
    record_path,
    sampfrom=0,
    sampto=number_of_samples,
    channel_names=["MLII"],
)

# Extract the voltage values and construct their time coordinates.
ecg = record.p_signal[:, 0]
time_seconds = np.arange(ecg.size) / sampling_rate

print("Selected channel:", record.sig_name[0])
print("Signal units:", record.units[0])
print("Loaded samples:", ecg.size)
print("Loaded duration:", ecg.size / sampling_rate, "seconds")

# Read reference annotations for the same 10-second segment.
annotations = wfdb.rdann(
    record_path,
    "atr",
    sampfrom=0,
    sampto=number_of_samples,
)

print("Annotation symbols in this segment:", annotations.symbol)

# Select reference beat events for detection evaluation, regardless of class.
# Rhythm changes (+), artifacts (|), and other non-beat events are excluded.
# This list is not an N/S/V classification mapping.
reference_beat_symbols = REFERENCE_BEAT_SYMBOLS
symbols = np.array(annotations.symbol)
beat_mask = np.isin(symbols, reference_beat_symbols)

print("Excluded non-beat annotation symbols:", np.unique(symbols[~beat_mask]))

beat_samples = annotations.sample[beat_mask]
beat_symbols = symbols[beat_mask]
beat_times = beat_samples / sampling_rate

print("Selected reference beats:", beat_samples.size)

for sample, time, symbol in zip(
    beat_samples, beat_times, beat_symbols
):
    print(f"Sample {sample}: time = {time:.3f} s, label = {symbol}")
# Calculate intervals between consecutive reference beats.
rr_samples = np.diff(beat_samples)
rr_seconds = rr_samples / sampling_rate
heart_rate_bpm = 60 / rr_seconds

print("\nReference beat-to-beat timing:")

for index in range(rr_seconds.size):
    start_time = beat_times[index]
    end_time = beat_times[index + 1]
    ending_label = beat_symbols[index + 1]

    print(
        f"{start_time:.3f} -> {end_time:.3f} s | "
        f"ending beat: {ending_label} | "
        f"RR: {rr_seconds[index]:.3f} s | "
        f"rate: {heart_rate_bpm[index]:.1f} bpm"
    )
# Find local maxima above the threshold using only the ECG waveform.
# Development setting for this first 10-second excerpt.
threshold_mv = 0.5

# The reusable detector takes waveform data only, never annotations.
minimum_separation_seconds = 0.250
minimum_separation_samples = int(
    np.ceil(minimum_separation_seconds * sampling_rate)
)
candidate_samples, detected_samples = detect_peaks(
    ecg, sampling_rate, threshold_mv, minimum_separation_seconds
)
detected_times = detected_samples / sampling_rate

print("\nMinimum-separation step:")
print("Minimum separation:", minimum_separation_seconds, "seconds")
print("Minimum separation:", minimum_separation_samples, "samples")
print("Candidates before separation:", candidate_samples.size)
print("Candidates after separation:", detected_samples.size)

print("\nSimple detector results:")
print("Amplitude threshold:", threshold_mv, "mV")
print("Retained peak candidates:", detected_samples.size)
print("Reference beats:", beat_samples.size)
print("Detected sample positions:", detected_samples)
# Evaluate detections against reference beats.
# For this exercise, allow a timing difference of up to 50 ms.
tolerance_seconds = 0.050
evaluation = evaluate_detections(
    beat_samples, detected_samples, sampling_rate, tolerance_seconds
)
tolerance_samples = evaluation["tolerance_samples"]
true_positives = evaluation["tp"]
false_positives = evaluation["fp"]
false_negatives = evaluation["fn"]
precision = evaluation["precision"]
recall = evaluation["recall"]
extra_samples = evaluation["extra_samples"]
missed_samples = evaluation["missed_samples"]

print("\nDetection evaluation:")
print("Matching tolerance:", tolerance_samples, "samples")
print("Matched beats (TP):", true_positives)
print("Extra detections (FP):", false_positives)
print("Missed beats (FN):", false_negatives)
print(f"Precision: {precision:.1%}")
print(f"Recall: {recall:.1%}")

if true_positives:
    errors_ms = evaluation["errors_ms"]
    print("Signed timing errors (ms):", np.round(errors_ms, 2))
    print(f"Mean absolute timing error: {np.mean(np.abs(errors_ms)):.2f} ms")

# Prepare evaluation markers separately from the detector.
extra_sample_positions = np.array(extra_samples, dtype=int)
missed_sample_positions = np.array(missed_samples, dtype=int)

# Draw the waveform.
plt.figure(figsize=(12, 4))
plt.plot(
    time_seconds,
    ecg,
    linewidth=1,
    label="Recorded ECG",
)

plt.scatter(
    beat_times,
    ecg[beat_samples],
    color="red",
    s=30,
    zorder=3,
    label="Reference beat annotations",
)

for time, sample, symbol in zip(
    beat_times, beat_samples, beat_symbols
):
    plt.annotate(
        symbol,
        (time, ecg[sample]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color="red",
    )

plt.scatter(
    detected_times,
    ecg[detected_samples],
    marker="x",
    color="green",
    s=70,
    linewidths=2,
    zorder=4,
    label="Retained detections",
)

if extra_sample_positions.size:
    plt.scatter(
        extra_sample_positions / sampling_rate,
        ecg[extra_sample_positions],
        marker="x",
        color="darkorange",
        s=70,
        linewidths=2,
        zorder=5,
        label="Extra detections (FP)",
    )

if missed_sample_positions.size:
    plt.scatter(
        missed_sample_positions / sampling_rate,
        ecg[missed_sample_positions],
        marker="o",
        facecolors="none",
        edgecolors="purple",
        s=130,
        linewidths=2,
        zorder=5,
        label="Missed reference beats (FN)",
    )

plt.axhline(
    threshold_mv,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="Detection threshold",
)
plt.legend(loc="upper right")

plt.title("MIT-BIH Record 100 — First 10 Seconds")
plt.xlabel("Time (seconds)")
plt.ylabel(f"ECG amplitude ({record.units[0]})")
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Compare reference RR intervals with intervals between retained detections.
# Every retained detection is included, including false positives.
detected_rr_seconds = np.diff(detected_samples) / sampling_rate
detected_interval_end_times = detected_times[1:]

print("\nDetected beat-to-beat timing:")
for end_time, interval in zip(
    detected_interval_end_times, detected_rr_seconds
):
    print(f"Ending at {end_time:.3f} s | detected interval: {interval:.3f} s")

interval_end_times = beat_times[1:]
interval_end_symbols = beat_symbols[1:]

plt.figure(figsize=(10, 4))

plt.plot(
    interval_end_times,
    rr_seconds,
    marker="o",
    linewidth=1,
    label="Reference RR interval",
)

plt.plot(
    detected_interval_end_times,
    detected_rr_seconds,
    marker="x",
    linestyle="--",
    color="darkorange",
    linewidth=1,
    label="Detected interval (includes extra detections)",
)

for time, rr, symbol in zip(
    interval_end_times, rr_seconds, interval_end_symbols
):
    plt.annotate(
        symbol,
        (time, rr),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
    )

plt.title("Record 100 — Reference and Detected Beat-to-Beat Intervals")
plt.xlabel("Time of the ending beat (seconds)")
plt.ylabel("Preceding RR interval (seconds)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
print("Opening the ECG and interval graphs...")
plt.show()
