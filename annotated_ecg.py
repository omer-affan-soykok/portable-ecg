from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import wfdb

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

# Select normal and atrial premature beats for this example.
symbols = np.array(annotations.symbol)
beat_mask = np.isin(symbols, ["N", "A"])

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

plt.legend(loc="upper right")

plt.title("MIT-BIH Record 100 — First 10 Seconds")
plt.xlabel("Time (seconds)")
plt.ylabel(f"ECG amplitude ({record.units[0]})")
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Create a second figure showing reference RR intervals.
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

plt.title("Record 100 — Reference Beat-to-Beat Intervals")
plt.xlabel("Time of the ending beat (seconds)")
plt.ylabel("Preceding RR interval (seconds)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
print("Opening the ECG graph...")
plt.show()