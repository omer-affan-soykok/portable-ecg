import numpy as np
import matplotlib.pyplot as plt
import wfdb

# Read the recording's metadata.
print("Reading recording information from PhysioNet...")

header = wfdb.rdheader("100", pn_dir="mitdb")

sampling_rate = header.fs
duration_seconds = 10
number_of_samples = int(sampling_rate * duration_seconds)

print("Available channels:", header.sig_name)
print("Sampling rate:", sampling_rate, "Hz")

# Read the first 10 seconds of the MLII channel.
print("Loading ECG samples...")

record = wfdb.rdrecord(
    "100",
    pn_dir="mitdb",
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

# Draw the waveform.
plt.figure(figsize=(12, 4))
plt.plot(time_seconds, ecg, linewidth=1)

plt.title("MIT-BIH Record 100 — First 10 Seconds")
plt.xlabel("Time (seconds)")
plt.ylabel(f"ECG amplitude ({record.units[0]})")
plt.grid(True, alpha=0.3)
plt.tight_layout()

print("Opening the ECG graph...")
plt.show()