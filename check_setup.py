import sys

print("Portable ECG project: setup check")
print("Python version:", sys.version)
print("Python interpreter:", sys.executable)

sampling_rate = 250
sample_interval_ms = 1000 / sampling_rate

print("Target sampling rate:", sampling_rate, "Hz")
print("Time between samples:", sample_interval_ms, "ms")
