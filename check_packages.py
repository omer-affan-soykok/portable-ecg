import sys
import numpy as np
import matplotlib
import wfdb

print("Python interpreter:", sys.executable)
print("NumPy version:", np.__version__)
print("Matplotlib version:", matplotlib.__version__)
print("WFDB version:", wfdb.__version__)

sample_values = np.array([0.10, 0.15, 0.90, 0.20, 0.10])

print("Example values:", sample_values)
print("Number of values:", sample_values.size)
print("Largest value:", sample_values.max())

print("All three packages loaded successfully.")