from pathlib import Path
import wfdb

# Locate the folder containing this script.
project_folder = Path(__file__).resolve().parent

# Choose where to store the original dataset files.
data_folder = project_folder / "data" / "raw" / "mitdb"
data_folder.mkdir(parents=True, exist_ok=True)

print("Download destination:", data_folder)
print("Downloading record 100...")

wfdb.dl_files(
    db="mitdb",
    dl_dir=str(data_folder),
    files=["100.hea", "100.dat", "100.atr"],
)

# Check that WFDB can read the downloaded files.
record_path = str(data_folder / "100")

header = wfdb.rdheader(record_path)
annotations = wfdb.rdann(record_path, "atr")

print("\nLocal files read successfully.")
print("Sampling rate:", header.fs, "Hz")
print("Channels:", header.sig_name)
print("Samples per channel:", header.sig_len)
print("Full duration:", header.sig_len / header.fs, "seconds")
print("Annotation entries:", len(annotations.sample))