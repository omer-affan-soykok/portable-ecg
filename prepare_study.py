"""Prepare a multi-record reference-centered development dataset.

Default: local files only. Pass --download to fetch missing development files.
Reserved test records are validated in the plan but never loaded here.
"""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import wfdb

from beat_features import extract_beat_windows, waveform_features, rr_context
from ecg_analysis import load_segment


def subject_groups(config):
    """Use distinct record groups except explicitly documented shared subjects."""
    groups = {}
    for records in config["shared_subject_record_groups"]:
        name = "mitdb_subject_" + "_".join(sorted(records))
        for record in records:
            if record in groups:
                raise ValueError("Overlapping shared-subject groups in study configuration.")
            groups[record] = name
    return groups


def validate_plan(config):
    if config.get("database") != "mitdb" or config.get("version") != "1.0.0":
        raise ValueError("This preparation pipeline supports MIT-BIH version 1.0.0 only.")
    groups = subject_groups(config)
    if groups.get("201") is None or groups.get("201") != groups.get("202"):
        raise ValueError("Documented records 201 and 202 must share a subject group.")
    assignments, group_partitions = {}, {}
    for partition in ["train", "validation", "reserved_test"]:
        records = config[f"{partition}_records"]
        if not records:
            raise ValueError(f"Empty partition: {partition}")
        for record in records:
            if not isinstance(record, str) or len(record) != 3 or not record.isdecimal():
                raise ValueError("Record IDs must be three-digit strings.")
            if record in assignments:
                raise ValueError(f"Record {record} occurs more than once.")
            group = groups.get(record, f"mitdb_subject_{record}")
            if group in group_partitions and group_partitions[group] != partition:
                raise ValueError(f"Subject group {group} crosses study partitions.")
            assignments[record] = (partition, group)
            group_partitions[group] = partition
    if assignments.get("100", (None,))[0] != "train":
        raise ValueError("Already-inspected record 100 must remain training/development data.")
    return assignments


def ensure_record(folder, record, download):
    for attempt in range(3):
        try:
            return _ensure_record_once(folder, record, download)
        except requests.RequestException:
            if not download or attempt == 2:
                raise
            print(f"Retrying record {record} after network interruption ({attempt + 1}/2)...", flush=True)


def _ensure_record_once(folder, record, download):
    files = [f"{record}.{extension}" for extension in ["hea", "dat", "atr"]]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing and not download:
        raise FileNotFoundError(
            f"Missing files for {record}. Run .venv/bin/python prepare_study.py --download first."
        )
    if missing:
        print(f"Downloading missing development files for {record}...", flush=True)
        for name in missing:
            url = f"https://physionet.org/files/mitdb/1.0.0/{name}"
            # A pinned version and finite timeouts avoid unbounded network waits.
            # Commit only complete responses; an interrupted .part is never an input.
            temporary = folder / f"{name}.part"
            existing = temporary.stat().st_size if temporary.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing else {}
            with requests.get(url, headers=headers, stream=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                resumed = response.status_code == 206 and existing > 0
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {existing}-"):
                    raise ValueError(f"Unexpected download range for {name}")
                size = 0
                with temporary.open("ab" if resumed else "wb") as handle:
                    for chunk in response.iter_content(chunk_size=65536):
                        handle.write(chunk)
                        size += len(chunk)
                expected = response.headers.get("Content-Length")
                if size == 0 or (expected is not None and size != int(expected)):
                    raise ValueError(f"Incomplete download: {name}")
            temporary.replace(folder / name)
            print(f"  Saved {name}: {(folder / name).stat().st_size:,} bytes", flush=True)
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in files
    }


def prepare(project, download=False):
    config_path = project / "study_config.json"
    config = json.loads(config_path.read_text())
    assignments = validate_plan(config)
    raw = project / "data/raw/mitdb"
    raw.mkdir(parents=True, exist_ok=True)
    # Preflight local inputs before replacing any generated study outputs.
    checksums = {}
    development = [record for record, (partition, _) in assignments.items()
                   if partition != "reserved_test"]
    # Independent records may download concurrently; limit load on PhysioNet.
    with ThreadPoolExecutor(max_workers=2 if download else 1) as pool:
        futures = {record: pool.submit(ensure_record, raw, record, download)
                   for record in development}
        for record, future in futures.items():
            checksums[record] = future.result()
    for record in development:
        header = wfdb.rdheader(str(raw / record))
        if config["channel"] != "MLII" or "MLII" not in header.sig_name:
            raise ValueError(f"Record {record} does not support this pipeline's MLII channel.")
    output = project / "results/multi_record_study"
    output.mkdir(parents=True, exist_ok=True)
    manifest_rows, count_rows, dropped_rows, feature_rows = [], [], [], []
    feature_names = None
    for record in development:
        partition, group = assignments[record]
        path = raw / record
        header = wfdb.rdheader(str(path))
        segment = load_segment(path, 0, header.sig_len / header.fs)
        fs = segment["sampling_rate"]
        samples, symbols = segment["beat_samples"], segment["beat_symbols"]
        windows = extract_beat_windows(
            segment["ecg"], samples, fs,
            config["window_before_seconds"], config["window_after_seconds"],
        )
        kept = windows["kept_positions"]
        features = waveform_features(windows["windows_mv"], fs, windows["before_samples"])
        feature_names = list(features)
        previous, following = rr_context(samples, fs)
        for window_index, position in enumerate(kept):
            feature_rows.append({
                "record_id": record, "subject_group": group, "partition": partition,
                "window_index": window_index, "reference_sample": int(samples[position]),
                "reference_seconds": samples[position] / fs,
                "reference_symbol": symbols[position],
                "previous_rr_seconds": previous[position] if np.isfinite(previous[position]) else "",
                "next_rr_seconds": following[position] if np.isfinite(following[position]) else "",
                **{name: features[name][window_index] for name in feature_names},
            })
        for position in windows["dropped_positions"]:
            dropped_rows.append({
                "record_id": record, "partition": partition,
                "reference_sample": int(samples[position]), "reference_symbol": symbols[position],
                "reason": "insufficient_before" if samples[position] < windows["before_samples"]
                else "insufficient_after",
            })
        for symbol in np.unique(symbols):
            count_rows.append({
                "record_id": record, "subject_group": group, "partition": partition,
                "reference_symbol": symbol,
                "all_reference_beats": int(np.count_nonzero(symbols == symbol)),
                "complete_windows": int(np.count_nonzero(symbols[kept] == symbol)),
            })
        np.savez_compressed(
            output / f"{record}_windows.npz", windows_mv=windows["windows_mv"],
            relative_time_seconds=windows["relative_time_seconds"],
            reference_samples=samples[kept], reference_symbols=symbols[kept],
            sampling_rate_hz=np.array(fs), center_index=np.array(windows["before_samples"]),
        )
        manifest_rows.append({
            "record_id": record, "subject_group": group, "partition": partition,
            "sampling_rate_hz": fs, "duration_seconds": header.sig_len / fs,
            "reference_beats": samples.size, "complete_windows": kept.size,
            "dropped_windows": windows["dropped_positions"].size,
            "excluded_nonbeat_symbols": " ".join(segment["excluded_symbols"]),
        })
        print(f"{partition:10s} {record}: {samples.size} beats, {kept.size} complete windows", flush=True)

    for filename, rows, fields in [
        ("features.csv", feature_rows, list(feature_rows[0])),
        ("records.csv", manifest_rows, list(manifest_rows[0])),
        ("symbol_counts.csv", count_rows, list(count_rows[0])),
        ("dropped_windows.csv", dropped_rows,
         ["record_id", "partition", "reference_sample", "reference_symbol", "reason"]),
    ]:
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    # Save the reserved plan without accessing any reserved signal or labels.
    plan = [{"record_id": record, "partition": partition, "subject_group": group}
            for record, (partition, group) in assignments.items()]
    with (output / "partition_plan.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(plan[0]))
        writer.writeheader()
        writer.writerows(plan)
    manifest = {
        "config": config, "raw_file_sha256": checksums,
        "configuration_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "software_versions": {"python": platform.python_version(),
                              "numpy": np.__version__, "wfdb": wfdb.__version__},
        "source_sha256": {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                          for name in ["prepare_study.py", "beat_features.py", "ecg_analysis.py"]},
        "feature_columns": feature_names + ["previous_rr_seconds", "next_rr_seconds"],
        "metadata_columns": ["record_id", "subject_group", "partition", "window_index",
                             "reference_sample", "reference_seconds", "reference_symbol"],
        "centering": "reference annotations only; detector performance is a separate experiment",
        "reserved_test_processed": False,
        "label_mapping": None, "model_trained": False,
        "split_status": "Custom subject-disjoint plan; validation data are development data",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved {len(feature_rows)} complete beat windows from {len(development)} records to {output}")
    for partition in ["train", "validation"]:
        counts = {}
        for row in count_rows:
            if row["partition"] == partition:
                symbol = str(row["reference_symbol"])
                counts[symbol] = counts.get(symbol, 0) + row["complete_windows"]
        print(f"{partition} complete-window symbols:", counts)
    print("Reserved test records were not downloaded, read or evaluated.")
    print("No model trained, no N/S/V mapping applied. Rerunning replaces generated outputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing development files from PhysioNet.")
    args = parser.parse_args()
    prepare(Path(__file__).resolve().parent, args.download)


if __name__ == "__main__":
    main()
