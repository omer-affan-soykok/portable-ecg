"""Explicit three-class study mapping and guarded development-table loading."""

import csv
import hashlib
import json

import numpy as np

from prepare_study import validate_plan


CLASSES = ["N", "S", "V"]
# Mapping source: Table 1, https://doi.org/10.3389/fphys.2022.850951
SYMBOL_TO_CLASS = {
    **dict.fromkeys(["N", "L", "R", "e", "j"], "N"),
    **dict.fromkeys(["A", "a", "J", "S"], "S"),
    **dict.fromkeys(["V", "E"], "V"),
}
EXCLUDED_SYMBOLS = {"F", "/", "f", "Q"}
WAVEFORM_FEATURES = [
    "window_min_mv", "window_max_mv", "window_peak_to_peak_mv",
    "window_mean_mv", "window_std_mv", "window_rms_mv",
    "window_abs_area_mv_seconds", "window_max_abs_slope_mv_per_second",
    "central_dominant_amplitude_mv", "central_dominant_offset_ms", "central_rms_mv",
]
FEATURE_SETS = {
    "waveform": WAVEFORM_FEATURES,
    "waveform_previous_rr": WAVEFORM_FEATURES + ["previous_rr_seconds"],
    "waveform_both_rr_offline": WAVEFORM_FEATURES + ["previous_rr_seconds", "next_rr_seconds"],
}


def map_symbol(symbol):
    if symbol in SYMBOL_TO_CLASS:
        return SYMBOL_TO_CLASS[symbol]
    if symbol in EXCLUDED_SYMBOLS:
        return None
    raise ValueError(f"Unmapped reference symbol {symbol!r}; review mapping explicitly.")


def load_development_table(project):
    folder = project / "results/multi_record_study"
    config_path = project / "study_config.json"
    config = json.loads(config_path.read_text())
    assignments = validate_plan(config)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["configuration_sha256"] != hashlib.sha256(config_path.read_bytes()).hexdigest():
        raise ValueError("Study configuration changed; rerun prepare_study.py before training.")
    if manifest.get("reserved_test_processed") is not False:
        raise ValueError("Expected a development-only feature export.")
    rows, excluded = [], []
    with (folder / "features.csv").open() as handle:
        for row in csv.DictReader(handle):
            expected = assignments.get(row["record_id"])
            if (expected is None or expected[0] == "reserved_test"
                    or expected != (row["partition"], row["subject_group"])):
                raise ValueError("Feature-table partition/group assignment violates the study plan.")
            label = map_symbol(row["reference_symbol"])
            if label is None:
                excluded.append(row)
            else:
                row["target_class"] = label
                rows.append(row)
    if not rows:
        raise ValueError("No eligible N/S/V rows.")
    return rows, excluded


def feature_matrix(rows, names):
    allowed = set(WAVEFORM_FEATURES + ["previous_rr_seconds", "next_rr_seconds"])
    if not names or not set(names) <= allowed:
        raise ValueError("Only explicitly allowed numeric features may enter the model.")
    values = np.array([[float(row[name]) if row[name] != "" else np.nan
                        for name in names] for row in rows], dtype=float)
    if np.any(np.isinf(values)):
        raise ValueError("Infinite feature value found.")
    return values
