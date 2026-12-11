# Multi-record study preparation

`study_config.json` defines a custom educational subset:

| Partition | Records | Use |
| --- | --- | --- |
| Train/development | 100, 101, 103, 106, 200, 118, 209, 222, 232 | Feature development and fitting |
| Validation | 105, 108 | Eventual model/parameter comparison; still development data |
| Reserved test | 208, 223 | Leave untouched until the study procedure is finalized |

This is not a published benchmark split. The subset and partition membership
were selected before inspecting the newly downloaded recordings. Record 100
is already development data and cannot be moved to the reserved partition.
The two reserved records alone will not establish broad clinical performance.

The training partition was expanded from five to nine subjects while keeping
validation and reserved records unchanged. The original feature tables/models/
reports are under `results/training_archives/`. `compare_training_expansion.py`
checks that validation features/cases and model settings are identical before
reporting the effect of adding training data.

## Running

The first run needs the additional development files:

```sh
.venv/bin/python prepare_study.py --download
```

After files are available, open `prepare_study.py` in VS Code and use the usual
**Run Python File in Terminal** menu. That default run is local-only. Missing
files produce an instruction rather than silently accessing the network.
Neither mode downloads or reads reserved-test signals or annotations.

The downloader retrieves only `.hea`, `.dat`, and `.atr` development files
from version-pinned PhysioNet URLs and keeps existing files. Downloads use
finite timeouts, up to two concurrent record downloads, and a temporary `.part`
file before committing each complete response. Network interruptions retry
up to twice; interrupted transfers resume
when the server supports byte ranges. Source files stay under
`data/raw/mitdb/`.

## Subject groups

PhysioNet documents 48 recordings from 47 subjects, with **201 and 202 from
the same subject**:
[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).
The preparation code groups that pair and treats the other MIT-BIH records as
distinct subject groups. Group names are project identifiers, not personal
identities. The configuration includes the documented pair even though it is
not selected in this subset, and validation rejects a plan placing that pair
across partitions. It also rejects duplicate records and moving record 100
outside the training/development partition.

## Generated outputs

`results/multi_record_study/` contains:

- `features.csv`: combined reference-centered features, raw reference symbols,
  record IDs, subject groups and planned partitions.
- `<record>_windows.npz`: original physical waveform windows per record.
- `records.csv`: recording metadata and retained/dropped window counts.
- `symbol_counts.csv`: counts by recording and raw annotation symbol.
- `dropped_windows.csv`: incomplete boundary windows.
- `partition_plan.csv`: the complete plan, including unprocessed reserved IDs.
- `manifest.json`: exact configuration, raw-file and source-code SHA-256 hashes,
  installed software versions, feature names and provenance.

CSV `window_index` is local to its recording's NPZ array. Refer to both
`record_id` and `window_index` when joining rows with waveforms. Only files
listed by the current manifest/configuration belong to the current export;
changing the configuration does not delete old generated files.

The pipeline uses the existing 200 ms before/400 ms after windows and the same
descriptive features as `build_beat_dataset.py`. No interpolation, padding,
normalization, balancing, feature selection, class mapping or model fitting is
performed. All appropriate reference beat symbols remain present, including
symbols that may eventually be excluded from an explicit N/S/V study.

Reference centering evaluates features under known beat locations; it does not
measure the performance of a deployed detector-plus-classifier pipeline.
The new records also need detector evaluation before making claims about
end-to-end performance.

The reserved-test label distribution is deliberately absent from reports.
Use training data to design preprocessing; use validation data to compare
choices. Keep the reserved test separate. Future imputation/scaling/selection
must be fitted inside the training partition, and subject grouping must be
preserved during any cross-validation. Metadata and labels are not predictive
feature columns. `next_rr_seconds` uses future data and remains offline-only.

## Cross-record detector audit

After preparation finishes, run `audit_study.py` through the usual VS Code
menu. It uses the fixed positive-peak and energy settings on every training
and validation record. It does not load the reserved records.

Outputs under `results/multi_record_study/detection/` include per-record and
pooled detection metrics, recall by raw reference symbol, unmatched event
locations, and `record_comparison.png`. Pooled precision and recall are
calculated from summed event counts, not averaged record percentages. Both
training and validation audits are development results. Detector mistakes do
not silently remove rows from the separate reference-centered feature table.

Run the plan checks with:

```sh
.venv/bin/python -m unittest -v test_study_plan
```

The separate classification stage is now implemented in `train_baselines.py`;
see [CLASSIFICATION.md](CLASSIFICATION.md). The preparation manifest remains a
snapshot of unclassified source data, with raw symbols preserved.
