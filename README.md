# Portable ECG Monitoring and Offline Arrhythmia Classification

**Electrical & Electronics Engineering graduation project · EENL401 · İstanbul Nişantaşı University**

An educational team project exploring ECG signal acquisition, digital signal processing, machine learning, and embedded wireless telemetry. This repository preserves the November 2026 source snapshot and distinguishes implemented software from proposed hardware.

## Project at a glance

| Subsystem | Status in this snapshot |
| --- | --- |
| Offline ECG signal processing and beat detection | Implemented; evaluated against MIT-BIH annotations |
| Offline N/S/V heartbeat classification | Baselines and subject-group experiments implemented; generalization limitations documented |
| Laptop live monitor | Synthetic/recorded sources, UDP ingestion, recording and replay implemented |
| ESP32 firmware | Synthetic UDP sender scaffold; no ADC acquisition |
| ESP32/AD8232 hardware | Proposed circuit and wiring documentation; integration and calibration pending |

**Research boundary:** The offline classifier is not part of the live monitor. This prototype is for education and research, not clinical diagnosis or patient monitoring.

## Quick start

From the cloned repository, create and activate a Python virtual environment, then install dependencies:

```sh
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell (instead): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python project.py status
python project.py simulate
```

A dataset-free, headless synthetic demo is also available:

```sh
python live_monitor.py --source simulation --headless-seconds 5
```

The demo generates a synthetic recording and waveform image under `results/live_sessions/`. Synthetic outputs are not patient data or clinical measurements. For the offline study, obtain the MIT-BIH data using the preparation instructions below.

## Repository guide

| Area | Entry points and documentation |
| --- | --- |
| Signal processing | [Detection notes](DETECTION_NOTES.md), [Beat features](BEAT_FEATURES.md), `ecg_analysis.py` |
| Offline ML | [Classification](CLASSIFICATION.md), [Grouped experiments](GROUPED_EXPERIMENTS.md), [Model development](MODEL_DEVELOPMENT.md) |
| Evaluation | [Offline pipeline](OFFLINE_PIPELINE.md), [Sampling-rate study](SAMPLING_RATE_STUDY.md), [Classifier noise](CLASSIFIER_NOISE.md) |
| Live telemetry | [Live software](LIVE_SOFTWARE.md), [Device protocol](DEVICE_PROTOCOL.md), `live_monitor.py` |
| Embedded hardware | [Firmware scaffold](firmware/README.md), [Proposed circuit Rev A](hardware/CIRCUIT_REV_A.md) |
| Reproduction | [Project launcher](LAUNCHER.md), [Multi-record study](MULTI_RECORD_STUDY.md), `study_config.json` |

## Detailed workflow and study notes

## Start here

Open `project.py`, right-click → **Run Python → Run Python File in Terminal**.
Choose a workflow from the numbered menu. See [LAUNCHER.md](LAUNCHER.md) for
commands, setup checks and behavior.

## Run from VS Code

Use the project's `.venv` interpreter. Open a script, right-click inside the
editor, then **Run Python → Run Python File in Terminal**. Close every graph
window for scripts using `plt.show()` to finish.

The current main tools are:

| Task | Script | Explanation |
| --- | --- | --- |
| Play recorded ECG through the 250 Hz live display | `recorded_monitor.py` | [Live software](LIVE_SOFTWARE.md) |
| Send recorded ECG packets over UDP | `recorded_device.py` | [Live software](LIVE_SOFTWARE.md) |
| Check recorded ECG UDP and recording integrity | `check_recorded_transport.py` | [Live software](LIVE_SOFTWARE.md) |
| Start a synthetic 250 Hz live display | `live_monitor.py` | [Live software](LIVE_SOFTWARE.md) |
| Check the experimental causal beat tracker on native-rate data | `evaluate_streaming_beats.py` | [Live software](LIVE_SOFTWARE.md) |
| Replay the newest recorded live session | `replay_session.py` | [Live software](LIVE_SOFTWARE.md) |
| Verify a recording and summarize observed delivery gaps | `review_live_session.py` | [Live software](LIVE_SOFTWARE.md) |
| Send simulated device packets over UDP | `simulate_device.py` | [Live software](LIVE_SOFTWARE.md) |
| Browse a segment and switch detectors | `inspect_segment.py` | [Detection notes](DETECTION_NOTES.md) |
| Compare detectors across development subjects | `audit_study.py` | [Multi-record study](MULTI_RECORD_STUDY.md) |
| Export beat windows and descriptive features | `build_beat_dataset.py` | [Beat features](BEAT_FEATURES.md) |
| Rebuild the local multi-record feature table | `prepare_study.py` | [Multi-record study](MULTI_RECORD_STUDY.md) |
| View the latest training-selected model report | `view_model_report.py` | [Model development](MODEL_DEVELOPMENT.md) |
| Run nested subject model selection | `optimize_classifier.py` | [Model development](MODEL_DEVELOPMENT.md) |
| Run the first fixed RF/SVM baselines | `train_baselines.py` | [Classification](CLASSIFICATION.md) |
| Compare original and expanded training checkpoints | `compare_training_expansion.py` | [Training expansion](TRAINING_EXPANSION.md) |
| Subject-group CV and normalized-feature experiments | `run_grouped_experiments.py` | [Grouped experiments](GROUPED_EXPERIMENTS.md) |
| Inspect original classifier errors | `analyze_classification_errors.py` | [Grouped experiments](GROUPED_EXPERIMENTS.md) |
| Frozen classifier sensitivity to synthetic additions | `classifier_noise_study.py` | [Classifier noise](CLASSIFIER_NOISE.md) |
| Compare native 360 Hz and resampled 250 Hz offline processing | `sampling_rate_study.py` | [Sampling-rate study](SAMPLING_RATE_STUDY.md) |
| Browse saved detector/classifier errors | `inspect_pipeline_errors.py` | [Model development](MODEL_DEVELOPMENT.md) |
| Evaluate the selected model after beat detection | `evaluate_selected_pipeline.py` | [Model development](MODEL_DEVELOPMENT.md) |
| Connect waveform detection to frozen classification | `evaluate_pipeline.py` | [Offline pipeline](OFFLINE_PIPELINE.md) |

Earlier scripts remain as learning checkpoints. New study scripts save CSV,
JSON, model or PNG artifacts under `results/`; rerunning replaces their
same-named generated outputs. Model-development runs instead use separate
timestamped folders. Downloaded originals remain in `data/raw/mitdb/`.

## Current study boundaries

MIT-BIH recordings are sampled at 360 Hz. The planned hardware's nominal
250 Hz rate is separate. Do not treat the current processing as tested on
hardware data or simply change a sampling-rate variable to resample a signal.

The custom plan uses training/development records 100, 101, 103, 106, 200,
118, 209, 222, 232 and
validation records 105, 108. Reserved test records 208 and 223 remain unread.
Known shared-subject records 201 and 202 are grouped if later added. The plan
is documented in `study_config.json` and is not a standard published split.

Three-class N/S/V mapping, exclusions and class counts are explicit. Validation
contains only four S examples. First classifier performance transfers poorly
between subjects; normalized features did not solve that problem. No model is
presented as a successful clinical diagnostic system. The detector is offline,
and all classifier windows require future waveform samples.

The source feature table is reference-centered. Its preparation manifest says
no model was trained during preparation; classification is a later separate
stage. `evaluate_pipeline.py` instead uses detected centers and detected RR
intervals, while keeping annotations strictly for evaluation.

The original five-subject ML checkpoint is preserved under
`results/training_archives/`. `compare_training_expansion.py` compares the
expanded training models with that checkpoint on identical validation cases.

The live display now has a separate causal beat-candidate and experimental
rate tracker. It clears estimates across discontinuities and labels them
UNVALIDATED. This is not the offline classifier or a reliable clinical monitor;
its native-rate development checks show substantial errors on record 108.

## Environment and verification

Direct installed dependency versions are recorded in `requirements.txt`.
Generated manifests record experiment settings and relevant provenance hashes.

From a terminal in this project folder:

```sh
.venv/bin/python -m unittest discover -v
```

Some integration tests use the prepared local study outputs; run preparation
first when recreating the project. Missing development recordings can be
downloaded explicitly with:

```sh
.venv/bin/python prepare_study.py --download
```

## Planned hardware

Human-connected testing must be appropriately supervised and battery-powered
with wireless communication, without USB, charging, or mains-connected
instrument connections. This project is an educational prototype, not a
clinical diagnostic device.

Device packet rules and recovery are documented in [DEVICE_PROTOCOL.md](DEVICE_PROTOCOL.md).
An uncompiled synthetic ESP32 sender scaffold is in [firmware/README.md](firmware/README.md);
it reads no ADC inputs and is not acquisition firmware.
