"""Frozen offline model at native 360 Hz and anti-aliased 250 Hz; no fitting."""
from datetime import datetime, timezone
import hashlib
import json
from math import gcd, lcm
from pathlib import Path
import uuid

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly
import scipy
import wfdb

from advanced_features import FEATURE_NAMES
from beat_features import extract_beat_windows, rr_context
from classification_data import CLASSES, load_development_table, map_symbol
from ecg_analysis import load_segment, detect_qrs_energy, evaluate_detections
from evaluate_pipeline import joint_counts
from evaluate_selected_pipeline import detected_features, verify_selection
from train_baselines import write_csv


def resample_signal(signal, source_rate, target_rate):
    signal = np.asarray(signal, float)
    if signal.ndim != 1 or not len(signal) or not np.all(np.isfinite(signal)):
        raise ValueError('Signal must be finite, nonempty and one dimensional.')
    if any(isinstance(rate, bool) or not np.isfinite(rate) or rate <= 0 or int(rate) != rate
           for rate in [source_rate, target_rate]):
        raise ValueError('Rates must be positive integer Hz.')
    source_rate, target_rate = int(source_rate), int(target_rate)
    if source_rate == target_rate:
        return signal.copy()
    divisor = gcd(source_rate, target_rate)
    return resample_poly(signal, target_rate // divisor, source_rate // divisor,
                         window=('kaiser', 5.0), padtype='line')


def common_clock(reference, detected, source_rate, target_rate):
    """Exact integer timebase avoids rounding reference positions for scoring."""
    clock = lcm(int(source_rate), int(target_rate))
    return (np.asarray(reference, dtype=np.int64) * (clock // int(source_rate)),
            np.asarray(detected, dtype=np.int64) * (clock // int(target_rate)), clock)


def class_metrics(counts):
    result = []
    for label in CLASSES:
        c = counts[label]
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        result.append(dict(class_label=label, **c,
                           precision=tp / (tp + fp) if tp + fp else 0.,
                           recall=tp / (tp + fn) if tp + fn else 0.,
                           f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.))
    return result


def main():
    project = Path(__file__).resolve().parent
    rows, _ = load_development_table(project)
    root = project / 'results/model_development'
    identifier = json.loads((root / 'latest.json').read_text())['run']
    if Path(identifier).name != identifier:
        raise ValueError('Invalid model run identifier.')
    run = root / identifier
    verify_selection(project, run)
    model_file = run / 'selected_model.joblib'
    original_model_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    bundle = joblib.load(model_file)
    if bundle['feature_names'] != FEATURE_NAMES or bundle['recipe_version'] != 1:
        raise ValueError('Incompatible feature recipe.')
    records = sorted({row['record_id'] for row in rows if row['partition'] == 'validation'})
    output = run / 'sampling_rate' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
    output.mkdir(parents=True)
    record_metrics, detection_rows, predictions = [], [], []
    pooled = {(rate, mode): {c: dict(tp=0, fp=0, fn=0, support=0) for c in CLASSES}
              for rate in [360, 250] for mode in ['reference_centered', 'detected_pipeline']}
    raw_hashes = {}
    for record in records:
        path = project / 'data/raw/mitdb' / record
        for suffix in ['hea', 'dat', 'atr']:
            file = path.with_suffix('.' + suffix)
            raw_hashes[str(file.relative_to(project))] = hashlib.sha256(file.read_bytes()).hexdigest()
        header = wfdb.rdheader(str(path))
        if header.fs != 360:
            raise ValueError('This paired study expects native 360 Hz MIT-BIH data.')
        segment = load_segment(path, 0, header.sig_len / header.fs)
        references = segment['beat_samples']
        symbols = segment['beat_symbols']
        for rate in [360, 250]:
            signal = resample_signal(segment['ecg'], header.fs, rate)
            detected = detect_qrs_energy(signal, rate)['detected_samples']
            reference_ticks, detected_ticks, clock = common_clock(references, detected, header.fs, rate)
            evaluation = evaluate_detections(reference_ticks, detected_ticks, clock)
            truths = dict(zip(reference_ticks.tolist(), [map_symbol(s) for s in symbols]))
            detection_rows.append(dict(record_id=record, rate_hz=rate, **{key: evaluation[key] for key in
                                  ['tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'mae_ms']}))
            for mode in ['reference_centered', 'detected_pipeline']:
                centers = (np.rint(references * rate / header.fs).astype(int)
                           if mode == 'reference_centered' else detected)
                if np.any(np.diff(centers) <= 0) or np.any(centers >= len(signal)):
                    raise ValueError('Resampling collapsed beat centers or moved them beyond signal.')
                windows = extract_beat_windows(signal, centers, rate)
                kept = windows['kept_positions']
                # Oracle RR stays on exact original times. Pipeline RR uses detections.
                previous, following = (rr_context(references, header.fs) if mode == 'reference_centered'
                                       else rr_context(detected, rate))
                x = detected_features(windows, rate, previous, following)
                labels = bundle['pipeline'].predict(x) if len(kept) else []
                ticks = reference_ticks if mode == 'reference_centered' else detected_ticks
                predicted = dict.fromkeys(ticks.tolist(), None)
                predicted.update(zip(ticks[kept].tolist(), labels))
                pairs = (np.column_stack([reference_ticks, reference_ticks]) if mode == 'reference_centered'
                         else evaluation['matched_pairs'])
                counts = joint_counts(truths, predicted, pairs)
                for metric in class_metrics(counts):
                    record_metrics.append(dict(record_id=record, rate_hz=rate, mode=mode, **metric))
                for label in CLASSES:
                    for key, value in counts[label].items():
                        pooled[(rate, mode)][label][key] += value
                matches = {int(d): int(r) for r, d in pairs}
                for tick, label in predicted.items():
                    ref = matches.get(tick)
                    predictions.append(dict(record_id=record, rate_hz=rate, mode=mode,
                                            clock_hz=clock, center_tick=tick, reference_tick=ref,
                                            true_class=truths.get(ref), predicted_class=label))
            print(f'{record} {rate} Hz: detection F1={evaluation["f1"]:.3f}', flush=True)
    summary, pooled_rows = [], []
    for (rate, mode), counts in pooled.items():
        metrics = class_metrics(counts)
        pooled_rows.extend(dict(rate_hz=rate, mode=mode, **m) for m in metrics)
        summary.append(dict(rate_hz=rate, mode=mode, macro_f1=float(np.mean([m['f1'] for m in metrics]))))
    for name, values in [('summary.csv', summary), ('class_metrics.csv', pooled_rows),
                         ('record_class_metrics.csv', record_metrics), ('detection_metrics.csv', detection_rows),
                         ('predictions.csv', predictions)]:
        write_csv(output / name, values)
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == original_model_hash
    manifest = dict(model_run=identifier, model_sha256=original_model_hash, raw_sha256=raw_hashes,
                    records=records, refitting_performed=False, reserved_test_evaluated=False,
                    resampling='scipy.signal.resample_poly, rational 25/36, Kaiser beta=5, line padding',
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__),
                    source_sha256={name: hashlib.sha256((project/name).read_bytes()).hexdigest() for name in
                    ['sampling_rate_study.py', 'advanced_features.py', 'evaluate_selected_pipeline.py',
                     'ecg_analysis.py', 'beat_features.py', 'evaluate_pipeline.py']},
                    scoring='Common integer timebase; chronological one-to-one 50 ms; N/S/V joint counts',
                    reference_centered_policy='Round centers only for windows; exact original RR; incomplete windows count as FN',
                    limitations=['Observed validation; four S beats', 'Offline future context',
                                 'Software rate conversion only; no ADC, electrode, acquisition filter, clock drift or packet simulation',
                                 'No claim of hardware performance or successful classification'])
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    figure, axis = plt.subplots(figsize=(8, 4))
    for offset, mode in [(-.18, 'reference_centered'), (.18, 'detected_pipeline')]:
        selected = [r for r in summary if r['mode'] == mode]
        axis.bar(np.arange(2) + offset, [r['macro_f1'] for r in selected], width=.36, label=mode)
    axis.set(xticks=[0, 1], xticklabels=['Native 360 Hz', 'Resampled 250 Hz'], ylim=(0, 1), ylabel='N/S/V macro F1',
             title='Frozen offline classifier: sampling-rate sensitivity')
    axis.legend(); figure.tight_layout(); figure.savefig(output/'rate_comparison.png', dpi=160)
    print(json.dumps(summary, indent=2)); print('Saved:', output)
    plt.show()


if __name__ == '__main__':
    main()
