"""Evaluate the frozen training-selected model using detected centers and RR."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import joblib
import numpy as np
import wfdb

from advanced_features import FEATURE_NAMES, SHAPE_POINTS, rich_features, rhythm_context
from beat_features import extract_beat_windows, rr_context
from classification_data import CLASSES, load_development_table, map_symbol
from ecg_analysis import load_segment, detect_qrs_energy, evaluate_detections
from evaluate_pipeline import joint_counts
from train_baselines import write_csv


def verify_selection(project, run):
    selection = json.loads((run / 'selection.json').read_text())
    paths = {**selection['source_sha256'],
             'results/multi_record_study/features.csv': selection['feature_table_sha256']}
    for record, digest in selection['window_files_sha256'].items():
        paths[f'results/multi_record_study/{record}_windows.npz'] = digest
    for name, digest in paths.items():
        if hashlib.sha256((project / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Selected model inputs/source changed: {name}. Rebuild model development first.')
    return selection


def detected_features(windows, fs, previous, following):
    """Preserve all-detection rhythm history when edge windows are unavailable."""
    kept = windows['kept_positions']
    if not len(kept):
        return np.empty((0, len(FEATURE_NAMES)))
    features = rich_features(windows['windows_mv'], fs, windows['before_samples'],
                             previous[kept], following[kept])
    features[:, SHAPE_POINTS:SHAPE_POINTS + 7] = rhythm_context(previous, following)[kept]
    return features


def main():
    project = Path(__file__).resolve().parent
    rows, _ = load_development_table(project)
    root = project / 'results/model_development'
    identifier = json.loads((root / 'latest.json').read_text())['run']
    if Path(identifier).name != identifier:
        raise ValueError('Invalid model run identifier.')
    run = root / identifier
    selection = verify_selection(project, run)
    model_path = run / 'selected_model.joblib'
    bundle = joblib.load(model_path)
    if bundle['feature_names'] != FEATURE_NAMES or bundle['recipe_version'] != 1:
        raise ValueError('Incompatible feature recipe.')
    records = sorted({r['record_id'] for r in rows if r['partition'] == 'validation'})
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    output = run / 'detected_pipeline' / stamp
    output.mkdir(parents=True)
    pooled = {label: dict(tp=0, fp=0, fn=0, support=0) for label in CLASSES}
    events, detection_rows, per_record = [], [], []
    raw_hashes = {}
    for record in records:
        path = project / 'data/raw/mitdb' / record
        for suffix in ['hea', 'dat', 'atr']:
            file = path.with_suffix('.' + suffix)
            raw_hashes[str(file.relative_to(project))] = hashlib.sha256(file.read_bytes()).hexdigest()
        header = wfdb.rdheader(str(path))
        segment = load_segment(path, 0, header.sig_len / header.fs)
        signal, fs = segment['ecg'], segment['sampling_rate']
        detected = detect_qrs_energy(signal, fs)['detected_samples']
        windows = extract_beat_windows(signal, detected, fs)
        kept = windows['kept_positions']
        # Build temporal context over ALL detections, even incomplete edge windows.
        previous, following = rr_context(detected, fs)
        features = detected_features(windows, fs, previous, following)
        labels = bundle['pipeline'].predict(features) if len(kept) else []
        predictions = dict.fromkeys(detected.tolist(), None)
        predictions.update(zip(detected[kept].tolist(), labels))
        # Reference data enters evaluation only after predictions are fixed.
        symbols = dict(zip(segment['beat_samples'].tolist(), segment['beat_symbols'].tolist()))
        truths = {sample: map_symbol(symbol) for sample, symbol in symbols.items()}
        evaluation = evaluate_detections(segment['beat_samples'], detected, fs)
        pairs = evaluation['matched_pairs']
        counts = joint_counts(truths, predictions, pairs)
        detection_rows.append({'record_id': record, **{k: evaluation[k] for k in
                              ['tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'mae_ms']},
                              'unavailable_windows': len(detected) - len(kept)})
        for label in CLASSES:
            per_record.append({'record_id': record, 'class': label, **counts[label]})
            for key, value in counts[label].items():
                pooled[label][key] += value
        matched = {int(d): int(r) for r, d in pairs}
        matched_refs = set(matched.values())
        for sample, prediction in predictions.items():
            reference = matched.get(sample)
            truth = truths.get(reference)
            status = ('unmatched_detection' if reference is None else
                      'excluded_reference_class' if truth is None else
                      'matched_no_window' if prediction is None else
                      'correct_class' if truth == prediction else 'wrong_class')
            events.append(dict(record_id=record, reference_sample=reference, detected_sample=sample,
                               reference_symbol=symbols.get(reference, ''), true_class=truth,
                               predicted_class=prediction, status=status))
        for sample, truth in truths.items():
            if sample not in matched_refs:
                events.append(dict(record_id=record, reference_sample=sample, detected_sample=None,
                                   reference_symbol=symbols[sample], true_class=truth,
                                   predicted_class=None, status='missed_detection'))
        print(f'{record}: detection TP={evaluation["tp"]}, FP={evaluation["fp"]}, FN={evaluation["fn"]}', flush=True)
    metrics = []
    for label, c in pooled.items():
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        metrics.append({'class': label, **c, 'precision': tp / (tp + fp) if tp + fp else 0.,
                        'recall': tp / (tp + fn) if tp + fn else 0.,
                        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.})
    for filename, data in [('joint_class_metrics.csv', metrics), ('events.csv', events),
                           ('record_class_counts.csv', per_record), ('detection_metrics.csv', detection_rows)]:
        write_csv(output / filename, data)
    manifest = dict(model_run=identifier, selected_candidate=selection['selected_candidate'], records=records,
                    reserved_test_evaluated=False, refitting_performed=False,
                    joint_macro_f1=float(np.mean([m['f1'] for m in metrics])),
                    model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), raw_sha256=raw_hashes,
                    evaluation_sources_sha256={name: hashlib.sha256((project/name).read_bytes()).hexdigest()
                    for name in ['evaluate_selected_pipeline.py', 'ecg_analysis.py', 'beat_features.py', 'evaluate_pipeline.py']},
                    matching='Chronological one-to-one, 50 ms; all supported reference beat symbols',
                    exclusions='Matched F, /, f, Q excluded from classification scoring only',
                    accounting='Wrong class: reference FN and prediction FP; missed/no-window N/S/V: FN; classified unmatched detection: FP',
                    scope='Offline detected centers and detection-derived RR; future waveform and next RR; observed validation only')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Joint class metrics:', json.dumps(metrics, indent=2))
    print('Joint macro F1:', manifest['joint_macro_f1'])
    print('Saved:', output)


if __name__ == '__main__':
    main()
