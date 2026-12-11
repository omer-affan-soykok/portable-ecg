"""Browse frozen detector/classifier outcomes; never rerun detection or prediction."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
import numpy as np
import wfdb


ERROR_STATUSES = ('wrong_class', 'missed_detection', 'unmatched_detection', 'matched_no_window')


def event_sample(event):
    value = event['detected_sample'] or event['reference_sample']
    return int(value)


def load_audit(project):
    root = project / 'results/model_development'
    identifier = json.loads((root / 'latest.json').read_text())['run']
    if Path(identifier).name != identifier:
        raise ValueError('Invalid model run identifier.')
    candidates = sorted((root / identifier / 'detected_pipeline').glob('*/manifest.json'))
    if not candidates:
        raise ValueError('Run evaluate_selected_pipeline.py first.')
    folder = candidates[-1].parent
    manifest = json.loads(candidates[-1].read_text())
    allowed = set(json.loads((project / 'study_config.json').read_text())['validation_records'])
    if not set(manifest['records']) <= allowed:
        raise ValueError('Audit contains records outside configured validation.')
    for name, digest in manifest['raw_sha256'].items():
        path = project / name
        if not path.resolve().is_relative_to((project / 'data/raw/mitdb').resolve()):
            raise ValueError('Unexpected raw data path.')
        if path.stem not in allowed:
            raise ValueError('Audit points outside validation data.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Raw recording changed: {name}')
    with (folder / 'events.csv').open() as handle:
        events = list(csv.DictReader(handle))
    if any(e['record_id'] not in allowed or e['record_id'] not in manifest['records'] for e in events):
        raise ValueError('Event record is not in this validation audit.')
    return folder, events


def read_event_segment(project, event, span=6):
    path = project / 'data/raw/mitdb' / event['record_id']
    header = wfdb.rdheader(str(path))
    sample = event_sample(event)
    if not 0 <= sample < header.sig_len:
        raise ValueError('Event sample outside recording.')
    width = min(header.sig_len, int(round(span * header.fs)))
    start = max(0, min(sample - width // 2, header.sig_len - width))
    record = wfdb.rdrecord(str(path), sampfrom=start, sampto=start + width, channel_names=['MLII'])
    return record.p_signal[:, 0], header.fs, start


class ErrorViewer:
    def __init__(self, project, folder, events):
        self.project, self.folder, self.events = project, folder, events
        self.index, self.filtered = 0, []
        self.figure, self.axis = plt.subplots(figsize=(13, 6))
        self.figure.subplots_adjust(left=.08, bottom=.28, top=.86)
        self.message = self.figure.text(.08, .04, '', fontsize=9)
        self.previous = Button(self.figure.add_axes([.08, .15, .13, .06]), 'Previous')
        self.next = Button(self.figure.add_axes([.23, .15, .13, .06]), 'Next')
        self.save_button = Button(self.figure.add_axes([.38, .15, .13, .06]), 'Save view')
        self.filters = RadioButtons(self.figure.add_axes([.63, .02, .34, .20]), ['all_errors', *ERROR_STATUSES])
        self.previous.on_clicked(lambda _: self.move(-1))
        self.next.on_clicked(lambda _: self.move(1))
        self.save_button.on_clicked(self.save)
        self.filters.on_clicked(self.filter)
        self.filter('all_errors')

    def filter(self, status):
        self.filtered = [e for e in self.events if e['status'] in ERROR_STATUSES
                         and (status == 'all_errors' or e['status'] == status)]
        self.filtered.sort(key=lambda e: (e['record_id'], event_sample(e)))
        self.index = 0
        self.draw()

    def move(self, step):
        if self.filtered:
            self.index = (self.index + step) % len(self.filtered)
        self.draw()

    def draw(self):
        self.axis.clear()
        if not self.filtered:
            self.axis.set_title('No events in this category')
            self.message.set_text('Choose another category.')
            self.figure.canvas.draw_idle()
            return
        event = self.filtered[self.index]
        signal, fs, start = read_event_segment(self.project, event)
        stop = start + len(signal)
        time = (np.arange(len(signal)) + start) / fs
        self.axis.plot(time, signal, lw=.8, color='steelblue')
        for other in self.events:
            if other['record_id'] != event['record_id']:
                continue
            for field, color, marker in [('reference_sample', 'red', 'o'), ('detected_sample', 'green', 'x')]:
                if other[field] and start <= int(other[field]) < stop:
                    sample = int(other[field])
                    self.axis.scatter(sample / fs, signal[sample - start], c=color, marker=marker, s=25)
                    label = (other['reference_symbol'] if field == 'reference_sample'
                             else other['predicted_class'] or 'no window')
                    self.axis.annotate(label, (sample / fs, signal[sample - start]),
                                       xytext=(0, 10 if field == 'reference_sample' else -17),
                                       textcoords='offset points', fontsize=8, color=color)
        self.axis.axvline(event_sample(event) / fs, c='darkorange', ls='--', label='Selected event')
        self.axis.set(xlabel='Absolute record time (seconds)', ylabel='MLII (mV)',
                      title=f"Record {event['record_id']} | {event['status']} | "
                            f"true: {event['true_class'] or 'unavailable'} → predicted: {event['predicted_class'] or 'unavailable'}")
        self.axis.grid(alpha=.25)
        self.axis.legend()
        self.message.set_text(f'{self.index + 1}/{len(self.filtered)} | Red circles: reference symbol; green crosses: predicted class.\n'
                              'Frozen offline validation outcomes; annotations shown for inspection only.')
        self.figure.canvas.draw_idle()

    def save(self, _=None):
        if self.filtered:
            event = self.filtered[self.index]
            path = self.folder / f"view_{event['record_id']}_{event_sample(event)}_{event['status']}.png"
            self.figure.savefig(path, dpi=160)
            print('Saved:', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Save the first error view and exit.')
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    folder, events = load_audit(project)
    counts = Counter((e['record_id'], e['status'], e['true_class'], e['predicted_class']) for e in events)
    with (folder / 'error_breakdown.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['record_id', 'status', 'true_class', 'predicted_class', 'count'])
        writer.writerows([*key, value] for key, value in sorted(counts.items()))
    print('Outcomes:', dict(Counter(e['status'] for e in events)))
    viewer = ErrorViewer(project, folder, events)
    if args.headless:
        viewer.save()
        plt.close(viewer.figure)
    else:
        plt.show()


if __name__ == '__main__':
    main()
