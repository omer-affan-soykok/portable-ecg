"""Check sample alignment and navigation in the frozen-event viewer."""
from pathlib import Path
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
import numpy as np
from inspect_pipeline_errors import ErrorViewer, event_sample, read_event_segment


class PipelineErrorViewerTests(unittest.TestCase):
    def test_missed_beat_uses_reference_position(self):
        self.assertEqual(event_sample({'detected_sample': '', 'reference_sample': '42'}), 42)
        self.assertEqual(event_sample({'detected_sample': '0', 'reference_sample': '42'}), 0)

    def test_segment_uses_absolute_sample_offset(self):
        header = type('Header', (), {'fs': 100, 'sig_len': 1000})()
        record = type('Record', (), {'p_signal': np.zeros((600, 1))})()
        with patch('inspect_pipeline_errors.wfdb.rdheader', return_value=header), patch(
                'inspect_pipeline_errors.wfdb.rdrecord', return_value=record) as reader:
            _, fs, start = read_event_segment(Path('/project'),
                dict(record_id='105', detected_sample='950', reference_sample=''))
        self.assertEqual((fs, start), (100, 400))
        self.assertEqual(reader.call_args.kwargs['sampto'], 1000)

    def test_empty_filter_and_wrapped_navigation(self):
        event = dict(record_id='105', detected_sample='100', reference_sample='',
                     reference_symbol='', true_class='', predicted_class='V', status='unmatched_detection')
        with patch('inspect_pipeline_errors.read_event_segment', return_value=(np.zeros(216), 360, 0)):
            viewer = ErrorViewer(Path('/project'), Path('/output'), [event])
            viewer.move(1)
            self.assertEqual(viewer.index, 0)
            viewer.filter('wrong_class')
            self.assertEqual(viewer.filtered, [])
            viewer.move(-1)
            plt.close(viewer.figure)


if __name__ == '__main__':
    unittest.main()
