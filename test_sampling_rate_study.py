"""Check anti-aliasing, time alignment and event accounting across rates."""
import unittest
import numpy as np
from sampling_rate_study import resample_signal, common_clock, class_metrics
from ecg_analysis import evaluate_detections


class SamplingRateTests(unittest.TestCase):
    def test_duration_and_native_copy(self):
        signal = np.sin(2 * np.pi * 10 * np.arange(3600) / 360)
        native = resample_signal(signal, 360, 360)
        np.testing.assert_array_equal(native, signal)
        self.assertIsNot(native, signal)
        result = resample_signal(signal, 360, 250)
        self.assertEqual(len(result), 2500)
        np.testing.assert_allclose(result[50:-50], np.sin(2 * np.pi * 10 * np.arange(2500)[50:-50] / 250), atol=.003)

    def test_above_target_nyquist_is_attenuated(self):
        signal = np.sin(2 * np.pi * 160 * np.arange(3600) / 360)
        result = resample_signal(signal, 360, 250)
        self.assertLess(np.sqrt(np.mean(result[50:-50] ** 2)), .01)

    def test_exact_common_clock_and_50ms_boundary(self):
        refs, detected, clock = common_clock([360], [250], 360, 250)
        self.assertEqual(clock, 9000)
        np.testing.assert_array_equal(refs, detected)
        result = evaluate_detections(refs, detected + 450, clock)
        self.assertEqual(result['tp'], 1)
        result = evaluate_detections(refs, detected + 451, clock)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 1, 1))

    def test_invalid_inputs(self):
        for rate in [0, -1, 250.5, np.nan, True]:
            with self.assertRaises(ValueError):
                resample_signal([1., 2.], 360, rate)
        with self.assertRaises(ValueError):
            resample_signal([np.nan], 360, 250)

    def test_empty_class_scores_are_zero(self):
        scores = class_metrics({label: dict(tp=0, fp=0, fn=0, support=0) for label in ['N', 'S', 'V']})
        self.assertTrue(all(row['f1'] == 0 for row in scores))


if __name__ == '__main__':
    unittest.main()
