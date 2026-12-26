import unittest
import numpy as np

from rgb.scoring import calibrate, overlap, score, window_count


class ScoringTests(unittest.TestCase):
    def test_shift_sign_and_boundaries(self):
        gt = np.arange(120)[:, None].astype(float)
        for shift in [-3, 3]:
            audio = np.roll(gt, shift, axis=0)
            self.assertEqual(calibrate(gt, audio, [98, 99])[0], shift)
            cf = gt.copy()
            cf[94:100] += 2
            result, trace = score(gt, cf, audio, [98, 99], shift)
            self.assertEqual([int(r[0]) for r in trace if r[-1]], list(range(94, 100)))
            self.assertEqual(result["mean_local_drop"], 2)
            self.assertEqual(result["valid_windows"], 117)
            self.assertEqual(result["max_outside_abs_drop"], 0)
            self.assertAlmostEqual(result["mean_global_drop"], 12/117)

    def test_early_control(self):
        x = np.zeros((120, 2))
        self.assertEqual(calibrate(x, x)[0], 0)
        self.assertEqual(score(x, x, x, [9, 10], 3)[0]["affected_windows"], 6)
        self.assertFalse(overlap(np.arange(15, 105), [9, 10]).any())

    def test_count(self):
        self.assertEqual(window_count(126, 80000, 499), 120)
        self.assertEqual(window_count(126, 80000, 491), 118)

    def test_missing_support(self):
        x = np.zeros((35, 2))
        with self.assertRaises(ValueError):
            calibrate(x, x, [19])
        with self.assertRaises(ValueError):
            score(x, x, x, [], 0)
