import unittest
import numpy as np

from diagnostics.occlusion_error_attribution import MODES, decompose, _first_hit


class RankTests(unittest.TestCase):
    def test_overflow(self):
        for dtype, low in [(np.uint8, 0), (np.int8, -128)]:
            clean = dict.fromkeys(MODES, np.array([[1, low]], dtype=dtype))
            masked = dict.fromkeys(MODES, np.array([[low, 1]], dtype=dtype))
            report = decompose(clean, masked, [1], [1], [1, 2], [2, 2])
            self.assertEqual(report["new_equal_rank1_misses"], 1)

    def test_stable_rank_with_filtered_rows(self):
        rng = np.random.default_rng(47)
        for size in (1, 7, 128, 4096):
            for _ in range(50):
                row = rng.integers(0, 5, size=size).astype(np.float32)
                valid = rng.random(size) > .25
                positive = valid & (rng.random(size) < .1)
                valid[-1] = positive[-1] = True
                order = np.argsort(-row, kind="stable")
                expected = np.flatnonzero(positive[order[valid[order]]])[0] + 1
                self.assertEqual(_first_hit(row, valid, np.flatnonzero(positive)), expected)

    def test_missing_camera(self):
        scores = dict.fromkeys(MODES, [[1., 0.]])
        with self.assertRaises(ValueError):
            decompose(scores, scores, [1], [np.nan], [1, 2], [1, 2])
