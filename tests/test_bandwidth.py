"""Small deterministic checks for the width study. No trained weights required."""

import unittest

import numpy as np

from experiments.bandwidth import evaluate, prepare
from experiments.channel_activity import generate


class BandwidthTests(unittest.TestCase):
    def test_training_budget_and_geometry(self):
        for split, budget in (("train", 62400), ("val", 20800)):
            seed, count = prepare.SPLITS[split]
            self.assertEqual(count * len(generate.SNRS) * len(prepare.ENABLED) * len(prepare.WIDTHS), budget)
            for layout, enabled in prepare.ENABLED.items():
                for width in prepare.WIDTHS:
                    noisy, clean = prepare.generate_cell(-12, layout, width, seed, 12)
                    self.assertEqual(noisy.shape, (12, 50, 100))
                    prepare.check_masks(clean, layout, width)
                    for index in enabled:
                        cols = clean[:, :, generate.BANDS[index]].any(axis=1)
                        self.assertTrue(np.all(cols.sum(axis=1) == width))
                        if width < 31:
                            self.assertGreater(len(set(cols.argmax(axis=1))), 1)

    def test_holdout_widths_and_paired_noise(self):
        self.assertEqual(set(evaluate.FRESH.values()) & set(prepare.WIDTHS), {31})
        self.assertNotIn(evaluate.SEED, [seed for seed, _ in prepare.SPLITS.values()])
        arrays = evaluate.generate_snr(-10, count=10)
        standard = arrays["centred_31_clean"]
        for name, width in evaluate.FRESH.items():
            clean = arrays[name + "_clean"]
            prepare.check_masks(clean, "all", width)
            for band in generate.BANDS:
                np.testing.assert_array_equal(clean[:, :, band].any(axis=2),
                                              standard[:, :, band].any(axis=2))
            for other in evaluate.FRESH:
                same = clean == arrays[other + "_clean"]
                np.testing.assert_array_equal(arrays[name + "_noisy"][same],
                                              arrays[other + "_noisy"][same])

    def test_edge_errors_exclude_unrelated_false_positives(self):
        truth = np.array([[[1, 1, 0, 0]], [[1, 0, 0, 0]]], dtype=bool)
        pred = np.array([[[1, 0, 1, 1]], [[1, 0, 0, 0]]], dtype=bool)
        standard = np.array([[[1, 1, 1, 0]], [[1, 1, 1, 0]]], dtype=bool)
        stats = evaluate.metrics(pred, truth, standard)
        self.assertAlmostEqual(stats["f1"], (.4 + 1) / 2)
        self.assertEqual(stats["fp_pixels"], 1)
        self.assertEqual(stats["fn_pixels"], .5)
        self.assertAlmostEqual(stats["missed_fraction"], 1 / 3)
        self.assertAlmostEqual(stats["edge_overfill"], 1 / 3)
        self.assertIsNone(evaluate.metrics(pred, truth)["edge_overfill"])


if __name__ == "__main__":
    unittest.main()
