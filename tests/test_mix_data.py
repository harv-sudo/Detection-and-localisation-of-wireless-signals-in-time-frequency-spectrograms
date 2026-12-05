"""Small checks for fresh, matched test observations across training mixtures."""

import unittest

import numpy as np

from experiments.bandwidth import evaluate, mix_test_data as mix, prepare
from experiments.bandwidth.mix import PER_WIDTH, REPLACE, widen
from experiments.channel_activity import generate as gen


class MixTestDataTests(unittest.TestCase):
    def test_widen_preserves_positions_in_dataset_schedules_and_pixel_draws(self):
        seed = prepare.SPLITS["train"][0]
        for layout in gen.SCENARIOS:
            counts = {}
            for width in prepare.WIDTHS:
                noisy, clean = prepare.generate_cell(-12, layout, width, seed, PER_WIDTH)
                before, original = noisy.copy(), clean.copy()
                if width != 31:
                    widen(noisy, clean, -12, layout, width)
                np.testing.assert_array_equal(clean[:-REPLACE], original[:-REPLACE])
                self.assertTrue(np.all(clean >= original))
                same = clean == original
                np.testing.assert_array_equal(noisy[same], before[same])
                for band in gen.BANDS:
                    np.testing.assert_array_equal(clean[:, :, band].any(axis=2),
                                                  original[:, :, band].any(axis=2))
                prepare.check_masks(clean[-REPLACE:], layout, 31)
                first = gen.BANDS[prepare.ENABLED[layout][0]]
                for value in clean[:, :, first].any(axis=1).sum(axis=1):
                    counts[int(value)] = counts.get(int(value), 0) + 1
            self.assertEqual(counts, {13: 100, 19: 100, 25: 100, 31: 300})

    def test_refuse_wrong_noise_and_keep_test_widths_out_of_training(self):
        self.assertNotIn(mix.SEED, [evaluate.SEED, *(s for s, _ in prepare.SPLITS.values())])
        self.assertFalse(set(mix.NARROW.values()) & set(prepare.WIDTHS))
        noisy, clean = prepare.generate_cell(-12, "centre", 19, prepare.SPLITS["train"][0], PER_WIDTH)
        noisy[-1, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "replay"):
            widen(noisy, clean, -12, "centre", 19)

    def test_layouts_match_each_channels_own_schedule(self):
        data = mix.generate_snr(-10, count=12)
        standard = gen.generate_snr(-10, count=12, seed=mix.SEED)
        for kind in ("clean", "noisy"):
            full = data["all_" + kind]
            np.testing.assert_array_equal(full, standard["all_" + kind])
            self.assertIs(full, data["centred_31_" + kind])
        for name in ("centre", "left", "right", "left_centre", "centre_right", "left_right"):
            expected = np.zeros_like(data["all_clean"])
            for channel, band in zip(("left", "centre", "right"), gen.BANDS):
                if channel in name.split("_"):
                    expected[:, :, band] = data["all_clean"][:, :, band]
            np.testing.assert_array_equal(data[name + "_clean"], expected)

    def test_width_placement_and_shared_noise(self):
        data = mix.generate_snr(-10, count=16)
        self.assertEqual(set(data), {f"{s}_{k}" for s in mix.SCENARIOS for k in ("clean", "noisy")})
        # Disjoint single-channel masks supply an idle observation at every pixel.
        idle = np.where(data["centre_clean"], data["left_noisy"], data["centre_noisy"])
        for name in mix.SCENARIOS:
            clean, noisy = data[name + "_clean"], data[name + "_noisy"]
            for array in (clean, noisy):
                self.assertEqual(array.shape, (16, 50, 100))
                self.assertEqual(array.dtype, np.uint8)
                self.assertLessEqual(array.max(), 1)
            self.assertTrue(np.all(clean <= data["all_clean"]))
            np.testing.assert_array_equal(noisy, np.where(clean, data["all_noisy"], idle))
            if not name.startswith(("centred_", "random_")):
                continue
            width = int(name.split("_")[1])
            for band in gen.BANDS:
                block = clean[:, :, band]
                rows = data["all_clean"][:, :, band].any(axis=2)
                starts = block.any(axis=1).argmax(axis=1)
                if name.startswith("centred_"):
                    self.assertTrue(np.all(starts == (31 - width) // 2))
                else:
                    self.assertGreater(np.unique(starts).size, 1)
                self.assertTrue(np.all(starts + width <= 31))
                offsets = np.arange(31) - starts[:, None]
                columns = (0 <= offsets) & (offsets < width)
                np.testing.assert_array_equal(block, rows[:, :, None] & columns[:, None, :])


if __name__ == "__main__":
    unittest.main()
