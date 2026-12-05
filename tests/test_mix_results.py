"""Synthetic score tables for the full-width training comparison."""

from itertools import product
import unittest

from experiments.bandwidth import mix_results as results


def scores():
    for panel, cases in results.PANELS.items():
        for model, training, seed, case, snr in product(
                results.MODELS, results.TRAINING, results.SEEDS, cases, results.SNRS):
            # Shared seed variation cancels in a paired difference.
            f1 = {"fixed": .6, "varied": .4, "half": .5}[training] + .1 * (seed - 43)
            if panel == "previous" or snr > -15 or case not in results.ORIGINAL:
                f1 = .9
            edge = None if panel == "fresh" else ""
            if case in results.NARROW:
                edge = .012 if snr == 5 and case == "centred_27" else .3
            yield dict(panel=panel, model=model, training=training, seed=str(seed), scenario=case,
                       snr_db=str(snr), images="800", f1=str(f1), fp_pixels=2, fn_pixels=3,
                       missed_fraction=.002, edge_overfill=edge)


class MixResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(scores())

    def test_panels_weak_range_paired_sd_and_edge_percentage(self):
        summary = results.summarize(reversed(self.rows))
        self.assertLess(summary.index("Fresh tests"), summary.index("Previous tests"))
        weak = [line for line in summary.splitlines() if line.startswith("Weak original F1")]
        self.assertEqual(len(weak), 4)
        self.assertIn("0.5000 (0.1000)", weak[0])
        self.assertIn("-0.1000 (0.0000)", weak[0])
        self.assertIn("+0.1000 (0.0000)", weak[0])
        self.assertIn("0.9000 (0.0000)", weak[2])
        edge = next(line for line in summary.splitlines() if line.startswith("27 centred +5 overfill"))
        self.assertIn("1.2000 (0.0000)", edge)

    def test_missing_and_duplicate_rows(self):
        with self.assertRaisesRegex(ValueError, "Missing 1 score"):
            results.summarize(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            results.summarize([self.rows[0], *self.rows[:-1]])

    def test_invalid_counts_fractions_and_edge_availability(self):
        for change in (dict(images=799), dict(f1="nan"), dict(missed_fraction=1.1),
                       dict(edge_overfill=0), dict(scenario="centred_27", edge_overfill="")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Invalid score row"):
                results.summarize([dict(self.rows[0], **change)])


if __name__ == "__main__":
    unittest.main()
