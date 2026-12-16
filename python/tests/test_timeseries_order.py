"""Chronological treatment of unequally ordered GNSS observations."""

import unittest

import numpy as np

from lithora.timeseries import fit_trend_seasonal_offsets


class ChronologicalResidualTest(unittest.TestCase):
    def test_shuffled_epochs_preserve_the_autocorrelation_correction(self):
        t = np.linspace(0.0, 4.0, 240)
        rng = np.random.default_rng(371)
        noise = rng.normal(size=t.size)
        for i in range(1, t.size):
            noise[i] += 0.9 * noise[i - 1]
        y = 2.0 * t + np.sin(2 * np.pi * t) + noise
        order = rng.permutation(t.size)

        chronological = fit_trend_seasonal_offsets(t, y)
        shuffled = fit_trend_seasonal_offsets(t[order], y[order])

        self.assertAlmostEqual(shuffled.velocity_mm_yr, chronological.velocity_mm_yr)
        self.assertGreater(chronological.lag1_autocorr, 0.4)
        self.assertAlmostEqual(shuffled.lag1_autocorr, chronological.lag1_autocorr)
        self.assertAlmostEqual(
            shuffled.velocity_sigma_inflated_mm_yr,
            chronological.velocity_sigma_inflated_mm_yr,
        )


if __name__ == "__main__":
    unittest.main()
