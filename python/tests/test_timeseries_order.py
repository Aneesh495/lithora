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

    def test_large_integer_epoch_origin_preserves_trend_and_uncertainty(self):
        # Dyadic sampling is exactly representable at both origins. Shifting
        # the calendar by an integer number of years cannot change phase,
        # trend, residuals, or the white-noise covariance.
        t = np.arange(256, dtype=float) / 64.0
        y = (12.0 + 3.25 * t + 2 * np.sin(2*np.pi*t)
             - 0.8*np.cos(4*np.pi*t) + (t >= 1.5)*4.0
             + 0.15*np.sin(2*np.pi*17*t))
        ordinary = fit_trend_seasonal_offsets(t, y, [1.5])
        offset = float(2**30)
        distant = fit_trend_seasonal_offsets(t + offset, y, [1.5 + offset])
        self.assertAlmostEqual(ordinary.velocity_mm_yr, distant.velocity_mm_yr, places=8)
        self.assertAlmostEqual(ordinary.velocity_sigma_white_mm_yr,
                               distant.velocity_sigma_white_mm_yr, places=9)
        self.assertAlmostEqual(ordinary.velocity_sigma_inflated_mm_yr,
                               distant.velocity_sigma_inflated_mm_yr, places=9)
        self.assertAlmostEqual(ordinary.seasonal_amp_annual_mm,
                               distant.seasonal_amp_annual_mm, places=8)
        self.assertAlmostEqual(ordinary.lag1_autocorr, distant.lag1_autocorr, places=8)

    def test_nonidentifiable_seasonal_model_fails_explicitly(self):
        t = np.arange(20, dtype=float) / 4.0
        y = 2*t
        with self.assertRaisesRegex(ValueError, "rank|identif"):
            fit_trend_seasonal_offsets(t, y, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
