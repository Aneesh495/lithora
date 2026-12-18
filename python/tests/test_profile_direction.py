"""The profile CLI must not export a fabricated direction."""
import unittest

import numpy as np
from lithora.profile import cross_section


class ProfileDirectionTest(unittest.TestCase):
    def test_coincident_or_antipodal_endpoints_have_no_unique_direction(self):
        for start, end in (
            ((0.0, 10.0), (0.0, 10.0)),
            ((0.0, 0.0), (0.0, 180.0)),
        ):
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "unique transect direction"):
                    cross_section(np.array([0.0]), np.array([0.0]), np.array([[1.0, 2.0]]),
                                  start=start, end=end)

    def test_nearby_distinct_endpoints_still_define_a_profile(self):
        profile = cross_section(np.array([0.0]), np.array([0.0001]), np.array([[4.0, 0.0]]),
                                start=(0.0, 0.0), end=(0.0, 0.01))
        self.assertEqual(profile.bins[0].n_stations, 1)
        self.assertAlmostEqual(profile.bins[0].mean_parallel_mm_yr, 4.0)
