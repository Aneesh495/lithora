"""Independent equatorial and rotation controls for angular resolution."""
import math
import unittest
import numpy as np
from lithora.transport import log_map, parallel_transport, exp_map, neighbor_features


class SmallAngleTests(unittest.TestCase):
    def test_geodesic_distance_does_not_collapse_nearby_points(self):
        a = np.array([1., 0., 0.])
        for theta in (1e-10, 1e-9, 1e-8, 1e-7, 1e-5, 0.2):
            for sign in (-1, 1):
                with self.subTest(theta=theta, sign=sign):
                    b = np.array([math.cos(theta), sign * math.sin(theta), 0.])
                    expected = np.array([0., sign * theta, 0.])
                    np.testing.assert_allclose(log_map(a, b), expected, atol=1e-14, rtol=1e-9)
                    np.testing.assert_allclose(exp_map(a, log_map(a, b)), b, atol=1e-14, rtol=0)

    def test_small_angle_transport_preserves_tangency(self):
        a = np.array([1., 0., 0.])
        v = np.array([0., 2., 3.])
        for theta in (1e-10, 1e-8, 1e-6, 0.3):
            b = np.array([math.cos(theta), math.sin(theta), 0.])
            expected = np.array([-2 * math.sin(theta), 2 * math.cos(theta), 3.])
            actual = parallel_transport(a, b, v)
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-9)
            self.assertLess(abs(float(actual @ b)), 1e-13)

    def test_neighbor_distances_separate_close_stations(self):
        angles = np.array([0., 1e-9, 2e-9, 4e-9])
        edges, feats = neighbor_features(np.zeros(4), np.degrees(angles), 2)
        expected = np.abs(angles[edges[:, 0]] - angles[edges[:, 1]])
        np.testing.assert_allclose(feats[:, 2], expected, rtol=1e-9, atol=1e-14)
