"""Independent analytical rotation tests, close to the limit of acos(dot)."""
import unittest
import numpy as np
from lithora.transport import log_map, parallel_transport


class AngularPrecisionTests(unittest.TestCase):
    def test_known_rotated_angles(self):
        rng = np.random.default_rng(435)
        for angle in (1e-10, 1e-8, 1e-6, 1e-3, .3):
            for _ in range(16):
                q, _ = np.linalg.qr(rng.normal(size=(3,3)))
                a, direction = q[:,0], q[:,1]
                b = a*np.cos(angle) + direction*np.sin(angle)
                np.testing.assert_allclose(log_map(a,b),direction*angle,atol=5e-15,rtol=1e-8)
                expected=direction*np.cos(angle)-a*np.sin(angle)
                np.testing.assert_allclose(parallel_transport(a,b,direction),expected,atol=5e-15,rtol=1e-8)
