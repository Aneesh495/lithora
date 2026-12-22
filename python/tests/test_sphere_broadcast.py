"""Scalar and grid inputs must broadcast consistently in spherical transforms."""
import unittest
import numpy as np

from lithora.sphere import latlon_to_unit, local_enu_basis, unit_to_latlon


class BroadcastTests(unittest.TestCase):
    def test_fixed_latitude_or_longitude(self):
        for lat, lon in ((11., np.array([-30., 0., 170.])),
                         (np.array([-60., 0., 45.]), 30.)):
            with self.subTest(lat=lat, lon=lon):
                shape = np.broadcast_shapes(np.shape(lat), np.shape(lon))
                position = latlon_to_unit(lat, lon)
                self.assertEqual(position.shape, shape + (3,))
                recovered_lat, recovered_lon = unit_to_latlon(position)
                np.testing.assert_allclose(recovered_lat, np.broadcast_to(lat, shape), atol=1e-10)
                np.testing.assert_allclose(recovered_lon, np.broadcast_to(lon, shape), atol=1e-10)

    def test_latitude_longitude_grid_has_orthonormal_basis(self):
        lat = np.array([-45., 20.])[:, None]
        lon = np.array([-90., 0., 70.])[None, :]
        east, north, up = local_enu_basis(lat, lon)
        self.assertEqual(east.shape, (2, 3, 3))
        self.assertEqual(north.shape, east.shape)
        self.assertEqual(up.shape, east.shape)
        np.testing.assert_allclose(np.cross(east, north), up, atol=1e-12)
        for axis in (east, north, up):
            np.testing.assert_allclose(np.linalg.norm(axis, axis=-1), 1.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
