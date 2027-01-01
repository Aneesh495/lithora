"""Deterministic deformation baselines (capability L15).

These are the non-learned predictors that any learned residual model must beat
to justify its complexity. All predict a horizontal velocity (east, north) in
mm/yr at a query location from a training set of stations:

* :class:`RigidOnly` predicts the best-fit rigid Euler-pole velocity
  everywhere. This is the null hypothesis: no deformation.
* :class:`NearestNeighbor` copies the velocity of the closest training
  station. It captures local structure but is discontinuous and blind to
  uncertainty.
* :class:`LocalRegression` fits a distance-weighted linear model of velocity
  in local tangent coordinates, a smooth interpolant with a bandwidth that
  trades bias against variance.

Distances are great-circle angles so the baselines are correct on the sphere,
not in a lat/lon plane that distorts near the poles. They operate on the
*residual* to the rigid fit so that each only has to model the deformation
part, which keeps them comparable to the learned residual model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .euler_fit import fit_euler_pole, predict_velocities
from .sphere import latlon_to_unit


def great_circle_angles(
    lat_q: np.ndarray, lon_q: np.ndarray, lat_t: np.ndarray, lon_t: np.ndarray
) -> np.ndarray:
    """Great-circle angular distances (radians) between query and train points.

    Returns a matrix of shape ``(n_query, n_train)``.
    """
    q = latlon_to_unit(lat_q, lon_q).reshape(-1, 3)
    t = latlon_to_unit(lat_t, lon_t).reshape(-1, 3)
    dots = np.clip(q @ t.T, -1.0, 1.0)
    cross = np.linalg.norm(
        np.cross(q[:, None, :], t[None, :, :]), axis=-1
    )
    return np.arctan2(cross, dots)


@dataclass
class RigidOnly:
    """Best-fit rigid Euler pole; predicts the rigid velocity everywhere."""

    omega: np.ndarray

    @classmethod
    def fit(cls, lat, lon, vel_en, cov_en=None) -> "RigidOnly":
        f = fit_euler_pole(lat, lon, vel_en, cov_en)
        return cls(omega=f.omega)

    def predict(self, lat_q, lon_q) -> np.ndarray:
        return predict_velocities(self.omega, lat_q, lon_q)


@dataclass
class NearestNeighbor:
    """Nearest-neighbor residual predictor on top of a rigid fit."""

    omega: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    residual_en: np.ndarray

    @classmethod
    def fit(cls, lat, lon, vel_en, cov_en=None) -> "NearestNeighbor":
        f = fit_euler_pole(lat, lon, vel_en, cov_en)
        rigid = predict_velocities(f.omega, lat, lon)
        return cls(
            omega=f.omega,
            lat=np.asarray(lat, float).reshape(-1),
            lon=np.asarray(lon, float).reshape(-1),
            residual_en=np.asarray(vel_en, float).reshape(-1, 2) - rigid,
        )

    def predict(self, lat_q, lon_q) -> np.ndarray:
        rigid = predict_velocities(self.omega, lat_q, lon_q)
        d = great_circle_angles(lat_q, lon_q, self.lat, self.lon)
        idx = np.argmin(d, axis=1)
        return rigid + self.residual_en[idx]


@dataclass
class LocalRegression:
    """Distance-weighted local linear regression of the residual field.

    At each query point we fit ``residual ~ a + b * d_east + c * d_north`` in the spherical logarithmic
    tangent frame, weighting training stations by a Gaussian of their
    great-circle distance with the given bandwidth (radians). This is smooth,
    adapts to local gradients, and reduces to a weighted mean when the local
    network is too small to fit the linear terms.
    """

    omega: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    residual_en: np.ndarray
    bandwidth_rad: float

    @classmethod
    def fit(cls, lat, lon, vel_en, cov_en=None, bandwidth_deg: float = 3.0) -> "LocalRegression":
        if not np.isfinite(bandwidth_deg) or bandwidth_deg <= 0:
            raise ValueError("local regression bandwidth must be positive and finite")
        f = fit_euler_pole(lat, lon, vel_en, cov_en)
        rigid = predict_velocities(f.omega, lat, lon)
        return cls(
            omega=f.omega,
            lat=np.asarray(lat, float).reshape(-1),
            lon=np.asarray(lon, float).reshape(-1),
            residual_en=np.asarray(vel_en, float).reshape(-1, 2) - rigid,
            bandwidth_rad=np.radians(bandwidth_deg),
        )

    def predict(self, lat_q, lon_q) -> np.ndarray:
        lat_q = np.asarray(lat_q, float).reshape(-1)
        lon_q = np.asarray(lon_q, float).reshape(-1)
        rigid = predict_velocities(self.omega, lat_q, lon_q)
        if not np.isfinite(self.bandwidth_rad) or self.bandwidth_rad <= 0:
            raise ValueError("local regression bandwidth must be positive and finite")
        d = great_circle_angles(lat_q, lon_q, self.lat, self.lon)
        with np.errstate(over="ignore", under="ignore"):
            w = np.exp(-0.5 * (d / self.bandwidth_rad) ** 2)
        train = latlon_to_unit(self.lat, self.lon).reshape(-1, 3)
        out = np.zeros((lat_q.size, 2))
        for i in range(lat_q.size):
            phi, lam = np.radians([lat_q[i], lon_q[i]])
            east = np.array([-np.sin(lam), np.cos(lam), 0.])
            north = np.array([-np.sin(phi)*np.cos(lam),
                              -np.sin(phi)*np.sin(lam), np.cos(phi)])
            # The spherical log map has direction equal to the
            # tangent projection, length equal to the geodesic angle.
            tangent = np.column_stack((train @ east, train @ north))
            norm = np.hypot(tangent[:, 0], tangent[:, 1])
            wi = w[i].copy()
            # No unique bearing exists at an antipode. Do not assign it
            # an arbitrary offset in an otherwise local regression.
            wi[d[i] >= np.pi - 32*np.finfo(float).eps] = 0.
            if wi.sum() < 1e-12:
                continue
            coords = np.zeros_like(tangent)
            valid = norm > 0.
            coords[valid] = (tangent[valid] / norm[valid, None]) * d[i, valid, None]
            active = wi > 0.
            scale = float(np.max(np.abs(coords[active])))
            mean = np.average(self.residual_en[active], axis=0, weights=wi[active])
            if scale == 0.:
                out[i] = mean
                continue
            # Solve the weighted least-squares system directly, with
            # dimensionless tangent columns. Normal equations square
            # the condition number, and an absolute ridge biases small
            # or wrapped neighborhoods in a coordinate-dependent way.
            design = np.column_stack((np.ones(np.count_nonzero(active)),
                                      coords[active]/scale))
            root = np.sqrt(wi[active])[:, None]
            coef, _, rank, _ = np.linalg.lstsq(root*design,
                                                root*self.residual_en[active],
                                                rcond=None)
            out[i] = coef[0] if rank == 3 else mean
        return rigid + out
