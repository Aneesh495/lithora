"""Exact Gaussian-process residual baseline with station covariance blocks.

Two independent latent tangent-component GPs share a chordal spherical RBF
kernel. Correlated or anisotropic measurement noise couples their posterior.
Predictions condition on the fitted rigid trend; they do not propagate Euler
parameter uncertainty or define a globally parallel-transported vector GP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .baselines import great_circle_angles
from .euler_fit import fit_euler_pole, predict_velocities


def _spherical_rbf(angle, length_scale_rad, signal_var):
    # Euclidean RBF restricted to the unit sphere is positive semidefinite.
    chord = 2.0 * np.sin(0.5 * angle)
    return signal_var * np.exp(-0.5 * (chord / length_scale_rad) ** 2)


def _noise_blocks(cov_en, n, floor):
    if cov_en is None:
        return np.broadcast_to(floor * np.eye(2), (n, 2, 2)).copy()
    cov = np.asarray(cov_en, float)
    if cov.shape != (n, 2, 2) or not np.isfinite(cov).all():
        raise ValueError("station covariance must be finite with shape (n, 2, 2)")
    # Symmetry and PSD tolerances belong to each block's own scale;
    # an absolute unit-sized tolerance hides materially invalid tiny blocks.
    scale = np.max(np.abs(cov), axis=(1, 2), keepdims=True)
    divisor = np.where(scale == 0., 1., scale)
    normalized = cov / divisor
    if not np.allclose(normalized, normalized.swapaxes(-1, -2), atol=1e-12, rtol=1e-10):
        raise ValueError("station covariance must be symmetric")
    symmetric = (normalized + normalized.swapaxes(-1, -2)) * 0.5
    values, vectors = np.linalg.eigh(symmetric)
    relative = np.max(np.abs(values), axis=1, keepdims=True)
    if np.any(values < -1e-10 * relative):
        raise ValueError("station covariance must be positive semidefinite")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.maximum(values * scale.reshape(n, 1), floor)
        result = (vectors * values[:, None, :]) @ vectors.swapaxes(-1, -2)
    if not np.isfinite(result).all():
        raise ValueError("station covariance exceeds representable range")
    return result


def _factor_covariance(k):
    # The measurement floor already expresses the model's regularization.
    # Factor a dimensionless matrix, then restore the physical square-root
    # scale. Do not silently inject an extra absolute covariance.
    scale = float(np.max(np.diag(k)))
    if not np.isfinite(k).all() or not np.isfinite(scale) or scale <= 0.:
        raise ArithmeticError("GP covariance outside representable range")
    try:
        factor = np.linalg.cholesky(k / scale)
    except np.linalg.LinAlgError as error:
        raise ArithmeticError("GP covariance is not numerically positive definite") from error
    return factor * np.sqrt(scale)


def _solve_cholesky(l, rhs):
    return solve_triangular(l.T, solve_triangular(l, rhs, lower=True), lower=False)


@dataclass
class GPResidual:
    """Conditionally exact residual GP; blocks are interleaved by station."""

    omega: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    residual_en: np.ndarray
    length_scale_rad: float
    signal_var: float
    noise_var: float  # scalar mean retained for compatibility
    _alpha: np.ndarray  # (nt, 2), station-major
    _l: np.ndarray  # n x n isotropic or 2n x 2n correlated/anisotropic
    _noise_cov: np.ndarray | None = None
    _block: bool = False

    @classmethod
    def fit(
        cls,
        lat,
        lon,
        vel_en,
        cov_en=None,
        length_scale_deg: float = 4.0,
        signal_std_mm_yr: float = 2.0,
        noise_floor_mm_yr: float = 0.5,
    ) -> "GPResidual":
        lat = np.asarray(lat, float).reshape(-1)
        lon = np.asarray(lon, float).reshape(-1)
        vel = np.asarray(vel_en, float).reshape(-1, 2)
        n = lat.size
        if lon.size != n or vel.shape != (n, 2) or not (
            np.isfinite(lat).all() and np.isfinite(lon).all() and np.isfinite(vel).all()
        ):
            raise ValueError("station coordinates and velocities must have matching finite rows")
        params = np.array([length_scale_deg, signal_std_mm_yr, noise_floor_mm_yr], float)
        if not np.isfinite(params).all() or np.any(params <= 0):
            raise ValueError("GP length scale, signal standard deviation and noise floor must be positive")
        ls = np.radians(length_scale_deg)
        with np.errstate(over="ignore", under="ignore"):
            sv = float(params[1] * params[1])
            floor = float(params[2] * params[2])
        if not np.isfinite([ls, sv, floor]).all() or min(ls, sv, floor) <= 0:
            raise ValueError("GP variance or length scale outside representable range")

        noise = _noise_blocks(cov_en, n, floor)
        # Use the same regularized noise in the conditional rigid fit.
        f = fit_euler_pole(lat, lon, vel, noise if cov_en is not None else None)
        rigid = predict_velocities(f.omega, lat, lon)
        resid = vel - rigid
        d = great_circle_angles(lat, lon, lat, lon)
        kernel = _spherical_rbf(d, ls, sv)
        isotropic = bool(np.all(noise[:, 0, 1] == 0.)
                         and np.all(noise[:, 0, 0] == noise[:, 1, 1]))
        if isotropic:
            k = kernel + np.diag(noise[:, 0, 0])
            l = _factor_covariance(k)
            alpha = _solve_cholesky(l, resid)
        else:
            k = np.kron(kernel, np.eye(2))
            for i in range(n):
                k[2*i:2*i+2, 2*i:2*i+2] += noise[i]
            l = _factor_covariance(k)
            alpha = _solve_cholesky(l, resid.reshape(-1)).reshape(n, 2)

        noise_scale = float(np.max(np.abs(noise)))
        mean_noise = ((noise / noise_scale).mean(axis=0) * noise_scale
                      if noise_scale else noise.mean(axis=0))
        return cls(
            omega=f.omega, lat=lat, lon=lon, residual_en=resid,
            length_scale_rad=ls, signal_var=sv,
            noise_var=float(mean_noise[0, 0] * 0.5 + mean_noise[1, 1] * 0.5),
            _alpha=alpha, _l=l, _noise_cov=mean_noise, _block=not isotropic,
        )

    def log_marginal_likelihood(self) -> float:
        """Conditional residual log likelihood under the factored noise model."""
        quadratic = float(np.sum(self.residual_en * self._alpha))
        logdet = 2.0 * float(np.log(np.diag(self._l)).sum())
        if not self._block:
            logdet *= 2.0  # independent east and north factors
        return -0.5 * (quadratic + logdet + 2*self.lat.size*np.log(2*np.pi))

    @classmethod
    def fit_grid(cls, lat, lon, vel_en, cov_en=None, *,
                 length_scales_deg, signal_stds_mm_yr, noise_floor_mm_yr=0.5):
        """Select the best of at most 16 distinct training-only parameter pairs.

        Returns the selected GP and the candidate score records. Ordering and
        ties are deterministic. The likelihood is conditional on the fitted
        rigid trend, not a marginal likelihood over Euler parameters.
        """
        lengths = sorted(set(float(v) for v in length_scales_deg))
        signals = sorted(set(float(v) for v in signal_stds_mm_yr))
        if not lengths or not signals or len(lengths)*len(signals) > 16:
            raise ValueError("GP grid requires 1 to 16 distinct parameter pairs")
        if not all(np.isfinite(v) and v > 0 for v in lengths + signals):
            raise ValueError("GP grid parameters must be positive and finite")
        records = []
        best = None
        best_score = -np.inf
        for length in lengths:
            for signal in signals:
                model = cls.fit(lat, lon, vel_en, cov_en,
                                length_scale_deg=length, signal_std_mm_yr=signal,
                                noise_floor_mm_yr=noise_floor_mm_yr)
                score = model.log_marginal_likelihood()
                if not np.isfinite(score):
                    raise ArithmeticError("GP grid likelihood is not finite")
                records.append({"length_scale_deg": length, "signal_std_mm_yr": signal,
                                "log_likelihood": score})
                if score > best_score:
                    best, best_score = model, score
        return best, records

    def predict(self, lat_q, lon_q, return_std: bool = False, *,
                return_cov: bool = False, include_observation_noise: bool = True):
        """Predict velocities and optionally marginal standard deviations or 2x2 blocks.

        Returns (n,2) velocities, or (velocities, stds) with stds (n,2), or
        (velocities, covariances) with blocks (n,2,2). The default uncertainty
        includes the mean station measurement covariance, not query-specific
        measurement errors. Set include_observation_noise=False for latent
        residual uncertainty conditional on the fitted trend. No cross-query
        covariance is returned.
        """
        if return_std and return_cov:
            raise ValueError("choose return_std or return_cov, not both")
        lat_q = np.asarray(lat_q, float).reshape(-1)
        lon_q = np.asarray(lon_q, float).reshape(-1)
        if lat_q.size != lon_q.size or not (np.isfinite(lat_q).all() and np.isfinite(lon_q).all()):
            raise ValueError("query coordinates must have matching finite rows")
        rigid = predict_velocities(self.omega, lat_q, lon_q)
        d = great_circle_angles(lat_q, lon_q, self.lat, self.lon)
        k_star = _spherical_rbf(d, self.length_scale_rad, self.signal_var)
        if self._block:
            cross = np.kron(k_star, np.eye(2))
            mean_resid = (cross @ self._alpha.reshape(-1)).reshape(-1, 2)
        else:
            mean_resid = k_star @ self._alpha
        out = rigid + mean_resid
        if not return_std and not return_cov:
            return out
        m = lat_q.size
        if self._block:
            v = solve_triangular(self._l, cross.T, lower=True).reshape(2*self.lat.size, m, 2)
            blocks = self.signal_var * np.eye(2) - np.einsum("nqi,nqj->qij", v, v)
        else:
            v = solve_triangular(self._l, k_star.T, lower=True)
            var = self.signal_var - np.sum(v*v, axis=0)
            blocks = var[:, None, None] * np.eye(2)
        # Roundoff may introduce a tiny negative eigenvalue at interpolation
        # points; project only roundoff-sized excursions back onto the PSD cone.
        blocks = 0.5 * (blocks + blocks.swapaxes(-1, -2))
        values, vectors = np.linalg.eigh(blocks)
        if np.any(values < -1e-8 * self.signal_var):
            raise ArithmeticError("invalid posterior covariance")
        blocks = (vectors * np.maximum(values, 0.)[:, None, :]) @ vectors.swapaxes(-1, -2)
        if include_observation_noise:
            blocks += self._noise_cov if self._noise_cov is not None else self.noise_var * np.eye(2)
        if return_cov:
            return out, blocks
        return out, np.sqrt(np.maximum(np.diagonal(blocks, axis1=1, axis2=2), 0.))
