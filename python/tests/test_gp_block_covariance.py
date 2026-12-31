"""Independent dense posterior controls for geodetic residual GPs."""

import numpy as np
import pytest

from lithora.gp import GPResidual
from lithora.euler_fit import predict_velocities


def _unit(lat, lon):
    phi, lam = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)))


def _oracle(gp, lat, lon, vel, noise, qlat, qlon, include_noise=True):
    # Build the interleaved covariance by literal component loops, not np.kron
    # or the implementation's factorization.
    train, query = _unit(lat, lon), _unit(qlat, qlon)
    n, m = len(lat), len(qlat)
    def kernel(a, b):
        return gp.signal_var * np.exp(-np.dot(a-b, a-b)/(2*gp.length_scale_rad**2))
    covariance = np.zeros((2*n, 2*n))
    cross = np.zeros((2*m, 2*n))
    for i in range(n):
        for j in range(n):
            for component in range(2):
                covariance[2*i+component, 2*j+component] = kernel(train[i], train[j])
        covariance[2*i:2*i+2, 2*i:2*i+2] += noise[i]
    covariance += np.eye(2*n)*1e-9
    for q in range(m):
        for i in range(n):
            for component in range(2):
                cross[2*q+component, 2*i+component] = kernel(query[q], train[i])
    residual = (vel-predict_velocities(gp.omega, lat, lon)).reshape(-1)
    mean = predict_velocities(gp.omega, qlat, qlon) + (cross@np.linalg.solve(covariance, residual)).reshape(m,2)
    blocks = []
    for q in range(m):
        block = cross[2*q:2*q+2]
        posterior = gp.signal_var*np.eye(2)-block@np.linalg.solve(covariance, block.T)
        if include_noise:
            posterior += np.mean(noise, axis=0)
        blocks.append(posterior)
    return mean, np.array(blocks)


def _fixture():
    lat = np.array([22., 28., 33., 39., 45.])
    lon = np.array([178., -179., 170., -168., 156.])
    vel = np.array([[2.,-1.], [1.,4.], [-2.,1.], [5.,-3.], [0.,2.]])
    cov = np.array([[[.25,.10],[.10,4.]], [[4.,-.30],[-.30,.40]],
                    [[.5,.15],[.15,2.]], [[1.,-.20],[-.20,3.]],
                    [[2.,.40],[.40,.9]]])
    qlat = np.array([25., 37., 50.])
    qlon = np.array([179., -173., 155.])
    return lat, lon, vel, cov, qlat, qlon


def test_component_noise_and_correlation_match_independent_block_posterior():
    lat, lon, vel, cov, qlat, qlon = _fixture()
    gp = GPResidual.fit(lat, lon, vel, cov, length_scale_deg=12., noise_floor_mm_yr=.1)
    expected_mean, expected_cov = _oracle(gp, lat, lon, vel, cov, qlat, qlon)
    actual_mean, actual_std = gp.predict(qlat, qlon, return_std=True)
    np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-9)
    np.testing.assert_allclose(actual_std**2, np.diagonal(expected_cov,axis1=1,axis2=2), atol=1e-9)
    assert np.max(np.abs(actual_std[:,0]-actual_std[:,1])) > .1


def test_isotropic_heteroscedastic_path_matches_block_reference():
    lat, lon, vel, _, qlat, qlon = _fixture()
    noise = np.arange(1, len(lat)+1)*.25
    cov = noise[:,None,None]*np.eye(2)
    gp = GPResidual.fit(lat, lon, vel, cov, length_scale_deg=12., noise_floor_mm_yr=.1)
    expected_mean, expected_cov = _oracle(gp, lat, lon, vel, cov, qlat, qlon)
    actual_mean, actual_std = gp.predict(qlat, qlon, return_std=True)
    np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-9)
    np.testing.assert_allclose(actual_std**2, np.diagonal(expected_cov,axis1=1,axis2=2), atol=1e-9)
    assert gp._l.shape == (len(lat),len(lat))
