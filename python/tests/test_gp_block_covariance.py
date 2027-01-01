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


def test_full_marginal_covariances_and_latent_measurement_split():
    lat, lon, vel, cov, qlat, qlon = _fixture()
    for signed in [1., -1.]:
        noise = cov.copy()
        noise[:,0,1] *= signed
        noise[:,1,0] *= signed
        gp = GPResidual.fit(lat, lon, vel, noise, length_scale_deg=12., noise_floor_mm_yr=.1)
        for include_noise in [True, False]:
            mean, expected = _oracle(gp, lat, lon, vel, noise, qlat, qlon, include_noise)
            got, blocks = gp.predict(qlat, qlon, return_cov=True, include_observation_noise=include_noise)
            np.testing.assert_allclose(got, mean, atol=1e-9)
            np.testing.assert_allclose(blocks, expected, atol=1e-9)
            assert np.linalg.eigvalsh(blocks).min() >= -1e-12
        _, observed = gp.predict(qlat, qlon, return_cov=True)
        _, latent = gp.predict(qlat, qlon, return_cov=True, include_observation_noise=False)
        np.testing.assert_allclose(observed-latent, np.broadcast_to(noise.mean(axis=0), observed.shape), atol=1e-10)
        assert np.max(np.abs(latent[:,0,1])) > 1e-5
        with pytest.raises(ValueError):
            gp.predict(qlat, qlon, return_std=True, return_cov=True)


def test_noise_eigenvalue_floor_and_invalid_blocks():
    lat, lon, vel, cov, qlat, qlon = _fixture()
    noise = cov.copy()
    noise[0] = [[1.,1.],[1.,1.]]
    floored = noise.copy()
    # Eigenvalues of this rank-one block are 0 and 2; only the
    # orthogonal null-space variance is raised to 0.25.
    floored[0] = [[1.125,.875],[.875,1.125]]
    gp = GPResidual.fit(lat, lon, vel, noise, length_scale_deg=12., noise_floor_mm_yr=.5)
    # Other blocks also get the same explicit eigenvalue floor.
    for i in range(1,len(noise)):
        vals, vecs = np.linalg.eigh(noise[i])
        floored[i] = (vecs*np.maximum(vals,.25))@vecs.T
    expected, cov_expected = _oracle(gp, lat, lon, vel, floored, qlat, qlon)
    actual, actual_cov = gp.predict(qlat, qlon, return_cov=True)
    np.testing.assert_allclose(actual, expected, atol=1e-9)
    np.testing.assert_allclose(actual_cov, cov_expected, atol=1e-9)
    for bad in [np.array([[1.,2.],[2.,1.]]), np.array([[1.,.2],[.3,1.]]), np.array([[np.nan,0.],[0.,1.]])]:
        invalid = cov.copy()
        invalid[0] = bad
        with pytest.raises(ValueError):
            GPResidual.fit(lat, lon, vel, invalid)


@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_gp_conditional_posterior_and_likelihood_are_equivariant_under_units(correlated, scale):
    lat, lon, vel, cov, qlat, qlon = _fixture()
    noise = cov if correlated else None
    base = GPResidual.fit(lat, lon, vel, noise, length_scale_deg=12.,
                          signal_std_mm_yr=2., noise_floor_mm_yr=.1)
    scaled = GPResidual.fit(lat, lon, vel * scale,
                            None if noise is None else noise * scale**2,
                            length_scale_deg=12., signal_std_mm_yr=2. * scale,
                            noise_floor_mm_yr=.1 * scale)
    np.testing.assert_allclose(scaled.omega / scale, base.omega, rtol=2e-8, atol=2e-8)
    for observed in [False, True]:
        mean, blocks = base.predict(qlat, qlon, return_cov=True,
                                    include_observation_noise=observed)
        scaled_mean, scaled_blocks = scaled.predict(qlat, qlon, return_cov=True,
                                                    include_observation_noise=observed)
        np.testing.assert_allclose(scaled_mean / scale, mean, rtol=2e-8, atol=2e-8)
        np.testing.assert_allclose(scaled_blocks / scale**2, blocks, rtol=2e-8, atol=2e-8)
    # Rescaling a 2n-dimensional density shifts the conditional log
    # likelihood by the Jacobian term, not by an added absolute variance.
    assert scaled.log_marginal_likelihood() + 2 * len(lat) * np.log(scale) == pytest.approx(
        base.log_marginal_likelihood(), abs=2e-7)


@pytest.mark.parametrize("bad", [
    [[1., 2.], [2., 1.]],
    [[1., .2], [.3, 1.]],
])
def test_tiny_station_covariance_rejects_material_relative_defects(bad):
    lat, lon, vel, cov, _, _ = _fixture()
    noise = cov * 1e-14
    noise[0] = np.asarray(bad) * 1e-14
    with pytest.raises(ValueError, match="positive semidefinite|symmetric"):
        GPResidual.fit(lat, lon, vel * 1e-7, noise,
                       signal_std_mm_yr=2e-7, noise_floor_mm_yr=.1e-7)
