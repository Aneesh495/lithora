"""Tests for Euler-pole fitting, including synthetic recovery (gate G05)."""

import numpy as np

from lithora.euler_fit import fit_euler_pole, predict_velocities
from lithora.synthetic import make_rigid_plate


def test_recovers_known_pole_low_noise():
    world = make_rigid_plate(
        n_stations=120,
        pole_lat_deg=55.0,
        pole_lon_deg=-120.0,
        rate_deg_per_myr=0.8,
        region_center=(40.0, -110.0),
        region_half_width_deg=12.0,
        noise_mm_yr=0.3,
        seed=1,
    )
    fit = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, world.cov_en_mm_yr)
    err = np.linalg.norm(fit.omega - world.true_omega)
    true_mag = np.linalg.norm(world.true_omega)
    assert err / true_mag < 0.05, f"relative omega error {err / true_mag}"
    assert not fit.rank_deficient
    assert fit.weighted_rms_mm_yr < 3.0


def test_recovery_within_uncertainty_over_many_worlds():
    # Gate G05 flavour: across many simulated datasets, the true omega lies
    # within a few sigma of the estimate most of the time.
    inside = 0
    trials = 60
    for s in range(trials):
        world = make_rigid_plate(
            n_stations=80,
            pole_lat_deg=30.0,
            pole_lon_deg=20.0,
            rate_deg_per_myr=0.5,
            region_center=(10.0, 25.0),
            region_half_width_deg=15.0,
            noise_mm_yr=0.5,
            seed=100 + s,
        )
        fit = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, world.cov_en_mm_yr)
        if fit.rank_deficient:
            continue
        diff = fit.omega - world.true_omega
        # Mahalanobis distance under the estimated covariance.
        try:
            d2 = diff @ np.linalg.inv(fit.omega_cov) @ diff
        except np.linalg.LinAlgError:
            continue
        # 3 dof chi-square 99% quantile ~ 11.34.
        if d2 < 11.34:
            inside += 1
    # Expect the large majority inside the 99% region.
    assert inside >= int(0.8 * trials), f"only {inside}/{trials} inside"


def test_clustered_stations_are_ill_conditioned():
    # Stations packed into a tiny area leave the axis poorly constrained.
    world = make_rigid_plate(
        n_stations=50,
        pole_lat_deg=10.0,
        pole_lon_deg=10.0,
        rate_deg_per_myr=0.4,
        region_center=(0.0, 0.0),
        region_half_width_deg=0.05,  # ~5 km cluster
        noise_mm_yr=0.5,
        seed=7,
    )
    fit = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, world.cov_en_mm_yr)
    # The condition number should be far larger than for a spread network.
    assert fit.condition_number > 1e5


def test_predicted_velocities_match_fit():
    world = make_rigid_plate(
        n_stations=40,
        pole_lat_deg=-20.0,
        pole_lon_deg=140.0,
        rate_deg_per_myr=0.6,
        region_center=(-30.0, 135.0),
        region_half_width_deg=10.0,
        noise_mm_yr=0.0,
        seed=3,
    )
    fit = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, world.cov_en_mm_yr)
    pred = predict_velocities(fit.omega, world.lat_deg, world.lon_deg)
    # With zero noise the fit should reproduce the velocities closely.
    assert np.allclose(pred, world.vel_en_mm_yr, atol=0.05)


def test_euler_fit_is_invariant_to_common_covariance_units():
    world = make_rigid_plate(n_stations=12, pole_lat_deg=40., pole_lon_deg=15.,
                             rate_deg_per_myr=0.7, region_center=(20., 30.),
                             region_half_width_deg=12., noise_mm_yr=0.2, seed=73)
    # Anisotropic correlated covariance; the common scale changes absolute
    # weights but not the minimizer or the scatter-rescaled formal covariance.
    cov = np.broadcast_to(np.array([[1., .25], [.25, .7]]), (12, 2, 2)).copy()
    reference = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, cov)
    for factor in (1e-307, 1e307):
        fit = fit_euler_pole(world.lat_deg, world.lon_deg, world.vel_en_mm_yr, cov * factor)
        print(f"Euler common covariance scale {factor:g}: omega={fit.omega}, cond={fit.condition_number:g}")
        assert not fit.rank_deficient
        np.testing.assert_allclose(fit.omega, reference.omega, rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(fit.omega_cov, reference.omega_cov, rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(fit.weighted_rms_mm_yr * np.sqrt(factor),
                                   reference.weighted_rms_mm_yr, rtol=1e-9)


def test_euler_fit_rejects_indefinite_and_asymmetric_covariance():
    import pytest
    lat = np.array([0., 35., 60.]); lon = np.array([0., 30., 110.])
    velocity = predict_velocities(np.array([.01, -.02, .003]), lat, lon)
    for block in (np.array([[1., 2.], [2., 1.]]), np.array([[-1., 0.], [0., -2.]]),
                  np.array([[1., .5], [.1, 1.]]), np.array([[np.nan, 0.], [0., 1.]])):
        with pytest.raises(ValueError, match="covariance"):
            fit_euler_pole(lat, lon, velocity, np.broadcast_to(block, (3, 2, 2)))
    zero = fit_euler_pole(lat, lon, velocity, np.zeros((3,2,2)))
    direct = fit_euler_pole(lat, lon, velocity)
    np.testing.assert_allclose(zero.omega, direct.omega)


def test_euler_axis_direction_and_norm_survive_extreme_square_scales():
    import math
    lat = np.array([-25., 0., 35., 60., 15.])
    lon = np.array([10., 60., 30., 110., -55.])
    unit = np.array([1., -2., 3.])
    magnitude = math.hypot(*unit)
    expected_lat = math.degrees(math.asin(unit[2]/magnitude))
    expected_lon = math.degrees(math.atan2(unit[1],unit[0]))
    measurements = []
    for scale in (1e-200,1e160):
        omega = unit*scale
        v = predict_velocities(omega,lat,lon)
        fit = fit_euler_pole(lat,lon,v)
        measurements.append((scale,fit))
        print(f"Euler scale {scale:g}: rate={fit.rate_deg_per_myr:g}, pole=({fit.pole_lat_deg:g},{fit.pole_lon_deg:g})")
    for scale,fit in measurements:
        np.testing.assert_allclose(fit.omega/scale, unit, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fit.rate_deg_per_myr/(scale*math.degrees(magnitude)),1.,rtol=1e-12)
        np.testing.assert_allclose([fit.pole_lat_deg,fit.pole_lon_deg],[expected_lat,expected_lon],rtol=1e-12)


def test_weighted_rms_does_not_underflow_for_tiny_nonzero_residuals():
    import math
    lat = np.array([-25., 0., 35., 60., 15.])
    lon = np.array([10., 60., 30., 110., -55.])
    scale=1e-200
    v = predict_velocities(scale*np.array([1.,-2.,3.]),lat,lon)
    v += scale*np.array([[100.,-30.],[10.,20.],[-20.,50.],[60.,30.],[-30.,-10.]])
    fit=fit_euler_pole(lat,lon,v)
    residual = v-predict_velocities(fit.omega,lat,lon)
    expected=math.hypot(*residual.ravel())/math.sqrt(2*len(lat)-3)
    assert expected > 0
    print("tiny weighted rms",fit.weighted_rms_mm_yr,"reference",expected)
    np.testing.assert_allclose(fit.weighted_rms_mm_yr/expected,1.,rtol=1e-11,atol=0)
