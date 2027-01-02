//! The WGS84 ellipsoid and the geodetic/geocentric latitude distinction.
//!
//! Reconstruction math runs on a sphere, but real GNSS stations are reported
//! in geodetic coordinates on the WGS84 ellipsoid, and surface velocities are
//! tangent to that ellipsoid. Confusing geodetic latitude (the angle of the
//! ellipsoidal surface normal) with geocentric latitude (the angle of the
//! radius vector) introduces errors up to ~0.19 degrees near 45 N, which at
//! plate-motion scales is not negligible. This module makes the conversion
//! explicit so callers choose deliberately.

use crate::units::Degrees;

/// WGS84 semi-major axis in metres.
pub const WGS84_A: f64 = 6_378_137.0;
/// WGS84 flattening.
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;

/// WGS84 semi-minor axis in metres, `b = a (1 - f)`.
pub fn wgs84_b() -> f64 {
    WGS84_A * (1.0 - WGS84_F)
}

/// First eccentricity squared, `e^2 = 2f - f^2`.
pub fn wgs84_e2() -> f64 {
    2.0 * WGS84_F - WGS84_F * WGS84_F
}

/// Convert geodetic latitude to geocentric latitude (both in degrees).
///
/// The relation is `tan(geocentric) = (1 - e^2) tan(geodetic)`.
pub fn geodetic_to_geocentric_lat_deg(geodetic_deg: f64) -> f64 {
    let gd = Degrees(geodetic_deg).to_radians();
    let gc = ((1.0 - wgs84_e2()) * gd.tan()).atan();
    Degrees::from_radians(gc).0
}

/// Convert geocentric latitude to geodetic latitude (both in degrees).
pub fn geocentric_to_geodetic_lat_deg(geocentric_deg: f64) -> f64 {
    let gc = Degrees(geocentric_deg).to_radians();
    let gd = (gc.tan() / (1.0 - wgs84_e2())).atan();
    Degrees::from_radians(gd).0
}

/// Radius of curvature in the prime vertical at a geodetic latitude, in metres.
/// This scales a surface angular rate into a local linear velocity.
pub fn prime_vertical_radius_m(geodetic_lat_deg: f64) -> f64 {
    let phi = Degrees(geodetic_lat_deg).to_radians();
    let s = phi.sin();
    WGS84_A / (1.0 - wgs84_e2() * s * s).sqrt()
}

// Reduce individually, then use the distances from the same seam for
// opposite-sign dateline coordinates. Unlike (delta+180) % 360 - 180,
// this preserves tiny signed differences away from the seam.
fn signed_lon_delta_deg(lon1: f64, lon2: f64) -> f64 {
    fn reduced(lon: f64) -> f64 {
        let r = lon % 360.0;
        if r > 180.0 {
            r - 360.0
        } else if r < -180.0 {
            r + 360.0
        } else {
            r
        }
    }
    let a = reduced(lon1);
    let b = reduced(lon2);
    let raw = b - a;
    if raw > 180.0 {
        (b - 180.0) - (a + 180.0)
    } else if raw < -180.0 {
        (180.0 - a) + (b + 180.0)
    } else {
        raw
    }
}

/// Geodesic distance in metres between two geodetic points on the WGS84
/// ellipsoid, by Vincenty's inverse formula.
///
/// This is the ellipsoidal counterpart to the spherical great-circle distance
/// in [`crate::polygon`]. It matters because the spherical approximation can
/// be off by up to about 0.5 percent for long paths, and plate-boundary
/// profiles span hundreds of kilometres. The function returns `None` for the
/// (near-)antipodal case where Vincenty's iteration does not converge, which
/// the caller should treat as "use a different method" rather than a silent
/// wrong number.
pub fn vincenty_distance_m(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> Option<f64> {
    if !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || !lon1_deg.is_finite()
        || !lon2_deg.is_finite()
        || lat1_deg.abs() > 90.0
        || lat2_deg.abs() > 90.0
    {
        return None;
    }
    let delta_lon = signed_lon_delta_deg(lon1_deg, lon2_deg);
    if lat1_deg == lat2_deg && (delta_lon == 0.0 || lat1_deg.abs() == 90.0) {
        return Some(0.0);
    }
    let a = WGS84_A;
    let f = WGS84_F;
    let b = wgs84_b();
    let l = Degrees(delta_lon).to_radians();

    // Work with a normalized reduced-latitude direction, not atan(tan(phi)).
    // Close to either pole, evaluate the small colatitude before converting
    // to radians so the tiny eastward component does not lose its scale.
    fn geodetic_direction(latitude: f64) -> (f64, f64) {
        if latitude.abs() > 45.0 {
            let colatitude = (90.0 - latitude.abs()).to_radians();
            (colatitude.cos().copysign(latitude), colatitude.sin())
        } else {
            latitude.to_radians().sin_cos()
        }
    }
    let k = 1.0 - f;
    let (s1, c1) = geodetic_direction(lat1_deg);
    let (s2, c2) = geodetic_direction(lat2_deg);
    let norm1 = c1.hypot(k * s1);
    let norm2 = c2.hypot(k * s2);
    let (sin_u1, cos_u1) = (k * s1 / norm1, c1 / norm1);
    let (sin_u2, cos_u2) = (k * s2 / norm2, c2 / norm2);
    // The signed cross product gives sin(U2-U1) from the original
    // latitude delta, even if the individually transformed angles agree.
    let delta_phi = Degrees(lat2_deg - lat1_deg).to_radians();
    let sin_delta_u = k * delta_phi.sin() / (norm1 * norm2);

    let mut lambda = l;

    for _ in 0..200 {
        let sin_lambda = lambda.sin();
        let cos_lambda = lambda.cos();
        // Keep the north component in a local-difference form and avoid
        // squaring tiny angular displacements before the norm.
        let north = sin_delta_u + 2.0 * sin_u1 * cos_u2 * (0.5 * lambda).sin().powi(2);
        let sin_sigma = (cos_u2 * sin_lambda).hypot(north);
        let cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lambda;
        if sin_sigma == 0.0 {
            return (cos_sigma > 0.0).then_some(0.0);
        }
        let sigma = sin_sigma.atan2(cos_sigma);
        let sin_alpha = cos_u1 * cos_u2 * sin_lambda / sin_sigma;
        let cos_sq_alpha = (1.0 - sin_alpha * sin_alpha).max(0.0);
        let cos_2sigma_m = if cos_sq_alpha != 0.0 {
            cos_sigma - 2.0 * sin_u1 * sin_u2 / cos_sq_alpha
        } else {
            0.0 // equatorial line
        };
        let c = f / 16.0 * cos_sq_alpha * (4.0 + f * (4.0 - 3.0 * cos_sq_alpha));
        let lambda_prev = lambda;
        lambda = l
            + (1.0 - c)
                * f
                * sin_alpha
                * (sigma
                    + c * sin_sigma
                        * (cos_2sigma_m
                            + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));
        // Preserve the angular correction relative to short arcs. A fixed
        // absolute tolerance prematurely accepted the uncorrected length.
        let tolerance = 1e-12 * lambda.abs().max(lambda_prev.abs()).min(1.0);
        if (lambda - lambda_prev).abs() <= tolerance {
            let u_sq = cos_sq_alpha * (a * a - b * b) / (b * b);
            let big_a =
                1.0 + u_sq / 16384.0 * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
            let big_b = u_sq / 1024.0 * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
            let delta_sigma = big_b
                * sin_sigma
                * (cos_2sigma_m
                    + big_b / 4.0
                        * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                            - big_b / 6.0
                                * cos_2sigma_m
                                * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                                * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));
            return Some(b * big_a * (sigma - delta_sigma));
        }
    }
    None // failed to converge (near-antipodal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poles_and_equator_are_fixed_points() {
        for lat in [-90.0, 0.0, 90.0] {
            let gc = geodetic_to_geocentric_lat_deg(lat);
            assert!((gc - lat).abs() < 1e-9, "lat {lat} -> {gc}");
        }
    }

    #[test]
    fn geodetic_geocentric_round_trip() {
        for lat in [12.3, 45.0, -67.8, 88.0] {
            let back = geocentric_to_geodetic_lat_deg(geodetic_to_geocentric_lat_deg(lat));
            assert!((back - lat).abs() < 1e-9, "lat {lat} -> {back}");
        }
    }

    #[test]
    fn geocentric_is_smaller_in_northern_midlatitudes() {
        // Geocentric latitude is pulled toward the equator relative to geodetic.
        let gd = 45.0;
        let gc = geodetic_to_geocentric_lat_deg(gd);
        assert!(
            gc < gd && gd - gc > 0.1 && gd - gc < 0.2,
            "diff {}",
            gd - gc
        );
    }

    #[test]
    fn prime_vertical_radius_is_near_semi_major_at_equator() {
        assert!((prime_vertical_radius_m(0.0) - WGS84_A).abs() < 1e-6);
        assert!(prime_vertical_radius_m(45.0) > WGS84_A);
    }

    #[test]
    fn vincenty_coincident_is_zero() {
        assert_eq!(vincenty_distance_m(40.0, -75.0, 40.0, -75.0), Some(0.0));
    }

    #[test]
    fn vincenty_one_degree_of_latitude() {
        // One degree of latitude is about 110.6 km on the WGS84 ellipsoid.
        let d = vincenty_distance_m(40.0, 0.0, 41.0, 0.0).unwrap();
        assert!((d - 111_034.0).abs() < 200.0, "d = {d}");
    }

    #[test]
    fn vincenty_matches_known_long_path() {
        // Approximate distance from near-equator to a mid-latitude point.
        // Flinders Peak to Buninyong (Vincenty's own test pair) is
        // about 54,972.271 m.
        let d = vincenty_distance_m(-37.95103, 144.42487, -37.65282, 143.92649).unwrap();
        assert!((d - 54_972.271).abs() < 1.0, "d = {d}");
    }

    #[test]
    fn vincenty_differs_from_spherical_on_long_paths() {
        use crate::coord::LatLon;
        use crate::polygon::great_circle_distance_m;
        use crate::units::EARTH_RADIUS_M;
        let a = LatLon::new(0.0, 0.0);
        let b = LatLon::new(60.0, 60.0);
        let vin = vincenty_distance_m(0.0, 0.0, 60.0, 60.0).unwrap();
        let sph = great_circle_distance_m(a, b, EARTH_RADIUS_M);
        // They agree to within a fraction of a percent but are not identical.
        let rel = (vin - sph).abs() / vin;
        assert!(rel < 0.01 && rel > 1e-5, "relative diff {rel}");
    }

    #[test]
    fn vincenty_short_equatorial_arc_retains_relative_accuracy() {
        // Below the old absolute lambda cutoff, the initial iterate is
        // accepted before the ellipsoidal flattening correction converges.
        let mut failed = Vec::new();
        for separation in [1e-12_f64, 1e-10, 1e-8, 1e-6, 1e-4] {
            let expected = WGS84_A * separation.to_radians();
            let distance = vincenty_distance_m(0.0, 0.0, 0.0, separation).unwrap();
            if (distance / expected - 1.0).abs() > 1e-9 {
                failed.push((separation, distance, expected));
            }
        }
        assert!(failed.is_empty(), "short equatorial arcs: {failed:?}");
    }

    #[test]
    fn vincenty_antimeridian_aliases_and_pole_identity() {
        assert_eq!(vincenty_distance_m(30.0, -180.0, 30.0, 180.0), Some(0.0));
        assert_eq!(vincenty_distance_m(90.0, 12.0, 90.0, -165.0), Some(0.0));
        let west = 180.0_f64 - 1e-8;
        let east = -180.0_f64 + 1e-8;
        let angle = (180.0 - west) + (east + 180.0);
        let expected = WGS84_A * angle.to_radians();
        let observed = vincenty_distance_m(0.0, west, 0.0, east).unwrap();
        assert!((observed / expected - 1.0).abs() < 1e-9);
        assert!(vincenty_distance_m(0.0, 0.0, 0.0, 180.0).is_none());
    }
    #[test]
    fn vincenty_signed_short_arcs_are_symmetric_and_validated() {
        for separation in [1e-14_f64, 1e-10, 1e-6] {
            let expected = WGS84_A * separation.to_radians();
            for sign in [-1.0, 1.0] {
                let d = vincenty_distance_m(0.0, 0.0, 0.0, sign * separation).unwrap();
                let reversed = vincenty_distance_m(0.0, sign * separation, 0.0, 0.0).unwrap();
                assert!((d / expected - 1.0).abs() < 1e-9);
                assert_eq!(d, reversed);
            }
        }
        assert!(vincenty_distance_m(91.0, 0.0, 0.0, 0.0).is_none());
        assert!(vincenty_distance_m(0.0, f64::INFINITY, 0.0, 0.0).is_none());
    }
    #[test]
    fn adjacent_meridian_latitudes_retain_local_ellipsoid_scale() {
        let mut failures = Vec::new();
        for latitude in [0.125_f64, 12.3, 30.0, 45.0, 80.0, 89.999] {
            let adjacent = f64::from_bits(latitude.to_bits() + 1);
            let e2 = wgs84_e2();
            let sin = latitude.to_radians().sin();
            let meridional_radius = WGS84_A * (1.0 - e2) / (1.0 - e2 * sin * sin).powf(1.5);
            let expected = meridional_radius * (adjacent - latitude).to_radians();
            let forward = vincenty_distance_m(latitude, 15.0, adjacent, 15.0).unwrap();
            let reverse = vincenty_distance_m(adjacent, 15.0, latitude, 15.0).unwrap();
            if (forward / expected - 1.0).abs() > 1e-8 || (reverse / expected - 1.0).abs() > 1e-8 {
                failures.push((latitude, forward, reverse, expected));
            }
        }
        assert!(failures.is_empty(), "adjacent meridian arcs: {failures:?}");
    }

    #[test]
    fn near_pole_east_arcs_use_geodetic_colatitude() {
        let adjacent = f64::from_bits(90.0_f64.to_bits() - 1);
        let mut failures = Vec::new();
        for latitude in [89.99999999, 89.9999999999, adjacent] {
            let colatitude = (90.0 - latitude).to_radians();
            let expected =
                prime_vertical_radius_m(latitude) * colatitude.sin() * 0.0001_f64.to_radians();
            for sign in [-1.0, 1.0] {
                let lat = sign * latitude;
                let forward = vincenty_distance_m(lat, 0.0, lat, 0.0001).unwrap();
                let reverse = vincenty_distance_m(lat, 0.0001, lat, 0.0).unwrap();
                if (forward / expected - 1.0).abs() > 1e-6
                    || (reverse / expected - 1.0).abs() > 1e-6
                {
                    failures.push((lat, forward, reverse, expected));
                }
            }
        }
        assert!(failures.is_empty(), "near-pole east arcs: {failures:?}");
    }

    #[test]
    fn polar_distance_is_longitude_independent_at_the_pole() {
        let adjacent = f64::from_bits(90.0_f64.to_bits() - 1);
        let mut failures = Vec::new();
        for latitude in [89.99999999, 89.9999999999, adjacent] {
            let expected = (90.0 - latitude).to_radians() * prime_vertical_radius_m(90.0);
            for sign in [-1.0, 1.0] {
                for lon in [-180.0, -90.0, 0.0, 90.0, 180.0] {
                    let fwd = vincenty_distance_m(sign * 90.0, 0.0, sign * latitude, lon).unwrap();
                    let rev = vincenty_distance_m(sign * latitude, lon, sign * 90.0, 0.0).unwrap();
                    if (fwd / expected - 1.0).abs() > 1e-8
                        || (rev / expected - 1.0).abs() > 1e-8
                    {
                        failures.push((latitude, sign, lon, fwd, rev, expected));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "polar longitude invariance: {failures:?}");
    }
}
