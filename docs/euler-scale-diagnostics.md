# Scale-safe Euler-pole diagnostics

The linear inverse fit estimates the three rotation-vector components
in rad/Myr. The axis direction and angular rate use ||omega||₂. Direct
sum-of-squares may overflow for large finite axes or underflow to zero
for small finite axes. A scaled hypot preserves the magnitude when the
true norm is representable; divide the components by that norm before
computing latitude and longitude. The rate in deg/Myr is the norm
times 180/pi.

For a weighted whitened residual vector r, the residual RMS is
s * ||r/s||₂ / sqrt(dof), s=max |r_i|, with exactly zero handled
separately. Dividing by the square-root degrees of freedom before
restoring s avoids an intermediate norm overflow. The existing
normalized covariance whitening scale is restored afterwards.

The controls include synthetic axes near 1e-200 and 1e160 with
nondegenerate station geometry, and deliberately nonzero tiny
residuals. These are representational stress cases, not realistic
geodetic magnitudes. The fitted components, pole direction and
rate are compared to the independently generated velocity model;
the residual RMS is checked against a scaled hypot reference.
This does not extend calibrated covariance to unrepresentable values.
