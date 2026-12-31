# Local strain-rate estimation

The existing local model fits two horizontal velocity components separately
in a small-angle tangent-plane approximation. For a query latitude and
longitude, form east displacement using the shortest signed longitude
difference in [-180,180) times cos(query latitude), and north displacement
from latitude difference. Multiplication by Earth radius gives metres.
The same longitude difference is used in the CLI neighborhood mask, so
the dateline is not a discontinuity of the selected observations.

A Gaussian bandwidth b (radians) defines weights w_i from great-circle
angles. Scale horizontal displacements by L = R b and form dimensionless
columns 1, x/L, y/L. Solve the weighted least squares problem directly:

```
min_C || diag(sqrt(w)) (X C - V) ||_F^2.
```

The SVD least-squares implementation avoids formation of normal equations,
which squares the condition number. The spatial coefficients divided by L
are the velocity gradient in (mm/yr)/m. The symmetric gradient multiplied
by 10^6 reports nanostrain/yr. A rank below three means no identifiable 2D
affine gradient; the backward-compatible zero fields are explicitly marked
estimable=false rather than represented as a measured zero tensor.
The maximum extension direction is an unoriented axis, with azimuth east
of north in [0,180); a zero spectral gap has no unique axis.

This remains a local planar fit to east/north velocity components, not a
global spherical covariant tensor or a measurement uncertainty calibration.
The direct tests use independently constructed synthetic affine fields
encoded on either side of the antimeridian and at a small physical scale,
a collinear geometry, and the CLI neighborhood selection. They do not
assert the same accuracy for noisy or large-area real GNSS measurements.
