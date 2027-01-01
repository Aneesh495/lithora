# Spherical residual local regression

This deterministic baseline fits an affine model to station residuals conditioned on the rigid Euler trend. It is not a spherical vector field transport model: the east and north residual components are fitted independently in a shared query-centred coordinate system.

For a unit query position q and unit station position p, let d=atan2(||q×p||, q·p) be the great-circle angle. Let e and n be the query's local east and north unit vectors. The tangent projection has components a=p·e and b=p·n. The spherical logarithm has coordinates

    x = d (a,b) / hypot(a,b).

Coincident points are the origin. At an antipode there is no unique geodesic direction, so exclude that station from the local fit. Unlike subtracting raw latitude and longitude, the mapping is invariant under longitude representation and accounts for curvature near the poles.

Each station carries the Gaussian angular-distance weight w=exp(-d²/(2h²)). Scale the tangent columns by the largest active offset and solve the weighted least-squares problem directly with SVD via numpy.linalg.lstsq:

    min_C || diag(sqrt(w)) [1, x_e/s, x_n/s] C - diag(sqrt(w)) R ||².

The first row of C predicts the residual at the query. Direct weighted least squares avoids squaring the condition number in normal equations. An absolute ridge in radians can distort a narrow neighborhood or make a longitude wrap appear to create a large gradient. When the weighted design has rank below three, use the weighted mean, as the baseline contract specifies. If effectively no nearby stations remain, return the rigid trend alone.

The regression fixtures independently generate station positions by the direct great-circle formula from known tangent offsets and apply a literal affine residual field. They check query predictions across the dateline, near both poles, and under longitude +360° representation. Prior native baseline returned [2.778154, -0.454413] instead of [3.25, -1.4] at the dateline, and approximately [3573.702, 14294.809] instead of [1.920170, 7.680681] for a rank-deficient control. The tests also cover no nearby stations and ambiguous antipodal direction. These are deterministic interpolation checks, not a claim of improved observed geophysical generalization or parallel transport.
