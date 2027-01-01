# Correlated station noise in the residual Gaussian process

Let r_i be the two-component observed velocity minus a fitted rigid Euler field at station i. The residual prior has independent east and north components, each with scalar covariance k(i,j)=s² exp(-||u_i-u_j||²/(2ℓ²)), using unit Cartesian positions u. Measurement noise is a block diagonal matrix D with a symmetric positive semidefinite 2x2 covariance at each station. A positive eigenvalue floor preserves the covariance axes and replaces only unresolved variance. The rigid fit uses the regularized station weights when supplied.

With station-major order, the training matrix is K = Gram ⊗ I₂ + D. Its positive definite factor L gives alpha = L⁻ᵀL⁻¹r. The cross matrix C at query stations uses the same scalar kernel and I₂. The posterior residual mean is C alpha and each query's marginal covariance is s²I₂ - V_qᵀV_q, where V=L⁻¹Cᵀ. The observation convention adds the mean regularized station covariance; setting include_observation_noise=False returns the conditional latent marginal. These are per-query blocks, not a joint covariance across all queries. The conditional model does not integrate uncertainty in the fitted Euler trend or parallel-transport tangent directions between stations.

If every D_i is scalar times the identity, the two components share the same n×n Cholesky, and the result is exactly equivalent to the general interleaved block posterior. Otherwise the factor is 2n×2n. Factorization costs O(n³) and memory O(n²); the full block path has about eight times the nominal dense-factorization work and four times the matrix storage, so the exact model remains bounded to spatial folds. Reuse the triangular factor for means and variances: each query covariance calculation takes O(n²), not a fresh generic factorization. No fitted timing or calibrated field-accuracy claim follows from these algebraic controls.

The regression builds the interleaved Gram matrix by literal station/component loops and direct dense solves, including a dateline fixture with unequal and signed cross-covariances, isotropic heteroscedastic agreement, latent/observation separation, rank-one floor, and invalid covariance controls. The old scalar averaging path disagreed in all six tested mean components with a maximum absolute difference of 1.91946844 mm/yr on this synthetic fixture. No field data or model calibration claim.

## Bounded training-only selection

For residual vector r and covariance C after fitting the rigid trend, score each candidate (ℓ,s) by −½(rᵀC⁻¹r + log det C + 2n log(2π)). The same Cholesky yields the quadratic form and log determinant; the isotropic shared-factor case contributes twice its scalar log determinant. This is conditional on the trend and is not a likelihood integrated over Euler parameters. Evaluate at most sixteen distinct positive finite parameter pairs, with deterministic sorted tie resolution. No test-station velocities enter the fit or selection. The spatial-evaluate CLI accepts optional comma-separated `--gp-length-scales` and `--gp-signal-stds`; it emits all scores and the selected parameters per training fold and preserves fixed default behavior without those flags. The native Python test compares every score to a direct dense log-determinant/solve oracle and verifies exact fold training rows through the CLI.


## Common physical-unit scaling

If every observed velocity and its standard uncertainties are multiplied
by a positive factor a, the station covariance and latent signal variance
are multiplied by a². The conditional rigid fit has the same relative
weights, the predicted velocities scale by a, the posterior marginal
covariance scales by a², and the conditional log likelihood changes by
-2n log(a) for n stations. An added fixed numerical covariance violates
this invariance when the physical variances are small.

Station symmetry and positive-semidefinite checks now use each block's
own magnitude, and the Euler weight inversion tests the determinant in
normalized units. The positive measurement floor remains a specified
physical variance. The GP factors K / max(diag(K)), then restores the
square-root covariance scale; no unconditional absolute jitter is
added. A matrix that cannot be factored at the represented scale reports
a numerical failure instead of silently changing the noise model.
Posterior negative-edge roundoff is likewise bounded relative to the
signal variance. Tests compare both isotropic and correlated posterior
means, covariance blocks and log likelihood under 1e-6 and 1e6 common
scaling, and reject materially invalid tiny station matrices. Dense
reference tests construct the stated covariance directly without a
hidden numerical covariance term.
