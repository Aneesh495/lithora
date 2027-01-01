# Uncertainty calibration

A prediction without a trustworthy uncertainty is only half a result. This note
reports where Lithora's uncertainty holds and, more importantly, where it does
not.

## What we measure

For the Gaussian-process residual model, which returns a predictive standard
deviation, we check interval coverage: the fraction of held-out velocity
components that fall within one predicted standard deviation of the truth. A
well-calibrated 1-sigma interval covers about 68 percent. We measure this on
the spatially buffered folds, not on the training stations, because coverage on
training data is meaningless.

## The finding: overconfidence under spatial structure

On the California transform margin the GP's mean 1-sigma coverage is about
0.09, far below the nominal 0.68. The GP is badly overconfident there. The
reason is structural and worth stating plainly: the squared-exponential kernel
assumes a smooth stationary field, but a transform margin has a sharp velocity
gradient across the fault. Held-out stations across the buffer from their
nearest training neighbours sit in exactly the regime the kernel underestimates,
so the intervals are too tight.

This is the concrete form of a general warning: coverage guarantees that rely
on exchangeability do not transfer automatically to a new region with different
covariate structure. A model calibrated on a dense interior network will be
overconfident when asked about a sparsely sampled or strongly deforming margin.
Lithora measures this rather than assuming it away.

## Heteroscedastic versus epistemic

Two different uncertainties are in play and must not be merged. Heteroscedastic
noise is the per-station measurement uncertainty, which the GP absorbs through
the observation-noise term. Epistemic uncertainty is the model's ignorance away
from data, which the GP expresses as growing predictive variance far from
training stations. The error-versus-distance-to-network metric in the evaluator
exposes the epistemic part directly: error grows with distance to the nearest
training station, and a model whose intervals do not grow correspondingly is
overconfident in empty regions.

## Implication for claims

Because of the measured overconfidence, Lithora does not claim calibrated
prediction regions hold uniformly. It reports coverage by region and flags the
margin as a region where the intervals fail. A deep-ensemble treatment across
seeds (the learned model supports at least three independent seeds) is the route
to a more honest epistemic band, and the seed spread reported in note 11 is a
first look at that variance.

## Reproduce

```
python -m lithora.cli spatial-evaluate --frame IGS14 --region cal
```

## Ensemble spread and unknown dependence

For each horizontal component and n ensemble members, the reported
population standard deviation uses denominator n, then the east and north
deviations are averaged. A binary power-of-two scale keeps the largest
member bounded; subtracting a member anchor before the mean avoids
losing adjacent large values. The centered squared deviations are taken
in that bounded scale. Each component's deviation is represented as
mantissa and exponent, and the mean of the two components is formed at
their common exponent before one final binary64 rounding. This avoids
halving two minimum-subnormal deviations separately to zero. The
calculation is O(n) time and working storage for two components, and
a decimal oracle checks adjacent large, subnormal, mixed-scale and
finite extreme cases. It is not a prediction-calibration claim.

If E_i are genuinely additive centered random errors with marginal
standard deviations s_i, the L2 norm triangle inequality gives
std(sum E_i) <= sum s_i, and the reverse triangle inequality gives
std(sum E_i) >= max(0, max s_i - sum of the other s_i).
For equal perfectly positively correlated errors, the upper bound is
attained. The maximum component alone is therefore not a conservative
joint upper bound. The existing nonindependent budget deliberately keeps
that maximum as a labeled dominant-component heuristic. Independent
quadrature is available only under the explicit independence assumption.
The optional additive-bounds function is conditional on actual marginal
standard deviations; Lithora's distance-to-network heuristic is not a
measured marginal standard deviation and does not acquire calibration
from the algebra. No spatial coverage result has changed.

The distance component\'s affine formula is evaluated over the exact binary64
input values as rational numbers and rounded once after the nonnegative sum.
A standalone distance/scale or growth*distance intermediate can overflow or
underflow even when the final affine value is representable. The exact scalar
calculation keeps those cases finite and rejects genuinely unrepresentable
results; a separate high-precision decimal oracle includes zero growth,
subnormal values, extreme scale and an ordinary great-circle example. This
preserves the model\'s mathematical formula, not its calibration. The work is
bounded by the exponent span of four scalar binary64 inputs.
