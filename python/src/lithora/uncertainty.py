"""Uncertainty budget: separating the sources of velocity error (L18).

A plate-motion prediction carries error from several distinct sources, and
adding them as independent variances is only valid when they are actually
independent, which they often are not. This module makes the budget explicit
and keeps two categorically different kinds of uncertainty separate:

* Heteroscedastic (aleatoric) noise: the per-station measurement uncertainty,
  which varies by station and is reported by the data product. It does not
  shrink with more model capacity.
* Epistemic uncertainty: the model's ignorance, which grows away from data and
  can shrink with more or better-placed stations. We estimate it from the
  spread across an ensemble of independently seeded models and from the
  distance to the nearest training station.

The budget function returns the components separately and a combined estimate,
and it refuses to simply sum components that the caller has not asserted are
independent. This directly supports the heteroscedastic-versus-epistemic
separation the report requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


@dataclass
class UncertaintyBudget:
    """Separated uncertainty components for a prediction, all in mm/yr.

    aleatoric:
        Per-component measurement noise std (heteroscedastic).
    epistemic_ensemble:
        Std across an ensemble of independently seeded predictions.
    epistemic_distance:
        A distance-to-network term that grows with how far the query is from
        the training stations.
    combined:
        Quadrature under the explicit independence assumption, or otherwise
        the dominant-component heuristic (not a calibrated joint standard
        deviation and not an upper bound under unknown correlation).
    independent_assumed:
        Whether quadrature combination was used.
    """

    aleatoric: float
    epistemic_ensemble: float
    epistemic_distance: float
    combined: float
    independent_assumed: bool

    @property
    def combination_method(self) -> str:
        return "independent-quadrature" if self.independent_assumed else "dominant-component-heuristic"


def additive_std_bounds(components: np.ndarray) -> tuple[float, float]:
    """Conditional covariance-free bounds for an additive centered error.

    If these are actual marginal standard deviations of additive random
    errors, the norm triangle and reverse-triangle inequalities give
    max(0, largest - sum(others)) <= std(sum(errors)) <= sum(components).
    No independence is required. The budget's distance heuristic is not
    a measured marginal deviation, so these bounds are not automatically
    a calibrated budget interval. Return representable binary64 endpoints.
    """
    values = np.asarray(components, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("additive components must be finite nonnegative standard deviations")
    index = int(np.argmax(values))
    largest = float(values[index])
    others = [float(value) for i, value in enumerate(values) if i != index]
    try:
        upper = math.fsum(map(float, values))
        lower = max(0.0, math.fsum([largest, *(-value for value in others)]))
    except OverflowError as error:
        raise ValueError("additive standard deviation bounds are not finite") from error
    return lower, upper


def ensemble_spread(predictions: np.ndarray) -> float:
    """Std across an ensemble of predictions for one query.

    ``predictions`` has shape ``(n_members, 2)`` (east, north per member). We
    report the mean per-component standard deviation across members, which is
    the epistemic spread the ensemble exposes.
    """
    preds = np.asarray(predictions, float)
    if preds.ndim != 2 or preds.shape[1] != 2 or not np.all(np.isfinite(preds)):
        raise ValueError("predictions must be a finite (n_members, 2) array")
    if preds.shape[0] < 2:
        return 0.0
    # Exact binary scaling retains representable adjacent normal values;
    # subtract an anchor before averaging to preserve their small residual.
    peak, exponent = np.frexp(np.max(np.abs(preds), axis=0))
    with np.errstate(under="ignore"):
        unit = np.ldexp(preds, -exponent)
        residual = unit - unit[0]
        centered = residual - residual.mean(axis=0)
        spread = np.sqrt(np.mean(centered * centered, axis=0))
        # Population deviation cannot exceed the component's maximum absolute
        # value. Enforce that mathematical bound before restoring its scale.
        spread = np.minimum(spread, peak)
        mantissa, relative_exponent = np.frexp(spread)
        nonzero = mantissa != 0
        if not np.any(nonzero):
            return 0.0
        actual_exponent = exponent[nonzero] + relative_exponent[nonzero]
        common_exponent = int(np.max(actual_exponent))
        # Average in a common scale before rounding back to binary64. Two
        # minimum-subnormal deviations must not each be halved to zero.
        mean_scaled = np.sum(np.ldexp(mantissa[nonzero], actual_exponent - common_exponent)) / 2.0
        return float(np.ldexp(mean_scaled, common_exponent))


def distance_term(dist_to_train_rad: float, scale_rad: float, floor: float, growth: float) -> float:
    """An epistemic term that grows with distance to the training network.

    It starts at ``floor`` mm/yr at zero distance and increases by ``growth``
    mm/yr per ``scale_rad`` of great-circle distance. This is a transparent,
    monotone model of extrapolation uncertainty, not a learned calibration; it
    is labelled as such; it is not a measured or guaranteed lower bound
    on epistemic error.
    """
    values = np.asarray([dist_to_train_rad, scale_rad, floor, growth], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or scale_rad <= 0:
        raise ValueError("distance, floor and growth must be finite and nonnegative; scale must be positive")
    distance, scale, intercept, slope = map(float, values)
    if distance == 0.0 or slope == 0.0:
        return intercept
    # Exactly evaluate the four represented binary64 inputs as rationals;
    # neither distance/scale nor slope*distance is necessarily representable
    # on its own. Round once, after the positive sum, to binary64.
    d, s, f, g = map(Fraction.from_float, (distance, scale, intercept, slope))
    try:
        result = float(f + g * d / s)
    except OverflowError as error:
        raise ValueError("distance uncertainty is not finite") from error
    if not math.isfinite(result):
        raise ValueError("distance uncertainty is not finite")
    return result


def budget(
    aleatoric_mm_yr: float,
    ensemble_predictions: np.ndarray,
    dist_to_train_rad: float,
    distance_scale_deg: float = 3.0,
    distance_floor: float = 0.3,
    distance_growth: float = 1.0,
    assume_independent: bool = False,
) -> UncertaintyBudget:
    """Assemble the uncertainty budget from its separated sources."""
    if not np.isfinite(aleatoric_mm_yr) or aleatoric_mm_yr < 0:
        raise ValueError("aleatoric uncertainty must be finite and nonnegative")
    epi_ens = ensemble_spread(ensemble_predictions)
    epi_dist = distance_term(
        dist_to_train_rad, np.radians(distance_scale_deg), distance_floor, distance_growth
    )
    comps = np.array([aleatoric_mm_yr, epi_ens, epi_dist])
    if assume_independent:
        combined = float(np.hypot.reduce(comps))
        if not np.isfinite(combined):
            raise ValueError("combined uncertainty is not finite")
    else:
        # Without an independence assumption, do not sum variances; use the
        # dominant component as an explicit heuristic, not a joint upper bound.
        combined = float(np.max(comps))
    return UncertaintyBudget(
        aleatoric=float(aleatoric_mm_yr),
        epistemic_ensemble=epi_ens,
        epistemic_distance=epi_dist,
        combined=combined,
        independent_assumed=assume_independent,
    )
