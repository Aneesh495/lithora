"""Tests for the uncertainty budget."""

import numpy as np
from decimal import Decimal, localcontext

from lithora.uncertainty import additive_std_bounds, budget, distance_term, ensemble_spread


def test_ensemble_spread_zero_for_identical_members():
    preds = np.tile([2.0, -1.0], (5, 1))
    assert ensemble_spread(preds) == 0.0


def test_ensemble_spread_positive_for_varied_members():
    preds = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0]])
    assert ensemble_spread(preds) > 0.0


def test_distance_term_grows_with_distance():
    near = distance_term(0.0, np.radians(3.0), 0.3, 1.0)
    far = distance_term(np.radians(9.0), np.radians(3.0), 0.3, 1.0)
    assert near == 0.3
    assert far > near
    # 9 degrees at 3-degree scale with growth 1 -> 0.3 + 3.0 = 3.3
    assert abs(far - 3.3) < 1e-9


def test_budget_does_not_sum_without_independence():
    preds = np.array([[1.0, 0.0], [2.0, 0.0]])
    b = budget(0.5, preds, dist_to_train_rad=np.radians(3.0), assume_independent=False)
    # Combined is the max component, not the quadrature sum.
    assert b.combined == max(b.aleatoric, b.epistemic_ensemble, b.epistemic_distance)
    assert not b.independent_assumed


def test_budget_quadrature_when_independent_asserted():
    preds = np.array([[1.0, 0.0], [2.0, 0.0]])
    b = budget(0.5, preds, dist_to_train_rad=0.0, assume_independent=True)
    expected = np.sqrt(b.aleatoric**2 + b.epistemic_ensemble**2 + b.epistemic_distance**2)
    assert abs(b.combined - expected) < 1e-9
    assert b.independent_assumed


def test_aleatoric_and_epistemic_kept_separate():
    preds = np.array([[5.0, 0.0], [5.0, 0.0]])  # zero ensemble spread
    b = budget(2.0, preds, dist_to_train_rad=0.0)
    # Aleatoric is reported independently of the (zero) epistemic spread.
    assert b.aleatoric == 2.0
    assert b.epistemic_ensemble == 0.0


def test_rejects_malformed_and_nonfinite_predictions():
    for predictions in (np.ones((2, 3)), np.ones(4), np.array([[np.nan, 1.0]]),
                        np.array([[1.0, np.inf], [2.0, 3.0]])):
        with np.testing.assert_raises(ValueError):
            ensemble_spread(predictions)


def test_invalid_uncertainty_inputs_rejected():
    preds = np.array([[1.0, 2.0], [2.0, 3.0]])
    for value in (-1.0, np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            budget(value, preds, 0.0)
    for args in ((-1, 1, 0, 1), (1, 0, 0, 1), (1, -1, 0, 1),
                 (1, 1, -1, 1), (1, 1, 0, -1), (np.nan, 1, 0, 1),
                 (1, np.inf, 0, 1)):
        with np.testing.assert_raises(ValueError):
            distance_term(*args)

def test_large_finite_ensemble_has_finite_spread():
    predictions = np.array([[1e300, 1e300], [-1e300, -1e300]])
    assert np.isclose(ensemble_spread(predictions) / 1e300, 1.0)

def test_component_scaling_preserves_small_variations():
    predictions = np.array([[1e300, 1e-100], [1e300, -1e-100]])
    assert np.isclose(ensemble_spread(predictions) / 1e-100, 0.5)

def _decimal_spread(predictions):
    with localcontext() as ctx:
        ctx.prec = 1100
        components = []
        for col in predictions.T:
            values = [Decimal.from_float(float(x)) for x in col]
            mean = sum(values) / len(values)
            components.append((sum((x - mean) ** 2 for x in values) / len(values)).sqrt())
        return float(sum(components) / 2)


def test_ensemble_spread_matches_centered_oracle_at_both_exponent_extremes():
    high = 1e308
    adjacent = np.nextafter(high, np.inf)
    tiny = np.nextafter(0.0, 1.0)
    cases = [
        np.array([[high, high], [adjacent, adjacent]]),
        np.array([[0.0, 0.0], [2 * tiny, 2 * tiny]]),
        np.array([[high, 0.0], [adjacent, 2 * tiny], [high, tiny]]),
        np.array([[np.finfo(float).max, 0.0], [-np.finfo(float).max, 0.0]]),
    ]
    actual = [ensemble_spread(case) for case in cases]
    expected = [_decimal_spread(case) for case in cases]
    print("ensemble spread observed:", actual, "decimal:", expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

def test_unknown_correlation_is_not_a_conservative_joint_std():
    # Three perfectly correlated zero-mean errors attain the norm sum.
    sample = np.array([-1.0, 1.0])
    components = np.array([2.0, 3.0, 5.0])
    actual = np.std(sum(scale * sample for scale in components))
    assert actual == 10.0 > max(components)
    assert additive_std_bounds(components) == (0.0, 10.0)
    assert additive_std_bounds(np.array([7.0, 2.0, 1.0])) == (4.0, 10.0)
    b = budget(0.5, np.array([[1.0, 0.0], [2.0, 0.0]]), 0.0)
    assert b.combination_method == "dominant-component-heuristic"
    independent = budget(0.5, np.array([[1.0, 0.0], [2.0, 0.0]]), 0.0, assume_independent=True)
    assert independent.combination_method == "independent-quadrature"
    for invalid in ([], [-1.0], [np.inf], [np.finfo(float).max, np.finfo(float).max]):
        with np.testing.assert_raises(ValueError):
            additive_std_bounds(np.array(invalid))
