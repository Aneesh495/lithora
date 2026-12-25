"""Spatial evaluation: buffered folds and velocity metrics (L19, L20, G07, G08).

Honest evaluation of a spatial predictor must prevent a test station from
being predicted by a training station sitting a few kilometres away, which
would leak the answer. We build spatially buffered folds: the sphere is
partitioned into blocks, each fold holds out one block for testing, and any
training station within a buffer distance of a test station is dropped. The
buffer is what separates this from ordinary k-fold cross-validation and is
required for the coverage claims to mean anything under spatial correlation.

Metrics reported per fold and aggregated:

* vector RMSE in mm/yr (the Euclidean error of the east/north residual);
* directional error conditional on speed (ignored for near-zero velocities
  where direction is ill defined);
* robust error (median absolute error), less sensitive to a few outliers;
* interval coverage and sharpness when a predictor returns a std;
* error as a function of great-circle distance to the nearest training
  station, which exposes overconfident extrapolation into empty regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral

import numpy as np

from .baselines import great_circle_angles


@dataclass
class Fold:
    """One spatial fold: train and test index arrays into the full network."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    dropped_to_buffer: int


def spatial_block_folds(
    lat: np.ndarray,
    lon: np.ndarray,
    n_folds: int = 5,
    buffer_deg: float = 1.0,
    seed: int = 0,
) -> list[Fold]:
    """Partition stations into ``n_folds`` spatial blocks with a buffer.

    Blocks are formed by k-means-like assignment to random seed centres on the
    sphere (a light, dependency-free clustering). For each fold the test set is
    one block; the train set is every other station *except* those within
    ``buffer_deg`` great-circle degrees of any test station.
    """
    lat = np.asarray(lat, float).reshape(-1)
    lon = np.asarray(lon, float).reshape(-1)
    n = lat.size
    rng = np.random.default_rng(seed)
    centre_idx = rng.choice(n, size=min(n_folds, n), replace=False)
    d_to_centres = great_circle_angles(lat, lon, lat[centre_idx], lon[centre_idx])
    assign = np.argmin(d_to_centres, axis=1)

    buffer_rad = np.radians(buffer_deg)
    folds: list[Fold] = []
    for b in range(len(centre_idx)):
        test_idx = np.where(assign == b)[0]
        if test_idx.size == 0:
            continue
        candidate_train = np.where(assign != b)[0]
        d = great_circle_angles(lat[candidate_train], lon[candidate_train], lat[test_idx], lon[test_idx])
        keep = d.min(axis=1) > buffer_rad
        train_idx = candidate_train[keep]
        folds.append(
            Fold(
                train_idx=train_idx,
                test_idx=test_idx,
                dropped_to_buffer=int((~keep).sum()),
            )
        )
    return folds


@dataclass
class VelocityMetrics:
    vector_rmse: float
    median_abs_error: float
    mean_direction_error_deg: float
    coverage_1sigma: float | None = None
    mean_sharpness: float | None = None
    n: int = 0
    error_vs_distance: list[tuple[float, float]] = field(default_factory=list)


def velocity_metrics(
    pred_en: np.ndarray,
    true_en: np.ndarray,
    std_en: np.ndarray | None = None,
    dist_to_train_rad: np.ndarray | None = None,
    speed_floor_mm_yr: float = 1.0,
) -> VelocityMetrics:
    """Compute velocity error metrics for one test set."""
    pred = np.asarray(pred_en, float).reshape(-1, 2)
    true = np.asarray(true_en, float).reshape(-1, 2)
    if pred.shape != true.shape:
        raise ValueError("predictions must match the observed station count")
    std = None if std_en is None else np.asarray(std_en, float).reshape(-1, 2)
    if std is not None and std.shape != true.shape:
        raise ValueError("uncertainties must match the observed station count")
    dist = None if dist_to_train_rad is None else np.asarray(dist_to_train_rad, float).reshape(-1)
    if dist is not None and dist.size != true.shape[0]:
        raise ValueError("expected one distance per station")
    err = pred - true
    per_station = np.linalg.norm(err, axis=1)
    rmse = float(np.sqrt(np.mean(per_station**2)))
    mae = float(np.median(per_station))

    # Directional error only where the true speed is above the floor.
    speed = np.linalg.norm(true, axis=1)
    mask = speed > speed_floor_mm_yr
    if mask.any():
        dot = np.sum(pred[mask] * true[mask], axis=1)
        pn = np.linalg.norm(pred[mask], axis=1) * speed[mask]
        cos = np.clip(dot / np.maximum(pn, 1e-12), -1, 1)
        dir_err = float(np.degrees(np.mean(np.arccos(cos))))
    else:
        dir_err = float("nan")

    coverage = sharpness = None
    if std is not None:
        within = np.abs(err) <= std
        coverage = float(np.mean(within))
        sharpness = float(np.mean(std))

    evd: list[tuple[float, float]] = []
    if dist is not None:
        d_deg = np.degrees(dist)
        order = np.argsort(d_deg)
        # Bin into quartiles of distance and report mean error per bin.
        bins = np.array_split(order, 4)
        for bi in bins:
            if bi.size:
                evd.append((float(np.mean(d_deg[bi])), float(np.mean(per_station[bi]))))

    return VelocityMetrics(
        vector_rmse=rmse,
        median_abs_error=mae,
        mean_direction_error_deg=dir_err,
        coverage_1sigma=coverage,
        mean_sharpness=sharpness,
        n=pred.shape[0],
        error_vs_distance=evd,
    )


def distance_to_training(lat_q, lon_q, lat_t, lon_t) -> np.ndarray:
    """Great-circle distance (radians) from each query to its nearest train."""
    d = great_circle_angles(lat_q, lon_q, lat_t, lon_t)
    return d.min(axis=1)


def fold_error_summary(rows: list[tuple[int, int, float]]) -> dict:
    """Retain station-weighted and equal-fold error with worst-fold support.

    Each row is (fold index, observed station count, vector RMSE). Folds
    must be disjoint held-out groups; callers supply those counts here.
    The weighting describes sampled stations/folds, not population risk.
    """
    if not rows:
        raise ValueError("at least one evaluated fold is required")
    seen = set()
    normalized = []
    for fold, n, rmse in rows:
        if (not isinstance(fold, Integral) or isinstance(fold, bool) or fold < 0
                or fold in seen or not isinstance(n, Integral) or isinstance(n, bool)
                or n < 1 or not math.isfinite(rmse) or rmse < 0):
            raise ValueError("invalid fold error or support")
        seen.add(fold)
        normalized.append((int(fold), int(n), float(rmse)))
    total = sum(n for _, n, _ in normalized)
    worst = max(normalized, key=lambda v: (v[2], -v[0]))
    scale = worst[2]
    if scale == 0:
        pooled = balanced = 0.0
    else:
        pooled = scale * math.sqrt(math.fsum(n/total*(r/scale)**2 for _,n,r in normalized))
        balanced = scale * math.sqrt(math.fsum((r/scale)**2 for _,_,r in normalized)/len(normalized))
    return {
        "station_pooled_rmse": pooled,
        "balanced_fold_rmse": balanced,
        "worst_fold": {"fold": worst[0], "stations": worst[1], "rmse": worst[2]},
        "total_stations": total,
        "n_folds": len(normalized),
    }


def fold_rank_stability(models: dict[str, list[tuple[int, int, float]]]) -> dict:
    """Compare competing predictors on identical held-out folds.

    A station-weighted winner may depend on one densely sampled region.
    Report exact numerical ties, and recompute the pooled score with each
    entire fold excluded. This is a sensitivity audit, not a significance test.
    """
    if not models:
        return {"all_stations": None, "equal_folds": None,
                "leave_one_fold_out": [], "winner_changes": []}
    summaries = {name: fold_error_summary(rows) for name, rows in models.items()}
    supports = [{int(fold): int(n) for fold, n, _ in rows} for rows in models.values()]
    if any(support != supports[0] for support in supports[1:]):
        raise ValueError("model rankings need identical fold identities and station supports")

    def winners(values):
        best = min(values.values())
        return sorted(name for name, score in values.items() if score == best)

    pooled = {name: summary["station_pooled_rmse"] for name, summary in summaries.items()}
    balanced = {name: summary["balanced_fold_rmse"] for name, summary in summaries.items()}
    full_winners = winners(pooled)
    exclusions = []
    support = supports[0]
    if len(support) > 1:
        for omitted in sorted(support):
            values = {name: fold_error_summary([row for row in rows if row[0] != omitted])["station_pooled_rmse"]
                      for name, rows in models.items()}
            exclusions.append({"omitted_fold": omitted, "omitted_stations": support[omitted],
                               "pooled_rmse": values, "winners": winners(values)})
    return {"all_stations": {"pooled_rmse": pooled, "winners": full_winners},
            "equal_folds": {"balanced_rmse": balanced, "winners": winners(balanced)},
            "leave_one_fold_out": exclusions,
            "winner_changes": [row["omitted_fold"] for row in exclusions if row["winners"] != full_winners]}
