"""Validated simultaneous inference for independent observations on the sphere.

The user must specify the grid and unit order before inspecting the observations.
Identifiers declare sampling ancestry; coordinates alone cannot establish it.
The theorem applies to iid units with equal weights after duplicate labels have
been combined. Observation-dependent weights are outside this procedure.
"""
import math

import numpy as np

import heat_profile as _heat


def _scalar(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        value = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return float(value)


def _grid(times, angles):
    if (times is None) == (angles is None):
        raise ValueError("provide exactly one of times or angles")
    name, supplied = ("times", times) if times is not None else ("angles", angles)
    if np.iscomplexobj(supplied):
        raise ValueError(f"{name} must contain real values")
    try:
        grid = np.atleast_1d(np.asarray(supplied, dtype=float))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonempty one-dimensional positive grid") from exc
    if grid.ndim != 1 or grid.size == 0 or grid.size > 1000:
        raise ValueError("the scale grid must contain between 1 and 1000 values")
    if np.any(~np.isfinite(grid)) or np.any(grid <= 0):
        raise ValueError(f"{name} must contain finite positive values")
    if angles is not None:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            grid = _heat.time_grid(grid)
        if np.any(~np.isfinite(grid)) or np.any(grid <= 0):
            raise ValueError("angles must convert to finite positive diffusion times")
    return grid.copy()


def _ordered_ids(ids):
    """Encode first appearance, so sorting identifiers cannot alter pairing."""
    positions, ordered, codes = {}, [], []
    for identifier in ids:
        if isinstance(identifier, np.generic):
            identifier = identifier.item()
        if not isinstance(identifier, (str, int, float)):
            raise ValueError("unit identifiers must be strings or finite real numbers")
        if isinstance(identifier, str):
            if not identifier.strip():
                raise ValueError("unit identifiers cannot be empty")
        elif isinstance(identifier, float) and not math.isfinite(identifier):
            raise ValueError("unit identifiers cannot be missing or nonfinite")
        if identifier not in positions:
            positions[identifier] = len(ordered)
            ordered.append(identifier)
        codes.append(positions[identifier])
    return np.asarray(codes, dtype=int), np.asarray(ordered, dtype=object)


def paired_inference(
    X,
    *,
    unit_ids=None,
    weights=None,
    observation_independent_weights=False,
    times=None,
    angles=None,
    delta=0.05,
    multiplicative_tolerance=1.5,
    tol=1e-10,
):
    """Report simultaneous intervals on a prespecified finite scale grid.

    Parameters
    ----------
    X : array-like, shape (labels, 3)
        Finite unit vectors. The core's numerical envelope accounts for its
        documented radial-projection and floating-point tolerances.
    unit_ids : one-dimensional sequence
        Explicit independent-unit identifiers. Repeated labels of the same
        unchanged observation share an identifier. Coincident independent
        observations must have different identifiers. Zero-weight labels are
        removed. Remaining units retain their order of first appearance.
    weights : optional one-dimensional sequence
        Nonnegative normalized label weights; defaults to equal label weights.
        Aggregated unit weights must be equal within relative tolerance 1e-12.
        Split labels therefore need weights that preserve their unit's mass.
    observation_independent_weights : bool
        Must explicitly be True. This is a declaration about the sampling design,
        not a property that can be inferred from the supplied numerical weights.
    times, angles : scalar or one-dimensional sequence
        Supply exactly one. Times are positive diffusion times; angles are the
        positive parameter sqrt(8t), in degrees. Neither grid nor pairing order
        may be selected by inspecting the sampled values.
    delta : float
        Simultaneous failure probability, with 1e-12 <= delta < 1.
    multiplicative_tolerance : float
        Desired factor greater than one for selected effective-number reports.
    tol : float
        Analytic heat-series tolerance in (0, 1). The production evaluator
        supports at most degree 256; unsupported fine scales are rejected.

    Returns
    -------
    dict
        The core band keys (lower, upper, N_lower, N_upper, N_report, selected,
        failure, center, radius), plus grid, numerical envelopes, and unit/pair
        metadata. ``center`` is the incomplete, disjoint-pair power estimate,
        not the complete off-diagonal estimator. ``N_report`` is certified only
        where ``selected`` is True. An odd final unit is unused for inference.

    Notes
    -----
    This wrapper validates declarations and representation, not actual iid
    sampling. Dependence, informative weighting, or a data-chosen pairing order
    cannot be repaired by assigning different identifiers. Full-U point estimates
    remain available separately through heat_profile.profile.
    """
    if unit_ids is None:
        raise ValueError("paired inference requires explicit independent-unit identifiers")
    if not isinstance(observation_independent_weights, (bool, np.bool_)) or not observation_independent_weights:
        raise ValueError("declare observation_independent_weights=True for inference")
    delta = _scalar(delta, "delta")
    factor = _scalar(multiplicative_tolerance, "multiplicative_tolerance")
    tol = _scalar(tol, "tol")
    if not 1e-12 <= delta < 1:
        raise ValueError("delta must satisfy 1e-12 <= delta < 1")
    if factor <= 1:
        raise ValueError("multiplicative_tolerance must be greater than one")
    if not 0 < tol < 1:
        raise ValueError("tol must lie in (0, 1)")
    grid = _grid(times, angles)
    # Reject unsupported resolutions before any pairwise work or long cutoff loop.
    tmin = float(np.min(grid))
    if tmin < 1 / (2 * 256 + 1) ** 2 or _heat.tail_bound(tmin, 256) > tol:
        raise ValueError("requested grid and tolerance require degree above 256")

    try:
        ids = np.asarray(unit_ids, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("provide one scalar identifier per label") from exc
    if np.iscomplexobj(X) or (weights is not None and np.iscomplexobj(weights)):
        raise ValueError("coordinates and weights must be real")
    X, weights, ids = _heat.validate(X, weights, ids)
    codes, ordered_ids = _ordered_ids(ids)
    units, unit_weights = _heat.independent_units(
        X, weights, codes, deterministic_weights=True
    )
    n = len(units)
    pairs = n // 2
    if not 2 <= pairs <= 10**6:
        raise ValueError("paired inference requires 4 to 2000001 positive independent units")
    if not np.allclose(unit_weights, 1 / n, rtol=1e-12, atol=0):
        raise ValueError("paired inference requires equal weights after unit aggregation")

    values, diagonal, error, degree = _heat.paired_kernels(units, grid, tol)
    band = _heat.paired_values_band(
        values, diagonal, error, delta=delta, log_tolerance=math.log(factor)
    )
    band.update(
        times=grid,
        units=n,
        labels=len(X),
        pairs=pairs,
        unit_ids=ordered_ids,
        pair_ids=ordered_ids[:2 * pairs].reshape(pairs, 2),
        unused_unit_id=ordered_ids[-1] if n % 2 else None,
        unit_weights=unit_weights,
        c=diagonal,
        error=error,
        degree=degree,
        delta=delta,
        multiplicative_tolerance=factor,
    )
    return band
