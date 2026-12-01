# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1"]
# ///
"""Compare three simultaneous S² power bands on the same samples."""

import argparse
import csv
from decimal import Decimal, localcontext
import gzip
import json
import math
import os
from pathlib import Path
import platform
import time

# Use the single-threaded numerical libraries of the reported comparison.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy

import heat_profile as heat
from inference import paired_inference


N = 300
REPLICATES = 200
SEED = 379524
ANGLES = (10, 35, 75)
TIMES = heat.time_grid(ANGLES)
DELTA = 0.05
TAIL_TOL = 1e-10
FACTOR = 1.5
LAWS = {"uniform": 0, "vmf": 4}
METHODS = ("complete_relative", "paired_bernstein", "hilbert_ball")
PAIRING_ID = "consecutive_sampling_order"
D = Decimal
ONE = D(1)
ZERO = D(0)
# As in paired_values_band, guard Decimal90 operations on this bounded grid.
GUARD = D("1e-40")
UNIT_ROUNDOFF = D.from_float(2.0**-53)


def outward(value, direction):
    """Convert a guarded Decimal endpoint to binary64, outwards."""
    return math.nextafter(float(value), direction)


def complete_band(mean, eta, bplus, n, chebyshev_factor):
    """Intersect the centered quadratic and constant-relative Chebyshev sets."""
    u = max(ONE, min(bplus, mean))

    def residual(a):
        variance = (
            4 * (a - ONE) * (bplus - a) / n
            + 2 * a * (bplus - a) / (n * (n - 1))
        )
        deviation = max(ZERO, abs(u - a) - eta)
        return chebyshev_factor * variance - deviation**2

    def centered_endpoint(boundary):
        # Concavity and residual(u) >= 0 give one inside segment per side.
        # Keep the outside bracket point for an outward endpoint.
        if residual(boundary) >= -GUARD:
            return boundary
        outside, inside = boundary, u
        for _ in range(90):
            midpoint = (outside + inside) / 2
            if residual(midpoint) < -GUARD:
                outside = midpoint
            else:
                inside = midpoint
        return outside

    d = (
        chebyshev_factor
        * (4 * (bplus.sqrt() - ONE) / n + 2 * (bplus - ONE) / (n * (n - 1)))
    ).sqrt() + GUARD
    relative_lo = (u - eta) / (ONE + d) - GUARD
    relative_hi = (u + eta) / (ONE - d) + GUARD if d < ONE else bplus
    lo = max(centered_endpoint(ONE), relative_lo)
    hi = min(centered_endpoint(bplus), relative_hi)
    if not ONE <= lo <= u <= hi <= bplus:
        raise ArithmeticError("Complete-band intersection must contain its projected center")
    return lo, hi, u


def hilbert_band(mean, off_eta, c, kernel_eta, bplus, n, chebyshev_factor):
    """Propagate the diagonal and complete-mean error before taking square roots."""
    raw = ((n - 1) * mean + c) / n
    raw_eta = ((n - 1) * off_eta + kernel_eta) / n + GUARD
    norm_lower = max(ZERO, max(ZERO, raw - ONE - raw_eta).sqrt() - GUARD)
    norm_upper = max(ZERO, raw - ONE + raw_eta).sqrt() + GUARD
    radius = ((bplus - ONE) / n).sqrt() * (
        ONE + (2 * chebyshev_factor.ln()).sqrt()
    ) + GUARD
    lo = max(ONE, ONE + max(ZERO, norm_lower - radius)**2 - GUARD)
    hi = min(bplus, ONE + (norm_upper + radius)**2 + GUARD)
    failed = lo > hi
    if failed:
        lo, hi = ONE, bplus
    return lo, hi, raw, raw_eta, norm_lower, norm_upper, radius, failed


def interval_fields(lo, hi, cminus, bplus, target, target_error, failed=False):
    lower = max(1.0, outward(lo, -math.inf))
    upper = outward(hi, math.inf)
    number_lower = outward(cminus / hi, -math.inf)
    number_upper = outward(bplus / lo, math.inf)
    return reported_fields(
        lower, upper, number_lower, number_upper, target, target_error, failed,
        selected=(bplus / lo / (cminus / hi)).ln()
        <= 2 * D.from_float(FACTOR).ln() - D("1e-12") and not failed,
    )


def reported_fields(lower, upper, number_lower, number_upper, target, target_error,
                    failed, selected):
    if target_error:
        target_lo = math.nextafter(target - target_error, -math.inf)
        target_hi = math.nextafter(target + target_error, math.inf)
    else:
        target_lo = target_hi = target
    if lower <= target_lo and target_hi <= upper:
        coverage = "covered"
    elif upper < target_lo or target_hi < lower:
        coverage = "miss"
    else:
        coverage = "ambiguous"
    return dict(
        power_lower=float(lower), power_upper=float(upper),
        number_lower=float(number_lower), number_upper=float(number_upper),
        log_power_width=math.log(upper) - math.log(lower),
        log_number_width=math.log(number_upper) - math.log(number_lower),
        target_coverage=coverage, failure=bool(failed), selected=bool(selected),
    )


def run_replicate(x, target, target_error, unit_ids):
    started = time.perf_counter()
    kernels, diagonal, complete_error, degree = heat.pair_kernels(x, TIMES, TAIL_TOL)
    # Remove the diagonal before reducing. There are at most 2n+1 operations
    # down any summation/division path, including worst-case linear reductions.
    for matrix in kernels:
        np.fill_diagonal(matrix, 0.0)
    complete_mean = kernels.sum(axis=2).sum(axis=1) / (N * (N - 1))
    evaluate_complete = time.perf_counter() - started

    started = time.perf_counter()
    paired = paired_inference(
        x, unit_ids=unit_ids, observation_independent_weights=True, times=TIMES,
        delta=DELTA, multiplicative_tolerance=FACTOR, tol=TAIL_TOL,
    )
    evaluate_paired_band = time.perf_counter() - started
    if paired["degree"] != degree or not np.array_equal(paired["c"], diagonal):
        raise ArithmeticError("Paired and complete evaluations disagree on the diagonal")
    if not np.array_equal(paired["error"], complete_error):
        raise ArithmeticError("Paired and complete evaluations disagree on the kernel envelope")

    started = time.perf_counter()
    norm_error = float(np.max(np.abs(np.sum(x * x, axis=1) - 1)))
    rows = []
    with localcontext() as context:
        context.prec = 90
        chebyshev_factor = D(len(TIMES)) / D.from_float(DELTA)
        gamma = (2 * N + 1) * UNIT_ROUNDOFF / (ONE - (2 * N + 1) * UNIT_ROUNDOFF)
        for j, angle in enumerate(ANGLES):
            c = D.from_float(float(diagonal[j]))
            eta = D.from_float(float(complete_error[j]))
            bplus = c + eta + GUARD
            cminus = max(ONE, c - eta - GUARD)
            reduction_eta = gamma * bplus + GUARD
            off_eta = eta + reduction_eta + GUARD
            mean = D.from_float(float(complete_mean[j]))
            target_j = float(target[j])
            target_error_j = float(target_error[j])
            common = dict(
                pairing_id=PAIRING_ID, angle_deg=angle, t=float(TIMES[j]), degree=degree,
                coordinate_sq_norm_error=norm_error, c=float(c),
                c_lower=outward(cminus, -math.inf), bplus=outward(bplus, math.inf),
                kernel_eta=float(eta), target_power=target_j, target_power_error=target_error_j,
            )

            lo, hi, projected = complete_band(mean, off_eta, bplus, N, chebyshev_factor)
            rows.append(dict(
                **common, method=METHODS[0], statistic_unprojected=float(mean),
                statistic=float(projected), statistic_eta=outward(off_eta, math.inf),
                **interval_fields(lo, hi, cminus, bplus, target_j, target_error_j),
            ))
            rows.append(dict(
                **common, method=METHODS[1], statistic_unprojected=float(paired["center"][j]),
                statistic=float(paired["center"][j]), statistic_eta=float(paired["error"][j]),
                radius=float(paired["radius"][j]),
                **reported_fields(
                    paired["lower"][j], paired["upper"][j], paired["N_lower"][j],
                    paired["N_upper"][j], target_j, target_error_j,
                    paired["failure"][j], paired["selected"][j],
                ),
            ))
            lo, hi, raw, raw_eta, norm_lo, norm_hi, radius, failed = hilbert_band(
                mean, off_eta, c, eta, bplus, N, chebyshev_factor
            )
            raw_float = float(raw)
            saved_raw_eta = raw_eta + abs(D.from_float(raw_float) - raw) + GUARD
            rows.append(dict(
                **common, method=METHODS[2], statistic_unprojected=raw_float,
                statistic=float(max(ZERO, raw - ONE).sqrt()),
                statistic_eta=outward(saved_raw_eta, math.inf),
                empirical_norm_lower=max(0.0, outward(norm_lo, -math.inf)),
                empirical_norm_upper=outward(norm_hi, math.inf),
                radius=outward(radius, math.inf),
                **interval_fields(lo, hi, cminus, bplus, target_j, target_error_j, failed),
            ))
    return rows, dict(
        complete_kernel_and_mean=evaluate_complete,
        paired_evaluation_and_band=evaluate_paired_band,
        remaining_bands_and_scoring=time.perf_counter() - started,
    )


def summarize(rows):
    scales, simultaneous = [], []
    for law in LAWS:
        for method in METHODS:
            subset = [row for row in rows if row["law"] == law and row["method"] == method]
            statuses = {}
            for row in subset:
                statuses.setdefault(row["replicate"], []).append(row["target_coverage"])
            simultaneous.append(dict(
                law=law, method=method, replicates=len(statuses),
                simultaneous_cover=sum(all(s == "covered" for s in ss) for ss in statuses.values()),
                simultaneous_miss=sum("miss" in ss for ss in statuses.values()),
                ambiguous=sum("miss" not in ss and "ambiguous" in ss for ss in statuses.values()),
                fallback_cells=sum(row["failure"] for row in subset),
                selection_cells=sum(row["selected"] for row in subset),
                max_kernel_eta=max(row["kernel_eta"] for row in subset),
                max_statistic_eta=max(row["statistic_eta"] for row in subset),
            ))
            for angle in ANGLES:
                at_scale = [row for row in subset if row["angle_deg"] == angle]
                widths = [row["log_number_width"] for row in at_scale]
                power_widths = [row["log_power_width"] for row in at_scale]
                scales.append(dict(
                    law=law, method=method, angle_deg=angle,
                    mean_log_width=float(np.mean(widths)), median_log_width=float(np.median(widths)),
                    mean_log_power_width=float(np.mean(power_widths)),
                    median_log_power_width=float(np.median(power_widths)),
                    fallback_cells=sum(row["failure"] for row in at_scale),
                    selection_cells=sum(row["selected"] for row in at_scale),
                    max_kernel_eta=max(row["kernel_eta"] for row in at_scale),
                    max_statistic_eta=max(row["statistic_eta"] for row in at_scale),
                ))
    return scales, simultaneous


def write_csv(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "spl")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    unit_ids = np.arange(N)
    references = {
        law: (np.ones(len(TIMES)), np.zeros(len(TIMES))) if kappa == 0
        else heat.reference(law, TIMES)
        for law, kappa in LAWS.items()
    }
    config = dict(
        platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__,
        seed=SEED, rng="PCG64", n=N,
        reps_per_law=REPLICATES, laws=LAWS, angles_deg=list(ANGLES), times=TIMES.tolist(),
        delta=DELTA, tail_tolerance=TAIL_TOL, selection_factor=FACTOR,
        pairing_id=PAIRING_ID, n_pairs=N // 2,
        pairs=unit_ids.reshape(-1, 2).tolist(),
        references={
            law: dict(target_power=power.tolist(), error=error.tolist())
            for law, (power, error) in references.items()
        },
    )
    log_config = {key: value for key, value in config.items() if key != "pairs"}
    print("CONFIG " + json.dumps(log_config), flush=True)
    rows, timing_rows = [], []
    seeds = np.random.SeedSequence(SEED).spawn(len(LAWS))
    for (law, kappa), law_seed in zip(LAWS.items(), seeds, strict=True):
        rng = np.random.Generator(np.random.PCG64(law_seed))
        for replicate in range(1, REPLICATES + 1):
            x = heat.sample_vmf(N, kappa, rng)
            measurements, timings = run_replicate(x, *references[law], unit_ids)
            rows.extend(dict(law=law, kappa=kappa, replicate=replicate, **row) for row in measurements)
            timing_rows.append(dict(law=law, replicate=replicate, **timings))
            if replicate % 25 == 0:
                print(f"PROGRESS {law} {replicate}/{REPLICATES}", flush=True)

    scales, simultaneous = summarize(rows)
    write_csv(output / "replicates.csv.gz", rows)
    write_csv(output / "timings.csv", timing_rows)
    write_csv(output / "scale-summary.csv", scales)
    write_csv(output / "simultaneous-summary.csv", simultaneous)
    timing_keys = ("complete_kernel_and_mean", "paired_evaluation_and_band", "remaining_bands_and_scoring")
    summary = dict(
        configuration=config, scale_summary=scales, simultaneous_summary=simultaneous,
        max_coordinate_sq_norm_error=max(row["coordinate_sq_norm_error"] for row in rows),
        min_degree=min(row["degree"] for row in rows), max_degree=max(row["degree"] for row in rows),
        wall_seconds=time.perf_counter() - started,
        mean_component_seconds={
            key: float(np.mean([row[key] for row in timing_rows])) for key in timing_keys
        },
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for row in scales:
        print("SCALE " + json.dumps(row))
    for row in simultaneous:
        print("SIMULTANEOUS " + json.dumps(row))
    print("NUMERICS " + json.dumps({
        key: summary[key] for key in ("max_coordinate_sq_norm_error", "min_degree", "max_degree")
    }))
    print("TIMINGS " + json.dumps({
        key: summary[key] for key in ("wall_seconds", "mean_component_seconds")
    }))
    print(f"OUTPUT {output.resolve()}")


if __name__ == "__main__":
    main()
