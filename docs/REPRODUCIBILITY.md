# Reproducing the manuscript

Run commands from the repository root. The supplied `results/` files are the completed manuscript run, copied without altering their numerical values. `figures/sampling_resolution.*` and `figures/particle_reporting.*` are the corresponding manuscript figures; `figures/hkep_fig_clouds.pgf` is the original Figure 3 drawing. New results are written under the ignored `runs/` directory by default.

## Saved results, figures, and tables

```sh
python code/replot_figures.py
python code/summarize_results.py
```

These commands perform no Monte Carlo simulation. The first writes Figures 1 and 2 to `runs/replot/figures/`, retaining Figure 1's legends below their panels and its first legend in two columns. The second writes `runs/tables/table1_certified_scales.csv` and `main_text_comparisons.json`.

Use `--root PATH` to read another completed run containing a `results/` directory; use `--output PATH` to choose the destination. PDFs/PNGs generated on another platform may differ in metadata, fonts, or rendering while representing the same numbers.

## Inferential experiments: Sections 7.1–7.2 and Appendix C

```sh
python code/reproduce_revision.py --smoke
python code/reproduce_revision.py
```

The default full design uses seed 20260916, sample sizes 100 and 300, and 500 repetitions per population/sample-size cell. The laws are uniform, weak von Mises–Fisher (concentration 0.3), von Mises–Fisher (concentration 4), and an equally weighted antipodal mixture with independent Bernoulli memberships. The angular grid is 10, 20, 35, 55, and 75 degrees, with times obtained by squaring the angles in radians and dividing by eight. The simultaneous failure probability is 0.05 and the reporting factor is 1.5.

A further 500 repetitions per law at n=1200 evaluate disjoint-pair reporting. The full off-diagonal convergence check uses 50 repetitions at n=1200 for uniform and concentrated populations; the deterministic unequal-weight sensitivity uses 200 repetitions at n=100. The known-target particle example uses seed 70017. Neither the n=1200 paired experiment nor the descriptive examples are substitutes for the full off-diagonal rate experiment.

Full output is written to `runs/full/`; smoke output is written to `runs/smoke/`. The smoke option sets **all four** repetition counts to two. Explicit `--reps`, `--paired-reps`, `--convergence-reps`, and `--weighted-reps` override the corresponding counts. Nondefault counts are debugging/custom experiments and do not reproduce the manuscript. `--output PATH` selects another output root.

Every run records its design and environment before drawing observations. `run_status.json` is marked complete only after results and figures have been saved. Summaries are CSV/JSON; `replicates.npz` contains the main per-repetition raw, off-diagonal, and paired estimates, interval endpoints, and selection flags. It does not contain the empty-intersection flags returned by the inference routines. Numerical evaluation failures raise exceptions. `timings.json` retains median and minimum times for each measured component; it does not retain all nine individual measurements. Timings depend on hardware and are not expected to match exactly.

The original `design.json` records the platform string `macOS-26.6.2-arm64-arm-64bit`, Python 3.11.4, and NumPy 2.4.6; its accompanying manuscript documentation records SciPy 1.17.1. The platform string is archived provenance, not a version inferred from the current machine. The September 27 repository validation environment also used Matplotlib 3.11.2, pandas 3.0.6, and scikit-learn 1.9.1. `requirements.txt` pins direct dependencies, and `requirements-lock.txt` records that validation environment. Other platforms may have small floating-point differences.

For each population/sample-size cell, the two recorded failure events are a repetition with any missed population grid value and a repetition with any certified report outside the requested multiplicative factor. Zero events in 500 independent repetitions give a one-sided 95% binomial upper bound of `1 - 0.05**(1/500)`, approximately 0.006, separately for each event and cell. This is an unconditional per-repetition bound, not a conditional error rate among certified reports or a simultaneous bound across all cells.

Existing uncertainty comparisons include bounded-differences bands, bands supplied with the simulated density's exact upper bound, and a first-projection normal comparator. The first two cover every primary repetition; the normal comparator's simultaneous coverage ranges from 0.930 to 1.000. Gaussian similarity also receives off-diagonal correction and a paired empirical Bernstein band in the known-target example, with the same five-scale multiplicity allocation. Its normalization uses an estimated quadrature tolerance, and it does not receive the heat-specific numerical certificate or lower bound of one. Order-two Vendi summarizes a different diversity functional and is compared descriptively. These results do not establish superior interval tightness or coverage efficiency.

## Public inference interface

```python
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path("code").resolve()))
from heat_profile import sample_law
from inference import paired_inference

X = sample_law("mixture", 300, np.random.default_rng(70017))
report = paired_inference(
    X, unit_ids=np.arange(len(X)),
    observation_independent_weights=True,
    angles=[10, 20, 35, 55, 75],
)
```

`X` contains unit vectors in three dimensions: this implementation covers the known unit sphere, S². Supply either diffusion `times` or degree-valued `angles`. Observations must be iid. Weights must be finite, nonnegative, normalized, and independent of observations. The paired procedure additionally requires equal weights after labels with the same identifier are aggregated. Zero-weight labels are removed. Different identifiers retain coincident independent observations; one identifier cannot refer to different coordinates.

Units are paired in their order of first appearance after aggregation. Choose the grid and input order independently of observed coordinates; sorting the sample by location or searching for a favorable pairing is outside the guarantee. Different prespecified pairings can change the realized intervals and certification decisions. An odd final unit is unused by the paired procedure. `N_lower` and `N_upper` give population-effective-number intervals; `N_report` has the requested precision only where `selected` is true. `center` is the disjoint-pair power estimate, not the complete off-diagonal estimate. Missing identifiers, informative weights, and unequal unit weights are rejected by this interface. Actual iid sampling cannot be verified from the data alone.

For K prespecified scales, the radius uses `ell = log(4*K/delta)` in both a `sqrt(ell/M)` variability term and an `ell/(M-1)` range term, where M is the number of disjoint pairs. Increasing the grid therefore incurs both square-root-logarithmic and logarithmic penalties. Simultaneous coverage permits selection among that grid; it does not justify adding scales after inspecting the data.

At fixed positive scales, the bounded-kernel paired guarantee applies to any population law, including atoms or other singular laws. A bounded density is required for the separate shrinking-scale mean-square result for the complete off-diagonal estimator. The paired estimator sacrifices that estimator's second-order efficiency under uniformity; its actual interval widths determine certification. Noncertification does not establish absent structure or impossibility of inference by another procedure.

`heat_profile.profile` separately provides descriptive and full off-diagonal point summaries, including the deterministic unequal-weight case. The simulation driver uses low-level routines with a controlled sampling design; callers with external data should use the validated wrapper for paired inference.

## Numerical scope

The certified heat evaluator treats supplied binary64 times as exact inputs. It checks the analytic tail condition with exact integer arithmetic, then evaluates the tail and accumulates the positive error envelope at 80 decimal digits with upper bounds and outward binary64 conversion. Positive Legendre-to-Chebyshev coefficients use 70 decimal digits, the kernel recurrence uses binary64, and confidence scalar calculations use 90 decimal digits with outward rounding. The guarantee assumes IEEE binary64 round-to-nearest and the finite checked domain in Appendix C.3; degrees above 256 are rejected. Inner-product clipping is included in the numerical envelope. Heat kernel entries and spectral energies are not silently clipped by this evaluator.

The certificate does not cover every generic full-U reduction or the Gaussian quadrature comparator. The older descriptive helper retains an explicitly documented compatibility option for small spectral energies, so those illustrations should not be described as certified inference. Notebook 02's comparison with a larger fixed truncation is an empirical sensitivity check.

## Descriptive studies: Section 7.3 and Appendix D

```sh
python code/reproduce_descriptive.py
```

The descriptive driver writes tabular results and PDF/PNG figures to `runs/descriptive/` without requiring a LaTeX installation. Verified copies are supplied in `results/descriptive/` and `figures/descriptive/`. The table files are `table2_fixed_configurations.csv` and `table3_digits.csv`; the gallery image is `figure3_fixed_configurations.pdf` (or `.png`). Select a subset with `--example gallery digits replications importance`; `--quick` uses three replications and `--no-plots` writes only numerical outputs. The supplied original PGF drawing remains available in `figures/hkep_fig_clouds.pgf`. The synthetic gallery preserves its fixed component counts, clipped girdle construction, and Fibonacci duplicate design; it must not be replaced by the iid mixture design from Section 7.1. The additional repeated-gallery study uses 30 constructions per case at n=180. Importance-sampling shading denotes the 25th–75th percentiles across 40 repetitions with 400 proposals, not a population confidence band.

For digits, standardization and three-component PCA are fitted to all 1797 observations; the first 30 examples per class form the 300-observation subset. Radial normalization onto S² discards the PCA radius and changes pairwise geometry. Tilted weights depend on the first fitted coordinate. These summaries describe the fitted spherical representation and make no population-confidence or held-out performance claim for the original images.

The importance-sampling example uses self-normalized weights that depend on the proposal observations. Its uniform proposal and continuous target give a bounded density ratio, so the manuscript's separate fixed-positive-scale consistency result applies. The deterministic-weight bias correction, variance formula, shrinking-scale result, and paired confidence band are not transferred to these weights. See `python code/reproduce_descriptive.py --help` for selecting studies and output paths.

## Verification

```sh
python -m unittest discover -s tests -v
```

Tests check independent-unit handling and rejected assumptions, invariance under label splitting and rotation, interval relationships, and consistency of supplied replicate arrays with the manuscript summaries. Numerical-certificate tests use deterministic inputs to check the upper bounds without new simulation studies. The experiment driver additionally checks exact weighted-variance enumeration, spectral/pairwise agreement, and population-reference calculations. See the dated [verification record](VERIFICATION.md) for what was executed; fresh simulation outputs can differ in timing and environment metadata.
