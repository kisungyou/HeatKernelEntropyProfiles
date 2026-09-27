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

Every run records its design and environment before drawing observations. `run_status.json` is marked complete only after results and figures have been saved. Summaries are CSV/JSON; `replicates.npz` contains the main per-repetition estimates, intervals, and selection flags. Timings depend on hardware and are not expected to match exactly.

The original run records Python 3.11.4 and NumPy 2.4.6; its accompanying manuscript documentation records SciPy 1.17.1. The repository validation environment also uses Matplotlib 3.11.2, pandas 3.0.6, and scikit-learn 1.9.1. `requirements.txt` pins direct dependencies, and `requirements-lock.txt` records the tested macOS ARM64 environment. Other platforms may have small floating-point differences.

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

`X` contains unit vectors in three dimensions. Supply either diffusion `times` or degree-valued `angles`. Weights must be finite, nonnegative, normalized, and independent of observations. The paired procedure additionally requires equal weights after labels with the same identifier are aggregated. Zero-weight labels are removed. Different identifiers retain coincident independent observations; one identifier cannot refer to different coordinates.

Units are paired in their order of first appearance. Specify the grid, pairing order, and sampling design before inspecting observations. An odd final unit is unused by the paired procedure. `N_lower` and `N_upper` give population-effective-number intervals; `N_report` has the requested precision only where `selected` is true. `center` is the disjoint-pair power estimate, not the complete off-diagonal estimate. Missing identifiers, informative weights, and unequal unit weights are rejected by this interface. Actual iid sampling cannot be verified from the data alone.

`heat_profile.profile` separately provides descriptive and full off-diagonal point summaries, including the deterministic unequal-weight case. The simulation driver uses low-level routines with a controlled sampling design; callers with external data should use the validated wrapper for paired inference.

## Numerical scope

The certified heat evaluator uses positive Legendre-to-Chebyshev conversion at 70 decimal digits, binary64 recurrence bounds, and confidence scalar calculations at 90 decimal digits with outward rounding. The guarantee assumes IEEE binary64 round-to-nearest and the finite checked domain in Appendix C.3; degrees above 256 are rejected. Inner-product clipping is included in the numerical envelope. Heat kernel entries and spectral energies are not silently clipped by this evaluator.

The certificate does not cover every generic full-U reduction or the Gaussian quadrature comparator. The older descriptive helper retains an explicitly documented compatibility option for small spectral energies, so those illustrations should not be described as certified inference. Notebook 02's comparison with a larger fixed truncation is an empirical sensitivity check.

## Descriptive studies: Section 7.3 and Appendix D

```sh
python code/reproduce_descriptive.py
```

The descriptive driver writes tabular results and PDF/PNG figures to `runs/descriptive/` without requiring a LaTeX installation. Verified copies are supplied in `results/descriptive/` and `figures/descriptive/`. The table files are `table2_fixed_configurations.csv` and `table3_digits.csv`; the gallery image is `figure3_fixed_configurations.pdf` (or `.png`). Select a subset with `--example gallery digits replications importance`; `--quick` uses three replications and `--no-plots` writes only numerical outputs. The supplied original PGF drawing remains available in `figures/hkep_fig_clouds.pgf`. The synthetic gallery preserves its fixed component counts, clipped girdle construction, and Fibonacci duplicate design; it must not be replaced by the iid mixture design from Section 7.1. The additional repeated-gallery study uses 30 constructions per case at n=180. Importance-sampling shading denotes the 25th–75th percentiles across 40 repetitions with 400 proposals, not a population confidence band.

For digits, standardization and three-component PCA are fitted to all 1797 observations; the first 30 examples per class form the 300-observation subset. Tilted weights depend on the first fitted coordinate. These fitted representations, selections, and weights support descriptive comparisons only. See `python code/reproduce_descriptive.py --help` for selecting studies and output paths.

## Verification

```sh
python -m unittest discover -s tests -v
```

Tests check independent-unit handling and rejected assumptions, invariance under label splitting and rotation, interval relationships, and consistency of supplied replicate arrays with the manuscript summaries. The experiment driver additionally checks exact weighted-variance enumeration, spectral/pairwise agreement, and population-reference calculations. Fresh simulation outputs can be compared with supplied numeric files; runtime and environment metadata are expected to vary.
