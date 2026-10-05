# Statistical Resolution of Heat-Kernel Diversity Profiles

Code, notebooks, and saved results for **Statistical Resolution of Heat-Kernel Diversity Profiles**.

A collection can contain many labels but few independent observations, or many observations concentrated in a small region. This project separates three questions: how widely the observed points are spread, how accurately they determine a population diversity profile, and whether they agree with a specified target distribution. The implementation covers the known unit sphere and the experiments in the manuscript.

## Start here

Use Python 3.11 or later. From the repository root:

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python code/replot_figures.py
python code/summarize_results.py
```

The last two commands regenerate Figures 1–2 and export Table 1 from the supplied results. New output goes to `runs/`; the manuscript results in `results/` are preserved. Dependencies are pinned to the tested environment; `requirements-lock.txt` records its complete package set.

For an interactive introduction, run `jupyter lab` and open [05_statistical_resolution.ipynb](notebooks/05_statistical_resolution.ipynb).

## Reproduce the manuscript

| Manuscript component | Code and supplied material |
|---|---|
| Figure 1 and Table 1: sampling resolution | `code/reproduce_revision.py`; `results/scale_metrics.csv`, `coverage.csv`, `n1200_reporting.json`, `replicates.npz` |
| Figure 2: known-target particle reporting | Same driver; `results/particle_task.json`; `figures/particle_reporting.pdf` |
| Heat/Gaussian comparison and order-two Vendi | Same driver; `results/baselines.csv` |
| Figure 3 and Table 2: fixed geometric configurations | `code/reproduce_descriptive.py`; [Notebook 01](notebooks/01_s2_synthetic_profiles.ipynb) |
| Appendix C: design and numerical checks | `results/design.json`, `unit_checks.json`, `uniform_moments.csv`, `convergence.json`, `unequal_weights.json`, `timings.json` |
| Appendix D: descriptive replications, importance sampling, and digits | `code/reproduce_descriptive.py`; [Notebook 03](notebooks/03_self_normalized_importance_sampling.ipynb) and [Notebook 04](notebooks/04_digits_embedding_profiles.ipynb) |

```sh
# Small end-to-end run: two repetitions in every repeated inferential study.
python code/reproduce_revision.py --smoke

# Full published inferential design (500 main and paired repetitions).
python code/reproduce_revision.py

# Fixed configurations and Appendix D descriptive studies.
python code/reproduce_descriptive.py
```

The full inferential command retains the manuscript seeds and sampling design. A smoke run checks execution; it does not reproduce the reported Monte Carlo results. See [Reproducibility](docs/REPRODUCIBILITY.md) for output locations, assumptions, numerical scope, and expected checks. The [verification record](docs/VERIFICATION.md) separates the September 27, 2026 full rerun and notebook validation from the subsequent audit and numerical maintenance.

## Descriptive profiles and inference

- `code/heat_profile.py` implements the manuscript's heat calculations, raw and off-diagonal estimators, and low-level confidence formulas.
- `code/inference.py` provides the validated `paired_inference` interface. It requires explicit independent-unit identifiers and an observation-independent-weight declaration, aggregates repeated labels, and requires equal unit weights for paired inference. Identifiers cannot establish actual independence: the sampling design must justify it.
- `code/descriptive_core.py` is shared by the descriptive notebooks. Those fixed configurations, fitted digit geometry, and coordinate-dependent importance weights do not receive population confidence guarantees.

The numerical implementation is for the known unit sphere, S². At fixed positive scales, the paired guarantee permits any population law, including a singular law, provided the observations are iid. The bounded-density assumption belongs to the shrinking-scale mean-square result for the complete off-diagonal estimator. That result does not determine the paired procedure's precision.

The public interface pairs units in their order of first appearance; the input order and scale grid must be chosen independently of observed coordinates. Different prespecified pairings can give different intervals. More grid points increase both the square-root-logarithmic and logarithmic terms in the simultaneous radius. See the inference and comparator details in [Reproducibility](docs/REPRODUCIBILITY.md).

[Notebook 02](notebooks/02_asymptotics_and_truncation.ipynb) contains additional descriptive asymptotic and truncation illustrations. Its fixed-degree sensitivity comparison is not the certified numerical evaluator used for inference. The certified method controls analytic truncation and arithmetic error within its documented domain; generic point summaries and the Gaussian comparator have different numerical scope.
