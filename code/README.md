# Computing the spherical bands

For the SPL paper, [repeat the spherical comparison](benchmark_s2.py) or [recreate Table 2 and Figure 1](report_spl.py) from saved intervals. The [study overview](../README.md) gives both commands.

## Earlier diversity-profile experiments

The following scripts and [reproduction notes](../docs/REPRODUCIBILITY.md) refer to *Statistical Resolution of Heat-Kernel Diversity Profiles*.

- `heat_profile.py`: manuscript numerical core and low-level estimators/bounds.
- `inference.py`: validated public paired-inference interface.
- `reproduce_revision.py`: Sections 7.1–7.2 and Appendix C experiments; full and smoke modes.
- `replot_figures.py`: Figures 1–2 from saved results, without simulation.
- `summarize_results.py`: Table 1 and main-text comparisons from saved results.
- `descriptive_core.py`: shared descriptive calculations and constructions.
- `reproduce_descriptive.py`: Figure 3, Table 2, and Appendix D studies.
- `legacy_reproduce_hkep_experiments.py`: compatibility entry point for earlier descriptive illustrations.

New outputs belong under `runs/` by default. Supplied `results/` and `figures/` are the manuscript reference material.

The implementation uses the known unit sphere, S². For external inferential data, use `paired_inference` with iid sampling units, equal aggregated unit weights, and a grid and input order chosen independently of observed coordinates. It pairs units in first-appearance order after aggregation; distinct identifiers alone cannot establish independence. Positive-time coverage allows singular population laws, while the complete estimator's shrinking-scale result assumes a bounded density.

The inference routines return empty-intersection flags; the archived experiment arrays retain intervals and selection flags, but not those failure flags. Archived timings contain component summaries, not every individual timing. See [Reproducibility](../docs/REPRODUCIBILITY.md) for the numerical certificate, pairing and grid effects, and the limits of the descriptive and uncertainty comparisons.
