# Code guide

See the repository [README](../README.md) for setup and [Reproducibility](../docs/REPRODUCIBILITY.md) for the full design and commands.

- `heat_profile.py`: manuscript numerical core and low-level estimators/bounds.
- `inference.py`: validated public paired-inference interface.
- `reproduce_revision.py`: Sections 7.1–7.2 and Appendix C experiments; full and smoke modes.
- `replot_figures.py`: Figures 1–2 from saved results, without simulation.
- `summarize_results.py`: Table 1 and main-text comparisons from saved results.
- `descriptive_core.py`: shared descriptive calculations and constructions.
- `reproduce_descriptive.py`: Figure 3, Table 2, and Appendix D studies.
- `legacy_reproduce_hkep_experiments.py`: compatibility entry point for earlier descriptive illustrations.

New outputs belong under `runs/` by default. Supplied `results/` and `figures/` are the manuscript reference material.
