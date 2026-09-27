# Verification of the repository update

Validated September 27, 2026, using the pinned environment.

- The full inferential design completed: 500 main repetitions per cell, 500 paired repetitions at n=1200, 50 full-U convergence repetitions, and 200 unequal-weight repetitions.
- All 48 primary replicate arrays were bit-for-bit identical to the manuscript's saved arrays. All scientific values in nine summary/check files were exactly equal; elapsed timings and environment metadata were excluded from that comparison.
- Figures 1 and 2 regenerated from saved results with identical PNG pixels. Table 1 reproduced at the manuscript's displayed precision.
- All descriptive studies completed, including 30 repeated configurations and 40 importance-sampling repetitions. Tables 2 and 3 reproduce every displayed value. Figure 3 coordinates and weights are unchanged. Removing hidden normalization in the descriptive helper changed full-precision gallery summaries by at most 5.68e-14, below displayed precision.
- All five notebooks executed successfully, including the independent-unit and repeated-label example. Notebook outputs were refreshed.
- All 20 unit/regression tests passed. Tests cover inference eligibility and invariance, descriptive validation and manuscript agreement, and saved-result consistency.

The supplied results remain the manuscript reference outputs. Fresh runs belong in `runs/`; timings and platform-specific rendering may vary. See [the machine-readable record](reproduction-verification.json) and [reproduction instructions](REPRODUCIBILITY.md).
