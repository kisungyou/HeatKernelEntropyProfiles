# Verification record

## September 27, 2026: historical reproduction

The following records validation using the pinned environment on that date. It does not assert a full rerun of subsequent code changes.

- The full inferential design completed: 500 main repetitions per cell, 500 paired repetitions at n=1200, 50 full-U convergence repetitions, and 200 unequal-weight repetitions.
- All 48 primary replicate arrays were bit-for-bit identical to the manuscript's saved arrays. All scientific values in nine summary/check files were exactly equal; elapsed timings and environment metadata were excluded from that comparison.
- Figures 1 and 2 regenerated from saved results with identical PNG pixels. Table 1 reproduced at the manuscript's displayed precision.
- All descriptive studies completed, including 30 repeated configurations and 40 importance-sampling repetitions. Tables 2 and 3 reproduce every displayed value. Figure 3 coordinates and weights are unchanged. Removing hidden normalization in the descriptive helper changed full-precision gallery summaries by at most 5.68e-14, below displayed precision.
- All five notebooks executed successfully, including the independent-unit and repeated-label example. Notebook outputs were refreshed.
- All 20 unit/regression tests passed. Tests cover inference eligibility and invariance, descriptive validation and manuscript agreement, and saved-result consistency.

The supplied results remain the manuscript reference outputs. Fresh runs belong in `runs/`; timings and platform-specific rendering may vary. See the [September 27 machine-readable record](reproduction-verification.json) and [reproduction instructions](REPRODUCIBILITY.md).

## October 4, 2026: audit and numerical maintenance

The documentation audit checked manuscript claims against the supplied code and saved results. It clarified sampling and pairing assumptions, grid penalties, comparator scope, fitted digit geometry, and importance weights. It also corrected the descriptions of archived failure flags and timing measurements. The archived platform string is reproduced as provenance rather than replaced by a guess about the historical OS.

The numerical maintenance replaced the binary exponential tail calculation with an upper bound using exact input-time checks, directed decimal arithmetic, and outward conversion. The complete positive error envelope is now accumulated upward as well. The kernel recurrence and sampling design were preserved. A deterministic check of the published grid retains degree 61 and the displayed maximum integral-tail bound of 4.08e-11.

All 28 unit/regression tests passed, including eight new deterministic numerical checks. These cover independent higher-precision tail and kernel evaluations, exact cutoff boundaries, positive underflow, invalid inputs, the degree limit, and outward accumulation of the full envelope. Saved-result consistency tests also passed.

No new simulation studies or notebook reruns were performed. The supplied result arrays, summaries, figures, and September 27 validation record were preserved. The archived per-repetition arrays do not contain numerical envelopes or coordinate norm errors, so these checks do not retrospectively recertify every archived interval under the revised arithmetic. Future runs use the strengthened evaluator; the September 27 equality record applies to the historical code and outputs. Published timings likewise describe the historical implementation, before directed decimal envelope accumulation.
