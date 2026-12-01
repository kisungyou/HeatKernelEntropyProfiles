# Sharp resolution limits for heat-smoothed concentration on manifolds


How finely can a sample of directions resolve population concentration? On the unit sphere, a simultaneous confidence band valid over all laws can have vanishing worst-case log width precisely when $n\theta_{\min}\to\infty$. Here $n$ is the number of independent draws and $\theta_{\min}$ is the smallest smoothing angle, in radians, on a prespecified grid of fixed size. The confidence level is fixed.

Table 2 compares mean log interval widths over 200 samples of 300 directions from each of two laws, uniform and von Mises–Fisher with concentration four. Figure 1 shows how often an interval $[L,R]$ meets a precision target $f$, measured by $\sqrt{R/L}\le f$. At 35° under uniform sampling, the kernel mean ball achieved a factor of 1.5 in all 200 samples, the disjoint-pair band in 31, and the complete-pair band in none.

## Reproduce Table 2 and Figure 1

From the repository root, run the following command with uv and pdfLaTeX (including the STIX fonts).

~~~sh
uv run --python 3.11 code/report_spl.py
~~~

This reads the [saved intervals](results/spl/replicates.csv.gz) and writes the table and both figure formats (PDF and PGF) to `runs/spl-report/`.

To repeat the simulation with the manuscript seed (379524) and use the new intervals for the same comparison, run

~~~sh
uv run --python 3.12 code/benchmark_s2.py
uv run --python 3.11 code/report_spl.py --results runs/spl
~~~

All three bands use the same observations at 10°, 35°, and 75°. Coverage is simultaneous over the three angles. The rates in Table 1 are derived in Online Appendix B.
