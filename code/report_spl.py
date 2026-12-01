# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.8", "numpy==2.3.5"]
# ///
"""Reproduce Table 2 and Figure 1 from the saved concentration intervals."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
CAS_WIDTH = 468.3324 / 72.27  # Convert the single-column CAS text width to inches.
LAWS = [("uniform", "Uniform"), ("vmf", "vMF(4)")]
METHODS = [
    ("complete_relative", "Complete pairs", "#0072B2", "-", "o"),
    ("paired_bernstein", "Disjoint pairs", "#D55E00", "--", "s"),
    ("hilbert_ball", "Kernel mean ball", "#009E73", "-.", "^"),
]
SCALES = [
    (10, (1, 8), (1, 4, 8)),
    (35, (1, 2.5), (1, 1.5, 2, 2.5)),
    (75, (1, 1.55), (1, 1.2, 1.5)),
]
REPLICATES = 200


def load_ratios(results):
    source = results / "replicates.csv.gz"
    expected = {
        (law, angle, method)
        for law, _ in LAWS
        for angle, *_ in SCALES
        for method, *_ in METHODS
    }
    ratios = defaultdict(dict)
    with gzip.open(source, "rt", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"law", "angle_deg", "method", "replicate", "power_lower", "power_upper"}
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f"{source}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                key = (row["law"], int(row["angle_deg"]), row["method"])
                replicate = int(row["replicate"])
                lower = float(row["power_lower"])
                upper = float(row["power_upper"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{source}:{reader.line_num}: invalid interval record") from error
            if key not in expected:
                raise ValueError(f"{source}:{reader.line_num}: unexpected law, angle or method {key}")
            if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
                raise ValueError(f"{source}:{reader.line_num}: expected finite positive ordered endpoints")
            ratio = upper / lower
            if not math.isfinite(ratio):
                raise ValueError(f"{source}:{reader.line_num}: endpoint ratio is not finite")
            if replicate in ratios[key]:
                raise ValueError(f"{source}:{reader.line_num}: duplicate replicate {replicate} for {key}")
            ratios[key][replicate] = ratio
    sample_ids = set(range(1, REPLICATES + 1))
    for key in sorted(expected):
        if ratios[key].keys() != sample_ids:
            raise ValueError(f"{source}: expected replicate IDs 1 to {REPLICATES} for {key}")
    return ratios


def write_table(ratios, output):
    columns = [(law, angle) for law, _ in LAWS for angle, *_ in SCALES]
    with (output / "table2.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["interval", *(f"{law}_{angle}_deg" for law, angle in columns)])
        for method, label, *_ in METHODS:
            widths = [
                fmean(math.log(ratio) for ratio in ratios[law, angle, method].values())
                for law, angle in columns
            ]
            writer.writerow([label, *(f"{width:.2f}" for width in widths)])


def write_figure(ratios, output):
    import matplotlib as mpl

    mpl.rcdefaults()
    mpl.use("pgf")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter

    # The 11pt CAS template sets the body at 10.95 TeX pt.
    body_size = 10.95
    mpl.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{stix}",
        "font.family": "serif",
        "font.size": body_size,
        "axes.labelsize": body_size,
        "figure.labelsize": body_size,
        "xtick.labelsize": body_size,
        "ytick.labelsize": body_size,
        "legend.fontsize": body_size,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(2, 3, figsize=(CAS_WIDTH, 3.55), sharex="col", sharey=True)
    fig.subplots_adjust(left=0.15, right=0.975, top=0.89, bottom=0.28,
                        hspace=0.58, wspace=0.26)
    target_style = {"color": "#626262", "linestyle": ":", "linewidth": 1.05}
    for i, (law, name) in enumerate(LAWS):
        for j, (angle, limits, ticks) in enumerate(SCALES):
            ax = axes[i, j]
            ax.set(xlim=limits, ylim=(-5, 105), yticks=(0, 50, 100), xticks=ticks)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.4)
            ax.axvline(1.5, **target_style)
            for method, _, color, line, marker in METHODS:
                factors = sorted(math.sqrt(ratio) for ratio in ratios[law, angle, method].values())
                if not limits[0] <= factors[0] <= factors[-1] <= limits[1]:
                    raise ValueError(f"Factors exceed the published axis limits for {law}, {angle}, {method}")
                percentages = [100 * count / len(factors) for count in range(1, len(factors) + 1)]
                ax.step([limits[0], *factors, limits[1]], [0, *percentages, 100],
                        where="post", color=color, linestyle=line, linewidth=1.0)
                # The first factor at which the empirical curve reaches 50%.
                ax.plot(factors[len(factors) // 2 - 1], 50, marker=marker,
                        color=color, markersize=3.4, markeredgewidth=0)
            panel = chr(ord("a") + i * 3 + j)
            ax.text(0, 1.07, f"({panel}) {angle}° {name}", transform=ax.transAxes,
                    va="bottom")
    fig.supylabel("Samples meeting target (%)", x=0.005, y=0.58)
    fig.supxlabel("Allowed multiplicative factor", y=0.105)
    handles = [Line2D([], [], color=color, linestyle=line, marker=marker,
                      markersize=3.4, linewidth=1, label=label)
               for _, label, color, line, marker in METHODS]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               handlelength=1.25, columnspacing=1, handletextpad=0.4)
    for extension in ("pgf", "pdf"):
        fig.savefig(output / f"precision.{extension}", backend="pgf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Rendering requires pdflatex and the LaTeX stix package."
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "spl",
                        metavar="DIR", help="input directory (default: results/spl in the repository)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "spl-report",
                        metavar="DIR", help="output directory (default: runs/spl-report in the repository)")
    args = parser.parse_args()

    try:
        ratios = load_ratios(args.results)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_figure(ratios, args.output)
    write_table(ratios, args.output)


if __name__ == "__main__":
    main()
