"""Reproduce fixed configurations and Appendix D descriptive illustrations.

Run from the repository root:
    python code/reproduce_descriptive.py --example all --output runs/descriptive

PDF/PNG output uses Matplotlib's native fonts and needs no LaTeX installation.
The full defaults reproduce 30 descriptive constructions and 40 importance
replications. --quick uses three replications and is a smoke check only.
"""
import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np
from descriptive_core import (
    CONFIGURATIONS, descriptive_replications, display_name, importance_replications,
    make_digits, make_synthetic, metrics, normalize, profile_values, spectral_energies_s2,
)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("cannot save an empty result table")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.size": 9,
                         "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "savefig.dpi": 180})
    return plt


def save_figure(fig, output, stem):
    """Native PDF/PNG rendering, intentionally without PGF/LaTeX."""
    for suffix in ("pdf", "png"):
        fig.savefig(Path(output)/f"{stem}.{suffix}", bbox_inches="tight")


def gallery(output, plots=True):
    rows = make_synthetic(n=300, seed=7, kappa=140)
    summary, coordinates = [], []
    for name, X, w in rows:
        B = spectral_energies_s2(X, w, Lmax=180)
        m = metrics(X, w, B, degs=(15,))
        summary.append(dict(configuration=display_name(name), R=m['R'], B2=m['B2'],
                            ESS=m['ESS'], Heat15=m['g15'], Gaussian15=m['lc15']))
        coordinates.extend(dict(configuration=display_name(name), label=i+1,
                                x=x[0], y=x[1], z=x[2], weight=weight)
                           for i, (x, weight) in enumerate(zip(X, w)))
    write_csv(output/'table2_fixed_configurations.csv', summary)
    write_csv(output/'figure3_coordinates.csv', coordinates)
    if plots:
        plt = _plotting()
        fig = plt.figure(figsize=(7.0, 3.85))
        positions = [(0, 0, 2), (0, 2, 2), (0, 4, 2), (1, 1, 2), (1, 3, 2)]
        for (name, X, w), (row, col, span) in zip(rows, positions):
            ax = plt.subplot2grid((2, 6), (row, col), colspan=span, projection="mollweide", fig=fig)
            X = normalize(X)
            ax.scatter(np.arctan2(X[:, 1], X[:, 0]), np.arcsin(np.clip(X[:, 2], -1, 1)),
                       s=4.2, alpha=.58, linewidths=0)
            ax.set_title(display_name(name), fontsize=8.2, pad=3.0)
            ax.grid(True, alpha=.25, linewidth=.45)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.05, wspace=.08, hspace=.36)
        save_figure(fig, output, 'figure3_fixed_configurations')
        plt.close(fig)
    return summary


def digits(output, plots=True):
    rows, summary, curves = make_digits(), [], []
    angles = np.geomspace(5, 140, 75)
    for name, X, w in rows:
        B = spectral_energies_s2(X, w, Lmax=160)
        m = metrics(X, w, B, degs=(15,))
        summary.append(dict(representation=name, n=m['n'], ESS=m['ESS'],
                            ESS_H=m['ESSH'], Heat15=m['g15'], Gaussian15=m['lc15']))
        U, G, _ = profile_values(B, angles)
        curves.extend(dict(representation=name, angle=angle, effective_number=g, occupied_volume=u)
                      for angle, g, u in zip(angles, G, U))
    write_csv(output/'table3_digits.csv', summary)
    write_csv(output/'digits_profiles.csv', curves)
    if plots:
        plt = _plotting()
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.1))
        for name, X, w in rows:
            points = [row for row in curves if row['representation'] == name]
            axes[0].plot(angles, [row['effective_number'] for row in points], label=name)
            axes[1].plot(angles, [row['occupied_volume'] for row in points], label=name)
        for ax in axes:
            ax.set_xscale('log')
            ax.set_xlabel('Angular scale (degrees)')
            ax.grid(True, alpha=.3)
        axes[0].set_ylabel('Geometric effective particle number')
        axes[1].set_ylabel('Effective occupied volume fraction')
        axes[0].set_title('Descriptive digit representation')
        axes[1].set_title('Descriptive occupied volume')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0, .12, 1, 1))
        save_figure(fig, output, 'appendixD_digits_profiles')
        plt.close(fig)
    return summary


def replications(output, reps=30, plots=True):
    angles, profiles = descriptive_replications(reps)
    raw, summaries = [], []
    for kind, values in profiles.items():
        for r, (G, U) in enumerate(zip(values['effective_number'], values['occupied_volume'])):
            raw.extend(dict(configuration=display_name(kind), replication=r+1, angle=angle,
                            effective_number=g, occupied_volume=u)
                       for angle, g, u in zip(angles, G, U))
        qG = np.quantile(values['effective_number'], [.25, .5, .75], axis=0)
        qU = np.quantile(values['occupied_volume'], [.25, .5, .75], axis=0)
        summaries.extend(dict(configuration=display_name(kind), angle=a,
                              number_q25=qG[0,i], number_median=qG[1,i], number_q75=qG[2,i],
                              volume_q25=qU[0,i], volume_median=qU[1,i], volume_q75=qU[2,i])
                         for i,a in enumerate(angles))
    write_csv(output/'descriptive_replications.csv', raw)
    write_csv(output/'descriptive_replication_summary.csv', summaries)
    if plots:
        plt = _plotting()
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.3))
        for kind in CONFIGURATIONS:
            points = [row for row in summaries if row['configuration'] == display_name(kind)]
            for ax, field in zip(axes, ['number', 'volume']):
                line, = ax.plot(angles, [row[f'{field}_median'] for row in points], label=display_name(kind))
                ax.fill_between(angles, [row[f'{field}_q25'] for row in points],
                                [row[f'{field}_q75'] for row in points], color=line.get_color(), alpha=.15)
        for ax in axes:
            ax.set_xscale('log')
            ax.set_xlabel('Angular scale (degrees)')
            ax.grid(True, alpha=.3)
        axes[0].set_ylabel('Geometric effective particle number')
        axes[1].set_ylabel('Effective occupied volume fraction')
        fig.suptitle(f'Descriptive median and interquartile range ({reps} constructions)')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0, .18, 1, .98))
        save_figure(fig, output, 'appendixD_descriptive_replications')
        plt.close(fig)
    return dict(replications=reps, labels=180, concentration=100)


def importance(output, reps=40, plots=True):
    angles, Gs, Us, ESS = importance_replications(reps)
    raw = [dict(replication=r+1, angle=a, effective_number=g, occupied_volume=u, weight_ESS=ESS[r])
           for r,(G,U) in enumerate(zip(Gs,Us)) for a,g,u in zip(angles,G,U)]
    q = np.quantile(Gs, [.25,.5,.75], axis=0)
    summary = [dict(angle=a, q25=q[0,i], median=q[1,i], q75=q[2,i]) for i,a in enumerate(angles)]
    write_csv(output/'importance_replications.csv', raw)
    write_csv(output/'importance_summary.csv', summary)
    if plots:
        plt = _plotting()
        fig, ax = plt.subplots(figsize=(6,3.5))
        ax.plot(angles, q[1], label='Geometric effective particle number')
        ax.fill_between(angles, q[0], q[2], alpha=.2, linewidth=0, label='Descriptive interquartile range')
        ax.axhline(np.median(ESS), ls='--', color='k', label='Median weight ESS')
        ax.set_xscale('log')
        ax.set_xlabel('Angular scale (degrees)')
        ax.set_ylabel('Effective number')
        ax.set_title('Descriptive importance sampling for an antipodal target')
        ax.grid(True, alpha=.3)
        ax.legend(loc='upper center', bbox_to_anchor=(.5,-.2), frameon=False)
        fig.tight_layout()
        save_figure(fig, output, 'appendixD_importance_sampling')
        plt.close(fig)
    return dict(replications=reps, proposals=400, concentration=18,
                seed=3001, median_weight_ESS=float(np.median(ESS)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', nargs='+', choices=['all','gallery','digits','replications','importance'], default=['all'])
    parser.add_argument('--output', type=Path, default=Path('runs/descriptive'))
    parser.add_argument('--quick', action='store_true', help='Three replications per study; not published settings')
    parser.add_argument('--no-plots', action='store_true', help='Write numerical outputs without PDF/PNG')
    args = parser.parse_args(argv)
    selected = ['gallery','digits','replications','importance'] if 'all' in args.example else list(dict.fromkeys(args.example))
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(scope='Descriptive only; no population confidence claim', quick=args.quick,
                  python=platform.python_version(), packages={}, legacy_clip=1e-13,
                  input_policy='Unit vectors and normalized nonnegative weights validated without repairs', examples={})
    for name in ['numpy','scipy','matplotlib','scikit-learn']:
        try:
            report['packages'][name] = version(name)
        except PackageNotFoundError:
            report['packages'][name] = 'not installed'
    for name in selected:
        kwargs = dict(plots=not args.no_plots)
        if name in ('replications','importance'):
            kwargs['reps'] = 3 if args.quick else (30 if name=='replications' else 40)
        report['examples'][name] = globals()[name](args.output, **kwargs)
        print(f'Completed descriptive {name}', flush=True)
    (args.output/'descriptive_design.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Outputs: {args.output}')
    return report


if __name__ == '__main__':
    main()
