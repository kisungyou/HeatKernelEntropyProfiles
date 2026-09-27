"""Export manuscript Table 1 and selected comparisons from saved results."""
import argparse
import csv
import json
from pathlib import Path
from replot_figures import read_rows


def summaries(root):
    results = root/'results'
    coverage = read_rows(results/'coverage.csv')
    large = json.loads((results/'n1200_reporting.json').read_text())
    labels = [('uniform', 'Uniform'), ('near_uniform', 'Weak departure'),
              ('vmf', 'vMF, concentration 4'), ('mixture', 'Antipodal mixture')]
    table = []
    for law, label in labels:
        row = {'population': label}
        for n in (100, 300):
            match = next(x for x in coverage if x['law'] == law and x['n'] == n)
            row[f'n_{n}'] = match['mean_certified_scales']
        row['n_1200'] = next(x for x in large if x['law'] == law)['mean_certified_scales']
        table.append(row)
    metrics = read_rows(results/'scale_metrics.csv')
    baseline = read_rows(results/'baselines.csv')
    tasks = json.loads((results/'particle_task.json').read_text())
    detail = {
        'uniform_n300_angle10': next(x for x in metrics if
                                    x['law'] == 'uniform' and x['n'] == 300 and x['angle'] == 10),
        'baseline_angle35': next(x for x in baseline if x['angle'] == 35),
        'target_mmd2_angle35': {x['condition']: x['target_MMD2_empirical'][2] for x in tasks},
    }
    return table, detail


def main():
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=repo)
    parser.add_argument('--output', type=Path, default=repo/'runs'/'tables')
    args = parser.parse_args()
    table, detail = summaries(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'table1_certified_scales.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (args.output/'main_text_comparisons.json').write_text(json.dumps(detail, indent=2)+'\n')
    for row in table:
        print(row['population'] + ': ' + ', '.join(f'{row[f"n_{n}"]:.2f}' for n in (100, 300, 1200)))


if __name__ == '__main__':
    main()
