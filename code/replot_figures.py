"""Regenerate manuscript Figures 1 and 2 from saved results, without simulation."""
import argparse
import csv
import json
from pathlib import Path
from reproduce_revision import make_figures


def read_rows(path):
    def convert(value):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    with path.open(newline='') as stream:
        return [{key: convert(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]


def main():
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=repo, help='root containing input results/')
    parser.add_argument('--output', type=Path, default=repo/'runs'/'replot', help='destination root')
    args = parser.parse_args()
    results = args.root/'results'
    (args.output/'figures').mkdir(parents=True, exist_ok=True)
    make_figures(args.output, read_rows(results/'coverage.csv'),
                 read_rows(results/'scale_metrics.csv'),
                 json.loads((results/'particle_task.json').read_text()),
                 json.loads((results/'n1200_reporting.json').read_text()),
                 read_rows(results/'baselines.csv'))
    print('Replotted Figures 1 and 2 in', args.output/'figures')


if __name__ == '__main__':
    main()
