"""Cross-check the supplied manuscript summaries against replicate archives."""
import csv
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class SavedResultsTests(unittest.TestCase):
    def test_replicates_support_main_summaries(self):
        out = ROOT/'results'
        design = json.loads((out/'design.json').read_text())
        self.assertEqual(design['main_repetitions'], 500)
        self.assertTrue(json.loads((out/'run_status.json').read_text())['complete'])
        with np.load(out/'replicates.npz', allow_pickle=False) as data:
            with (out/'scale_metrics.csv').open() as stream:
                for row in csv.DictReader(stream):
                    prefix = row['law']+'_'+row['n']
                    j = design['angles_degrees'].index(float(row['angle']))
                    truth = float(row['truth_A'])
                    for kind in ('raw', 'off'):
                        a = data[prefix+'_'+kind]
                        self.assertEqual(a.shape, (500, 5))
                        self.assertTrue(np.isfinite(a).all())
                        self.assertAlmostEqual(float(a[:, j].mean()-truth), float(row[kind+'_bias']), places=11)
                        self.assertAlmostEqual(float(np.mean((a[:, j]-truth)**2)), float(row[kind+'_mse']), places=11)
                    self.assertAlmostEqual(data[prefix+'_selected'][:, j].mean(), float(row['certification_rate']))
            with (out/'coverage.csv').open() as stream:
                for row in csv.DictReader(stream):
                    prefix = row['law']+'_'+row['n']
                    self.assertAlmostEqual(data[prefix+'_selected'].sum(axis=1).mean(), float(row['mean_certified_scales']))

    def test_table1_matches_manuscript_precision(self):
        import sys
        sys.path.insert(0, str(ROOT/'code'))
        from summarize_results import summaries
        table, _ = summaries(ROOT)
        expected = [('0.83', '2.06', '3.36'), ('0.79', '2.06', '3.31'),
                    ('0.00', '1.93', '3.00'), ('0.42', '1.89', '2.75')]
        for row, values in zip(table, expected):
            self.assertEqual(tuple(f'{row[f"n_{n}"]:.2f}' for n in (100, 300, 1200)), values)


if __name__ == '__main__':
    unittest.main()
