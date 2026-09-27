"""Validate descriptive inputs and the manuscript's retained numerical examples."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from descriptive_core import (
    display_name, heat_from_B, lc_diversity, make_synthetic, metrics,
    normalize, spectral_energies_s2, validate_measure,
)


def saved_rows(name):
    with (ROOT/'results'/'descriptive'/name).open() as stream:
        return list(csv.DictReader(stream))


class DescriptiveTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0., 1.], [0., 0., -1.]])
        self.w = np.array([.5, .5])

    def test_invalid_weights_or_geometry_are_rejected_by_estimators(self):
        bad = [(self.X, [2., -1.]), (self.X, [1., 1.]),
               (self.X, [0., 0.]), (self.X, [np.nan, 1.]),
               (np.zeros((2, 3)), self.w), (self.X*2, self.w),
               (np.array([[np.nan, 0., 1.], [0., 0., 1.]]), self.w)]
        for X, w in bad:
            for name, evaluate in [
                ('heat energies', lambda: spectral_energies_s2(X, w)),
                ('Gaussian similarity', lambda: lc_diversity(X, w, 15)),
                ('summaries', lambda: metrics(X, w)),
            ]:
                with self.subTest(estimator=name, X=X, w=w), self.assertRaises(ValueError):
                    evaluate()

    def test_bad_scales_are_rejected(self):
        B = spectral_energies_s2(self.X, self.w)
        for angle in (0, -1, np.nan, np.inf):
            with self.subTest(angle=angle):
                with self.assertRaises(ValueError):
                    heat_from_B(B, angle)
                with self.assertRaises(ValueError):
                    lc_diversity(self.X, self.w, angle)

    def test_normalization_is_explicit_and_cannot_repair_zero_vectors(self):
        with self.assertRaises(ValueError):
            validate_measure(2*self.X, self.w)
        X = normalize(2*self.X)
        checked_X, checked_w = validate_measure(X, self.w)
        np.testing.assert_array_equal(checked_X, self.X)
        np.testing.assert_array_equal(checked_w, self.w)
        with self.assertRaises(ValueError):
            normalize(np.zeros((1, 3)))

    def test_gallery_coordinates_and_weights_reproduce_saved_figure3(self):
        archived = saved_rows('figure3_coordinates.csv')
        for name, X, w in make_synthetic():
            points = [r for r in archived if r['configuration'] == display_name(name)]
            np.testing.assert_array_equal(X, [[float(r[k]) for k in ('x','y','z')] for r in points])
            np.testing.assert_array_equal(w, [float(r['weight']) for r in points])

    def test_table2_matches_manuscript_displayed_values(self):
        rows = saved_rows('table2_fixed_configurations.csv')
        expected = [('.993','4.79','1.4','1.4'), ('.006','4.78','2.9','2.9'),
                    ('.029','1.24','13.3','13.4'), ('.007','0.00','5.5','5.5'),
                    ('.005','0.00','29.7','29.7')]
        self.assertEqual(len(rows), len(expected))
        for row, target in zip(rows, expected):
            actual = (f"{float(row['R']):.3f}"[1:], f"{float(row['B2']):.2f}",
                      f"{float(row['Heat15']):.1f}", f"{float(row['Gaussian15']):.1f}")
            self.assertEqual(actual, target)
            self.assertEqual(round(float(row['ESS'])), 300)

    def test_table3_matches_manuscript_displayed_values(self):
        rows = saved_rows('table3_digits.csv')
        expected = [(300,300,300,'36.7','36.8'), (300,123,156,'15.4','15.5'),
                    (60,60,60,'9.8','9.9')]
        self.assertEqual(len(rows), len(expected))
        for row, target in zip(rows, expected):
            actual = (int(row['n']), round(float(row['ESS'])), round(float(row['ESS_H'])),
                      f"{float(row['Heat15']):.1f}", f"{float(row['Gaussian15']):.1f}")
            self.assertEqual(actual, target)


if __name__ == '__main__':
    unittest.main()
