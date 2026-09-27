"""Small design-contract and numerical-invariance checks; no simulation rerun."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from inference import paired_inference


class PairedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.],
            [0., -1., 0.], [0., 0., -1.],
        ])
        self.ids = np.array([50, 2, 40, 1, 30, 0])

    def infer(self, X=None, **overrides):
        kwargs = dict(unit_ids=self.ids, observation_independent_weights=True,
                      angles=[35., 75., 120.])
        kwargs.update(overrides)
        return paired_inference(self.X if X is None else X, **kwargs)

    def test_split_labels_preserve_units_pairing_and_intervals(self):
        original = self.infer()
        # Split the first unit into two labels, retaining its original mass.
        X = np.insert(self.X, 1, self.X[0], axis=0)
        ids = np.insert(self.ids, 1, self.ids[0])
        weights = np.array([1/12, 1/12] + [1/6] * 5)
        split = self.infer(X, unit_ids=ids, weights=weights)
        self.assertEqual(split["units"], 6)
        np.testing.assert_array_equal(split["unit_ids"], self.ids)
        np.testing.assert_array_equal(split["pair_ids"], self.ids.reshape(3, 2))
        for key in ["center", "radius", "lower", "upper", "N_lower", "N_upper", "selected"]:
            np.testing.assert_array_equal(split[key], original[key])

    def test_identifier_names_do_not_sort_or_change_pairing(self):
        reference = self.infer()
        renamed = self.infer(unit_ids=["z", "a", "y", "b", "x", "c"])
        np.testing.assert_array_equal(renamed["pair_ids"], [["z", "a"], ["y", "b"], ["x", "c"]])
        np.testing.assert_array_equal(renamed["center"], reference["center"])
        np.testing.assert_array_equal(renamed["N_report"], reference["N_report"])

    def test_coincident_independent_units_are_not_merged(self):
        X = np.repeat([[0., 0., 1.]], 6, axis=0)
        report = self.infer(X)
        self.assertEqual(report["units"], 6)
        # Every unit comes from the same point-mass law, whose effective number is one.
        self.assertTrue(np.all(report["N_lower"] <= 1))
        self.assertTrue(np.all(report["N_upper"] >= 1))

    def test_rotation_preserves_pairing_and_report(self):
        report = self.infer()
        rotated = self.infer(self.X[:, [2, 0, 1]])
        np.testing.assert_array_equal(rotated["pair_ids"], report["pair_ids"])
        for key in ["center", "lower", "upper", "N_report"]:
            np.testing.assert_allclose(rotated[key], report[key], rtol=1e-12, atol=1e-12)

    def test_zero_weight_label_is_removed_and_odd_last_unit_is_unused(self):
        report = self.infer(self.X[:5], unit_ids=self.ids[:5])
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(report["unused_unit_id"], self.ids[4])
        zero = self.infer(self.X, weights=[.2, .2, .2, .2, .2, 0])
        self.assertEqual(zero["labels"], 5)
        np.testing.assert_array_equal(zero["center"], report["center"])

    def test_requires_ids_and_weight_declaration(self):
        for kwargs in [dict(unit_ids=None), dict(observation_independent_weights=False),
                       dict(observation_independent_weights="True")]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.infer(**kwargs)

    def test_rejects_unequal_or_informative_unit_weights(self):
        with self.assertRaisesRegex(ValueError, "equal weights"):
            self.infer(weights=[.1, .1, .2, .2, .2, .2])
        # Equal label weights are not equal unit weights when one label is copied.
        with self.assertRaisesRegex(ValueError, "equal weights"):
            self.infer(np.insert(self.X, 1, self.X[0], axis=0),
                       unit_ids=np.insert(self.ids, 1, self.ids[0]))
        with self.assertRaises(ValueError):
            self.infer(weights=np.full(6, 1/6), observation_independent_weights=False)

    def test_rejects_inconsistent_ids_and_insufficient_units(self):
        with self.assertRaisesRegex(ValueError, "identical coordinates"):
            self.infer(unit_ids=[1, 1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            self.infer(self.X[:3], unit_ids=[1, 2, 3])
        for ids in [[1, 2, 3, 4, 5, None], [1, 2, 3, 4, 5, np.nan],
                    ["1", "2", "3", "4", "5", ""], [1, 2]]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.infer(unit_ids=ids)

    def test_rejects_invalid_weights_and_coordinates(self):
        for weights in [[-1, .4, .4, .4, .4, .4], np.ones(6),
                        [np.nan, .2, .2, .2, .2, .2]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.infer(weights=weights)
        for point in [[0., 0., 0.], [np.nan, 0., 1.], [2., 0., 0.]]:
            X = self.X.copy()
            X[0] = point
            with self.subTest(point=point), self.assertRaises(ValueError):
                self.infer(X)
        with self.assertRaises(ValueError):
            self.infer(self.X.astype(complex) + 1j)
        with self.assertRaises(ValueError):
            self.infer(weights=np.full(6, 1/6 + 1j))

    def test_grid_and_parameter_validation(self):
        invalid = [dict(angles=[]), dict(angles=[0]), dict(angles=[-1]),
                   dict(angles=[np.inf]), dict(angles=[[20, 30]]), dict(angles=[35 + 1j]),
                   dict(angles=np.full(1001, 75.)), dict(angles=[1e300]),
                   dict(angles=None, times=[1e-300]), dict(angles=None, times=[]),
                   dict(angles=None, times=[np.nan]), dict(angles=None),
                   dict(times=[.1]), dict(delta=0), dict(delta=1),
                   dict(delta=np.nan), dict(multiplicative_tolerance=1),
                   dict(multiplicative_tolerance=np.inf), dict(tol=0), dict(tol=np.nan)]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.infer(**kwargs)

    def test_times_and_angles_agree(self):
        angular = self.infer()
        timed = self.infer(angles=None, times=angular["times"])
        np.testing.assert_array_equal(angular["center"], timed["center"])
        np.testing.assert_array_equal(angular["N_report"], timed["N_report"])

    def test_reported_interval_relationships(self):
        report = self.infer()
        self.assertTrue(np.all(np.isfinite(report["lower"])))
        self.assertTrue(np.all(report["lower"] <= report["upper"]))
        self.assertTrue(np.all(report["N_lower"] <= report["N_report"]))
        self.assertTrue(np.all(report["N_report"] <= report["N_upper"]))
        self.assertTrue(np.all(report["error"] > 0))
        selected = report["selected"]
        self.assertTrue(np.any(selected))
        self.assertFalse(np.any(selected & report["failure"]))
        log_width = np.log(report["N_upper"] / report["N_lower"])
        self.assertTrue(np.all(log_width[selected] <= 2 * np.log(1.5)))


if __name__ == "__main__":
    unittest.main()
