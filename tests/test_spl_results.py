"""Check the SPL table and the reference point marked in Figure 1."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from report_spl import load_ratios, write_table


class SphericalBandResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = ROOT / "results" / "spl"
        cls.ratios = load_ratios(cls.results)

    def test_table2_from_concentration_endpoints(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_table(self.ratios, output)
            self.assertEqual((output / "table2.csv").read_text(),
                             (self.results / "table2.csv").read_text())

    def test_factor_at_35_degrees_under_uniform_sampling(self):
        counts = {"complete_relative": 0, "paired_bernstein": 31, "hilbert_ball": 200}
        for method, count in counts.items():
            with self.subTest(method=method):
                ratios = self.ratios["uniform", 35, method]
                self.assertEqual(len(ratios), 200)
                self.assertEqual(sum(r <= 1.5 ** 2 for r in ratios.values()), count)
