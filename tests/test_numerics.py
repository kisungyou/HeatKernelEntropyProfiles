"""Deterministic numerical-certificate checks; no sampled data or experiments."""
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import heat_profile as heat


def reference_tail(t, degree):
    """Independent higher-precision evaluation with an exact exponent."""
    with localcontext() as ctx:
        # Binary64 input times (including subnormals) have finite exact decimal
        # expansions. This precision also leaves room for the integer factors.
        ctx.prec = 1200
        td = Decimal.from_float(float(t))
        exponent = -2 * td * degree * (degree + 1)
        divisor = 2 * td
        ctx.prec = 220
        ctx.rounding = ROUND_CEILING
        return exponent.exp().next_plus() / divisor


class NumericalCertificateTests(unittest.TestCase):
    def test_tail_encloses_high_precision_reference(self):
        times = heat.time_grid([10., 20., 35., 55., 75.])
        cases = [(float(t), 61) for t in times]
        cases += [(.125, 1), (1., 0), (.03125, 20), (1e-5, 256)]
        for t, degree in cases:
            with self.subTest(t=t, degree=degree):
                bound = heat.tail_bound(t, degree)
                truth = reference_tail(t, degree)
                self.assertGreaterEqual(Decimal.from_float(bound), truth)
                self.assertLessEqual(bound, math.nextafter(float(truth), math.inf))

    def test_monotonicity_condition_uses_exact_binary_time(self):
        for degree in [0, 1, 61, 256]:
            threshold = 1 / (2*degree + 1)**2
            for t in [math.nextafter(threshold, 0.), threshold,
                      math.nextafter(threshold, math.inf)]:
                numerator, denominator = t.as_integer_ratio()
                valid = numerator * (2*degree + 1)**2 >= denominator
                with self.subTest(t=t, degree=degree):
                    self.assertEqual(math.isfinite(heat.tail_bound(t, degree)), valid)

    def test_positive_underflow_is_rounded_up(self):
        smallest = math.nextafter(0., math.inf)
        for t, degree in [(200., 1), (1000., 1), (1e308, 61)]:
            with self.subTest(t=t, degree=degree):
                self.assertEqual(heat.tail_bound(t, degree), smallest)
        # A subnormal input also avoids a reciprocal overflow in the condition.
        self.assertEqual(heat.tail_bound(smallest, 256), math.inf)

    def test_cutoff_boundary_and_reported_grid(self):
        t = float(heat.time_grid([10.])[0])
        self.assertEqual(heat.cutoff(t, 1e-10), 61)
        boundary = heat.tail_bound(t, 61)
        self.assertEqual(heat.cutoff(t, boundary), 61)
        self.assertEqual(heat.cutoff(t, math.nextafter(boundary, 0.)), 62)
        for tol in [1e-5, 1e-10, 1e-50, math.nextafter(0., math.inf)]:
            degree = heat.cutoff(t, tol)
            self.assertLessEqual(heat.tail_bound(t, degree), tol)
            if degree > 1:
                self.assertGreater(heat.tail_bound(t, degree-1), tol)

    def test_invalid_tail_inputs_fail_explicitly(self):
        for t in [0., -1., math.nan, math.inf]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                heat.tail_bound(t, 61)
        for degree in [-1, 1.5, True]:
            with self.subTest(degree=degree), self.assertRaises(ValueError):
                heat.tail_bound(.1, degree)

    def test_production_degree_limit_rejects_unsupported_resolution(self):
        with self.assertRaisesRegex(ValueError, 'degree at most256'):
            heat.chebyshev_coefficients((math.nextafter(0., math.inf),), 1e-10)

    def test_full_error_envelope_is_outward(self):
        times = heat.time_grid([10., 20., 35., 55., 75.])
        beta, degree = heat.chebyshev_coefficients(tuple(times), 1e-10)
        diagonal = beta.sum(axis=1)
        for norm_error in [0., 2.**-52, 2e-10]:
            reported = heat._kernel_error_upper(beta, diagonal, times, degree, norm_error)
            with localcontext() as ctx:
                # At 1600 digits these finite binary-input sums/products are
                # exact for this test; the separately enclosed tail is added last.
                ctx.prec = 1600
                D = Decimal
                u = D.from_float(2.**-53)
                dx = 8 * (D.from_float(norm_error) + 16*u)
                for row, c, t, bound in zip(beta, diagonal, times, reported):
                    rounding = sum((D.from_float(float(b)) *
                                    (j*j*dx + 6*u*j*(j-1))
                                    for j, b in enumerate(row)), D(0))
                    rounding += 32*u*(degree+1)*D.from_float(float(c))
                    target = (D.from_float(heat.tail_bound(float(t), degree))
                              + rounding + D('1e-50'))
                    with self.subTest(t=t, norm_error=norm_error):
                        self.assertGreaterEqual(D.from_float(float(bound)), target)

    def test_fixed_coordinates_enclose_independent_legendre_evaluation(self):
        # Exact unit vectors include coincident, orthogonal and antipodal pairs.
        X = np.array([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [1., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
        times = heat.time_grid([10., 35., 75.])
        values, _, error, degree = heat.paired_kernels(X, times)
        with localcontext() as ctx:
            ctx.prec = 180
            D = Decimal
            for i, t in enumerate(times):
                td = D.from_float(float(t))
                for r, dot in enumerate([D(1), D(0), D(-1)]):
                    p0, p1 = D(1), dot
                    total = D(1) + 3*(-4*td).exp()*p1
                    for ell in range(2, degree+1):
                        p = ((2*ell-1)*dot*p1 - (ell-1)*p0)/ell
                        total += (2*ell+1)*(-2*td*ell*(ell+1)).exp()*p
                        p0, p1 = p1, p
                    discrepancy = abs(D.from_float(float(values[i, r]))-total)
                    self.assertLessEqual(discrepancy + reference_tail(float(t), degree),
                                         D.from_float(float(error[i])))


if __name__ == "__main__":
    unittest.main()
