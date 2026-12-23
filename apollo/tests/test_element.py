"""The reference element against exact integrals and exact derivatives."""

import unittest
from fractions import Fraction
from math import comb, factorial

import numpy as np

from apollo.core import element
from apollo.verify import transcribe_tables

ORDERS = (1, 2, 3)


def monomials(degree):
    return [(m, n) for m in range(degree + 1) for n in range(degree + 1 - m)]


def exact_rs(m, n):
    """Exact integral of r^m s^n: expand r = 2a - 1, s = 2b - 1, in integers."""
    total = Fraction(0)
    for i in range(m + 1):
        for j in range(n + 1):
            total += (comb(m, i) * comb(n, j) * 2 ** (i + j) * (-1) ** (m - i + n - j)
                      * Fraction(4 * factorial(i) * factorial(j), factorial(i + j + 2)))
    return float(total)


class Element(unittest.TestCase):
    def setUp(self):
        self.elements = {p: element.reference(p) for p in ORDERS}

    def test_sizes_are_those_of_the_solver(self):
        for p, e in self.elements.items():
            self.assertEqual((len(e.r), len(e.cub_w), len(e.edge_w)),
                             {1: (3, 12, 4), 2: (6, 19, 6), 3: (10, 36, 8)}[p])

    def test_tables_are_the_ones_in_the_headers(self):
        with open(transcribe_tables.TARGET) as fh:
            self.assertEqual(fh.read(), transcribe_tables.generate())

    def test_weights_sum_to_the_area(self):
        for e in self.elements.values():
            self.assertAlmostEqual(e.cub_w.sum(), 2.0, delta=1e-13)
            self.assertAlmostEqual(e.edge_w.sum(), 2.0, delta=1e-13)

    def test_cubature_is_exact_to_its_order(self):
        for p, e in self.elements.items():
            for m, n in monomials(3 * (p + 1)):
                with self.subTest(order=p, monomial=(m, n)):
                    q = (e.cub_w * e.cub_r ** m * e.cub_s ** n).sum()
                    self.assertAlmostEqual(q, exact_rs(m, n), delta=1e-13)

    def test_edge_rule_is_exact_to_degree_4p_plus_3(self):
        for p, e in self.elements.items():
            for m in range(4 * p + 4):
                with self.subTest(order=p, degree=m):
                    exact = 2.0 / (m + 1) if m % 2 == 0 else 0.0
                    self.assertAlmostEqual((e.edge_w * e.edge_z ** m).sum(), exact, delta=1e-13)

    def test_matrices_reproduce_polynomials_and_their_derivatives(self):
        for p, e in self.elements.items():
            z, one = e.edge_z, np.ones_like(e.edge_z)
            er = np.concatenate([z, -z, -one])
            es = np.concatenate([-one, z, -z])
            for m, n in monomials(p):
                with self.subTest(order=p, monomial=(m, n)):
                    u = e.r ** m * e.s ** n
                    r, s = e.cub_r, e.cub_s
                    dr = m * r ** max(m - 1, 0) * s ** n
                    ds = n * r ** m * s ** max(n - 1, 0)
                    self.assertLess(np.abs(e.V @ u - r ** m * s ** n).max(), 1e-12)
                    self.assertLess(np.abs(e.Dr @ u - dr).max(), 1e-12)
                    self.assertLess(np.abs(e.Ds @ u - ds).max(), 1e-12)
                    self.assertLess(np.abs(e.interp @ u - er ** m * es ** n).max(), 1e-12)

    def test_mass_matrix(self):
        """P1: the closed form of evidence/probe/dg_maxwell.py, (3/A)(4I - 1)
        with A = 2. Every order: the cubature's own mass matrix."""
        e = self.elements[1]
        self.assertLess(np.abs(e.inv_mass - 1.5 * (4 * np.eye(3) - 1)).max(), 1e-13)
        self.assertLess(np.abs(np.linalg.inv(e.inv_mass) - (np.eye(3) + 1) / 6).max(), 1e-13)
        for e in self.elements.values():
            mass = e.V.T @ (e.cub_w[:, None] * e.V)
            self.assertLess(np.abs(mass @ e.inv_mass - np.eye(len(e.r))).max(), 1e-12)

    def test_unsupported_orders_are_refused(self):
        for p in (0, 4, '1'):
            with self.assertRaisesRegex(ValueError, 'use 1, 2 or 3'):
                element.reference(p)


if __name__ == '__main__':
    unittest.main()
