"""The edge a column is driven at (T404): judged by what it does, there being no
reference to be equal to."""


import functools
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from apollo.config import problem
from apollo.core import backend, dg, driver, mesh
from apollo.core.parts import System
from apollo.core.physics import phmaxwell, twofluid
from apollo.verify import column, hall_column
from apollo.verify.oracle import REPO

jnp = backend.get('jax')
# Of the applied field, of the electric field, of the transverse field. Measured in
# this column: 0.006 to 0.009, 0.0016 to 0.0035 and 1.5e-4 (notes/T404.md); the C++
# solver's boundary has 12 and 0.9 for the last two (known-issues 13).
FILLS, CLEAN, SPEEDS = 0.02, 0.01, 1e-3


@functools.cache
def disc(h=0.14):
    """The unit disc."""
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, 'disc.msh')
        subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'mkdiscmesh.py'), '-o', path, '--outer', '1',
                        '--h-inner', str(h)], check=True, stdout=subprocess.DEVNULL)
        return dg.cubature(mesh.load(path), 1, (1,), 'jax')


def edge(**k):
    return twofluid.DrivenEdge(**{**dict(frequency=0.05, B_rmf=1.0, phase=0.3, rise_time=8.0, B_axial=2.0,
                                         electrons=None, ions=None, field=0), **k})


def vacuum(cleaning=1.0, end=12.0, **k):
    """The empty column: fields at rest but for the axial one, then driven."""
    d, bc = disc(), edge(**k)
    system = System(equations=(phmaxwell.PHMaxwell(1.0, 0.0, cleaning),), boundaries={1: bc})
    u = np.zeros(d.x.shape + (8,))
    u[..., 5] = bc.B_axial
    return d, bc, list(driver.run(d, system, u, driver.TimeLoop(times=tuple(np.linspace(0, end, 4)))))


class Applied(unittest.TestCase):
    def test_the_field_is_the_curl_of_one_potential(self):
        """dB/dt = -curl E, by differences, while it rises and after."""
        b, h = edge(), 1e-5
        x, y = np.random.default_rng(0).uniform(-1, 1, (2, 20))
        for t in (1.0, 5.0, 9.0):
            (_, ax, ay), (_, bx, by) = (b.applied(x, y, t + s, np) for s in (h, -h))
            up, down, right, left = (b.applied(x + dx, y + dy, t, np)[0] for dx, dy in (
                (0, h), (0, -h), (h, 0), (-h, 0)))
            np.testing.assert_allclose((ax - bx) / (2 * h), -(up - down) / (2 * h), atol=1e-8)
            np.testing.assert_allclose((ay - by) / (2 * h), (right - left) / (2 * h), atol=1e-8)
        _, bx, by = b.applied(x, y, 9.0, np)
        np.testing.assert_allclose(np.hypot(bx, by), 1)

    def test_what_it_imposes_and_what_it_leaves(self):
        q = np.random.default_rng(1).standard_normal((5, 18))
        nx, ny, x, y = 0.6, 0.8, 0.7, 0.7
        b = edge(electrons=0, ions=5, field=10, density=3.0, pressure=0.5, gas_gamma=1.5)
        q[:, [0, 5]] = np.abs(q[:, [0, 5]]) + 1
        ghost = b.ghost(q, nx, ny, x, y, 9.0, np)
        mean = (q + ghost) / 2                          # what the edge has in it
        ez, bx, by = b.applied(x, y, 9.0, np)
        np.testing.assert_allclose(mean[:, 6] * nx + mean[:, 7] * ny, 0, atol=1e-15)        # no ion crosses
        np.testing.assert_allclose(ghost[:, 0], 3)
        np.testing.assert_allclose(ghost[:, 1:4] / 3, q[:, 1:4] / q[:, :1])
        np.testing.assert_allclose((ghost[:, 4] - 0.5 * (ghost[:, 1:4] ** 2).sum(1) / 3) * 0.5, 0.5)
        np.testing.assert_allclose(mean[:, 12], ez)
        np.testing.assert_allclose(mean[:, 13] * nx + mean[:, 14] * ny, bx * nx + by * ny)
        np.testing.assert_allclose(mean[:, 15], 2.0)
        np.testing.assert_allclose(mean[:, 16], 0, atol=1e-15)
        for left in (lambda v: v[:, 13] * ny - v[:, 14] * nx, lambda v: v[:, 10], lambda v: v[:, 11],
                     lambda v: v[:, 17]):
            np.testing.assert_allclose(left(mean), left(q))


class EmptyColumn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.bc, cls.frames = vacuum()

    def test_the_applied_field_fills_it(self):
        want = column.vacuum(self.bc, 1.0, 1.0)(np.asarray(self.d.x), np.asarray(self.d.y), self.frames[-1].t)
        got = np.asarray(self.frames[-1].u)
        for i, w in enumerate(want):
            self.assertLess(np.abs(got[..., 2 + i] - w).max(), FILLS)
        self.assertLess(np.abs(got[..., 5] - 2).max(), 1e-10)

    def test_the_cleaning_potential_is_not_fed(self):
        for f in self.frames[1:]:
            self.assertLess(column.cleaning(np.asarray(f.u)), CLEAN)

    def test_the_cleaning_speed_does_not_matter(self):
        _, _, other = vacuum(cleaning=0.5)
        a, b = (np.asarray(f[-1].u)[..., 3:5] for f in (self.frames, other))
        self.assertLess(np.sqrt(((a - b) ** 2).mean() / (a ** 2).mean()), SPEEDS)


class SmallSignal(unittest.TestCase):
    """The report's column at a thousandth of its field: Ohm's law and nothing else."""

    def test_the_field_falls_off_as_the_closed_form_says(self):
        """Started on the closed form, a run stays on it; and it is the resistive skin
        depth, 4.07 mm, with the electrons' inertia, 3.4 % of the friction here."""
        period = 2 * np.pi / column.OMEGA
        depth = 1 / column.kappa(column.OMEGA, column.RESISTIVITY, column.ME / (column.DENSITY * column.E ** 2), 1e99,
                                 column.MU0).real
        self.assertAlmostEqual(depth / np.sqrt(2 * column.RESISTIVITY / (column.OMEGA * column.MU0)), 1, delta=0.03)
        self.assertGreater(abs(depth / np.sqrt(2 * column.RESISTIVITY / (column.OMEGA * column.MU0)) - 1), 0.01)
        c = column.configuration(0.03, start=period, end=period + 2e-8, frames=1, order=3, cfl=1.5)
        with tempfile.TemporaryDirectory() as work:
            column.write(work, c, 2.5e-3)
            p = problem.build(c, work)
        end = list(p.run(column.small_signal(p)(period)))[-1]
        off = column.off_the_closed_form(p, end.u, end.t, 4e-3)
        self.assertLess(off['transverse field'], 0.02)             # measured: 0.011
        self.assertLess(off['axial momentum of the electrons'], 0.02)
        self.assertEqual(end.limited, 0)
        # and with nothing of the plasma's answer it would not be: the applied field itself
        bare = np.array(end.u)
        _, bare[..., 13], bare[..., 14] = p.system.boundaries[1].applied(np.asarray(p.disc.x), np.asarray(p.disc.y),
                                                                         end.t, np)
        self.assertGreater(column.off_the_closed_form(p, bare, end.t, 4e-3)['transverse field'], 0.5)


class Column(unittest.TestCase):
    def test_gauss_and_the_well_on_states_made_up_here(self):
        c = column.configuration(30.0, end=1e-9, frames=1, order=1)
        with tempfile.TemporaryDirectory() as work:
            column.write(work, c, 4e-3)
            p = problem.build(c, work, 'numpy')
        eps0 = 1 / (column.MU0 * 9e12)
        self.assertLess(column.gauss(p.disc, p.u0, eps0), 1e-12)
        u = p.u0.copy()
        u[..., 15] -= 100e-4 * (1 - (p.disc.x ** 2 + p.disc.y ** 2) / column.RADIUS ** 2)
        self.assertAlmostEqual(float(column.well(p.disc, p.mesh, 160e-4)(u)), 100, delta=2)
        # a tenth of the electrons away, and then the field that goes with it
        u[..., 0] *= 0.9
        self.assertAlmostEqual(column.gauss(p.disc, u, eps0), 0.1, delta=1e-6)
        for k, x in ((10, p.disc.x), (11, p.disc.y)):
            u[..., k] = 0.05 * column.DENSITY * column.E / eps0 * x
        self.assertLess(column.gauss(p.disc, u, eps0), 1e-6)

    def test_the_configuration_says_what_the_edge_has(self):
        c = column.configuration(30.0, end=1e-9, frames=1)
        b = problem.system(c, (1,)).boundaries[1]
        self.assertAlmostEqual(b.pressure, 112.15, delta=0.01)
        self.assertEqual(b.density, column.DENSITY * column.ME)
        wrong = c.model_copy(update=dict(boundaries=[c.boundaries[0].model_copy(update=dict(rise_time=0.0))]))
        with self.assertRaisesRegex(ValueError, 'rise_time, density and pressure have to be positive'):
            problem.system(wrong, (1,))


class ReportsModel(unittest.TestCase):
    """verify/hall_column.py: the report's equations by other means."""

    def test_it_comes_to_the_linear_answer_and_to_the_largest_well(self):
        """At a weak drive nothing is driven; at the report's 30 G the well is the
        published one's two thirds of the largest, and the same on finer rings."""
        _, weak = hall_column.solve(0.03, 2e-6, samples=2, rings=16, harmonics=4)
        self.assertLess(abs(weak).max(), 1e-3)
        t, a = hall_column.solve(30.0, 3e-6, samples=3, rings=16, harmonics=5)
        _, b = hall_column.solve(30.0, 3e-6, samples=3, rings=24, harmonics=5)
        self.assertLess(np.abs(a - b).max(), 5)
        self.assertGreater(b[-1], 110)
        self.assertLess(b[-1], 125)


if __name__ == '__main__':
    unittest.main()
