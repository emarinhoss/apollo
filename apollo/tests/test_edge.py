"""The edge a column is driven at (T404): judged by what it does, there being no
reference to be equal to."""


import contextlib
import dataclasses
import functools
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from apollo.config import problem, schema
from apollo.core import backend, dg, driver, mesh
from apollo.core.parts import System
from apollo.core.physics import euler, phmaxwell, twofluid
from apollo.fit import least_squares, runs
from apollo.verify import column, column_fit, hall_column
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


class CoilEdge(unittest.TestCase):
    """The wall of a column whose coils are far outside (T405, evidence/stx/PROPOSAL.md)."""

    def test_what_it_imposes_and_what_it_leaves(self):
        rng = np.random.default_rng(2)
        q = rng.standard_normal((5, 18))
        q[:, [0, 5]] = np.abs(q[:, [0, 5]]) + 1
        b = twofluid.CoilEdge(0.05, 0.3, np.array([0.0, 4.0, 10.0]), np.array([0.0, 1.0, 4.0]), np.array([2.0, 3.0, 9.0]))
        nx, ny, t = 0.6, 0.8, 6.0
        ghost = b.ghost(q, nx, ny, 0.7, 0.7, t, np)
        mean = (q + ghost) / 2
        a = 2 * np.pi * 0.05 * t + 0.3
        coils = 2.0 * np.array([np.cos(a), np.sin(a)])          # 2 at t = 6, on the second line
        turning = (coils[1] - coils[0]) / np.sqrt(2)            # the coils' B_theta at (0.7, 0.7)
        # on a side that stands square to the radius it is twice that, whatever is inside
        square = (q + b.ghost(q, np.sqrt(0.5), np.sqrt(0.5), 0.7, 0.7, t, np)) / 2
        np.testing.assert_allclose((square[:, 14] - square[:, 13]) / np.sqrt(2), 2 * turning)
        # and on any other side a field that has it already, and any B_r, is left alone
        right = q.copy()
        radial = rng.standard_normal(5)
        right[:, 13], right[:, 14] = (radial - 2 * turning) / np.sqrt(2), (radial + 2 * turning) / np.sqrt(2)
        np.testing.assert_allclose(b.ghost(right, nx, ny, 0.7, 0.7, t, np)[:, 13:15], right[:, 13:15])
        np.testing.assert_allclose(mean[:, 15], 5.0)
        np.testing.assert_allclose(mean[:, 16:], 0, atol=1e-15)
        for s in (0, 5):                                        # neither fluid crosses, and nothing else is done to it
            np.testing.assert_allclose(mean[:, s + 1] * nx + mean[:, s + 2] * ny, 0, atol=1e-15)
            np.testing.assert_allclose(ghost[:, [s, s + 3, s + 4]], q[:, [s, s + 3, s + 4]])
        np.testing.assert_allclose(ghost[:, 10:13], q[:, 10:13])
        np.testing.assert_allclose(ghost[:, 13] * nx + ghost[:, 14] * ny, q[:, 13] * nx + q[:, 14] * ny)

    def test_the_field_falls_off_as_the_closed_form_says(self):
        """The conductor of SmallSignal, started on the closed form of this edge."""
        period = 2 * np.pi / column.OMEGA
        c = column.under_coils(column.configuration(0.03, start=period, end=period + 2e-8, frames=1, order=3, cfl=1.5), 0.03)
        with tempfile.TemporaryDirectory() as work:
            column.write(work, c, 2.5e-3)
            p = problem.build(c, work)
        end = list(p.run(column.small_signal(p)(period)))[-1]
        off = column.off_the_closed_form(p, end.u, end.t, 4e-3)
        self.assertLess(off['transverse field'], FILLS)
        self.assertLess(off['axial momentum of the electrons'], FILLS)
        self.assertEqual(end.limited, 0)

    def test_from_rest_the_field_comes_in_as_another_method_has_it(self):
        """No field at the start, so that all there is came through this edge, while its table
        rises and after. What a sudden or a slow start leaves behind dies away over 4.5 us,
        which is why this is not held to the steady rotation. The 20 ns of the test above do
        not show what an edge does in the end: with the field held at the angle of each side of
        the polygon, and not of the circle, they pass and this is 0.3 off."""
        c = column.under_coils(column.configuration(0.03, end=0.6e-6, frames=1, order=2, cfl=1.5), 0.03)
        b = c.boundaries[0].model_copy(update=dict(times=[0.0, 0.4e-6, 0.6e-6], vacuum=[0.0, 3e-6, 3e-6], axial=[160e-4] * 3))
        c = c.model_copy(update=dict(boundaries=[b]))
        with tempfile.TemporaryDirectory() as work:
            column.write(work, c, 5e-3)
            p = problem.build(c, work)
        last = list(p.run())[-1]
        x, y, u = np.asarray(p.disc.x), np.asarray(p.disc.y), np.asarray(last.u)
        inside = np.hypot(x, y) < column.RADIUS - 4e-3
        want = np.stack(column.rising(p, last.t)(x, y), axis=-1)[inside]
        off = np.sqrt(((u[..., 13:15][inside] - want) ** 2).sum() / (want ** 2).sum())
        self.assertLess(off, 0.09)          # measured: 0.064; at P3 0.025, with a table that rises for 0.8 us

    def test_what_is_refused(self):
        c = column.under_coils(column.configuration(30.0, end=1e-9, frames=1), 30.0)
        self.assertEqual(problem.system(c, (1,)).boundaries[1].vacuum.tolist(), [30e-4] * 2)
        for bad in (dict(times=[0.0, 0.0]), dict(times=[0.0]), dict(vacuum=[1.0]), dict(axial=[1.0, 1.0, 1.0])):
            wrong = c.model_copy(update=dict(boundaries=[c.boundaries[0].model_copy(update=bad)]))
            with self.assertRaisesRegex(ValueError, 'times has to rise'):
                problem.system(wrong, (1,))


class Supply(unittest.TestCase):
    """The pairs put in where the ions run thin."""
    GIVEN = dict(density=3.0, time=0.5, electron_mass=0.1, ion_mass=2.0, electron_temperature=0.7, ion_temperature=0.2,
                 gas_gamma=1.5)

    def test_alone_in_a_box_both_fluids_gain_the_same_number(self):
        """n = 3 - 2 exp(-t/0.5) from n = 1, at the temperatures it comes with; what is dense is left alone."""
        d, supply = disc(), twofluid.PairSupply(**self.GIVEN)
        fluid = euler.Euler(1.5)
        system = System(equations=(fluid, fluid, phmaxwell.PHMaxwell(1.0, 0.0, 1.0)), boundaries={1: twofluid.ConductingWall()},
                        sources=(supply,))
        for n0, want in ((1.0, 3 - 2 * np.exp(-0.4 / 0.5)), (4.0, 4.0)):
            u = np.zeros(d.x.shape + (18,))
            for s, m, T in ((0, 0.1, 0.7), (5, 2.0, 0.2)):
                u[..., s], u[..., s + 4] = n0 * m, n0 * T / 0.5
            last = np.asarray(list(driver.run(d, system, u, driver.TimeLoop(times=(0.0, 0.4))))[-1].u)
            electrons, ions = last[..., 0] / 0.1, last[..., 5] / 2.0
            np.testing.assert_allclose(electrons, ions, rtol=1e-12)
            np.testing.assert_allclose(ions, want, rtol=1e-6)
            np.testing.assert_allclose(last[..., 4] * 0.5 / electrons, 0.7, rtol=1e-12)
            np.testing.assert_allclose(last[..., 9] * 0.5 / ions, 0.2, rtol=1e-12)
            np.testing.assert_allclose(last[..., [1, 2, 3, 6, 7, 8, *range(10, 18)]], 0, atol=1e-12)

    def test_the_configuration_makes_it(self):
        c = column.configuration(30.0, end=1e-9, frames=1)
        given = {**{k: v for k, v in self.GIVEN.items() if 'mass' not in k}, 'me': 0.1, 'mi': 2.0}
        block = schema.SOURCES['pairSupply'].model(kind='pairSupply', name='s', InpRange=[5], OutRange=[0, 4, 5, 9], **given)
        self.assertEqual(problem.system(c.model_copy(update=dict(sources=[block])), (1,)).sources,
                         (twofluid.PairSupply(**self.GIVEN),))
        for bad in given:
            with self.assertRaisesRegex(ValueError, 'every number has to be positive'):
                problem.system(c.model_copy(update=dict(sources=[block.model_copy(update={bad: 0.0})])), (1,))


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
        # what differs around the axis is averaged over it: 5 G more at one side, 5 G less at the other
        tilted = p.u0.copy()
        tilted[..., 15] += 5e-4 * p.disc.x / (column.RADIUS / 100)
        self.assertAlmostEqual(float(column.well(p.disc, p.mesh, 160e-4)(tilted)), 0, delta=1e-9)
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
        for bad in ('rise_time', 'density', 'pressure'):
            wrong = c.model_copy(update=dict(boundaries=[c.boundaries[0].model_copy(update={bad: 0.0})]))
            with self.subTest(bad), self.assertRaisesRegex(ValueError, 'rise_time, density and pressure have to be positive'):
                problem.system(wrong, (1,))


class Fitting(unittest.TestCase):
    """verify/column_fit.py: what goes into the fit, without its runs."""

    def test_the_data_and_their_sigma(self):
        t, a, b = column_fit.digitized('fig4')
        self.assertEqual((len(t), t[0], t[-1]), (30, 0.5, 15.0))
        s = column_fit.sigma(t, (a + b) / 2)
        self.assertAlmostEqual(s[-1], 2, delta=0.02)            # flat
        self.assertAlmostEqual(s[4], np.hypot(2, 0.1 * 50), delta=0.4)     # 50 G in a microsecond
        self.assertEqual(len(column_fit.digitized('fig5')[0]), 42)

    def test_the_linear_step_to_other_data_is_that_of_a_fit(self):
        rng = np.random.default_rng(0)
        slope, s, change = rng.uniform(1, 2, 9), rng.uniform(1, 2, 9), rng.uniform(-1, 1, 9)
        found = least_squares.fit(lambda p: runs.Seen(slope * p[0], slope[:, None], 0), [1.0], 3 * slope + change, s,
                                  within=0)
        exact = np.linalg.lstsq((slope / s)[:, None], change / s, rcond=None)[0][0]
        self.assertAlmostEqual(column_fit.moved(slope, s, change), exact, delta=1e-12)
        # the search ends where its sum of squares no longer changes: at the root of the rounding
        self.assertAlmostEqual(found.values[0] - 3, exact, delta=1e-7)

    def test_the_well_and_its_slope_come_from_one_pass(self):
        """A few steps of a coarse column with an axial field that its resistivity moves."""
        with tempfile.TemporaryDirectory() as work:
            p = column_fit.problem(30.0, work, order=1, h=5e-3, cfl=1.0)
            p = dataclasses.replace(p, loop=dataclasses.replace(p.loop, times=(0.0, 2e-9, 5e-9)))
        r2 = (np.asarray(p.disc.x) ** 2 + np.asarray(p.disc.y) ** 2) / column.RADIUS ** 2
        u = np.array(p.u0)
        u[..., 15] -= 0.01 * (1 - r2)
        m = column_fit.model(dataclasses.replace(p, u0=u))
        eta = np.array([5.2e-5])
        seen = m(eta)
        self.assertEqual((seen.predicted.shape, seen.slope.shape), ((2,), (2, 1)))
        self.assertAlmostEqual(seen.predicted[0], 100, delta=3)
        central = (m.predict(eta * 1.01) - m.predict(eta * 0.99)) / (0.02 * eta)
        np.testing.assert_allclose(seen.slope[:, 0], central, rtol=1e-3)
        # every run made for it has said of itself, at every frame, whether it was sound
        self.assertEqual([w for w, _, _ in m.watched], ['the run whose steps are held', 'a forward pass'] +
                         ['a run with the held steps'] * 2)
        for _, _, answers in m.watched:
            said = column_fit.by_frame(answers)
            self.assertEqual(set(said), {'limited', 'least_density', 'greatest_density', 'gauss_over_ne',
                                         'greatest_speed_over_c0'})
            self.assertEqual({len(v) for v in said.values()}, {3})
            self.assertAlmostEqual(said['least_density'][0], 1, delta=1e-12)
            self.assertLess(max(said['gauss_over_ne']), 0.1)
            self.assertEqual(said['limited'], [0, 0, 0])

    def test_what_the_prediction_is_held_to(self):
        t, first, second = column_fit.digitized('fig5')
        figure = (first + second) / 2
        run = dict(well_G=figure, limited=0, refusals=0, failed=None)
        self.assertTrue(column_fit.predicted(run)['holds'])
        ripple = 40 * (np.abs(t - 3.0) < 0.05)                  # one frame, late: the plateau's mean hardly moves
        for bad in (dict(limited=1), dict(refusals=1), dict(failed='broke up'), dict(well_G=figure[:20]),
                    dict(well_G=1.06 * figure), dict(well_G=figure + ripple),
                    dict(well_G=np.interp(t - 0.25, t, figure))):
            self.assertFalse(column_fit.predicted(dict(run, **bad))['holds'], bad)

    def test_the_score(self):
        """Numbers for a pencil: every point has 2 G of sigma and moves 1 G for 1e-7 ohm m."""
        def scored(meshes=(3.0, 2.0), **change):
            fit = dict(slope_G_per_ohm_m=[1e7] * 4, sigma_G=[2.0] * 4, well_G=[10.0, 20.0, 30.0, 40.0], data_G=[13.0, 17.0, 33.0, 37.0],
                       resistivity=5e-5, sigma=3e-7, chi2=12.0, freedom=3, of_the_first_digitization=5.02e-5, of_the_second=4.98e-5)
            fit.update(change)
            with tempfile.TemporaryDirectory() as work:
                out = column_fit.Folder(work)
                for name, said in (('fit', fit), *((f'refine-{k}', dict(failed=None, limited=0, refusals=0, well_G=[w + d for w in fit['well_G']]))
                                                   for k, d in enumerate(meshes))):
                    with open(out.path(name), 'w') as fh:
                        json.dump(said, fh)
                return column_fit.score(out)
        s = scored()
        # chi2 is four times its freedom: twice the sigma; half of the 4e-7 between the digitizations; the larger shift
        for part, want in (('of_the_residuals', 6e-7), ('of_the_digitization', 2e-7), ('of_the_mesh', 3e-7)):
            self.assertAlmostEqual(s['parts'][part] / want, 1, delta=1e-9)
        self.assertAlmostEqual(s['sigma'] / 7e-7, 1, delta=1e-9)            # 36 + 4 + 9 = 49
        self.assertAlmostEqual(s['sigmas_from']['5.2e-5'], 2 / 0.7, delta=1e-9)
        self.assertAlmostEqual(s['residual_rms_G'], 3, delta=1e-9)
        self.assertAlmostEqual(s['moves']['refine-0']['value'] / -3e-7, 1, delta=1e-9)
        # 5.160475e-5 is what 1.7 stands for, and it goes as the square: (1.65/1.7)^2, (1.75/1.7)^2
        np.testing.assert_allclose(s['allowed'], (4.861382e-5, 5.468496e-5), rtol=1e-6)
        self.assertTrue(s['agrees'])
        for value in (4.86e-5, 5.47e-5):
            self.assertFalse(scored(resistivity=value)['agrees'], value)
        self.assertTrue(s['mesh_converged'])                                # 1 G apart, under half of 3
        self.assertFalse(scored(meshes=(3.0, 1.0))['mesh_converged'])       # 2 G apart
        self.assertFalse(scored(meshes=(3.0,))['mesh_converged'])           # nothing to agree with
        self.assertAlmostEqual(scored(chi2=0.3)['parts']['of_the_residuals'] / 3e-7, 1, delta=1e-9)     # never narrowed

    def test_when_the_mutation_is_seen(self):
        fit = dict(gauss=15.0, converged=True, reason='', resistivity=2e-5, path=[7e-5, 2e-5], chi2=1.0, refusals=0,
                   runs=[dict(limited=[0, 0])])
        self.assertTrue(column_fit.mutated(fit, 5.1e-5, 1e-6)['seen'])
        for bad in (dict(refusals=1), dict(runs=[dict(limited=[0, 3])]), dict(failed='broke up'),
                    dict(resistivity=5.4e-5)):
            self.assertFalse(column_fit.mutated(dict(fit, **bad), 5.1e-5, 1e-6)['seen'], bad)
        # whatever kind of search it was, one that did not converge has no value to compare, however
        # far off the last it tried was
        for how in ({}, dict(how='secant steps on whole runs')):
            self.assertTrue(column_fit.mutated(dict(fit, **how), 5.1e-5, 1e-6)['seen'])
            for bad in (dict(converged=False), dict(converged=False, resistivity=None), dict(resistivity=np.nan)):
                said = column_fit.mutated(dict(fit, **how, **bad), 5.1e-5, 1e-6)
                self.assertEqual((said['seen'], said['last']), (False, 2e-5), (how, bad))
        self.assertFalse(column_fit.mutated(fit, 5.1e-5, 1e-5)['seen'])         # within five sigmas
        # inside what the report's figures allow, however many sigmas away
        self.assertFalse(column_fit.mutated(dict(fit, resistivity=5.4e-5), 4.9e-5, 1e-7)['seen'])

    def test_the_search_by_whole_runs(self):
        """Runs whose well goes as the root of the resistivity: it ends at the data's own value,
        and a run that did not finish ends the search instead of being used."""
        t, first, second = column_fit.digitized('fig4')
        class Ran:
            status = {'status': 'finished'}

        def rows(ran):
            eta = float(os.path.basename(os.path.dirname(ran)))
            well = (first + second) / 2 * (eta / 1e-5) ** 0.5
            return [dict(well_G=w, limited=0, refusals=0, density=[1, 1], gauss_over_ne=0,
                         greatest_electron_speed_over_c0=0) for w in (0, *well)], Ran
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(column_fit, 'subprocess'), mock.patch.object(column, 'write', return_value='x'), \
                mock.patch.object(column, 'rows', rows), \
                mock.patch.object(column_fit, 'problem', lambda *a, **k: mock.Mock(configuration=mock.Mock(
                    canonical=lambda: {'x': 1}))):
            out = column_fit.Folder(work)
            column_fit.secant(out, 15.0, 2.0, work, start=(2e-5, 1.6e-5))
            found = out.read('mutation-15')
            self.assertTrue(found['converged'])
            self.assertLess(abs(found['resistivity'] - 1e-5), 2 * found['sigma'])
            self.assertEqual(len(found['runs']), len(found['path']))
            self.assertTrue(column_fit.mutated(found, 5e-5, 1e-6)['seen'])
            # a last run a sigma and a half away is not the end, one at half a sigma is
            for away, runs_made in ((1.5, 3), (0.5, 2)):
                last = 1e-5 + away * found['sigma']
                column_fit.secant(out, 15.0 + away, 2.0, os.path.join(work, str(away)), start=(1.2e-5, last))
                self.assertEqual(len(out.read(f'mutation-{15 + away:g}')['path']), runs_made)
            Ran.status = {'status': 'failed'}
            with self.assertRaisesRegex(driver.RunFailure, 'is failed'):
                column_fit.secant(out, 14.0, 2.0, work)

    def test_the_bracketing_search(self):
        """Wells that never come near the data: it ends where a fine scan has the least sum of
        squares, and one that is stopped too early does not say that it converged. In the third
        case the first least falls beside a run already made, on either side of which others are:
        it is the least of a curve through its neighbours, and no run has been made at it."""
        t, first, second = column_fit.digitized('fig4')
        data = (first + second) / 2
        s, far = column_fit.sigma(t, data), [1.2e-5, 9e-6, 3.7e-5, 8e-5, 2e-5]

        def well(eta):
            return 180 * np.exp(-6 * 1.2e-5 / eta / t) / (1 + eta / 2.5e-5)

        def rows(ran):
            w = well(float(os.path.basename(os.path.dirname(ran))))
            return [dict(well_G=v, limited=0, refusals=0, density=[1, 1], gauss_over_ne=0,
                         greatest_electron_speed_over_c0=0) for v in (0, *w)], mock.Mock(status={'status': 'finished'})
        fine = np.geomspace(1e-5, 4e-5, 4001)
        exact = fine[np.argmin([(((well(e) - data) / s) ** 2).sum() for e in fine])]
        for before, most, converged in ((far, 6, True), (far, 2, False), ([1.35e-5, 1.752e-5, 2.28e-5], 6, True)):
            with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(column_fit, 'subprocess'), mock.patch.object(column, 'write', return_value='x'), \
                    mock.patch.object(column, 'rows', rows), \
                    mock.patch.object(column_fit, 'problem', lambda *a, **k: mock.Mock(configuration=mock.Mock(
                        canonical=lambda: {'x': 1}))):
                out = column_fit.Folder(work)
                with open(out.path('mutation-15'), 'w') as fh:
                    json.dump(dict(path=before), fh)
                column_fit.bracket(out, 15.0, 2.0, work, most=most)
                found = out.read('mutation-15-bracketed')
            if converged:                       # a least that a run was made at, and a sigma to say so by
                self.assertGreater(len(found['path']), 1)
                self.assertIn(found['path'][-1], [r['resistivity'] for r in found['runs']])
                self.assertIsNotNone(found['sigma'])
            self.assertEqual(found['converged'], converged)
            self.assertEqual(column_fit.mutated(found, 5e-5, 1e-6)['seen'], converged)
            if converged:
                self.assertLess(abs(found['resistivity'] - exact), found['sigma'])
                self.assertEqual([r['resistivity'] for r in found['runs'] if r['chi2'] < found['chi2']], [])

    def test_what_is_there_is_not_run_again(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            out = column_fit.Folder(work)
            with open(out.path('fit'), 'w') as fh:
                json.dump({'resistivity': 1.0}, fh)
            column_fit.fit(out, 30.0, 1.5)
            self.assertEqual(out.read('fit'), {'resistivity': 1.0})


    def test_a_run_that_is_refused_is_a_result_and_a_fit_without_a_value_is_none(self):
        def refused(self, *a):
            yield from ()
            raise driver.RunFailure('frame 1 refused')
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            out = column_fit.Folder(work)
            with mock.patch.object(problem.Problem, 'run', refused):
                column_fit.one_run(out, 'x', 30.0, 1.5, resistivity=5e-5, h=5e-3)
            self.assertEqual((out.read('x')['failed'], out.read('x')['well_G']), ('frame 1 refused', []))
            for bad in (dict(resistivity=np.nan, converged=True), dict(resistivity=1.0, converged=False)):
                with open(out.path('fit'), 'w') as fh:
                    json.dump(dict(bad, reason='why'), fh)
                with self.assertRaisesRegex(ValueError, 'the fit has none: why'):
                    column_fit.one_run(out, 'predict', 160.0, 1.5)

    def test_the_step_is_chosen_by_the_rule(self):
        def chosen(**change):
            with tempfile.TemporaryDirectory() as work:
                out = column_fit.Folder(work)
                for c in column_fit.TRIED:
                    said = dict(well_G=[10.0, 20.0 + 0.01 * c ** 4], limited=0, refusals=0)
                    said.update(change.get(f'at_{c:g}'.replace('.', '_'), {}))
                    with open(out.path(f'cfl-{c:g}'), 'w') as fh:
                        json.dump(said, fh)
                return column_fit.choose(out)[0]
        self.assertEqual(chosen(), 2.0)                 # 0.15 G from its half; 3 is 0.76
        self.assertEqual(chosen(at_2=dict(well_G=[10.0, 20.31])), 1.5)          # 0.3 G from that at 1
        self.assertEqual(chosen(at_2=dict(limited=1)), 1.5)
        self.assertEqual(chosen(at_2=dict(refusals=1)), 1.5)
        self.assertEqual(chosen(at_2=dict(failed='not finite', well_G=[])), 1.5)
        with self.assertRaisesRegex(ValueError, 'no cfl'):
            chosen(at_0_5=dict(well_G=[0, 0]), at_0_75=dict(well_G=[0, 0]), at_2=dict(limited=1))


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
