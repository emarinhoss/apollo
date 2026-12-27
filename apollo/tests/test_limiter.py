"""Positive density and pressure: the scaling limiter and what it leaves alone."""

import dataclasses
import functools
import os
import re
import unittest

import numpy as np

from apollo.core import backend, dg, driver, limiter, mesh, timestep
from apollo.core.parts import System
from apollo.core.physics import euler, phmaxwell
from apollo.tests.test_driver import Heating
from apollo.tests.test_problem import ROOT

MESH = os.path.join(ROOT, 'euler', 'isentropicVortex', 'grid.msh')       # 10 x 10, 250 triangles
GAS = System(equations=(euler.Euler(1.4),), boundaries={1: euler.SlipWall()})


@functools.cache
def disc(order, xp_name='jax'):
    m = mesh.load(MESH)
    return dg.cubature(m._replace(tag=np.where(m.tag == mesh.INTERIOR, m.tag, 1)), order, (1,), xp_name)


def into_a_vacuum(order, background=1e-4):
    """A gas at rest whose density and pressure fall by four decades over a
    width of 0.5 at the radius 2: the plasma edge of known-issues 22 without its
    fields. It expands into the background faster than sound."""
    d = disc(order)
    r = np.hypot(np.asarray(d.x) - 5, np.asarray(d.y))
    f = background + (1 - background) * 0.5 * (1 - np.tanh((r - 2) / 0.5))
    u = np.zeros(r.shape + (5,))
    u[..., 0], u[..., 4] = f, f / 0.4
    return d, u


def everywhere(d, u):
    """The state at every point where a flux is evaluated, and at the nodes."""
    return np.concatenate([u, np.asarray(d.V) @ u, np.asarray(d.interp) @ u], axis=1)


def totals(d, u):
    return (np.asarray(d.cub_w * d.J) * (np.asarray(d.V) @ u)).sum(axis=(0, 1))


class NearVacuum(unittest.TestCase):
    def run_it(self, order, positivity, **k):
        d, u = into_a_vacuum(order)
        loop = driver.TimeLoop(times=(0.0, 0.5, 1.0), positivity=positivity, max_refusals=2)
        return d, u, list(driver.run(d, GAS, u, loop))

    def test_it_stays_positive_and_loses_nothing(self):
        for order in (1, 2):
            with self.subTest(order=order):
                d, u, frames = self.run_it(order, 'zhang-shu')
                self.assertEqual(frames[0].limited, 0)
                self.assertGreater(min(f.limited for f in frames[1:]), 100)
                for f in frames[1:]:
                    q = everywhere(d, np.asarray(f.u))
                    self.assertGreater(q[..., 0].min(), 0)
                    self.assertGreater(GAS.equations[0].pressure(q).min(), 0)
                    self.assertEqual(f.positivity, 'zhang-shu')
                    # between walls: mass and energy; the walls push on the momentum
                    kept = totals(d, np.asarray(f.u)) / np.where(totals(d, u) == 0, 1, totals(d, u))
                    self.assertAlmostEqual(kept[0], 1, delta=1e-11)
                    self.assertAlmostEqual(kept[4], 1, delta=1e-11)
                # it did expand: this is not a state that nothing happens to
                self.assertGreater(np.abs(np.asarray(frames[-1].u) - u).max(), 0.1)

    def test_without_it_the_run_is_refused_and_says_where(self):
        d, u = into_a_vacuum(1)
        with self.assertRaises(driver.RunFailure) as refused:
            self.run_it(1, 'none')
        said = str(refused.exception)
        m = re.search(r'stage (\d+) of step (\d+) of \d+, t = ([\d.e-]+): the (density|pressure) of '
                      r'fluid 1 is (-[\d.e-]+) in element (\d+), at the node \(([\d.-]+), ([\d.-]+)\)',
                      said)
        self.assertTrue(m, said)
        k, x, y = int(m[6]), float(m[7]), float(m[8])
        at = np.hypot(np.asarray(d.x)[k] - x, np.asarray(d.y)[k] - y)
        self.assertLess(at.min(), 1e-4)             # the place is a node of that element
        # at the foot of the edge, where the gas arrives at the background
        self.assertGreater(np.hypot(x - 5, y), 2)
        self.assertGreater(float(m[3]), 0)

    def test_a_limited_run_is_refused_where_the_limited_loop_goes_wrong(self):
        """Cooling takes the background's energy to nothing at t = 0.1, mean and all.
        Without the limiter the same loop goes wrong long before, at the edge."""
        d, u = into_a_vacuum(1)
        cooled = dataclasses.replace(GAS, sources=(Heating(-u[..., 4].min() / 0.1),))
        when = {}
        for name in limiter.NAMES:
            loop = driver.TimeLoop(times=(0.0, 0.2), positivity=name, max_refusals=0)
            with self.assertRaises(driver.RunFailure) as refused:
                list(driver.run(d, cooled, u, loop))
            m = re.search(r't = ([\d.e-]+): the pressure of fluid 1 is .* in element (\d+), at the node '
                          r'\(([\d.-]+), ([\d.-]+)\)', str(refused.exception))
            self.assertTrue(m, str(refused.exception))
            when[name] = float(m[1]), np.hypot(float(m[3]) - 5, float(m[4]))
        self.assertLess(when['none'][0], 0.05)
        self.assertLess(when['none'][1], 4)
        self.assertAlmostEqual(when['zhang-shu'][0], 0.1, delta=0.025)     # one step
        self.assertGreater(when['zhang-shu'][1], 4)           # in the background

    def test_at_p2_the_start_itself_is_negative_between_its_nodes(self):
        d, u = into_a_vacuum(2)
        self.assertGreater(u[..., 0].min(), 0)
        self.assertLess(everywhere(d, u)[..., 0].min(), 0)
        with self.assertRaisesRegex(driver.RunFailure, r'at the start.* density of fluid 1 is -.*at '
                                    r'the (cubature|edge) point'):
            self.run_it(2, 'none')


class WhatItDoes(unittest.TestCase):
    def setUp(self):
        self.d = disc(1, 'numpy')
        self.u = np.zeros(self.d.x.shape + (5,))
        self.u[..., 0], self.u[..., 1], self.u[..., 4] = 1.0, 0.5, 2.0

    def test_density(self):
        self.u[7, :, 0], self.u[7, :, 1] = [2.0, 1.5, -0.5], 0.0          # mean 1, at rest
        u, n = limiter.limit(self.d, GAS, self.u)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(u[7].mean(axis=0), self.u[7].mean(axis=0), rtol=1e-14)
        self.assertAlmostEqual(u[7, :, 0].min(), 1.01e-3, delta=1e-12)
        np.testing.assert_array_equal(np.delete(u, 7, 0), np.delete(self.u, 7, 0))

    def test_what_is_positive_and_under_a_thousandth_of_the_mean_is_scaled(self):
        """The margin, not the sign: the least value is above zero in both."""
        self.u[7, :, 0], self.u[7, :, 1] = [2.0, 0.9995, 0.0005], 0.0     # mean density 1, at rest
        self.u[3, :, 4] = [3.8745, 2.0, 0.1255]                           # pressure 2e-4, mean 0.75
        self.assertGreater(GAS.equations[0].pressure(self.u).min(), 0)
        u, n = limiter.limit(self.d, GAS, self.u)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(u[7, :, 0].min(), 1.01e-3, delta=1e-12)
        self.assertGreater(GAS.equations[0].pressure(u[3]).min(), 1e-3 * 0.75)

    def test_only_the_density_is_scaled_where_that_is_enough(self):
        self.u[7, :, 0], self.u[7, :, 1] = [2.0, 1.5, -0.5], 0.0
        self.u[7, :, 4] = [1.0, 2.0, 3.0]
        u, _ = limiter.limit(self.d, GAS, self.u)
        np.testing.assert_array_equal(u[7, :, 4], self.u[7, :, 4])

    def test_pressure(self):
        self.u[3, :, 4] = [4.0, 1.95, 0.05]                     # kinetic energy 0.125
        u, n = limiter.limit(self.d, GAS, self.u)
        self.assertEqual(n, 1)
        gas = GAS.equations[0]
        mean = gas.pressure(self.u[3].mean(axis=0))
        self.assertGreater(gas.pressure(u[3]).min(), 1e-3 * mean)
        self.assertLess(gas.pressure(u[3]).min(), 0.02 * mean)  # not further than it has to
        np.testing.assert_allclose(u[3].mean(axis=0), self.u[3].mean(axis=0), rtol=1e-14)

    def test_a_scaled_element_is_not_scaled_again(self):
        rng = np.random.default_rng(1)
        for order in (1, 2, 3):
            d = disc(order, 'numpy')
            u = np.ones(d.x.shape + (5,)) * [1.0, 0.3, -0.2, 0.1, 1.0]
            u = u * (1 + 1.2 * rng.uniform(-1, 1, u.shape))
            once, n = limiter.limit(d, GAS, u)
            self.assertGreater(n, 10)
            twice, again = limiter.limit(d, GAS, once)
            self.assertEqual(again, 0)
            np.testing.assert_array_equal(twice, once)
            mean = np.einsum('j,kjc->kc', (d.cub_w * d.V).sum(axis=0) / d.cub_w.sum(), u)
            sound = (mean[:, 0] > 0) & (GAS.equations[0].pressure(mean) > 0)
            self.assertGreater(sound.sum(), 100)
            q = everywhere(d, once)[sound]
            self.assertGreater(min(q[..., 0].min(), GAS.equations[0].pressure(q).min()), 0)

    def test_an_element_without_a_sound_mean_is_left_alone_and_refused(self):
        self.u[5, :, 4] = -1.0
        u, n = limiter.limit(self.d, GAS, self.u)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(u, self.u)
        self.assertTrue(np.isnan(timestep.bound(disc(1), backend.get('jax').asarray(u), 0.0, GAS, 1.0)))
        with self.assertRaisesRegex(driver.RunFailure, r'at the start.*pressure of fluid 1 is .* in '
                                    r'element 5, at the node .* 1 element\(s\)'):
            next(driver.run(disc(1), GAS, u, driver.TimeLoop(times=(0.0, 1.0))))

    def test_each_fluid_for_itself_and_the_fields_not_at_all(self):
        """Fields between two fluids, so that nothing rests on the usual order."""
        system = System(equations=(euler.Euler(1.4), phmaxwell.PHMaxwell(1.0, 1.0, 1.0),
                                   euler.Euler(5 / 3)), boundaries={})
        rng = np.random.default_rng(0)
        u = np.concatenate([self.u, rng.standard_normal(self.u.shape[:2] + (8,)), self.u], axis=-1)
        u[2, :, 0] = [3.0, 1.0, -1.0]
        u[4, :, 13] = [3.0, 1.0, -1.0]
        u[6, :, 0] = u[6, :, 13] = [3.0, 1.0, -1.0]
        for name in ('numpy', 'jax'):
            xp = backend.get(name)
            out, n = limiter.limit(disc(1, name), system, xp.asarray(u))
            out = np.asarray(out)
            self.assertEqual(int(n), 4)
            changed = np.argwhere((out != u).any(axis=1))
            self.assertEqual({tuple(c) for c in changed if c[1] in (0, 13)},
                             {(2, 0), (4, 13), (6, 0), (6, 13)})
            self.assertFalse([c for c in changed if 5 <= c[1] < 13 or c[0] not in (2, 4, 6)])

    def test_the_names(self):
        self.assertFalse(limiter.acts(GAS, 'none'))
        self.assertTrue(limiter.acts(GAS, driver.TimeLoop(times=(0, 1)).positivity))
        light = System(equations=(phmaxwell.PHMaxwell(1.0, 1.0, 1.0),), boundaries={})
        self.assertFalse(limiter.acts(light, 'zhang-shu'))
        with self.assertRaisesRegex(ValueError, "unknown positivity 'floor'"):
            next(driver.run(disc(1), GAS, self.u, driver.TimeLoop(times=(0, 1), positivity='floor')))


class WhatItLeavesAlone(unittest.TestCase):
    def test_a_run_it_never_acts_in_has_the_same_bits(self):
        x, y = (np.asarray(v) for v in (disc(1).x, disc(1).y))
        u = np.zeros(x.shape + (5,))
        u[..., 0], u[..., 4] = 1 + 0.3 * np.sin(x), 2.5 + 0.5 * np.cos(y)
        ends = {}
        for name in limiter.NAMES:
            loop = driver.TimeLoop(times=(0.0, 0.5), positivity=name)
            ends[name] = list(driver.run(disc(1), GAS, u, loop))[-1]
        self.assertEqual({f.limited for f in ends.values()}, {0})
        self.assertGreater(ends['none'].steps, 5)
        np.testing.assert_array_equal(*(np.asarray(f.u) for f in ends.values()))

    def test_every_stage_is_counted(self):
        """One element that is scaled in the first stage, over one step."""
        d, u = disc(1), np.zeros(disc(1).x.shape + (5,))
        u[..., 0], u[..., 4] = 1.0, 1.0
        u[7, :, 4] = [2.0, 1.0001, -0.0001]
        loop = driver.TimeLoop(times=(0.0, 1e-9))
        end = list(driver.run(d, GAS, u, loop))[-1]
        self.assertEqual((end.steps, end.limited), (1, 11))     # ten stages and the end
        self.assertEqual(dataclasses.replace(loop, positivity='none').positivity, 'none')


if __name__ == '__main__':
    unittest.main()
