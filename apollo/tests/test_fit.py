"""Least squares on runs: what is recovered, its uncertainty, what is refused (T402, T403)."""

import contextlib
import dataclasses
import functools
import io
import types
import unittest
from unittest import mock

import numpy as np
from scipy import optimize

from apollo.core import backend, driver
from apollo.core.physics import euler
from apollo.core.parts import System
from apollo.fit import least_squares, runs, sample
from apollo.tests import test_driver, test_grad, test_limiter
from apollo.verify import inverse

jnp = backend.get('jax')


class Vortex(unittest.TestCase):
    """T402: the answer is exact, so what is left is the scheme's error."""

    @classmethod
    def setUpClass(cls):
        cls.coarse = inverse.model(0, 2)
        cls.data = inverse.data()
        cls.found = [inverse.recover(cls.coarse, s, cls.data) for s in inverse.STARTS]

    def right(self, found, within):
        self.assertTrue(found.converged, found.reason)
        self.assertEqual(found.limited, 0)          # else the order is not the smooth scheme's
        self.assertEqual(found.identified, (True,) * 3)
        self.assertLess(inverse.error(found), within)

    def test_five_starts_come_to_the_answer(self):
        self.assertEqual(len(self.found), 5)
        for f in self.found:
            self.right(f, 0.03)
        # to one another they come far closer than to the answer
        self.assertLess(np.ptp([f.values for f in self.found], axis=0).max(), 1e-3 * inverse.error(self.found[0]))

    def test_the_error_falls_at_the_design_order(self):
        fine = inverse.model(1, 2)
        found = inverse.recover(fine, inverse.STARTS[0], self.data)
        self.right(found, 0.03)
        self.assertGreater(np.log2(inverse.error(self.found[0]) / inverse.error(found)), 2.5)

    def test_the_order_between_two_meshes(self):
        """Errors of 0.4 and 0.1 on triangles of half the side, of which there are four times as many."""
        def coarse(level, order):
            return types.SimpleNamespace(level=level, disc=types.SimpleNamespace(x=np.zeros((250 * 4 ** level, 3))),
                                         record=types.SimpleNamespace(steps=(1,)), runs=1, passes=1)

        def off(m, start, seen):
            v = inverse.TRUTH + [0.4 / 4 ** m.level, 0, 0]
            return types.SimpleNamespace(converged=True, limited=0, evaluations=1, values=v, sigma=v)
        with mock.patch.object(inverse, 'model', coarse), mock.patch.object(inverse, 'recover', off), \
                contextlib.redirect_stdout(io.StringIO()):
            rows = inverse.study(2, range(2), inverse.STARTS[:2])
        self.assertEqual([r['triangles'] for r in rows], [250, 1000])
        self.assertAlmostEqual(rows[1]['observed_order'], 2, delta=1e-9)

    def test_samples_of_another_time_give_another_answer(self):
        """The mutation tasks.md asks for: the fit converges, and not to the truth."""
        found = inverse.recover(self.coarse, inverse.STARTS[0], inverse.data(inverse.END + 0.05))
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.values[0], inverse.TRUTH[0] + 0.05, delta=0.01)
        with self.assertRaises(AssertionError):
            self.right(found, 0.03)


GAS = System(equations=(euler.Euler(1.4),), boundaries=test_limiter.GAS.boundaries)
NAMES = ('speed', 'density', 'pressure', 'bump')
TRUTH = np.array([0.4, 1.0, 1.0, 0.1])
SCALE = [0.4, 1.0, 1.0, 0.1]
SIGMA = 0.01


@functools.cache
def gas():
    """A gas pulled apart, seen at 40 points at two times by its density and its
    momentum in x. There is a bump in its density near a corner, 3 away from the
    nearest of them, and sound goes 1.2 in the time: the data say nothing about it."""
    d = test_limiter.disc(1)
    x, y = jnp.asarray(np.asarray(d.x)), jnp.asarray(np.asarray(d.y))
    m = test_limiter.mesh.load(test_limiter.MESH)
    rng = np.random.default_rng(403)
    k, basis = sample.at_points(m, 1, rng.uniform(1, 6, 40), rng.uniform(-4, 4, 40))
    basis = jnp.asarray(basis)[:, :, None]

    def make(p):
        v = p[0] * jnp.tanh((x - 5) / 1.5)
        rho = p[1] + p[3] * jnp.exp(-((x - 9) ** 2 + (y - 3.5) ** 2) / 0.5)
        return GAS, jnp.stack([rho, rho * v, 0 * x, 0 * x, p[2] / 0.4 + 0.5 * rho * v ** 2], -1)

    def observe(i, u):
        return (basis * u[k][..., :2]).sum(axis=1).ravel() if i else jnp.zeros(0)
    return runs.Model(d, make, driver.TimeLoop(times=(0.0, 0.5, 1.0)), observe)


class Uncertainty(unittest.TestCase):
    """T403: known parameters, known noise."""

    @classmethod
    def setUpClass(cls):
        cls.model = gas()
        cls.clean = cls.model(TRUTH).predicted
        start = TRUTH * [1.2, 0.9, 1.1, 1.0]
        cls.found = [least_squares.fit(cls.model, start, cls.noisy(cls, seed), SIGMA, names=NAMES, scale=SCALE,
                                       resolution=cls.model.one_step_more(TRUTH)) for seed in range(20)]

    def noisy(self, seed):
        return self.clean + SIGMA * np.random.default_rng(seed).standard_normal(self.clean.shape)

    def test_the_interval_of_one_sigma_covers_the_truth_as_often_as_it_should(self):
        off = np.array([(f.values - TRUTH)[:3] / f.sigma[:3] for f in self.found])
        self.assertTrue(all(f.converged for f in self.found))
        # 60 intervals at 0.683: 41, give or take 3.6; within two of those
        self.assertLessEqual(abs(int((np.abs(off) < 1).sum()) - 41), 7)
        # and all together, correlations included: the sum is chi2 with 60 degrees of freedom
        together = sum(d @ np.linalg.solve(f.covariance[:3, :3], d) for f in self.found
                       for d in [(f.values - TRUTH)[:3]])
        self.assertLess(abs(together - 60), 2 * np.sqrt(120))
        self.assertLess(abs(np.mean([f.chi2 / f.freedom for f in self.found]) - 1),
                        2 * np.sqrt(2 / (20 * self.found[0].freedom)))

    def test_what_the_data_do_not_constrain_has_no_value(self):
        for f in self.found:
            self.assertEqual(f.identified, (True, True, True, False))
            self.assertTrue(np.isnan([f.values[3], f.sigma[3]]).all())
            self.assertTrue(np.isnan(f.covariance[3]).all() and np.isnan(f.covariance[:, 3]).all())
            self.assertTrue(np.isfinite(f.covariance[:3, :3]).all())
            self.assertEqual(f.freedom, len(self.clean) - 4)
        self.assertIn('bump: not identified by these data', str(self.found[0]))

    def test_the_same_as_an_independent_least_squares(self):
        data = self.noisy(3)

        def seen(p):                    # the three that the data constrain
            s = self.model(np.append(p, TRUTH[3]))
            return s._replace(slope=s.slope[:, :3])
        theirs = optimize.least_squares(lambda p: (seen(p).predicted - data) / SIGMA, TRUTH[:3] * 1.1,
                                        jac=lambda p: seen(p).slope / SIGMA, method='lm', xtol=1e-12)
        ours = least_squares.fit(seen, TRUTH[:3] * 1.1, data, SIGMA, within=1e-5)
        self.assertLess(np.abs((theirs.x - ours.values) / ours.sigma).max(), 1e-3)
        np.testing.assert_allclose(np.linalg.inv(theirs.jac.T @ theirs.jac), ours.covariance, rtol=1e-4)
        self.assertAlmostEqual(2 * theirs.cost / ours.chi2, 1, delta=1e-6)

    def test_an_unknown_sigma_is_taken_from_the_residuals(self):
        f = least_squares.fit(self.model, TRUTH, self.noisy(5), names=NAMES, scale=SCALE, within=1e-3)
        same = self.found[5]
        self.assertTrue(f.converged)
        self.assertEqual(f.identified, same.identified)
        np.testing.assert_allclose(f.sigma[:3] / same.sigma[:3], (same.chi2 / same.freedom) ** 0.5, rtol=1e-3)

    def test_the_steps_are_held_until_a_state_does_not_allow_them(self):
        m = gas.__wrapped__()
        m(TRUTH)
        record = m.record
        m(TRUTH * 0.98)
        self.assertEqual((m.runs, m.passes, m.record), (1, 2, record))
        seen = m(TRUTH * [1, 1, 4, 1])                  # twice the sound speed
        self.assertEqual((m.runs, m.passes), (2, 4))
        self.assertGreater(m.record.steps[0], record.steps[0])
        self.assertTrue(np.isfinite(seen.slope).all())
        self.assertLess(np.abs(m.one_step_more(TRUTH)).max(), 1e-3)
        self.assertGreater(np.abs(m.one_step_more(TRUTH)).max(), 1e-14)


class Search(unittest.TestCase):
    """The search itself, on functions that cost nothing."""

    @staticmethod
    def curve(p):
        t = np.linspace(0, 1, 9)
        return runs.Seen(p[0] * np.exp(-p[1] * t), np.stack([np.exp(-p[1] * t), -p[0] * t * np.exp(-p[1] * t)], 1), 7)

    def test_a_far_start_and_the_count_of_the_limiter(self):
        data = self.curve([2.0, 3.0]).predicted
        f = least_squares.fit(self.curve, [30.0, 20.0], data, 0.1, names=('a', 'k'), scale=[1, 1], within=0)
        self.assertTrue(f.converged, f.reason)
        np.testing.assert_allclose(f.values, [2, 3], rtol=1e-9)
        self.assertEqual((f.limited, f.limited_at_the_end), (7 * f.evaluations, 7))

    def test_a_step_that_makes_it_worse_is_not_taken(self):
        """From 2 the linear problem of atan(p) = 0 asks for a step to -3.5, and from there for one to 14."""
        def model(p):
            return runs.Seen(np.arctan(p), np.array([[1 / (1 + p[0] ** 2)]]), 0)
        full = 2 - np.arctan(2) * 5
        self.assertGreater(abs(np.arctan(full)), np.arctan(2))
        f = least_squares.fit(model, [2.0], [0.0], 1e-6)
        self.assertTrue(f.converged, f.reason)
        self.assertLess(abs(f.values[0]), 1e-7)
        sums = [np.arctan(v[0]) ** 2 for v in f.path]
        self.assertEqual(sums, sorted(sums, reverse=True))
        self.assertGreater(f.evaluations, len(f.path))              # some were tried and left

    def test_what_a_model_says_of_its_runs(self):
        """The limiter's count of the pass a fit went by, and the refusals of the run whose steps it holds."""
        d, make = test_grad.gas()
        loop, values = driver.TimeLoop(times=(0.0, 0.02, 0.04)), np.array([4.0, 1.0])
        acted = sum(f.limited for f in driver.run(d, *make(jnp.asarray(values)), loop))
        self.assertGreater(acted, 100)

        def energy(i, u):
            return u[:3, 0, 4] if i else jnp.zeros(0)
        m = runs.Model(d, make, loop, energy)
        self.assertEqual(m(values).limited, acted)
        f = least_squares.fit(m, values, np.ones(6), 1.0, evaluations=1)
        self.assertEqual((f.limited, f.limited_at_the_end), (acted, acted))

        d = test_grad.square()
        still = jnp.asarray(np.tile(np.array([1, 0, 0, 0, 1.0]), d.x.shape + (1,)))

        def heated(p):
            return System(equations=(euler.Euler(5 / 3),), boundaries={1: euler.SlipWall()},
                          sources=(test_driver.Heating(p[0]),)), still
        loop, values = driver.TimeLoop(times=(0.0, 0.05)), np.array([30.0])
        refused = sum(f.refusals for f in driver.run(d, *heated(jnp.asarray(values)), loop))
        self.assertGreater(refused, 0)
        m = runs.Model(d, heated, loop, energy)
        m(values)
        self.assertEqual((m.runs, m.refusals), (1, refused))

    def test_a_state_has_to_allow_the_step_after_it_too(self):
        """The second frame's steps are four times the first's. A state between them that allows
        the first's alone sends the model back to a run of its own."""
        d = test_grad.square()

        def make(p):
            return System(equations=(euler.Euler(1.4),), boundaries={1: euler.SlipWall()}), \
                jnp.asarray(np.tile(np.array([1, 0, 0, 0, 1.0]), d.x.shape + (1,))) * p[0]
        loop, values = driver.TimeLoop(times=(0.0, 0.02, 0.04)), np.array([1.0])
        m = runs.Model(d, make, loop, lambda i, u: u[0, :1, 0])
        m(values)
        short, real = m.record.dt[0], m._run.forward
        u = make(values)[1]
        cold = u.at[..., 4].multiply(1 / 100)                       # sound at a tenth of the speed
        for between, runs_made in ((cold, 1), (u, 2)):
            m._run.record = dataclasses.replace(m.record, dt=(short, 4 * short))
            m.runs = 1
            passes = iter([lambda v: iter([(s, jnp.zeros((1,) + s.shape), 0) for s in (u, between, cold)]), real])
            with mock.patch.object(m._run, 'forward', lambda v: next(passes)(v)):
                m(values)
            self.assertEqual(m.runs, runs_made)

    def test_two_parameters_that_only_act_together(self):
        def product(p):
            seen = self.curve([p[0] * p[1], p[2]])
            a, k = seen.slope.T
            return runs.Seen(seen.predicted, np.stack([a * p[1], a * p[0], k], 1), 0)
        f = least_squares.fit(product, [1.0, 1.5, 2.0], self.curve([2.0, 3.0]).predicted, 0.01, within=1e-6)
        self.assertEqual(f.identified, (False, False, True))
        self.assertAlmostEqual(f.values[2], 3, delta=1e-6)
        self.assertAlmostEqual(f.at[0] * f.at[1], 2, delta=1e-6)

    def test_it_says_when_it_did_not_converge(self):
        data = self.curve([2.0, 3.0]).predicted
        f = least_squares.fit(self.curve, [30.0, 20.0], data, 0.1, scale=[1, 1], evaluations=2)
        self.assertFalse(f.converged)
        self.assertIn('stopped after 2 evaluations', f.reason)

        def only_at_the_start(p, start=[1.0, 1.0]):
            if list(p) != start:
                raise driver.RunFailure('refused there')
            return self.curve(p)
        f = least_squares.fit(only_at_the_start, [1.0, 1.0], data, 0.1)
        self.assertFalse(f.converged)
        self.assertIn('could not be run: refused there', f.reason)

    def test_it_goes_no_further_than_the_resolution(self):
        data = self.curve([2.0, 3.0]).predicted
        coarse = least_squares.fit(self.curve, [2.2, 3.3], data, 0.1, resolution=0.05, within=0)
        fine = least_squares.fit(self.curve, [2.2, 3.3], data, 0.1, within=0)
        self.assertTrue(coarse.converged and fine.converged)
        self.assertLess(coarse.evaluations, fine.evaluations)

    def test_what_is_refused(self):
        for why, args, more in (('at least as many data', ([1.0, 1.0], [1.0], 1.0), {}),
                                ('finite', ([1.0, np.nan], np.ones(9), 1.0), {}),
                                ('starts from 0', ([1.0, 0.0], np.ones(9), 1.0), {}),
                                ('sigma', ([1.0, 1.0], np.ones(9), 0.0), {})):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                least_squares.fit(self.curve, *args, **more)

    def test_a_point_outside_the_mesh(self):
        m = test_limiter.mesh.load(test_limiter.MESH)
        with self.assertRaisesRegex(ValueError, r'the point \(11, 0\) is in no triangle'):
            sample.at_points(m, 1, [5.0, 11.0], [0.0, 0.0])
        for order in (1, 2, 3):
            d = test_limiter.disc(order, 'numpy')
            x, y = np.random.default_rng(0).uniform(0.1, 4.9, (2, 50))
            k, w = sample.at_points(m, order, x, y)
            np.testing.assert_allclose((w * (d.x * d.y if order > 1 else d.x + d.y)[k]).sum(1),
                                       x * y if order > 1 else x + y, atol=1e-11)

    def test_the_cost_that_is_named(self):
        self.assertEqual(runs.cost(100.0, 2, 5), 100 * (3 + 1.9 * 10))


if __name__ == '__main__':
    unittest.main()
