"""A result does not depend on the threads or on the place in a batch (FR-009).

The devices need a GPU: python3 -m apollo.verify.independence devices, whose
result is in specs/001-.../notes/T302.md."""

import tempfile
import unittest

import jax
import numpy as np

from apollo.config import problem
from apollo.core.parts import System
from apollo.core.physics import advection, euler, phmaxwell
from apollo.verify import independence

# Of the size of each component. Measured: notes/T302.md.
BOUND = 1e-12


class Threads(unittest.TestCase):
    def test_one_thread_and_every_thread(self):
        with tempfile.TemporaryDirectory() as work:
            seen = independence.threads('formation-few', work)
        self.assertEqual(seen['cores'][0], 1)
        self.assertGreater(seen['cores'][1], 1)
        self.assertGreater(seen['steps'][0], 5)
        self.assertLess(seen['over_the_size'], BOUND)


class Batch(unittest.TestCase):
    def check(self, seen):
        self.assertLess(seen['over_the_size'], BOUND)
        self.assertLess(seen['position_over_the_size'], BOUND)

    def test_a_member_is_what_it_is_alone_in_every_position(self):
        for name, steps in (('vortex', 10), ('pulse', 10), ('formation', 3)):
            with self.subTest(name):
                self.check(independence.batch(name, n=3, steps=steps))

    def test_also_where_the_limiter_acts(self):
        self.check(independence.batch('gap', n=2, steps=2))

    def test_a_term_that_depends_on_the_batch_is_seen(self):
        def leaking(single):
            def together(states):
                out = jax.vmap(single)(states)
                return out * (1 + 1e-10 * (out - out[:1]))      # the first member's state leaks in
            return together

        def by_position(single):
            return lambda states: jax.vmap(single)(states) * (
                1 + 1e-10 * np.arange(len(states))[:, None, None, None])
        for wrong in (leaking, by_position):
            with self.subTest(wrong.__name__):
                seen = independence.batch('vortex', n=3, steps=5, advance=wrong)
                with self.assertRaises(AssertionError):
                    self.check(seen)
                # one state in every position: only the second depends on the place
                self.assertEqual(seen['position_identical'], wrong is leaking)
                self.assertEqual(seen['position_over_the_size'] > BOUND, wrong is by_position)


class Rounding(unittest.TestCase):
    def test_a_run_whose_start_is_changed_by_one_rounding_unit(self):
        seen = independence.rounding_run('vortex', seeds=(9, 10))
        self.assertEqual(len(seen['steps_each']), 3)
        self.assertEqual(len(seen['each']), 2)
        self.assertEqual(seen['different_ends'], 3)
        self.assertGreater(min(seen['each']), 0)
        self.assertLess(seen['over_the_size'], BOUND)


    def test_one_compiled_loop_beside_itself_starts_from_other_values(self):
        seen = independence.rounding('vortex', steps=5)
        self.assertGreater(seen['over_the_size'], 1e-17)
        self.assertLess(seen['over_the_size'], BOUND)


class Sizes(unittest.TestCase):
    def test_what_a_difference_is_measured_against(self):
        c, meshes = independence.configuration('formation-few')
        p = problem.build(c, meshes, 'numpy')
        size = independence.sizes(p.system, p.u0)
        rho, energy = p.u0[0, 0, 0], p.u0[0, 0, 4]
        np.testing.assert_allclose(size[:5], [rho, *[rho * np.sqrt(5 / 3 * 2 / 3 * energy / rho)] * 3,
                                              energy], rtol=1e-9)
        # the bias field alone: electric fields against c0 times it
        np.testing.assert_allclose(size[10:], [18e3] * 3 + [6e-3] * 4 + [18e3], rtol=1e-9)
        same, most = independence.difference(p.system, p.u0, p.u0)
        self.assertEqual((same, most), (True, 0))
        u = p.u0.copy()
        u[3, 1, 11] = 18.0
        same, most = independence.difference(p.system, u, p.u0)
        self.assertFalse(same)
        self.assertAlmostEqual(most, 1e-3, delta=1e-12)
        u[3, 1, 11] = np.nan
        self.assertEqual(independence.difference(p.system, u, p.u0)[1], np.inf)

    def test_a_system_without_a_size_of_its_own(self):
        s = System(equations=(advection.Advection(1.0, 0.0), phmaxwell.PHMaxwell(1.0, 1.0, 1.0),
                              euler.Euler(1.4)), boundaries={})
        u = np.zeros((2, 3, 14))
        u[..., 0], u[..., 9], u[..., 13] = -4.0, 1.0, 2.5
        size = independence.sizes(s, u)
        self.assertEqual((size[0], size[1]), (4, 1))
        self.assertTrue((size > 0).all())


if __name__ == '__main__':
    unittest.main()
