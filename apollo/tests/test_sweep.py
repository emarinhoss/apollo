"""A batch of runs against each of its members run alone (T501).

The bound a batched member is held to is that of T302 as restated at Gate G3: ten
times the largest of three measures of what rounding does to that member, each a
whole run through the driver. Steps, sizes of step, refusals, the limiter's count
and `within_bound` are the member's own, exactly.

Exactly is only possible for a member whose counts rounding leaves alone. The
column at 1,000 G does not have that property (notes/T501.md), so the members
here are chosen to, and the test asserts it of every one of them.
"""

import dataclasses
import functools
import os
import tempfile
import unittest

import numpy as np

from apollo.config import parameters, problem, schema
from apollo.core import backend, driver
from apollo.sweep import batch, sizes
from apollo.verify import column, folders, independence

jnp = backend.get('jax')
SEEDS = (9, 10, 11)
EXACT = ('t', 'index', 'steps', 'dt', 'last_dt', 'refusals', 'within_bound', 'integrator', 'cfl',
         'safety', 'fixed_dt', 'positivity', 'limited')
# T404's column on a coarser mesh, for two frames of 5 ns
COLUMN = ('edge.B_rmf', 'friction.resistivity', 'edge.rise_time')
CALM, LIMITED, REFUSED, FAILS = ((30e-4, 5e-5, 1e-8), (700e-4, 5e-5, 1e-8), (30e-4, 0.05, 1e-8),
                                 (30e-4, 0.5, 1e-8))
LATE = (1.2, 5e-5, 4e-8)                    # 12,000 G: more refusals in the second frame than the first
VORTEX = ('euler.gas_gamma',)
GAMMAS = ((1.4,), (1.9,), (1.2,))


@functools.cache
def column_case():
    work = tempfile.mkdtemp()
    c = column.configuration(30, 5e-5, end=1e-8, frames=2, order=2, cfl=1.5, rise_time=1e-8)
    column.write(work, c, 6e-3)
    return c, work, problem.build(c, work)


@functools.cache
def vortex_case():
    path = os.path.join(independence.EXAMPLES, 'euler', 'isentropicVortex', 'isentropicVortex.json')
    c = folders.read_configuration(path).canonical()
    c.update(end=0.1, frames=2)
    c = schema.Configuration.model_validate(c)
    return c, os.path.dirname(path), problem.build(c, os.path.dirname(path))


def alone(case, names, values, start=None, **loop):
    """([the frames of the member run by itself], the message it gave up with or None)."""
    c, folder, _ = case
    p = problem.build(parameters.written(c, names, values), folder)
    u = p.u0 if start is None else start(p.u0)
    out = []
    try:
        for f in driver.run(p.disc, p.system, u, dataclasses.replace(p.loop, **loop)):
            out.append(f)
    except driver.RunFailure as e:
        return out, str(e)
    return out, None


def rounded(seed):
    return lambda u0: u0 * (1 + 2e-16 * np.random.default_rng(seed).choice([-1, 1], u0.shape))


def together(case, names, members, **loop):
    p = case[2]
    _, make = parameters.of(p, list(names))
    return list(batch.run(p.disc, make, np.array(members, dtype=np.float64), dataclasses.replace(p.loop, **loop)))


class Held(unittest.TestCase):
    def hold(self, case, names, members, **loop):
        """Every frame of every member of a batch against that member alone."""
        out = together(case, names, members, **loop)
        system = case[2].system
        for k, values in enumerate(members):
            mine, failed = alone(case, names, values, **loop)
            others = [alone(case, names, values, rounded(s), **loop) for s in SEEDS]
            for seen, why in others:            # what "exactly" asks of the member
                self.assertEqual((failed is None, [(f.steps, f.refusals, f.limited) for f in mine]),
                                 (why is None, [(f.steps, f.refusals, f.limited) for f in seen]),
                                 f'rounding alone changes the counts of member {values}')
            with self.subTest(member=values):
                for i, f in enumerate(mine):
                    g = out[i][k]
                    self.assertIsInstance(g, driver.Frame, f'frame {i}: {g}')
                    self.assertEqual([getattr(g, n) for n in EXACT], [getattr(f, n) for n in EXACT], f'frame {i}')
                    limit = independence.bound([independence.difference(system, o[i].u, f.u)[1]
                                                for o, _ in others])
                    self.assertLessEqual(independence.difference(system, g.u, f.u)[1], limit, f'frame {i}')
                if failed is None:
                    self.assertEqual(len(mine), len(out))
                    continue
                gone = out[len(mine)][k]
                self.assertIsInstance(gone, batch.Failure)
                self.assertEqual(gone.index, len(mine))
                self.assertEqual(gone.reason.split(': ')[0], failed.split(': ')[0])
                self.assertIn(f'refused {gone.refusals} time(s)', failed)
                self.assertEqual([out[i][k] for i in range(len(mine) + 1, len(out))],
                                 [None] * (len(out) - len(mine) - 1))
        return out

    def test_the_vortex_whose_members_differ_in_their_steps(self):
        out = self.hold(vortex_case(), VORTEX, GAMMAS)
        self.assertEqual(len({f.steps for f in out[1]}), 3, 'the members were to differ in their steps')

    def test_the_column_with_the_limiter_refusals_and_a_member_that_fails(self):
        out = self.hold(column_case(), COLUMN, (CALM, LIMITED, REFUSED, FAILS))
        calm, limited, refused, fails = out[2]
        self.assertEqual(calm.limited, 0)
        self.assertGreater(limited.limited, 100)
        self.assertGreater(refused.refusals, calm.refusals)
        self.assertIsNone(fails)
        self.assertEqual(out[1][3].index, 1)

    def test_a_member_that_fails_in_a_later_frame(self):
        out = self.hold(column_case(), COLUMN, (CALM, LATE), max_refusals=2)
        self.assertEqual(out[2][1].index, 2)
        self.assertIsInstance(out[1][1], driver.Frame)

    def test_within_bound_is_the_members_own(self):
        """A fixed step that one member's bound allows and another's does not."""
        case = vortex_case()
        bounds = [alone(case, VORTEX, v)[0][0].bound for v in GAMMAS]
        dt = float(np.sort(bounds)[1]) * 0.97       # between the least and the greatest of them
        out = self.hold(case, VORTEX, GAMMAS, fixed_dt=dt)
        self.assertEqual({f.within_bound for f in out[2]}, {True, False})


class Refused(unittest.TestCase):
    def setUp(self):
        self.p = vortex_case()[2]
        self.make = parameters.of(self.p, list(VORTEX))[1]

    def run_of(self, members):
        return list(batch.run(self.p.disc, self.make, members, self.p.loop))

    def test_what_is_not_a_batch(self):
        for members in (np.zeros(2), np.zeros((0, 1)), np.array([[np.nan]])):
            with self.subTest(members=members.tolist()), self.assertRaises(ValueError):
                self.run_of(members)
        with self.assertRaises(backend.PrecisionError):
            self.run_of(np.array([[1.4]], dtype=np.float32))

    def test_a_member_whose_start_is_not_admissible(self):
        out = self.run_of(np.array([[1.4], [0.5]]))            # a gamma below 1: no pressure
        failed = out[0][1]
        self.assertIsInstance(failed, batch.Failure)
        self.assertEqual((failed.index, failed.refusals), (0, 0))
        self.assertIn('not admissible', failed.reason)
        self.assertIsInstance(out[0][0], driver.Frame)
        self.assertEqual([f[1] for f in out[1:]], [None] * (len(out) - 1))
        self.assertEqual(out[-1][0].index, 2)


class Written(unittest.TestCase):
    def test_a_value_goes_into_its_block_and_nowhere_else(self):
        c = column_case()[0]
        new = parameters.written(c, ('edge.B_rmf', 'friction.resistivity'), (0.01, 2e-5))
        self.assertEqual(sorted(schema.changed(c.canonical(), new.canonical())),
                         ['boundaries[0].B_rmf', 'sources[6].resistivity'])
        self.assertEqual((new.boundaries[0].B_rmf, new.sources[6].resistivity), (0.01, 2e-5))
        self.assertNotEqual(new.hash(), c.hash())

    def test_what_is_refused(self):
        c = column_case()[0]
        for names, values in ((('edge.B_rmf',), (1.0, 2.0)), (('nobody.B_rmf',), (1.0,)),
                              (('edge.resistivity',), (1.0,))):
            with self.subTest(names=names), self.assertRaises(parameters.NotAParameter):
                parameters.written(c, names, values)


class Sizes(unittest.TestCase):
    def test_what_the_measure_of_the_batch_size_says(self):
        said = sizes.measure('vortex', sizes=(1, 3))
        self.assertEqual((said['case'], said['member']), ('vortex', {'euler.gas_gamma': 1.4}))
        self.assertEqual((said['steps_alone'], said['limited_alone']), ([0, 5, 5], [0, 0, 0]))
        one, three = said['sizes']
        self.assertEqual((one['size'], three['size']), (1, 3))
        self.assertEqual((one['steps'], three['limited']), ([0, 5, 5], [0, 0, 0]))
        self.assertEqual(one['same_bits_as'], [])
        for row in (one, three):
            self.assertLess(max(row['from_alone']), 1e-12)
            self.assertEqual(len(row['from_alone']), 3)
        self.assertEqual(one['from_a_batch_of_one'], [0.0] * 3)
        self.assertLess(max(three['from_a_batch_of_one']), 1e-12)


if __name__ == '__main__':
    unittest.main()
