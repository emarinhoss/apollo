"""The cost of a run, estimated before it and compared with it afterwards."""

import dataclasses
import os
import unittest
from unittest import mock

import numpy as np

from apollo.config import estimate, problem
from apollo.core import driver
from apollo.tests.test_problem import ROOT, configuration


def small(name='maxwell/circularPulse/circularPulse.pin', mesh='grid.msh', **changes):
    c = configuration(name).model_copy(update=dict(mesh=mesh, **changes))
    return problem.build(c, os.path.join(ROOT, os.path.dirname(name)))


def actual(p, e):
    frames = list(p.run())
    device, cores = estimate.here(frames[-1].u)
    return estimate.Actual(p.configuration.hash(), device, cores, sum(f.steps for f in frames),
                           sum(f.refusals for f in frames), 1.0)


class Estimate(unittest.TestCase):
    def test_steps_are_exact_where_the_speed_is_constant(self):
        for name, mesh, changes in (
                ('maxwell/circularPulse/circularPulse.pin', 'grid.msh', dict(end=0.3, frames=3)),
                ('advection/advection.pin', 'test.msh', dict(frames=2))):
            with self.subTest(name):
                p = small(name, mesh, **changes)
                e = estimate.estimate(p, probe_seconds=0.02)
                a = actual(p, e)
                self.assertTrue(e.steps_exact)
                self.assertEqual((a.steps, a.refusals), (e.steps, 0))
                self.assertGreater(e.steps, 2 * p.configuration.frames)
                self.assertEqual(estimate.score(e, a)['steps'], 1)

    def test_the_fastest_set_is_named(self):
        vortex = small('euler/isentropicVortex/isentropicVortex.pin', 'grid.msh', end=0.1)
        self.assertEqual(estimate._fastest(vortex), ('euler', True))
        c = configuration('multifluid/rmf_frc/antenna/vacuum.pin')
        p = problem.build(c, os.path.join(ROOT, 'multifluid/rmf_frc/antenna'), 'numpy')
        self.assertEqual(estimate._fastest(p), ('maxwell', False))
        slow = c.model_copy(update=dict(equations=[*c.equations[:2], c.equations[2].model_copy(
            update=dict(c0=1.0))]))
        p = problem.build(slow, os.path.join(ROOT, 'multifluid/rmf_frc/antenna'), 'numpy')
        self.assertEqual(estimate._fastest(p), ('eulerElc', True))
        # light first, but a fluid close behind that may overtake it
        c = configuration('multifluid/rmf_frc/phase3/03-formation/formation.pin')
        p = problem.build(c, os.path.join(ROOT, 'multifluid/rmf_frc/phase3/03-formation'), 'numpy')
        self.assertEqual(estimate._fastest(p), ('maxwell', True))

    def test_what_the_numbers_are_made_of(self):
        """With a clock that gains a second between two readings."""
        p = small(end=0.3, frames=3, safety=0.5)
        with mock.patch.object(estimate.time, 'perf_counter', mock.Mock(side_effect=range(99))):
            e = estimate.estimate(p)
        self.assertEqual(e.seconds_per_step, 0.5)               # two steps in a second
        self.assertEqual(e.seconds, 0.5 * e.steps + 1)          # one loop to compile, for every frame
        self.assertEqual(e.first_loop_seconds, 1)
        # frames of one length and of twice that: other numbers of steps, and still one loop
        uneven = dataclasses.replace(p, loop=dataclasses.replace(p.loop, times=(0.0, 0.1, 0.3)))
        with mock.patch.object(estimate.time, 'perf_counter', mock.Mock(side_effect=range(99))):
            two = estimate.estimate(uneven)
        self.assertEqual(len({f.steps for f in list(uneven.run())[1:]}), 2)
        self.assertEqual(two.seconds, 0.5 * two.steps + 1)
        self.assertEqual(actual(p, e).steps, e.steps)
        m = mock.Mock(argument_size_in_bytes=1, output_size_in_bytes=20, temp_size_in_bytes=300)
        self.assertEqual(estimate._memory(mock.Mock(memory_analysis=lambda: m)), 321)
        with self.assertRaisesRegex(estimate.EstimateError, 'does not say'):
            estimate._memory(mock.Mock(memory_analysis=lambda: None))

    def test_the_loop_it_times_is_the_one_the_run_uses(self):
        """Every loop that is called comes from `driver.frame_loop`, asked with the
        configuration's own limiter."""
        name, asked = 'euler/isentropicVortex/isentropicVortex.pin', []
        real = driver.frame_loop

        def loop_for(system, loop):
            f, calls = real(system, loop), []
            asked.append((loop.positivity, calls))
            return mock.Mock(side_effect=lambda *a: calls.append(1) or f(*a), lower=f.lower)
        for positivity in ('zhang-shu', 'none'):
            asked.clear()
            p = small(name, 'grid.msh', end=0.1, positivity=positivity)
            with mock.patch.object(driver, 'frame_loop', loop_for):
                estimate.estimate(p, probe_seconds=1e-9)
            self.assertEqual({a[0] for a in asked}, {positivity})
            self.assertEqual([len(a[1]) for a in asked], [3])       # once to warm up, twice for its time

    def test_the_devices_own_peak(self):
        def on(stats):
            return estimate.peak_memory(mock.Mock(devices=lambda: {mock.Mock(
                memory_stats=lambda: stats)}))
        self.assertEqual(on({'bytes_in_use': 1, 'peak_bytes_in_use': 7}), 7)
        self.assertIsNone(on(None))
        self.assertIsNone(on({'bytes_in_use': 1}))

    def test_time_and_memory_grow_with_the_run(self):
        short, long = (estimate.estimate(small(end=t, frames=1), probe_seconds=0.05)
                       for t in (0.1, 10.0))
        self.assertGreater(long.steps, 90 * short.steps)
        self.assertGreater(long.seconds, short.seconds)
        # the run holds at least the state it is given and the one it returns
        self.assertGreater(short.memory_bytes, 2 * 224 * 3 * 8 * 8)
        self.assertGreater(short.seconds_per_step, 0)

    def test_a_state_that_is_not_admissible(self):
        p = small()
        with self.assertRaisesRegex(estimate.EstimateError, 'not admissible'):
            estimate.estimate(dataclasses.replace(p, u0=np.full_like(p.u0, np.nan)))
        with self.assertRaisesRegex(estimate.EstimateError, 'would take .* steps'):
            estimate.estimate(small(cfl=1e-12))
        c = configuration('advection/advection.pin')
        with self.assertRaisesRegex(estimate.EstimateError, 'nothing moves'):
            estimate.estimate(small('advection/advection.pin', 'test.msh', equations=[
                c.equations[0].model_copy(update=dict(ux=0.0, uy=0.0))]))


class Score(unittest.TestCase):
    e = estimate.Estimate('h', 'cpu A', 4, 100, True, 'maxwell', 0.1, 1, 0.5, 50.0)
    a = estimate.Actual('h', 'cpu A', 4, 110, 0, 100.0)

    def test_ratios(self):
        self.assertEqual(estimate.score(self.e, self.a), {'steps': 1.1, 'seconds': 2.0})

    def test_a_run_after_its_estimate_does_not_pay_for_the_first_loop_again(self):
        e = dataclasses.replace(self.e, first_loop_seconds=10.0)
        self.assertEqual(estimate.score(e, self.a)['seconds'], 2.0)
        self.assertEqual(estimate.score(e, dataclasses.replace(
            self.a, after_estimate=True))['seconds'], 100 / 40)

    def test_another_device_or_configuration_is_refused(self):
        for name, other in (('device', 'gpu B'), ('cores', 1), ('configuration_hash', 'g')):
            with self.subTest(name), self.assertRaisesRegex(estimate.EstimateError, name):
                estimate.score(self.e, dataclasses.replace(self.a, **{name: other}))


if __name__ == '__main__':
    unittest.main()
