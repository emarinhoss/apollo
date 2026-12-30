"""Derivatives of a run with its steps held: forward, reverse and differences (T401)."""

import dataclasses
import functools
import os
import re
import unittest

import jax
import numpy as np

from apollo.config import parameters, problem
from apollo.core import backend, dg, driver, grad, mesh, timestep
from apollo.core.parts import System
from apollo.core.physics import euler, phmaxwell, twofluid
from apollo.tests import test_driver, test_limiter
from apollo.tests.test_problem import ROOT, configuration

jnp = backend.get('jax')
GAS = test_limiter.GAS


@functools.cache
def square():
    return dg.cubature(mesh.load(test_driver.MESH), 1, (1,), 'jax')


def gas():
    """A uniform gas pulled apart at the first value, of the density of the second."""
    d = test_limiter.disc(1)
    x = jnp.asarray(np.asarray(d.x))

    def make(p):
        v = p[0] * jnp.tanh((x - 5) / 0.5)
        return GAS, jnp.stack([p[1] * jnp.ones_like(x), v, 0 * x, 0 * x, 1 + 0.5 * v ** 2], axis=-1)
    return d, make


def light():
    """A pulse between conducting walls: the speed of light, and the pulse's width."""
    d = square()
    x, y = (jnp.asarray(np.asarray(v)) for v in (d.x, d.y))

    def make(p):
        bz = jnp.exp(-((x - x.mean()) ** 2 + (y - y.mean()) ** 2) / p[1] ** 2)
        u = jnp.stack([0 * x] * 5 + [bz] + [0 * x] * 2, axis=-1)
        return System(equations=(phmaxwell.PHMaxwell(p[0], 1.0, 1.0),),
                      boundaries={1: phmaxwell.ConductingWall()}), u
    return d, make


def plasma():
    """Two fluids and fields with friction and an antenna: the resistivity, the
    antenna's field and the density."""
    d, (system, q, _) = square(), test_driver.two_fluid(('electrons', 'ions', 'fields'))
    x, y = (np.asarray(v) for v in (d.x, d.y))
    radius = float(np.hypot(x, y).max())
    wave = jnp.asarray(1 + 0.1 * np.sin(3 * x))[..., None] * jnp.asarray(q)

    def make(p):
        antenna = twofluid.RMFAntenna(1.0, p[1], 0.0, 0.1, 0.5 * radius, 0.3 * radius, np.inf, 1.0, 1.0)
        friction = twofluid.Resistivity(1.0, 0.01, 1.0, test_driver.GAMMA, p[0])
        scale = jnp.where(jnp.arange(18) < 10, p[2], 1.0)
        return dataclasses.replace(system, sources=system.sources + (friction, antenna)), wave * scale
    return d, make


# name: (the case, its values, the output times, the limiter acts)
CASES = {'euler': (gas, (0.2, 1.0), (0.0, 0.1, 0.5), False),
         'euler, limited': (gas, (4.0, 1.0), (0.0, 0.1, 0.25), True),
         'maxwell': (light, (1.0, 0.4), (0.0, 0.05, 0.13), False),
         'two fluids': (plasma, (0.1, 0.1, 1.0), (0.0, 0.01, 0.025), False)}


def run_of(name, chunk=4, **loop):
    case, values, times, _ = CASES[name]
    d, make = case()
    system, u = jax.jit(make)(jnp.asarray(values))          # as grad.Run makes its start
    frames = list(driver.run(d, system, u, driver.TimeLoop(times=times, **loop)))
    return grad.Run(d, make, grad.held(frames), chunk=chunk), np.array(values), frames


def number(i, u):
    """Something of every component, of each frame its own share."""
    k = jnp.arange(1, u.shape[-1] + 1)
    return ((1 + i) * jnp.sin(k) * u ** 2).mean()


def total(states):
    return sum(float(number(i, s[0])) for i, s in enumerate(states))


def pushed(run, values):
    slopes, count = np.zeros(len(values)), 0
    for i, (u, du, n) in enumerate(run.forward(values)):
        slopes += [float(jax.jvp(lambda v: number(i, v), (u,), (d,))[1]) for d in du]
        count += n
    return slopes, count


def difference(run, values, k, h):
    d = np.zeros(len(values))
    d[k] = h * values[k]
    return (total(run.states(values + d)) - total(run.states(values - d))) / (2 * d[k])


class ThreeWays(unittest.TestCase):
    def test_reverse_forward_and_differences(self):
        for name in CASES:
            with self.subTest(name):
                run, values, frames = run_of(name)
                self.assertNotEqual(run.record.steps[0], run.record.steps[1])
                slopes, count = pushed(run, values)
                self.assertEqual(count, sum(f.limited for f in frames))
                self.assertEqual(count > 100, CASES[name][3])
                said, back = run.reverse(values, number)
                self.assertAlmostEqual(float(said) / total(run.states(values)), 1, delta=1e-13)
                np.testing.assert_allclose(back, slopes, rtol=1e-12)
                # where the limiter acts the pieces are narrow: a small step, and a coarser agreement
                h, good = (1e-7, 1e-5) if count else (1e-4, 2e-6)
                for k in range(len(values)):
                    self.assertAlmostEqual(difference(run, values, k, h) / slopes[k], 1, delta=good)

    def test_a_field_is_a_parameter_of_reverse_mode(self):
        """The slope with respect to the whole initial state, against one direction of it."""
        d, make = gas()
        run, values, frames = run_of('euler')
        u = make(jnp.asarray(values))[1]
        way = jnp.asarray(np.random.default_rng(0).standard_normal(u.shape))
        field = grad.Run(d, lambda u0: (GAS, u0), run.record, chunk=4)
        _, back = field.reverse(u, number)
        along = grad.Run(d, lambda p: (GAS, u + p[0] * way), run.record)
        slopes, _ = pushed(along, np.zeros(1))
        self.assertAlmostEqual(float((back * way).sum()) / slopes[0], 1, delta=1e-12)


class StepsHeld(unittest.TestCase):
    def test_the_record_gives_the_run_again(self):
        for name in ('euler, limited', 'maxwell'):
            with self.subTest(name):
                run, values, frames = run_of(name)
                again = list(run.states(values))
                self.assertEqual([n for _, n in again], [f.limited for f in frames])
                for (u, _), f in zip(again, frames):
                    np.testing.assert_array_equal(u, f.u)

    def test_a_refused_attempt_is_no_part_of_it_and_a_last_step_is(self):
        """Heating outruns the bound, so the frame is done again; and a run with a
        fixed step ends on a shorter one."""
        d = square()
        gas_ = System(equations=(euler.Euler(5 / 3),), boundaries={1: euler.SlipWall()})
        still = np.tile(np.array([1, 0, 0, 0, 1.0]), d.x.shape + (1,))

        def make(p):
            return dataclasses.replace(gas_, sources=(test_driver.Heating(p[0]),)), jnp.asarray(still)
        for how in ({}, {'fixed_dt': 0.008}):
            values = jnp.asarray([30.0])
            frames = list(driver.run(d, *make(values), driver.TimeLoop(times=(0.0, 0.05), **how)))
            if not how:
                self.assertGreater(frames[1].refusals, 0)
            else:
                self.assertLess(frames[1].last_dt, 0.5 * frames[1].dt)
            run = grad.Run(d, make, grad.held(frames), chunk=3)
            np.testing.assert_array_equal(list(run.states(values))[-1][0], frames[-1].u)
            # the energy is 1 + rate t: its slope is t
            _, du, _ = list(run.forward(values))[-1]
            np.testing.assert_allclose(np.asarray(du)[0, ..., 4], 0.05, rtol=1e-11)
            _, back = run.reverse(values, lambda i, u: u[..., 4].mean() if i else 0.0)
            self.assertAlmostEqual(float(back[0]) / 0.05, 1, delta=1e-11)

    def test_both_runs_of_a_difference_take_the_steps_of_the_record(self):
        """A limited case whose length is a whole number of steps at the bound: a
        little faster and a run of its own takes one step more, a little slower
        and it does not."""
        d, make = gas()
        values = np.array([4.0, 1.0])
        system, u = make(jnp.asarray(values))
        dt = 0.9 * float(timestep.bound(d, u, 0.0, system, timestep.default_cfl(1)))
        loop = driver.TimeLoop(times=(0.0, 12 * dt * (1 + 1e-12)))
        steps = [list(driver.run(d, *make(jnp.asarray(values * [1 + h, 1])), loop))[-1].steps
                 for h in (1e-6, -1e-6)]
        self.assertEqual(steps[0] - steps[1], 1)
        frames = list(driver.run(d, system, u, loop))
        self.assertGreater(frames[-1].limited, 100)
        run = grad.Run(d, make, grad.held(frames))
        slopes, _ = pushed(run, values)
        self.assertAlmostEqual(difference(run, values, 0, 1e-6) / slopes[0], 1, delta=1e-5)

    def test_what_is_not_the_record_of_a_run(self):
        _, _, frames = run_of('euler')
        for wrong in (frames[:1], frames[::2], frames[::-1]):
            with self.assertRaisesRegex(ValueError, 'its frames in order'):
                grad.held(wrong)
        with self.assertRaisesRegex(ValueError, 'more than one run'):
            grad.held([frames[0], dataclasses.replace(frames[1], positivity='none')])
        d, make = gas()
        with self.assertRaisesRegex(ValueError, 'needs a jax discretization'):
            grad.Run(test_limiter.disc(1, 'numpy'), make, grad.held(frames))
        with self.assertRaisesRegex(ValueError, 'at least one step'):
            grad.Run(d, make, grad.held(frames), chunk=0)
        with self.assertRaisesRegex(ValueError, 'vector of numbers'):
            list(grad.Run(d, make, grad.held(frames)).states(jnp.ones((2, 1))))
        with self.assertRaises(backend.PrecisionError):
            list(grad.Run(d, make, grad.held(frames)).states(jnp.ones(2, 'float32')))


class Cost(unittest.TestCase):
    def test_every_loop_is_compiled_once(self):
        run, values, _ = run_of('euler', chunk=2)
        self.assertGreater(len(set(run.record.steps)), 1)
        for what, compiled in ((lambda: list(run.states(values)), {'advance': 1}),
                               (lambda: list(run.forward(values)), {'advance': 1}),
                               (lambda: run.reverse(values, number), {'_through': 1, 'back': 1})):
            with jax.log_compiles(), self.assertLogs('jax', 'WARNING') as said:
                what()
            names = re.findall(r'Finished XLA compilation of jit\((?:[\w<>.]*\.)?(advance|_through|back)\)',
                               '\n'.join(said.output))
            self.assertEqual({n: names.count(n) for n in names}, compiled)

    def test_what_a_chunk_keeps(self):
        """Its states, one for each step, and beside them what one step needs: not
        the tape of its steps, nor that of its stages."""
        d, make = gas()
        run, values, frames = run_of('euler')
        state = frames[0].u.nbytes
        few, many = (grad.Run(d, make, run.record, chunk=n).memory(values).program / state for n in (8, 40))
        self.assertLess((many - few) / 32, 1.5)
        self.assertGreater((many - few) / 32, 0.9)

        def through(v):
            one = driver.one_step('ssprk104', True)
            for _ in range(2):
                v, _ = one(d, GAS, v, 0.0, 1e-3)
            return number(0, v)
        tape = jax.jit(jax.grad(through)).lower(frames[0].u).compile().memory_analysis().temp_size_in_bytes
        self.assertLess(few * state - 8 * state, tape / 2)
        named = grad.Run(d, make, run.record, chunk=4).memory(values)
        self.assertEqual(named.chunks, sum(-(-n // 4) for n in run.record.steps))
        self.assertEqual(named.host, (named.chunks + 3) * state)


    def test_what_is_on_the_device_beside_the_program_is_named(self):
        """While a chunk is gone back through, everything alive that is not handed to
        the program: the caller's frames among it."""
        run, values, frames = run_of('euler', chunk=4)
        named, back, seen = run.memory(values), run._back, []

        def looked_at(*args):
            given = {id(v) for v in jax.tree.leaves(args) if isinstance(v, jax.Array)}
            seen.append(sum(v.nbytes for v in jax.live_arrays() if id(v) not in given))
            return back(*args)
        run.__dict__['_back'] = looked_at
        run.reverse(values, number)
        self.assertEqual(len(seen), named.chunks)
        self.assertGreater(max(seen), 3 * frames[0].u.nbytes)
        # on a CPU a copy "on the host" is a view of the array, which it keeps alive
        self.assertLessEqual(max(seen), named.beside + named.host)
        self.assertGreater(max(seen), named.host)
        self.assertEqual(named.device, named.program + named.beside)


class Names(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = 'multifluid/rmf_frc/phase3/03-formation'
        cls.problem = problem.build(configuration(name + '/formation.pin'), os.path.join(ROOT, name))

    def test_a_number_of_the_system(self):
        names = ['Resistivity.me', 'maxwell.c0', 'rmfAntenna.B_rmf']
        values, make = parameters.of(self.problem, names)
        system, u = make(values)
        self.assertEqual(jax.tree.map(float, system), jax.tree.map(float, self.problem.system))
        np.testing.assert_array_equal(u, self.problem.u0)
        system, _ = make(values * jnp.asarray([2.0, 3.0, 4.0]))
        self.assertAlmostEqual(float(system.sources[6].electron_mass / values[0]), 2)
        self.assertAlmostEqual(float(system.equations[2].c0 / values[1]), 3)
        self.assertAlmostEqual(float(system.sources[7].B_rmf / values[2]), 4)
        self.assertEqual(system.equations[0], self.problem.system.equations[0])
        given, initial = parameters.names(self.problem)
        self.assertIn('eulerElc.gas_gamma', given)
        self.assertIn('initial.p0', initial)

    def test_two_numbers_of_one_block(self):
        """Both are in the system that is made, and the slope along each is what it is alone."""
        names = ['Resistivity.me', 'Resistivity.resistivity']
        values, make = parameters.of(self.problem, names)
        part = make(values * jnp.asarray([2.0, 3.0]))[0].sources[6]
        self.assertAlmostEqual(float(part.electron_mass / values[0]), 2)
        self.assertAlmostEqual(float(part.resistivity / values[1]), 3)
        q = jnp.asarray(self.problem.u0[:4]).at[..., 3].multiply(2.0).at[..., 3].add(1e-6)

        def slopes(wanted):
            v, made = parameters.of(self.problem, wanted)
            return np.asarray(jax.jacfwd(lambda p: made(p)[0].sources[6].source(q, 0.0, 0.0, 0.0, jnp))(v))
        together = slopes(names)
        for k, name in enumerate(names):
            alone = slopes([name])[..., 0]
            self.assertGreater(np.abs(alone).max(), 0)
            np.testing.assert_allclose(together[..., k], alone, rtol=1e-14)

    def test_a_number_of_a_boundary(self):
        name = 'euler/isentropicVortex'
        p = problem.build(configuration(name + '/isentropicVortex.pin'), os.path.join(ROOT, name))
        values, make = parameters.of(p, ['allSides.beta'])
        for part in make(values * 2)[0].boundaries.values():
            self.assertEqual(float(part.beta), 10)
        # one condition on edges of three tags
        p = dataclasses.replace(p, system=problem.system(p.configuration, (1, 2, 7)))
        values, make = parameters.of(p, ['allSides.beta'])
        self.assertEqual({t: float(b.beta) for t, b in make(values * 2)[0].boundaries.items()}, {1: 10, 2: 10, 7: 10})

    def test_what_is_refused(self):
        for name, why in (('initial.p0', "'initial.p0' reaches the state only through the deck's expressions"),
                          ('cfl', "'cfl' sets the steps"), ('Resistivity.boltz', 'not a number the core reads'),
                          ('maxwell.chi', "'maxwell.chi' = 1 is where max.* has a corner"),
                          ('eulerElc.minPressure', 'not a number the core reads'),
                          ('Resistvity.resistivity', 'There are: .*Resistivity.resistivity')):
            with self.subTest(name), self.assertRaisesRegex(parameters.NotAParameter, why):
                parameters.of(self.problem, [name])
        # a part that was not made with the number its block has: a derivative would be at another value
        s = self.problem.system
        other = s.sources[:6] + (dataclasses.replace(s.sources[6], resistivity=2 * s.sources[6].resistivity),) + s.sources[7:]
        with self.assertRaisesRegex(parameters.NotAParameter, 'not a number the core reads'):
            parameters.of(dataclasses.replace(self.problem, system=dataclasses.replace(s, sources=other)), ['Resistivity.resistivity'])
        # the corner of max(chi, gamma, 1) is gamma's as well, and beside it there is none
        c = self.problem.configuration
        for gamma, chi, corner in ((1.0, 0.5, True), (2.0, 2.0, True), (2.0, 0.5, False)):
            block = c.equations[2].model_copy(update=dict(gamma=gamma, chi=chi))
            there = c.model_copy(update=dict(equations=[*c.equations[:2], block]))
            there = dataclasses.replace(self.problem, configuration=there, system=problem.system(there, tuple(s.boundaries)))
            with self.subTest(gamma=gamma, chi=chi):
                if corner:
                    with self.assertRaisesRegex(parameters.NotAParameter, "'maxwell.gamma' = .* has a corner"):
                        parameters.of(there, ['maxwell.gamma'])
                else:
                    self.assertEqual(parameters.of(there, ['maxwell.gamma'])[0].tolist(), [gamma])
        with self.assertRaisesRegex(parameters.NotAParameter, 'each once'):
            parameters.of(self.problem, ['maxwell.c0'] * 2)


if __name__ == '__main__':
    unittest.main()
