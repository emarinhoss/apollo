"""The timestep bound and the time loop."""

import dataclasses
import os
import tempfile
import unittest

import jax
import numpy as np

from apollo.core import backend, dg, driver, mesh, timestep
from apollo.core.parts import System, part
from apollo.core.physics import advection, euler, phmaxwell, twofluid
from apollo.verify import oracle, parity

MESH = os.path.join(parity.EXAMPLES, 'maxwell', 'transverseMagnetic', 'square.msh')
GAMMA = 5 / 3


@part()
class Heating:
    """Energy at a constant rate into a single fluid."""
    rate: float

    def source(self, q, x, y, t, xp):
        return self.rate * xp.stack([xp.zeros_like(q[..., 0])] * 4
                                    + [xp.ones_like(q[..., 0])], axis=-1)


def two_fluid(order, light=3.0):
    """Electrons of mass 0.01, ions of mass 1 and fields, listed in `order`, with
    the state each set starts from. The electrons are the fastest wave."""
    sets = {'electrons': (euler.Euler(GAMMA), [0.01, 0, 0, 0, 0.6]),
            'ions': (euler.Euler(GAMMA), [1, 0, 0, 0, 0.6]),
            'fields': (phmaxwell.PHMaxwell(light, 1.0, 1.0), [0, 0, 0, 0, 0, 1, 0, 0])}
    first, at = 0, {}
    for name in order:
        at[name] = first
        first += sets[name][0].neq
    e, i, f = at['electrons'], at['ions'], at['fields']
    system = System(
        equations=tuple(sets[n][0] for n in order),
        boundaries={1: twofluid.ConductingWall(fluids=(e, i), field=f)},
        sources=(twofluid.LorentzForce(-1.0, 0.01, e, f), twofluid.LorentzForce(1.0, 1.0, i, f),
                 twofluid.Current(-1.0, 0.01, 1.0, e, f), twofluid.Current(1.0, 1.0, 1.0, i, f)))
    return system, np.concatenate([sets[n][1] for n in order]).astype(np.float64), at


class Loop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = dg.cubature(mesh.load(MESH), 1, (1,), 'jax')
        cls.gas = System(equations=(euler.Euler(GAMMA),), boundaries={1: euler.SlipWall()})
        cls.still = np.tile(np.array([1, 0, 0, 0, 1.0]), cls.disc.x.shape + (1,))

    def frames(self, system, u, **loop):
        return list(driver.run(self.disc, system, u, driver.TimeLoop(**loop)))

    def test_bound_is_the_formula(self):
        """Uniform gas at rest: the speed is sqrt(gamma p/rho), by hand."""
        speed = np.sqrt(GAMMA * (GAMMA - 1) * 1.0)
        m = mesh.load(MESH)
        want = 2 / 3 * 0.25 * m.inradius.min() * 2.0 / speed       # P1 nodes are 2 apart
        got = float(timestep.bound(self.disc, backend.get('jax').asarray(self.still), 0.0,
                                   self.gas, 0.25))
        self.assertAlmostEqual(got / want, 1, delta=1e-13)

    def test_one_fast_element_sets_the_bound(self):
        """The bound is over every element, wherever the fast one is."""
        slow = float(timestep.bound(self.disc, self.still, 0.0, self.gas, 1.0))
        for k in (0, len(self.still) // 2, len(self.still) - 1):
            u = self.still.copy()
            u[k, :, 4] *= 100
            got = float(timestep.bound(self.disc, u, 0.0, self.gas, 1.0))
            self.assertAlmostEqual(got / slow, 0.1, delta=1e-12)

    def test_order_of_the_equations_does_not_matter(self):
        """docs/known-issues.md, section 16: the same dt, and the same answer."""
        orders = [('electrons', 'ions', 'fields'), ('fields', 'electrons', 'ions'),
                  ('fields', 'ions', 'electrons')]
        for light, tried in ((3.0, orders), (30.0, orders[:2])):    # electrons, light fastest
            seen = []
            for order in tried:
                system, q, at = two_fluid(order, light)
                x = np.asarray(self.disc.x)
                u = q * (1 + 0.1 * np.sin(3 * x))[..., None]
                end = self.frames(system, u, times=(0.0, 0.01))[-1]
                parts = [np.asarray(end.u)[..., at[n]:at[n] + k]
                         for n, k in (('electrons', 5), ('ions', 5), ('fields', 8))]
                seen.append((end.dt, end.steps, end.bound, np.concatenate(parts, axis=-1)))
            for other in seen[1:]:
                with self.subTest(light=light):
                    self.assertEqual(other[:2], seen[0][:2])
                    self.assertAlmostEqual(other[2] / seen[0][2], 1, delta=1e-12)
                    self.assertLess(np.abs(other[3] - seen[0][3]).max(), 1e-12)

    def test_steps_end_on_the_frame_within_the_bound(self):
        a, b, c = self.frames(self.gas, self.still, times=(0.0, 0.2, 0.7), safety=0.8)
        self.assertEqual((a.steps, a.t, a.index), (0, 0.0, 0))
        for f, length in ((b, 0.2), (c, 0.5)):
            self.assertAlmostEqual(f.steps * f.dt, length, delta=1e-15)
            self.assertLessEqual(f.dt, 0.8 * f.bound * (1 + 1e-12))
            self.assertGreater(f.dt, 0.8 * f.bound * f.steps / (f.steps + 1) * (1 - 1e-12))
            self.assertEqual((f.refusals, f.within_bound), (0, True))

    def test_a_state_that_outruns_the_bound_is_refused_and_redone(self):
        """Heating quadruples the energy, so the sound speed doubles in a frame."""
        system = dataclasses.replace(self.gas, sources=(Heating(30.0),))
        start, end = self.frames(system, self.still, times=(0.0, 0.1))
        self.assertAlmostEqual(end.bound / start.bound, 0.5, delta=1e-10)
        self.assertGreaterEqual(end.refusals, 1)
        self.assertLessEqual(end.dt, end.bound)
        self.assertTrue(end.within_bound)
        # redone from the start of the frame: the heat went in exactly once
        self.assertLess(np.abs(np.asarray(end.u)[..., 4] - 4.0).max(), 1e-11)
        with self.assertRaisesRegex(driver.RunFailure, 'frame 1, t = 0 to 0.1, refused 1 time'):
            self.frames(system, self.still, times=(0.0, 0.1), max_refusals=0)

    def test_an_inadmissible_state_stops_the_run(self):
        cooling = dataclasses.replace(self.gas, sources=(Heating(-20.0),))
        with self.assertRaisesRegex(driver.RunFailure, 'refused 3 time.*not finite or not adm'):
            self.frames(cooling, self.still, times=(0.0, 0.1), max_refusals=2)
        with self.assertRaisesRegex(driver.RunFailure, 'at the start'):
            self.frames(self.gas, -self.still, times=(0.0, 0.1))

    def test_fixed_dt_is_used_recorded_and_judged(self):
        bound = self.frames(self.gas, self.still, times=(0.0, 0.01))[0].bound
        for dt, ok in ((0.4 * bound, True), (1.5 * bound, False)):
            f = self.frames(self.gas, self.still, times=(0.0, 7.5 * dt), fixed_dt=dt)[-1]
            self.assertEqual((f.fixed_dt, f.dt, f.steps, f.within_bound), (dt, dt, 8, ok))
            self.assertAlmostEqual(f.last_dt / dt, 0.5, delta=1e-12)
        # shorter than one step: what is recorded is the step that was taken
        f = self.frames(self.gas, self.still, times=(0.0, 0.1 * bound), fixed_dt=9 * bound)[-1]
        self.assertEqual((f.steps, f.dt, f.last_dt, f.within_bound), (1, f.t, f.t, True))
        # round-off in the times is not a step, however late the frame is
        self.assertEqual(driver._fixed_steps(0.0, 0.1 * 3, 0.1)[0], 3)
        for start in (0.0, 1e3, 1e6):
            self.assertEqual(driver._fixed_steps(start + 0.01, start + 0.02, 1e-3)[0], 10)
        self.assertEqual(driver._fixed_steps(0.0, 1.001, 0.1)[0], 11)
        with self.assertRaisesRegex(driver.RunFailure, 'not finite'):
            rng = np.random.default_rng(0)
            self.frames(self.gas, self.still * (1 + 0.1 * rng.uniform(-1, 1, self.still.shape)),
                        times=(0.0, 4000 * bound), fixed_dt=40 * bound)

    def test_derivatives_exist_for_a_fluid_at_rest(self):
        """|m| has no derivative at m = 0; the ones asked for here all exist, and
        a deck starts from rest. Both modes against central differences."""
        jnp = backend.get('jax')
        advance = driver._compiled('ssprk33', 3)
        system, q, _ = two_fluid(('electrons', 'ions', 'fields'))
        antenna = twofluid.RMFAntenna(1.0, 0.1, 0.0, 1.0, 0.5, 0.3, np.inf, 1.0, 1.0)
        plasma = np.tile(q, self.disc.x.shape + (1,))
        push = np.zeros_like(self.still)
        push[..., 1] = np.sin(np.asarray(self.disc.x))

        def of_velocity(v):
            u = advance(self.disc, self.gas, jnp.asarray(self.still) + v * push, 0.0, 1e-3, 1e-3)
            return jnp.sum(u[..., 4] * push[..., 1]) + jnp.sum(u[..., 1])

        def of_field(b):
            driven = dataclasses.replace(system, sources=system.sources + (
                dataclasses.replace(antenna, B_rmf=b),))
            u = advance(self.disc, driven, jnp.asarray(plasma), 1.0, 1e-3, 1e-3)
            return jnp.sum(u[..., 12] * push[..., 1])
        for f, at in ((of_velocity, 0.0), (of_field, 0.1)):
            with self.subTest(f.__name__):
                central = (f(at + 1e-4) - f(at - 1e-4)) / 2e-4
                self.assertGreater(abs(central), 1e-9)
                for d in (jax.grad(f)(at), jax.jvp(f, (at,), (1.0,))[1]):
                    self.assertAlmostEqual(float(d / central), 1, delta=1e-6)
        # through the part itself, free space being an infinite conductor radius
        tangent = dataclasses.replace(jax.tree.map(lambda v: 0.0, antenna), B_rmf=1.0)
        x = jnp.asarray([0.0, 0.5, 0.9])
        _, d = jax.jvp(lambda a, x: a.source(jnp.zeros((3, 18)), x, 0 * x, 1.0, jnp),
                       (antenna, x), (tangent, jnp.ones(3)))
        self.assertTrue(np.isfinite(np.asarray(d)).all())
        g = jax.grad(lambda a: a.max_speed(None, jnp))(advection.Advection(0.0, 0.0))
        self.assertEqual((float(g.ux), float(g.uy)), (0.0, 0.0))

    def test_bad_requests_are_refused(self):
        for bad in (dict(times=(0.0,)), dict(times=(0.0, 0.0)), dict(times=(0.0, np.nan)), dict(times=(0.0, np.inf)),
                    dict(safety=0.0), dict(safety=1.1), dict(cfl=-1.0), dict(fixed_dt=0.0),
                    dict(fixed_dt=np.nan), dict(integrator='euler')):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.frames(self.gas, self.still, **{'times': (0.0, 0.1), **bad})
        with self.assertRaises(backend.PrecisionError):
            self.frames(self.gas, self.still.astype(np.float32), times=(0.0, 0.1))


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class WholeRun(unittest.TestCase):
    def test_pulse_deck_ends_where_the_solver_does(self):
        """rks2 with the solver's step sequence, against its final frame."""
        with tempfile.TemporaryDirectory() as work:
            pulse = parity.CASES['pulse']
            o = oracle.Oracle(pulse.pin, work)
            u0, _, meta = o.evaluate()
            final, steps = o.run_to_end()
            m = mesh.load(o.mesh_path)
            system, k = pulse.system(o), len(m.area)
            disc = dg.cubature(m, 1, system.boundaries, 'jax')
            cfl = float(o.value('cfl'))
            loop = driver.TimeLoop(times=tuple(np.linspace(0, 1, 6)), integrator='rks2',
                                   cfl=cfl, fixed_dt=meta['dt'])
            frames = list(driver.run(disc, system, u0[:k], loop))
            # one wave speed everywhere, so here the bound is the C++'s own
            self.assertAlmostEqual(frames[0].bound / meta['dt'], 1, delta=1e-12)
            self.assertEqual(sum(f.steps for f in frames), steps)
            seen = np.abs(np.asarray(frames[-1].u) - final[:k]).max() / np.abs(final[:k]).max()
            if os.environ.get('APOLLO_SHOW'):
                print(f'{steps} steps, final frame differs by {seen:.1e}')
            self.assertLessEqual(seen, 1e-12)


if __name__ == '__main__':
    unittest.main()
