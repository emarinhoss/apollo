"""Arrays held with the component first give what the arrays they stand for give."""

import dataclasses
import unittest

import jax
import numpy as np

from apollo.core import backend, component_first as held, dg
from apollo.core.parts import System, part
from apollo.core.physics import euler, phmaxwell
from apollo.tests.test_driver import two_fluid
from apollo.tests.test_limiter import disc
from apollo.core.physics import twofluid

jnp = backend.get('jax')


@part()
class Unusual:
    """A source that does with a state what none of the package's parts does."""
    rate: float

    def source(self, q, x, y, t, xp):
        whole = xp.sum(q * q, axis=-1, keepdims=True)
        shifted = xp.roll(q, 1, axis=-1) + xp.zeros_like(q) - q[..., ::-1] / 3
        weights = xp.arange(q.shape[-1]) * 0.1
        return self.rate * (shifted * weights + 1e-3 * whole * q + q ** 2 - q[0:1] * 0.5
                            + xp.where(q > 0, q, -q) + q[..., 3][..., None])


@part()
class OneArray:
    """A flux put together by other means than `stack`."""
    neq = 2
    components = ('a', 'b')

    def flux(self, q, xp):
        return 2 * q, xp.asarray(q)[..., ::-1]

    def max_speed(self, q, xp):
        return 2 + 0 * xp.abs(q[..., 0])


def state(neq, seed=0):
    d = disc(1)
    rng = np.random.default_rng(seed)
    return d, 1 + 0.3 * rng.uniform(-1, 1, d.x.shape + (neq,))


def both(system, u, t=0.3):
    """(the operator as a JAX run has it, the reference on NumPy)."""
    ours = jax.jit(dg.Cubature.rhs)(disc(1), jnp.asarray(u), t, system)
    return np.asarray(ours), disc(1, 'numpy').rhs(u, t, system)


class Operator(unittest.TestCase):
    def same(self, system, u, t=0.3):
        a, b = both(system, u, t)
        self.assertEqual(a.shape, b.shape)
        self.assertGreater(np.abs(b).max(axis=(0, 1)).min(), 0)
        np.testing.assert_array_less(np.abs(a - b).max(axis=(0, 1)),
                                     1e-12 * np.abs(b).max(axis=(0, 1)))

    def two_fluids(self, *more):
        system, q, _ = two_fluid(('electrons', 'fields', 'ions'))
        antenna = twofluid.RMFAntenna(1.0, 0.1, 0.0, 1.0, 5.0, 3.0, np.inf, 1.0, 1.0,
                                      field=system.sources[0].field)
        return dataclasses.replace(system, sources=system.sources + (antenna,) + more), q

    @staticmethod
    def plasma(system, q, seed=0):
        """Both fluids moving, every field at work."""
        xi = state(18, seed)[1]
        u = q * xi
        for e, s in system.slices():
            if isinstance(e, phmaxwell.PHMaxwell):
                u[..., s] += xi[..., :8] - 1
            else:
                u[..., s.start + 1:s.start + 4] += 0.1 * (xi[..., 8:11] - 1) * u[..., s.start][..., None]
        return u

    def test_two_fluids_with_every_source_and_the_wall(self):
        system, q = self.two_fluids()
        self.same(system, self.plasma(system, q))

    def test_physics_that_does_something_else_with_a_state(self):
        system, q = self.two_fluids(Unusual(0.7))
        self.same(system, self.plasma(system, q))

    def test_a_flux_and_a_boundary_made_without_stack(self):
        @part()
        class Copy:
            def ghost(self, q, nx, ny, x, y, t, xp):
                return q * 0.5
        system = System(equations=(OneArray(), euler.Euler(1.4)), boundaries={1: Copy()})
        d, xi = state(7)
        xi[..., 6] += 3
        self.same(system, xi)

    def test_which_systems_it_is_for(self):
        """One equation set keeps the plain arrays: the small Maxwell deck loses with
        the other on a GPU (research.md, section 6)."""
        seen = []

        @part()
        class Spy(euler.Euler):
            def flux(self, q, xp):
                seen.append(isinstance(q, held.Held))
                return euler.Euler.flux(self, q, xp)
        gas = System(equations=(Spy(1.4),), boundaries={1: euler.SlipWall()})
        d, xi = state(5)
        xi[..., 4] += 3
        d.rhs(jnp.asarray(xi), 0.0, gas)
        self.assertEqual(set(seen), {False})
        del seen[:]
        two = System(equations=(Spy(1.4), Spy(1.4)), boundaries={1: twofluid.ConductingWall((0, 5), 10)})
        two = dataclasses.replace(two, equations=two.equations + (phmaxwell.PHMaxwell(1.0, 1.0, 1.0),))
        d.rhs(jnp.asarray(np.concatenate([xi, xi, xi, xi[..., :3]], axis=-1)), 0.0, two)
        self.assertEqual(set(seen), {True})

    def test_a_batch_and_a_gradient_go_through_it(self):
        system, q = self.two_fluids()
        d = disc(1)
        batch = jnp.asarray(np.stack([self.plasma(system, q, seed) for seed in (0, 1)]))
        together = jax.vmap(lambda u: d.rhs(u, 0.3, system))(batch)
        for u, r in zip(batch, together):
            alone = np.asarray(d.rhs(u, 0.3, system))
            np.testing.assert_allclose(np.asarray(r), alone, rtol=0, atol=1e-12 * np.abs(alone).max())

        # against the derivative of the same lines on plain arrays
        g, plain = (np.asarray(jax.grad(lambda u: jnp.sum(f(u) ** 2))(batch[0])) for f in (
            lambda u: d.rhs(u, 0.3, system), lambda u: d._rhs(u, 0.3, system, jnp, jnp)))
        self.assertGreater(np.abs(plain).max(axis=(0, 1)).min(), 0)
        np.testing.assert_array_less(np.abs(g - plain).max(axis=(0, 1)),
                                     1e-11 * np.abs(plain).max(axis=(0, 1)))


class Arrays(unittest.TestCase):
    def setUp(self):
        self.a = jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, (4, 3, 6)))
        self.xp = held.Namespace()
        self.apart = held.Namespace(apart=True)

    def forms(self):
        yield 'held', held.take(self.a)
        yield 'apart', self.apart.stack([self.a[..., i] for i in range(6)], axis=-1)

    def test_every_operation(self):
        a, b, one = self.a, self.a[::-1], self.a[:, :1, :1] + 1
        for name, h in self.forms():
            other = held.take(b)
            for what, got, want in (
                    ('a component', h[..., 2], a[..., 2]), ('a slice', h[..., 1:4], a[..., 1:4]),
                    ('of a slice', h[..., 1:4][..., 1], a[..., 2]),
                    ('an element', h[1], a[1]), ('a mask', h[a[:, 0, 0] > 1], a[a[:, 0, 0] > 1]),
                    ('plus', h + other, a + b), ('minus', h - other, a - b), ('from', 1 - h, 1 - a),
                    ('times', one * h, one * a), ('over', h / one, a / one), ('under', one / h, one / a),
                    ('power', h ** 2, a ** 2), ('negative', -h, -a), ('above', h > other, a > b),
                    ('with an array', h * b, a * b), ('an array with', b - h, b - a),
                    ('one per component', h * jnp.arange(6.0), a * jnp.arange(6.0)),
                    ('fewer indices', h * one[0], a * one[0]),
                    ('sum', sum([h, h, other]), a + a + b),
                    ('two apart', h + next(iter(self.forms()))[1], a + a),
                    ('a method', h.max(axis=0), a.max(axis=0)), ('a function', self.xp.abs(h), abs(a)),
                    ('matmul', self.xp.matmul(jnp.ones((2, 3)), h), jnp.matmul(jnp.ones((2, 3)), a)),
                    ('stack', self.xp.stack([h, h], axis=0), jnp.stack([a, a])),
                    ('end to end', self.xp.concatenate([h, other], axis=-1), jnp.concatenate([a, b], -1)),
                    ('one after the other', self.xp.concatenate([h, other], axis=0),
                     jnp.concatenate([a, b], 0)),
                    ('with an array after', self.xp.concatenate([h, b], axis=-1),
                     jnp.concatenate([a, b], -1)),
                    ('flat', h.reshape(-1, 6), a.reshape(-1, 6)), ('flat all', h.reshape(-1), a.reshape(-1)),
                    ('points', h.reshape(-1, 6)[jnp.asarray([[3, 1], [0, 2]])],
                     a.reshape(-1, 6)[jnp.asarray([[3, 1], [0, 2]])])):
                with self.subTest(name, what=what):
                    self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype))
                    np.testing.assert_allclose(np.asarray(held.give(got)), np.asarray(want), rtol=1e-15)
            self.assertEqual((h.ndim, h.shape), (3, (4, 3, 6)))
        self.assertEqual(self.xp.pi, np.pi)
        self.assertIs(held.give(self.a), self.a)


if __name__ == '__main__':
    unittest.main()
