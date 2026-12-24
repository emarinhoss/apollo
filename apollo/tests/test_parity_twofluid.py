"""The two-fluid system equals the frozen solver's: sources, wall, fluxes.

On random states every component is held to 1e-11 of its own largest residual.
On the deck's own states the difference is held to ROUND_OFF of the terms that
add up to the residual, because around the deck's uniform start the residual is
itself round-off in both codes (tasks.md, T107 as amended; notes/T107.md).
"""

import dataclasses
import os
import tempfile
import unittest
from math import pi

import numpy as np

from apollo.core.physics import twofluid
from apollo.tests.parity_checks import BACKENDS, DEFECT, RANDOM
from apollo.verify import oracle, parity

ROUND_OFF = 1e-13
TIME = 1e-7        # the antenna is at 96 % of its current


class WrongSign(twofluid.LorentzForce):
    def source(self, q, x, y, t, xp):
        s = np.array(super().source(q, x, y, t, xp))
        s[..., self.fluid + 1] += (2 * self.charge / self.mass
                                   * q[..., self.fluid + 3] * q[..., self.field + 4])
        return s


class IntoPsi(twofluid.Charge):
    def source(self, *a):
        return np.roll(super().source(*a), 1, axis=-1)


def as_defect(cls, s):
    return cls(*(getattr(s, f.name) for f in dataclasses.fields(s)))


def defects(system):
    """{label: system with one source broken or missing}"""
    out = {}
    for i, s in enumerate(system.sources):
        broken = {'missing': ()}
        if isinstance(s, twofluid.LorentzForce):
            broken['one sign'] = (as_defect(WrongSign, s),)
        if isinstance(s, twofluid.Charge):
            broken['into psi'] = (as_defect(IntoPsi, s),)
        if isinstance(s, twofluid.RMFAntenna):
            broken['quarter period ahead'] = (dataclasses.replace(s, phase=s.phase + pi / 2),)
        for label, new in broken.items():
            out[f'{type(s).__name__} {i} {label}'] = dataclasses.replace(
                system, sources=system.sources[:i] + new + system.sources[i + 1:])
    return out


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class TwoFluidParity(unittest.TestCase):
    def check(self, name, order, seeds=3):
        with tempfile.TemporaryDirectory() as work:
            c = parity.Parity(name, order, work)
            start = c.reference()
            later = c.reference(at=1)
            for label, (u, f, meta) in {
                    'initial': start, 'later frame': later,
                    'later frame, later time': c.reference(state=later[0], time=TIME)}.items():
                t = meta['time']
                size = parity.term_size(c.disc['numpy'], u, t, c.system)
                for b in ('numpy', 'jax'):
                    with self.subTest(label, case=name, order=order, backend=b):
                        self.assertLessEqual(parity.over_terms(c.rhs(b, u, t), f, size), ROUND_OFF)
            for seed in range(seeds):
                u, f, _ = c.reference(state=c.random_state(seed, start[0]), time=TIME)
                ours = {b: c.rhs(b, u, TIME) for b in ('numpy', 'jax')}
                with self.subTest('random', case=name, order=order, seed=seed):
                    for r in ours.values():
                        self.assertLessEqual(parity.worst(r, f, scale=1), RANDOM)
                    self.assertLessEqual(parity.worst(ours['jax'], ours['numpy'], 1), BACKENDS)
            for label, system in defects(c.system).items():
                with self.subTest(label, case=name, order=order):
                    drawn = parity.worst(c.rhs('numpy', u, TIME, system=system), f, 1)
                    self.assertGreater(drawn, DEFECT)
                if os.environ.get('APOLLO_SHOW'):
                    v, g, meta = later
                    size = parity.term_size(c.disc['numpy'], v, meta['time'], c.system)
                    seen = parity.over_terms(
                        c.rhs('numpy', v, meta['time'], system=system), g, size)
                    print(f'P{order} {label}: random {drawn:.1e} of its own, later frame '
                          f'{seen:.1e} of the terms')

    def test_all_sources_p1(self):
        self.check('formation', 1)

    def test_values_the_deck_leaves_at_zero_or_one(self):
        """chi = 2, gamma = 3 and an antenna phase of 0.4."""
        self.check('formation-other-values', 1, seeds=1)

    def test_all_sources_p2(self):
        self.check('formation', 2)

    def test_all_sources_p3(self):
        self.check('formation', 3)


def _alone(name):
    return lambda self: self.check(f'formation-{name}', 1)


for _name in parity.SOURCES:
    setattr(TwoFluidParity, f'test_{_name}_alone', _alone(_name))


class Antenna(unittest.TestCase):
    def test_amplitude_is_the_shell_integral(self):
        """The closed form for the mean of s^2 against quadrature."""
        a = twofluid.RMFAntenna(7.95e5, 5e-3, 0., 3e-8, 0.036, 0.005, 0.05, 1., 4e-7 * pi)
        z = (np.arange(4000) + 0.5) / 4000 - 0.5
        s = a.radius + a.width * z
        shell = np.mean((1 + np.cos(2 * pi * z)) * (1 - (s / a.conductor_radius) ** 2))
        self.assertLess(abs(a.amplitude() * a.mu0 / 2 * shell / a.B_rmf - 1), 1e-12)


if __name__ == '__main__':
    unittest.main()
