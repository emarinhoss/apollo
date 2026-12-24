"""An undamped plasma oscillation does not grow (docs/known-issues.md, 20).

A uniform plasma of the formation deck, cold, without resistivity, antenna or
magnetic field: electrons and ions move against each other and E restores them.
In a uniform state the fluxes contribute nothing, so only the package's sources
are advanced, and a change of the energy is the integrator's doing.
"""

import os
import tempfile
import unittest

import numpy as np

from apollo.core import integrate
from apollo.core.physics.twofluid import Current, LorentzForce
from apollo.verify import parity
from apollo.verify.oracle import Deck

STEPS = 2000
Y = 5.642e9 * 3.57232e-11        # w_pe dt on the formation mesh, known-issues 20


class Oscillation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as work:
            deck = Deck(parity.CASES['formation'].pin, work)
            system = parity.configured_system(deck)
            density = float(deck.value('num_dens'))
        cls.sources = [s for s in system.sources if isinstance(s, (LorentzForce, Current))]
        currents = {s.fluid: s for s in cls.sources if isinstance(s, Current)}
        electrons, ions = currents[0], currents[5]
        cls.epsilon0 = electrons.epsilon0
        cls.rho = {0: density * electrons.mass, 5: density * ions.mass}
        cls.w_pe = abs(electrons.charge) * np.sqrt(density / (electrons.mass * cls.epsilon0))
        cls.total = cls.w_pe * np.sqrt(1 + electrons.mass / ions.mass)
        # at rest in total, moving against each other: nothing but the oscillation
        p = 1e-3 * density * electrons.mass * 3e6
        cls.start = np.zeros((1, 18))
        for s, m in ((0, p), (5, -p)):
            cls.start[0, s], cls.start[0, s + 1] = cls.rho[s], m
            cls.start[0, s + 4] = m * m / cls.rho[s]       # half of it motion: cold

    def energy(self, u):
        return 0.5 * (self.epsilon0 * u[0, 10] ** 2
                      + sum(u[0, s + 1] ** 2 / rho for s, rho in self.rho.items()))

    def rhs(self, u, t):
        return sum(s.source(u, 0.0, 0.0, t, np) for s in self.sources)

    def advance(self, name, steps=STEPS):
        step, dt, u = integrate.get(name), Y / self.w_pe, self.start
        seen = [self.energy(u)]
        for i in range(steps):
            u = step(self.rhs, u, i * dt, dt)
            seen.append(self.energy(u))
        return np.array(seen), u

    def test_it_is_the_plasma_oscillation(self):
        """A quarter period later the momentum is gone and E holds the energy."""
        self.assertEqual({type(s) for s in self.sources}, {LorentzForce, Current})
        self.assertEqual(len(self.sources), 4)
        u, n = self.start, 200
        dt = np.pi / 2 / self.total / n
        for i in range(n):
            u = integrate.ssprk104(self.rhs, u, i * dt, dt)
        self.assertLess(abs(u[0, 1] / self.start[0, 1]), 1e-6)
        self.assertAlmostEqual(0.5 * self.epsilon0 * u[0, 10] ** 2 / self.energy(self.start),
                               1, delta=1e-6)

    def test_the_default_integrator_does_not_feed_it(self):
        energy, _ = self.advance(integrate.DEFAULT)
        if os.environ.get('APOLLO_SHOW'):
            print(f'{integrate.DEFAULT}: energy {energy[-1] / energy[0] - 1:+.3e}')
        self.assertLessEqual(np.diff(energy).max(), 0.0)
        self.assertGreater(energy[-1] / energy[0], 0.999)       # nor does it damp it

    def test_the_solvers_integrator_feeds_it_at_the_predicted_rate(self):
        """The test above would have caught it."""
        energy, _ = self.advance('rks2')
        seen = (energy[-1] / energy[0]) ** (0.5 / STEPS) - 1
        y = Y * self.total / self.w_pe
        r = integrate.rks2(lambda u, t: 1j * y * u, np.array(1.0 + 0j), 0.0, 1.0)
        if os.environ.get('APOLLO_SHOW'):
            print(f'rks2: amplitude {seen:+.3e} per step, |R(iy)| - 1 = {abs(r) - 1:+.3e}')
        self.assertAlmostEqual(seen / (abs(r) - 1), 1, delta=0.1)
        self.assertGreater(np.diff(energy).max(), 0.0)


if __name__ == '__main__':
    unittest.main()
