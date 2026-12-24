"""Euler, its boundary conditions and advection equal the frozen solver's."""

import dataclasses
import tempfile
import unittest

from apollo.core.parts import part
from apollo.core.physics.advection import Advection
from apollo.core.physics.euler import IsentropicVortex
from apollo.tests.parity_checks import ParityChecks
from apollo.verify import oracle, parity


class FrozenVortex(IsentropicVortex):
    def ghost(self, q, nx, ny, x, y, t, xp):
        return self.state(x, y, 0.0, xp)


@part()
class SolverAdvection(Advection):
    """The dissipation speed of wxadvectioneqn.cc."""
    def max_speed(self, q, xp):
        return xp.maximum(xp.abs(self.ux), xp.abs(self.uy))


class OneSidedSpeed:
    """The discretization with the wave speed of its own side only."""
    def __init__(self, disc):
        self.disc = disc

    def rhs(self, u, t, system):
        d = self.disc

        class Broken(type(d)):
            def _numerical_flux(self, a, b, system, xp):
                e = system.equations[0]
                fa, ga = e.flux(a, xp)
                fb, gb = e.flux(b, xp)
                return 0.5 * (self.edge_nx * (fa + fb) + self.edge_ny * (ga + gb)
                              + e.max_speed(a, xp)[..., None] * (a - b))
        fields = {f.name: getattr(d, f.name) for f in dataclasses.fields(d)}
        return Broken(**fields).rhs(u, t, system)


def defects(c):
    d, s = c.disc['numpy'], c.system
    return {'wave speed of one side only': (OneSidedSpeed(d), s)}


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class EulerParity(ParityChecks, unittest.TestCase):
    def check_vortex(self, order):
        self.check_parity('vortex', order, frames=(0, 1, 2), times=(0.7, 4.0), defects=defects)

    def test_vortex_p1(self):
        self.check_vortex(1)

    def test_vortex_p2(self):
        self.check_vortex(2)

    def test_vortex_p3(self):
        self.check_vortex(3)

    def test_vortex_moving_and_placed_obliquely(self):
        """v0 = 0.5 and y0 = 1; the deck has 0 for both."""
        self.check_parity('vortex-oblique', 1, frames=(0, 1), times=(0.7, 4.0), defects=defects)

    def test_boundary_state_moves_with_time(self):
        """A boundary frozen at t = 0 must be seen at t = 4, when the vortex
        is centred at x = 9 and crosses the edge of the domain at x = 10."""
        with tempfile.TemporaryDirectory() as work:
            c = parity.Parity('vortex', 1, work)
            u, f, _ = c.reference(time=4.0)
            frozen = dataclasses.replace(c.system, boundaries={
                1: FrozenVortex(*dataclasses.astuple(c.system.boundaries[1]))})
            self.assert_close(c.rhs('numpy', u, 4.0), f, 1e-9)
            self.assertGreater(parity.worst(c.rhs('numpy', u, 4.0, system=frozen), f), 1e-6)

    def test_slip_wall(self):
        self.check_parity('vortex-in-a-box', 1, frames=(0,))

    def test_advection_with_the_solvers_dissipation(self):
        """Ours dissipates with |(ux, uy)|, the C++ with the larger component:
        the operators differ by that speed and by nothing else."""
        case = parity.CASES['advection']

        def system(o):
            s = case.system(o)
            return dataclasses.replace(s, equations=(
                SolverAdvection(*dataclasses.astuple(s.equations[0])),))
        parity.CASES['advection-as-solver'] = case._replace(system=system)
        self.addCleanup(parity.CASES.pop, 'advection-as-solver')
        self.check_parity('advection-as-solver', 1, defects=lambda c: {
            'the full speed': (c.disc['numpy'], dataclasses.replace(
                c.system, equations=(Advection(*dataclasses.astuple(c.system.equations[0])),)))})


if __name__ == '__main__':
    unittest.main()
