"""Exact solutions: the closed forms, the order of accuracy, the antenna."""

import dataclasses
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np

from apollo.core import backend, dg, driver, mesh, timestep
from apollo.core.parts import part
from apollo.core.physics import euler, twofluid
from apollo.verify import convergence, exact, parity
from apollo.verify.oracle import REPO, Deck

ANTENNA = os.path.join(parity.EXAMPLES, 'multifluid', 'rmf_frc', 'antenna', 'vacuum.pin')


class ClosedForms(unittest.TestCase):
    def test_they_solve_the_equations(self):
        """dq/dt + dF/dx + dG/dy = 0 by central differences, at random points."""
        rng = np.random.default_rng(0)
        h = 1e-4
        for name, p, box in (('vortex', exact.vortex((1,)), (7, 10, -1.5, 1.5)),
                             ('cavity', exact.cavity((1,), -1.0, -1.0, 2.0), (-1, 1, -1, 1))):
            x, y = rng.uniform(*box[:2], 200), rng.uniform(*box[2:], 200)
            e = p.system.equations[0]

            def flux(i, *at):
                return e.flux(p.state(*at, np), np)[i]
            terms = [(p.state(x, y, 0.3 + h, np) - p.state(x, y, 0.3 - h, np)) / (2 * h),
                     (flux(0, x + h, y, 0.3) - flux(0, x - h, y, 0.3)) / (2 * h),
                     (flux(1, x, y + h, 0.3) - flux(1, x, y - h, 0.3)) / (2 * h)]
            with self.subTest(name):
                self.assertGreater(min(np.abs(t).max() for t in terms), 0.1)
                self.assertLess(np.abs(sum(terms)).max(), 1e-5)

    def test_the_cavity_satisfies_the_wall(self):
        """Tangential E and normal B vanish on it: the mirror state is the state."""
        p = exact.cavity((1,), 0.0, 0.0, 1.0)
        s = np.linspace(0, 1, 21)
        for x, y, nx, ny in ((0 * s, s, -1, 0), (0 * s + 1, s, 1, 0),
                             (s, 0 * s, 0, -1), (s, 0 * s + 1, 0, 1)):
            q = p.state(x, y, 0.3, np)
            ghost = p.system.boundaries[1].ghost(q, nx, ny, x, y, 0.3, np)
            self.assertLess(np.abs(ghost - q).max(), 1e-14)


class LateVortex(euler.IsentropicVortex):
    """The boundary state of one step ago."""
    delay = None

    def ghost(self, q, nx, ny, x, y, t, xp):
        return self.state(x, y, t - self.delay, xp)


def late_boundary(p, disc):
    """The vortex problem with its boundary one step late, on this mesh."""
    dt = driver.TimeLoop.safety * float(timestep.bound(
        disc, p.state(disc.x, disc.y, 0.0, backend.get('jax')), 0.0, p.system,
        timestep.default_cfl(disc.order)))
    kind = part()(type('Late', (LateVortex,), {'delay': dt}))
    return p._replace(system=dataclasses.replace(p.system, boundaries={
        t: kind(*dataclasses.astuple(b)) for t, b in p.system.boundaries.items()}))


class Order(unittest.TestCase):
    """At least P + 0.75 between the two finest of three nested meshes."""

    def check(self, name, order):
        rows = convergence.study(name, order)
        if os.environ.get('APOLLO_SHOW'):
            print(f'{name} P{order}', *rows, sep='\n    ')
        self.assertEqual([r.triangles // rows[0].triangles for r in rows], [1, 4, 16])
        self.assertGreaterEqual(rows[-1].order, order + 0.75)
        self.assertEqual({r.limited for r in rows}, {0})        # smooth: nothing for it to do

    def test_vortex_p1(self):
        self.check('vortex', 1)

    def test_vortex_p2(self):
        self.check('vortex', 2)

    def test_vortex_p3(self):
        self.check('vortex', 3)

    def test_a_boundary_one_step_late_loses_the_order(self):
        """At P3: at P1 and P2 the scheme's own error on these meshes hides it."""
        rows = convergence.study('vortex', 3, change=late_boundary)
        if os.environ.get('APOLLO_SHOW'):
            print('late boundary P3', *rows, sep='\n    ')
        self.assertLess(rows[-1].order, 3.75)

    def test_cavity_p1(self):
        self.check('cavity', 1)

    def test_cavity_p2(self):
        self.check('cavity', 2)

    def test_cavity_p3(self):
        self.check('cavity', 3)


def shipped_antenna_test():
    """test/test_rmf_antenna_field.py: its checks and tolerances, unchanged."""
    here = os.path.join(REPO, 'test')
    spec = importlib.util.spec_from_file_location(
        'shipped_antenna_test', os.path.join(here, 'test_rmf_antenna_field.py'))
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, here)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(here)
    return m


def interior(deck_test, change=lambda antenna: antenna):
    """The deck run by the core, in the form those checks read: (t, Bx, By,
    which nodes are inside the winding) for every frame."""
    with tempfile.TemporaryDirectory() as work:
        deck = Deck(ANTENNA, work)
        system = parity.configured_system(deck)
        rho, energy = float(deck.value('rho0')), float(deck.value('p0')) / float(deck.value('gm1'))
        disc = dg.cubature(mesh.load(deck.mesh_path), deck.order, system.boundaries, 'jax')
    antenna, = system.sources
    system = dataclasses.replace(system, sources=(change(antenna),))
    u = np.zeros(disc.x.shape + (18,))
    u[..., [0, 5]], u[..., [4, 9]] = rho, energy
    r = np.hypot(np.asarray(disc.x), np.asarray(disc.y))
    inside = (r > 0.004) & (r < deck_test.COIL_R - 0.5 * deck_test.COIL_W)
    # three times the deck's cfl: ssprk104 is stable well beyond it (T108)
    loop = driver.TimeLoop(times=tuple(np.linspace(0, deck_test.TEND, deck_test.NOUT + 1)),
                           cfl=1.0)
    for f in driver.run(disc, system, u, loop):
        q = np.asarray(f.u)
        yield f.t, q[..., deck_test.BX], q[..., deck_test.BY], inside


class HalfImage(twofluid.RMFAntenna):
    """The wall's image current counted at half its size."""
    def amplitude(self):
        free = 2 * self.B_rmf / self.mu0
        return free / (1 - 0.5 * (1 - free / super().amplitude()))


_shipped = shipped_antenna_test()


class AntennaInVacuum(_shipped.TestRMFAntennaField):
    """The shipped test of the C++ solver, asked of the core instead."""
    __unittest_skip__ = False       # the original skips without a C++ binary

    @classmethod
    def setUpClass(cls):
        cls.interior = list(interior(_shipped))

    @classmethod
    def tearDownClass(cls):
        del cls.interior

    def test_half_the_image_current_is_noticed(self):
        """The field is linear in the amplitude, so scaling it is a run with the
        defect; the magnitude check has to fail on it."""
        with tempfile.TemporaryDirectory() as work:
            antenna, = parity.configured_system(Deck(ANTENNA, work)).sources
        half = HalfImage(*(getattr(antenna, f.name) for f in dataclasses.fields(antenna)))
        scale = half.amplitude() / antenna.amplitude()

        class Broken(_shipped.TestRMFAntennaField):
            interior = [(t, scale * bx, scale * by, m) for t, bx, by, m in self.interior]
        with self.assertRaisesRegex(AssertionError, 'closed form'):
            Broken('test_magnitude_matches_the_closed_form').test_magnitude_matches_the_closed_form()



if __name__ == '__main__':
    unittest.main()
