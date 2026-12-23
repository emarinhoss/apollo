"""The Maxwell operator equals the frozen solver's, at P1, P2 and P3."""

import dataclasses
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from apollo.core import dg, mesh
from apollo.core.parts import System
from apollo.core.physics.phmaxwell import ConductingWall, PHMaxwell
from apollo.verify import oracle, parity

RANDOM, REACHED, BACKENDS, DEFECT = 1e-11, 1e-9, 1e-13, 1e-6


class LowDissipation(PHMaxwell):
    def max_speed(self, q, xp):
        return 0.999 * super().max_speed(q, xp)


class WrongSign(PHMaxwell):
    def flux(self, q, xp):
        f, g = super().flux(q, xp)
        return f, g * np.array([1, 1, 1, 1, 1, -1, 1, 1.])


class LeakyWall(ConductingWall):
    def ghost(self, q, nx, ny, x, y, t, xp):
        return super().ghost(q, nx, ny, x, y, t, xp) * np.array([1, 1, 1, 1, 1, 1, -1, 1.])


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class MaxwellParity(unittest.TestCase):
    def check_order(self, p):
        with tempfile.TemporaryDirectory() as work:
            c = parity.Parity('pulse', p, work)
            u0, *_ = first = c.reference()
            cases = [('initial', REACHED, first), ('frame 1', REACHED, c.reference(at=1))]
            cases += [(f'random {s}', RANDOM, c.reference(state=c.random_state(s, u0)))
                      for s in range(3)]
            for label, tolerance, (u, f, meta) in cases:
                ours = {b: c.rhs(b, u, meta['time']) for b in ('numpy', 'jax')}
                for b, r in ours.items():
                    with self.subTest(label, order=p, backend=b):
                        self.assertLessEqual(parity.differences(r, f)[0].max(), tolerance)
                with self.subTest(label, order=p, between='numpy and jax'):
                    self.assertLessEqual(
                        parity.differences(ours['jax'], ours['numpy'])[0].max(), BACKENDS)
            self.check_defects(c, u, f)

    def check_defects(self, c, u, f):
        """Each seeded defect must be far above the tolerance."""
        d, s = c.disc['numpy'], c.system
        eq = dataclasses.astuple(s.equations[0])
        k, ng3 = d.outside.shape
        ng = ng3 // 3
        inside = d.outside < k * ng3
        turned = d.outside.reshape(k, 3, ng)[:, :, ::-1].reshape(k, ng3)
        # the neighbour's previous edge instead of the shared one
        cell, edge, point = d.outside // ng3, (d.outside % ng3) // ng, d.outside % ng
        shifted = cell * ng3 + (edge + 1) % 3 * ng + point
        defects = {
            'dissipation 0.1 % low': (d, dataclasses.replace(s, equations=(LowDissipation(*eq),))),
            'one flux sign': (d, dataclasses.replace(s, equations=(WrongSign(*eq),))),
            'wall leaves phi unreflected': (d, dataclasses.replace(s, boundaries={1: LeakyWall()})),
            'neighbour points in own direction': (dataclasses.replace(
                d, outside=np.where(inside, turned, d.outside)), s),
            'wrong edge of the neighbour': (dataclasses.replace(
                d, outside=np.where(inside, shifted, d.outside)), s),
        }
        for label, (disc, system) in defects.items():
            with self.subTest(label, order=c.order):
                seen = parity.differences(c.rhs('numpy', u, 0.0, disc, system), f)[0].max()
                self.assertGreater(seen, DEFECT)
                if os.environ.get('APOLLO_SHOW'):
                    print(f'P{c.order} {label}: {seen:.1e}')

    def test_p1(self):
        self.check_order(1)

    def test_p2(self):
        self.check_order(2)

    def test_p3(self):
        self.check_order(3)


class Operator(unittest.TestCase):
    """What can be checked without the solver."""

    MESH = os.path.join(parity.EXAMPLES, 'maxwell', 'circularPulse', 'square.msh')
    SYSTEM = System(equations=(PHMaxwell(1.5, 1.1, 0.9),), boundaries={1: ConductingWall()})

    def test_p1_equals_the_evidence_probe(self):
        folder = os.path.join(oracle.REPO, 'specs', '001-accelerated-differentiable-core',
                              'evidence', 'probe')
        modules = []
        for name in ('mesh', 'dg_maxwell'):
            spec = importlib.util.spec_from_file_location('probe_' + name,
                                                          os.path.join(folder, name + '.py'))
            modules.append(importlib.util.module_from_spec(spec))
            spec.loader.exec_module(modules[-1])
        probe_mesh, probe = modules
        m = probe_mesh.p1_dg(probe_mesh.read_gmsh22(self.MESH))
        d = dg.cubature(mesh.load(self.MESH), 1, self.SYSTEM.boundaries, 'numpy')
        u = np.random.default_rng(5).standard_normal(d.x.shape + (8,))
        theirs = probe.rhs(u, m, dict(c0=1.5, chi=1.1, gamma=0.9), np)
        self.assertLessEqual(parity.differences(d.rhs(u, 0.0, self.SYSTEM), theirs)[0].max(),
                             1e-12)

    def test_refusals(self):
        m = mesh.load(self.MESH)
        with self.assertRaisesRegex(ValueError, 'no boundary condition for tag 1'):
            dg.cubature(m, 1, {2: None}, 'numpy')
        d = dg.cubature(m, 1, self.SYSTEM.boundaries, 'numpy')
        with self.assertRaisesRegex(TypeError, 'float64'):
            d.rhs(np.zeros(d.x.shape + (8,), np.float32), 0.0, self.SYSTEM)
        with self.assertRaisesRegex(ValueError, 'state has shape'):
            d.rhs(np.zeros(d.x.shape + (5,)), 0.0, self.SYSTEM)


if __name__ == '__main__':
    unittest.main()
