"""The edge a column is driven at (T404): judged by what it does, there being no
reference to be equal to."""


import functools
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from apollo.core import backend, dg, driver, mesh
from apollo.core.parts import System
from apollo.core.physics import phmaxwell, twofluid
from apollo.verify import column
from apollo.verify.oracle import REPO

jnp = backend.get('jax')
# Of the applied field, of the electric field, of the transverse field. Measured in
# this column: 0.006 to 0.009, 0.0016 to 0.0035 and 1.5e-4 (notes/T404.md); the C++
# solver's boundary has 12 and 0.9 for the last two (known-issues 13).
FILLS, CLEAN, SPEEDS = 0.02, 0.01, 1e-3


@functools.cache
def disc(h=0.14):
    """The unit disc."""
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, 'disc.msh')
        subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'mkdiscmesh.py'), '-o', path, '--outer', '1',
                        '--h-inner', str(h)], check=True, stdout=subprocess.DEVNULL)
        return dg.cubature(mesh.load(path), 1, (1,), 'jax')


def edge(**k):
    return twofluid.DrivenEdge(**{**dict(frequency=0.05, B_rmf=1.0, phase=0.3, rise_time=8.0, B_axial=2.0,
                                         electrons=None, ions=None, field=0), **k})


def vacuum(cleaning=1.0, end=12.0, **k):
    """The empty column: fields at rest but for the axial one, then driven."""
    d, bc = disc(), edge(**k)
    system = System(equations=(phmaxwell.PHMaxwell(1.0, 0.0, cleaning),), boundaries={1: bc})
    u = np.zeros(d.x.shape + (8,))
    u[..., 5] = bc.B_axial
    return d, bc, list(driver.run(d, system, u, driver.TimeLoop(times=tuple(np.linspace(0, end, 4)))))


class Applied(unittest.TestCase):
    def test_the_field_is_the_curl_of_one_potential(self):
        """dB/dt = -curl E, by differences, while it rises and after."""
        b, h = edge(), 1e-5
        x, y = np.random.default_rng(0).uniform(-1, 1, (2, 20))
        for t in (1.0, 5.0, 9.0):
            (_, ax, ay), (_, bx, by) = (b.applied(x, y, t + s, np) for s in (h, -h))
            up, down, right, left = (b.applied(x + dx, y + dy, t, np)[0] for dx, dy in (
                (0, h), (0, -h), (h, 0), (-h, 0)))
            np.testing.assert_allclose((ax - bx) / (2 * h), -(up - down) / (2 * h), atol=1e-8)
            np.testing.assert_allclose((ay - by) / (2 * h), (right - left) / (2 * h), atol=1e-8)
        _, bx, by = b.applied(x, y, 9.0, np)
        np.testing.assert_allclose(np.hypot(bx, by), 1)

    def test_what_it_imposes_and_what_it_leaves(self):
        q = np.random.default_rng(1).standard_normal((5, 18))
        nx, ny, x, y = 0.6, 0.8, 0.7, 0.7
        b = edge(electrons=0, ions=5, field=10, density=3.0, pressure=0.5, gas_gamma=1.5)
        q[:, [0, 5]] = np.abs(q[:, [0, 5]]) + 1
        ghost = b.ghost(q, nx, ny, x, y, 9.0, np)
        mean = (q + ghost) / 2                          # what the edge has in it
        ez, bx, by = b.applied(x, y, 9.0, np)
        np.testing.assert_allclose(mean[:, 6] * nx + mean[:, 7] * ny, 0, atol=1e-15)        # no ion crosses
        np.testing.assert_allclose(ghost[:, 0], 3)
        np.testing.assert_allclose(ghost[:, 1:4] / 3, q[:, 1:4] / q[:, :1])
        np.testing.assert_allclose((ghost[:, 4] - 0.5 * (ghost[:, 1:4] ** 2).sum(1) / 3) * 0.5, 0.5)
        np.testing.assert_allclose(mean[:, 12], ez)
        np.testing.assert_allclose(mean[:, 13] * nx + mean[:, 14] * ny, bx * nx + by * ny)
        np.testing.assert_allclose(mean[:, 15], 2.0)
        np.testing.assert_allclose(mean[:, 16], 0, atol=1e-15)
        for left in (lambda v: v[:, 13] * ny - v[:, 14] * nx, lambda v: v[:, 10], lambda v: v[:, 11],
                     lambda v: v[:, 17]):
            np.testing.assert_allclose(left(mean), left(q))


class EmptyColumn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.bc, cls.frames = vacuum()

    def test_the_applied_field_fills_it(self):
        want = column.vacuum(self.bc, 1.0, 1.0)(np.asarray(self.d.x), np.asarray(self.d.y), self.frames[-1].t)
        got = np.asarray(self.frames[-1].u)
        for i, w in enumerate(want):
            self.assertLess(np.abs(got[..., 2 + i] - w).max(), FILLS)
        self.assertLess(np.abs(got[..., 5] - 2).max(), 1e-10)

    def test_the_cleaning_potential_is_not_fed(self):
        for f in self.frames[1:]:
            self.assertLess(column.cleaning(np.asarray(f.u)), CLEAN)

    def test_the_cleaning_speed_does_not_matter(self):
        _, _, other = vacuum(cleaning=0.5)
        a, b = (np.asarray(f[-1].u)[..., 3:5] for f in (self.frames, other))
        self.assertLess(np.sqrt(((a - b) ** 2).mean() / (a ** 2).mean()), SPEEDS)
