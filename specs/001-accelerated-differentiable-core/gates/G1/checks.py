"""Gate G1 review: four claims about the frozen C++ solver, each measured here.

    python3 specs/001-accelerated-differentiable-core/gates/G1/checks.py

Milestone 1 recorded these in its task notes while matching the solver. Before
they went into docs/known-issues.md the reviewer measured each again, by a route
of its own. Needs the built solver (src/build-opt/apollo, or APOLLO_BIN).

1. Only the first of a deck's boundary conditions is applied (known-issues 24).
2. Three shipped meshes have a corner triangle whose two boundary edges carry
   different tags, which the solver's tag table could not hold (24).
3. The Euler slip wall sets the ghost's z momentum to zero (27).
4. The edge Gauss weights come from the last-but-one Newton iterate (28).
"""

import glob
import math
import os
import re
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 4))
sys.path.insert(0, REPO)

from apollo.core import mesh                      # noqa: E402
from apollo.verify import parity                  # noqa: E402
from apollo.verify.oracle import Oracle           # noqa: E402

EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')


def first_condition_only(work):
    """The backward-facing step lists [inflow, bottomWall, noGrad] and its mesh
    has three tags. One right-hand side at the initial condition, three ways."""
    pin = os.path.join(EXAMPLES, 'euler', 'backwardFacingStep', 'backwardFacingStep.pin')

    def listing(names):
        def edit(text):
            new, n = re.subn(r'(?m)^(\s*boundaryConditions\s*=\s*)\[[^]]*\]',
                             lambda m: m.group(1) + '[' + names + ']', text)
            if n != 2:
                raise RuntimeError(f'expected two boundaryConditions lists, found {n}')
            return new
        return edit
    f = {}
    for label, names in (('shipped', 'inflow,bottomWall,noGrad'), ('first', 'inflow'),
                         ('wall first', 'bottomWall,inflow,noGrad')):
        o = Oracle(pin, os.path.join(work, label.replace(' ', '_')), edit=listing(names))
        f[label] = o.evaluate()[1]
    print('1. backward-facing step, one right-hand side at the initial condition')
    print(f'   [inflow, bottomWall, noGrad] against [inflow] alone: '
          f'{"bit for bit the same" if np.array_equal(f["shipped"], f["first"]) else "DIFFERENT"}')
    print(f'   against [bottomWall, inflow, noGrad]: differs by '
          f'{np.abs(f["shipped"] - f["wall first"]).max():.3e}, the largest residual being '
          f'{np.abs(f["shipped"]).max():.3e}')


def corners():
    found = []
    for path in sorted(glob.glob(os.path.join(EXAMPLES, '**', '*.msh'), recursive=True)):
        try:
            m = mesh.load(path)
        except mesh.MeshError:
            continue
        edge = m.tag != mesh.INTERIOR
        mixed = sum(len(set(m.tag[k][edge[k]].tolist())) > 1
                    for k in np.flatnonzero(edge.sum(axis=1) >= 2))
        if mixed:
            found.append(f'{os.path.relpath(path, EXAMPLES)} ({mixed})')
    print('2. meshes with a corner triangle whose two boundary edges have different tags:')
    print('   ' + ', '.join(found))


def slip_wall(work):
    c = parity.Parity('vortex-in-a-box', 1, os.path.join(work, 'box'))
    u0 = c.reference()[0]
    rng = np.random.default_rng(0)
    wall = (c.mesh.tag != mesh.INTERIOR).any(axis=1)
    print('3. the vortex deck between slip walls: the core against the solver, per component,')
    print('   over the component\'s own largest residual (rho, rho u, rho v, rho w, E)')
    for w in (0.0, 0.1):
        u = parity.scaled(rng, u0)
        u[..., 3] = w * rng.uniform(-1, 1, u.shape[:-1]) * u[..., 0]
        u, f, meta = c.reference(state=u)
        ours = c.rhs('numpy', u, meta['time'])
        own = parity.differences(ours, f)[1]
        d = np.abs(ours - f).max(axis=(1, 2))
        print(f'   z momentum up to {w} of the density: '
              + ' '.join('   -   ' if np.isnan(v) else f'{v:.1e}' for v in own)
              + f'; largest difference in elements on the wall {d[wall].max():.1e}, '
              f'elsewhere {d[~wall].max():.1e}')


def gauleg(n, eps=3.0e-13):
    """src/lib/wxmath.h:171-206, line for line, on [-1, 1]."""
    x, w, last = np.zeros(n + 2), np.zeros(n + 2), []
    for i in range(1, (n + 1) // 2 + 1):
        z = math.cos(3.14159265358979323846 * (i - 0.25) / (n + 0.5))
        while True:
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            z1 = z
            z = z1 - p1 / pp
            if not abs(z - z1) > eps:
                break
        last.append(abs(z - z1))
        x[i], x[n + 1 - i] = -z, z
        w[i] = w[n + 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp)     # pp is that of z1
    return x[1:n + 1], w[1:n + 1], last


def weights():
    print('4. the solver\'s edge rule against Gauss-Legendre (numpy.polynomial.legendre.leggauss)')
    for order, n in ((1, 4), (2, 6), (3, 8)):
        x, w, last = gauleg(n)
        z, wz = np.polynomial.legendre.leggauss(n)
        print(f'   P{order}, {n} points: nodes differ by {np.abs(x - z).max():.1e}, weights by '
              f'{np.abs(w / wz - 1).max():.1e} of themselves; largest last Newton correction '
              f'{max(last):.1e}')


def main():
    with tempfile.TemporaryDirectory() as work:
        first_condition_only(work)
        corners()
        slip_wall(work)
    weights()


if __name__ == '__main__':
    main()
