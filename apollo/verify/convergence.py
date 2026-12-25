"""The observed order of accuracy on nested meshes.

    python3 -m apollo.verify.convergence [vortex cavity] [--orders 1 2 3]

A shipped mesh is split twice, every triangle into four. The error is the L2
norm over the domain of the whole state's difference from the exact solution,
integrated with the scheme's cubature; h is 1/sqrt(number of triangles). Both
domains have straight sides, so the refined meshes fill them exactly.
"""

import argparse
import os
from typing import NamedTuple

import numpy as np

from apollo.core import backend, dg, driver, mesh
from apollo.core.mesh import INTERIOR
from apollo.verify import exact
from apollo.verify.oracle import REPO

EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')
CASES = {'vortex': (os.path.join(EXAMPLES, 'euler', 'isentropicVortex', 'grid.msh'), 0.5),
         'cavity': (os.path.join(EXAMPLES, 'maxwell', 'transverseMagnetic', 'square.msh'), 1.0)}
LEVELS = 3


def refine(raw):
    """Every triangle into four and every boundary line into two."""
    nv, k = len(raw.vx), len(raw.tri)
    ends = np.concatenate([raw.tri, raw.tri[:, [1, 2, 0]]]).reshape(2, -1)
    seg = raw.seg.T
    key, at = np.unique(np.sort(np.concatenate([ends, seg], axis=1), axis=0), axis=1,
                        return_inverse=True)
    middle = nv + at.ravel()
    v0, v1, v2 = raw.tri.T
    m01, m12, m20 = middle[:3 * k].reshape(k, 3).T
    lines = middle[3 * k:]
    return mesh.Raw(
        np.concatenate([raw.vx, raw.vx[key].mean(axis=0)]),
        np.concatenate([raw.vy, raw.vy[key].mean(axis=0)]),
        np.concatenate([np.stack(t, axis=1) for t in (
            (v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20))]),
        np.concatenate([np.stack([seg[0], lines], axis=1), np.stack([lines, seg[1]], axis=1)]),
        np.tile(raw.seg_tag, 2))


def problem(name, m):
    tags = set(np.unique(m.tag).tolist()) - {INTERIOR}
    if name == 'vortex':
        return exact.vortex(tags)
    return exact.cavity(tags, m.x.min(), m.y.min(), np.ptp(m.x))


class Row(NamedTuple):
    triangles: int
    steps: int
    error: float
    order: float     # against the row before; NaN in the first
    limited: int     # how often the limiter scaled an element


def l2_error(disc, u, want):
    """`want` is the exact state at the cubature points."""
    d = np.asarray(disc.V) @ np.asarray(u) - want
    return float(np.sqrt((np.asarray(disc.cub_w) * np.asarray(disc.J) * d ** 2).sum()))


def study(name, order, levels=LEVELS, change=None):
    """[Row] on `levels` nested meshes. `change(problem, disc)` returns another
    problem to run, compared with the same exact solution."""
    path, end = CASES[name]
    raw, rows = mesh.read_gmsh22(path), []
    for _ in range(levels):
        m = mesh.build(raw)
        p = problem(name, m)
        disc = dg.cubature(m, order, p.system.boundaries, 'jax')
        run = change(p, disc) if change else p
        xp = backend.get('jax')
        *_, last = driver.run(disc, run.system, p.state(disc.x, disc.y, 0.0, xp),
                              driver.TimeLoop(times=(0.0, end)))
        error = l2_error(disc, last.u,
                         p.state(np.asarray(disc.cub_x), np.asarray(disc.cub_y), end, np))
        k = len(m.area)
        seen = (np.log(rows[-1].error / error) / np.log(np.sqrt(k / rows[-1].triangles))
                if rows else np.nan)
        rows.append(Row(k, last.steps, error, float(seen), last.limited))
        raw = refine(raw)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cases', nargs='*', default=sorted(CASES))
    ap.add_argument('--orders', type=int, nargs='+', default=[1, 2, 3])
    a = ap.parse_args()
    for name in a.cases:
        for p in a.orders:
            for r in study(name, p):
                print(f'{name:7s} P{p}  {r.triangles:6d} triangles {r.steps:5d} steps  '
                      f'L2 error {r.error:.3e}  order {r.order:.2f}', flush=True)


if __name__ == '__main__':
    main()
