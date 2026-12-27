"""An inverse problem with an exact answer: a vortex found from samples of itself (T402).

    python3 -m apollo.verify.inverse [--orders 1 2] [--levels 3] [--starts 5] [--out FILE]
    python3 -m apollo.verify.inverse --sets 40 [--orders 1 2] [--levels 4] [--out FILE]

The data are the density and the two momenta of the exact travelling vortex at
POINTS points around where it is at the time END, taken from the formula and not
from a run. What is fitted is where it began and how strong it is, which set both
the initial state and the boundary. The answer is known exactly, so the error of
what is recovered is that of the scheme, and on nested meshes it falls at the
scheme's order.

What one set of points gives is three numbers of either sign, which can pass through
0 on some mesh. With --sets the error is the root mean square over that many sets of
points, each a fit of its own to first order in the error: one pass at the truth
gives them all, and is checked against the fits.
"""

import argparse
import json

import numpy as np

from apollo.core import backend, dg, driver, mesh as meshes
from apollo.core.mesh import INTERIOR
from apollo.fit import least_squares, runs, sample
from apollo.io import provenance
from apollo.verify import convergence, exact

NAMES = ('x0', 'y0', 'beta')
TRUTH = np.array([5.0, 0.2, 5.0])
SCALE = np.array([1.0, 1.0, 5.0])
STARTS = np.array([[4.6, 0.5, 4.0], [5.4, -0.1, 6.0], [5.3, 0.6, 3.5], [4.7, -0.2, 5.5], [5.0, 0.0, 2.5]])
END, POINTS = 0.25, 60


def points(seed=402):
    """Around the vortex at the time END, the same on every mesh."""
    rng = np.random.default_rng(seed)
    r, a = 2 * np.sqrt(rng.uniform(0, 1, POINTS)), rng.uniform(0, 2 * np.pi, POINTS)
    return TRUTH[0] + END + r * np.cos(a), TRUTH[1] + r * np.sin(a)


def data(sampled_at=END, at=None):
    p = exact.vortex((1,), x0=TRUTH[0], y0=TRUTH[1], beta=TRUTH[2])
    return p.state(*(points() if at is None else at), sampled_at, np)[:, :3].ravel()


def mesh_of(level):
    raw = meshes.read_gmsh22(convergence.CASES['vortex'][0])
    for _ in range(level):
        raw = convergence.refine(raw)
    return meshes.build(raw)


def model(level, order, at=None):
    jnp = backend.get('jax')
    m = mesh_of(level)
    tags = set(np.unique(m.tag).tolist()) - {INTERIOR}
    disc = dg.cubature(m, order, tags, 'jax')
    k, basis = sample.at_points(m, order, *(points() if at is None else at))
    basis = jnp.asarray(basis)[:, :, None]

    def make(v):
        p = exact.vortex(tags, x0=v[0], y0=v[1], beta=v[2])
        return p.system, p.state(disc.x, disc.y, 0.0, jnp)

    def observe(index, u):
        return (basis * u[k][..., :3]).sum(axis=1).ravel() if index else jnp.zeros(0)
    return runs.Model(disc, make, driver.TimeLoop(times=(0.0, END)), observe)


def recover(m, start, seen):
    """The fit from one start, carried no further than one step more in the run matters."""
    return least_squares.fit(m, start, seen, resolution=m.one_step_more(start), names=NAMES, scale=SCALE,
                             within=1e-4)


def error(found):
    """The largest error of a parameter over its scale."""
    return float((np.abs(found.values - TRUTH) / SCALE).max())


def study(order, levels, starts, sampled_at=END, keep=lambda rows: None):
    rows, seen = [], data(sampled_at)
    for level in levels:
        m = model(level, order)
        found = [recover(m, s, seen) for s in starts]
        rows.append(dict(order=order, triangles=int(m.disc.x.shape[0]), steps=list(m.record.steps),
                         starts=len(found), converged=all(f.converged for f in found),
                         limited=sum(f.limited for f in found), errors=[error(f) for f in found],
                         apart=float((np.ptp([f.values for f in found], axis=0) / SCALE).max()),
                         evaluations=[f.evaluations for f in found], runs=m.runs, passes=m.passes,
                         values=found[0].values.tolist(), sigma=found[0].sigma.tolist()))
        if len(rows) > 1:
            a, b = rows[-2:]
            rows[-1]['observed_order'] = float(np.log(max(a['errors']) / max(b['errors']))
                                               / np.log(np.sqrt(b['triangles'] / a['triangles'])))
        print(json.dumps(rows[-1]), flush=True)
        keep(rows)
    return rows


def over_sets(order, levels, sets, keep=lambda rows: None):
    """[row per mesh]: the error over many sets of points. The first is that of `study`."""
    each = [points(402 + i) for i in range(sets)]
    at, rows = np.concatenate(each, axis=1), []
    for level in levels:
        m = model(level, order, at)
        seen = m(TRUTH)
        J = (seen.slope * SCALE).reshape(sets, 3 * POINTS, 3)
        r = (seen.predicted - data(at=at)).reshape(sets, 3 * POINTS)
        errors = np.array([-np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(J, r)])
        rms = np.sqrt((errors ** 2).mean(axis=0))
        rows.append(dict(order=order, triangles=int(m.disc.x.shape[0]), steps=list(m.record.steps), sets=sets,
                         limited=seen.limited, first_set=errors[0].tolist(), rms=dict(zip(NAMES, rms.tolist())),
                         rms_of_all=float(np.sqrt((rms ** 2).sum()))))
        if len(rows) > 1:
            a, b = rows[-2:]
            step = np.log(np.sqrt(b['triangles'] / a['triangles']))
            b['observed_order'] = float(np.log(a['rms_of_all'] / b['rms_of_all']) / step)
            b['observed_order_of_each'] = {n: float(np.log(a['rms'][n] / b['rms'][n]) / step) for n in NAMES}
        print(json.dumps(rows[-1]), flush=True)
        keep(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--orders', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--levels', type=int, default=3)
    ap.add_argument('--starts', type=int, default=len(STARTS))
    ap.add_argument('--sets', type=int)
    ap.add_argument('--out')
    a = ap.parse_args()
    done = []

    def keep(rows):                                 # written after every mesh: the last takes long
        import jax
        if a.out:
            block = provenance.gather({'problem': 'vortex', 'truth': TRUTH.tolist()}, jax.numpy.zeros(1))
            with open(a.out, 'w') as fh:
                json.dump(dict(provenance=block, truth=dict(zip(NAMES, TRUTH.tolist())), rows=done + rows), fh,
                          indent=1)
    for p in a.orders:
        done += (over_sets(p, range(a.levels), a.sets, keep) if a.sets else
                 study(p, range(a.levels), STARTS[:a.starts], keep=keep))


if __name__ == '__main__':
    main()
