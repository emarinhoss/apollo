"""Gate G3 review: a gas torn apart until a vacuum forms, on the new core.

    python3 specs/001-accelerated-differentiable-core/gates/G3/review/vacuum.py OUT.json

Not the case of the milestone's own test (a gas at rest beside a thin
background). Here a uniform gas, density 1 and pressure 0.4, moves away from the
line x = 5 at 4 on either side: 5.3 times its sound speed, and more than the
7.5 between the two sides beyond which the exact solution has a vacuum between
them. The walls of the box are slip walls, so mass and energy stay.

For each order and each `positivity` it says whether the run reached its end,
the least density and pressure at every point where the operator looks (nodes,
cubature points, edge points), how often an element was scaled, how many
attempts at a frame were thrown away, and what became of mass and energy. And
it asks the same of a larger `cfl`, because notes/T303.md says the means stay
positive up to 2.5 times the default one at P1.

Exit status 1 unless: with `zhang-shu` every run at the default cfl reaches its
end positive with mass and energy kept to 1e-11, and with `none` every one is
refused with a place.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.core import dg, driver, mesh, timestep                    # noqa: E402
from apollo.core.parts import System                                  # noqa: E402
from apollo.core.physics import euler                                 # noqa: E402
from apollo.verify.oracle import REPO                                 # noqa: E402

MESH = os.path.join(REPO, 'examples', 'unstructuredDG', 'euler', 'isentropicVortex', 'grid.msh')
GAS = System(equations=(euler.Euler(1.4),), boundaries={1: euler.SlipWall()})
SPEED, WIDTH, END = 4.0, 0.4, 0.6


def problem(order):
    m = mesh.load(MESH)
    d = dg.cubature(m._replace(tag=np.where(m.tag == mesh.INTERIOR, m.tag, 1)), order, (1,), 'jax')
    x = np.asarray(d.x)
    u = np.zeros(x.shape + (5,))
    v = SPEED * np.tanh((x - 5) / WIDTH)
    u[..., 0], u[..., 1] = 1.0, v
    u[..., 4] = 0.4 / 0.4 + 0.5 * v ** 2
    return d, u


def everywhere(d, u):
    return np.concatenate([u, np.asarray(d.V) @ u, np.asarray(d.interp) @ u], axis=1)


def totals(d, u):
    return (np.asarray(d.cub_w * d.J) * (np.asarray(d.V) @ u)).sum(axis=(0, 1))


def one(order, positivity, cfl):
    d, u = problem(order)
    start = everywhere(d, u)
    row = dict(order=order, positivity=positivity, cfl=cfl,
               start_least_density=float(start[..., 0].min()),
               start_least_pressure=float(GAS.equations[0].pressure(start).min()))
    loop = driver.TimeLoop(times=tuple(np.linspace(0.0, END, 4)), positivity=positivity, cfl=cfl,
                           max_refusals=3)
    try:
        frames = list(driver.run(d, GAS, u, loop))
    except driver.RunFailure as e:
        said = str(e)
        row.update(outcome='refused', said=said[:400], names_a_place=bool(
            re.search(r'in element \d+, at the (node|cubature point|edge point) \(', said)))
        return row
    q = [everywhere(d, np.asarray(f.u)) for f in frames[1:]]
    kept = totals(d, np.asarray(frames[-1].u))[[0, 4]] / totals(d, u)[[0, 4]] - 1
    row.update(outcome='reached the end', steps=sum(f.steps for f in frames),
               refusals=sum(f.refusals for f in frames), limited=sum(f.limited for f in frames),
               least_density=float(min(v[..., 0].min() for v in q)),
               least_pressure=float(min(GAS.equations[0].pressure(v).min() for v in q)),
               mass_kept=float(kept[0]), energy_kept=float(kept[1]),
               moved=float(np.abs(np.asarray(frames[-1].u) - u).max()))
    return row


def main():
    out = sys.argv[1]
    rows, bad = [], []
    for order in (1, 2, 3):
        default = timestep.default_cfl(order)
        for positivity, cfl in (('none', None), ('zhang-shu', None), ('zhang-shu', 2.5 * default),
                                ('zhang-shu', 4 * default)):
            r = one(order, positivity, cfl)
            rows.append(r)
            print(json.dumps(r), flush=True)
            if positivity == 'none' and not (r['outcome'] == 'refused' and r['names_a_place']):
                bad.append(f'P{order} without the limiter was not refused with a place')
            if positivity == 'zhang-shu' and cfl is None and not (
                    r['outcome'] == 'reached the end' and r['least_density'] > 0
                    and r['least_pressure'] > 0 and abs(r['mass_kept']) < 1e-11
                    and abs(r['energy_kept']) < 1e-11 and r['limited'] > 0):
                bad.append(f'P{order} with the limiter: {r}')
    import jax
    with open(out, 'w') as fh:
        json.dump({'jax': jax.__version__, 'speed': SPEED, 'width': WIDTH, 'end': END, 'rows': rows,
                   'not_as_it_should_be': bad}, fh, indent=1)
    sys.exit('\n'.join(bad) if bad else 0)


if __name__ == '__main__':
    main()
