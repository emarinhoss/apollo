"""The sweep of T404's column over the amplitude of its drive and its resistivity. PROTOTYPE.

    python3 -m apollo.sweep.column plan FOLDER --gauss 15 30 60 --resistivity 3e-5 5.03e-5 --batch 4
    python3 -m apollo.sweep.column run FOLDER [--device gpu]         # again after a stop
    python3 -m apollo.sweep.column show FOLDER

A row has the well depth, what says whether a frame is sound (the limiter's count,
the refusals, the electrons' density and speed, what Gauss's law is off by), and
the rule they were judged by. The rule is that of evidence/stx/RULES.md: nothing
limited, nothing refused, the electrons under 0.3 of the speed of light and
between 0.5 and 1.5 of the column's density, Gauss's law off by under 0.3 n e.

Every member has the same step, which the reduced speed of light bounds, and the
sources are stepped explicitly. So `plan` works out, for each member, the plasma
frequency times that step, that together with the electrons' cyclotron frequency
in its drive, and what the integrator holds on the imaginary axis, writes them in
the plan and refuses a member past it (gates/G5.md 3.8). The friction's rate times
the step is not looked at: a member the step does not hold for that is refused by
the driver and is a row that says so.

A member is advanced while it is inside the rule: its first frame outside is its
last (apollo/sweep/dataset.py).
"""

import argparse
import json
import math
import sys
import tempfile

import numpy as np

from apollo.config import problem
from apollo.core import backend, driver, integrate, timestep
from apollo.sweep import dataset
from apollo.verify import column, column_fit

NAME = 'column'
NAMES = ('edge.B_rmf', 'friction.resistivity')
# evidence/stx/RULES.md
RULE = {'limited': [None, 0], 'refusals': [None, 0], 'greatest_speed_over_c0': [None, 0.3],
        'least_density': [0.5, None], 'greatest_density': [None, 1.5], 'gauss_over_ne': [None, 0.3]}


def observer(p):
    """look(frame) -> what a row keeps of one frame."""
    watch = column_fit.watch(p)
    depth = column.well(p.disc, p.mesh, p.configuration.boundaries[0].B_axial)

    def look(f):
        seen = watch(f.index, f.u, f.limited)
        return dict(well_G=float(depth(f.u)), **{k: v for k, v in seen.items() if k != 'limited'})
    return look


def members(gauss, resistivity):
    """[[B_rmf in T, resistivity]] of every pair, the drive fastest to change last."""
    if not gauss or not resistivity:
        raise dataset.SweepError('name at least one drive and one resistivity')
    if not all(g > 0 for g in gauss):
        raise dataset.SweepError(f'a drive has to be above 0, got {list(gauss)}')
    if not all(r > 0 for r in resistivity):
        raise dataset.SweepError(f'a resistivity has to be above 0, got {list(resistivity)}')
    return [[g * column.GAUSS, r] for g in gauss for r in resistivity]


def plan(folder, gauss, resistivity, size, *, end=4.2e-6, frames=42, order=2, h=2.5e-3, cfl=1.5,
         rise_time=column_fit.RISE, rule=RULE):
    """The column of LA-8516-MS on a mesh of triangles of side `h`."""
    values = members(gauss, resistivity)
    c = column.configuration(gauss[0], values[0][1], end=end, frames=frames, order=order, cfl=cfl,
                             rise_time=rise_time)
    with tempfile.TemporaryDirectory() as work:
        column.write(work, c, h)
        step = require_held(problem.build(c, work), values)
        return dataset.make_plan(folder, c, f'{work}/{c.mesh}', NAMES, values, size, rule, NAME,
                                 says=dict(step=step))


def held(integrator):
    """The largest w for which the integrator does not amplify y' = i w y in steps of 1."""
    w = np.linspace(0.0, 12.0, 120001)
    grows = np.abs(integrate.get(integrator)(lambda y, t: 1j * w * y, np.ones_like(w, dtype=complex), 0.0, 1.0))
    past = np.nonzero((grows > 1 + 1e-12) & (w > 1e-3))[0]
    return float(w[past[0] - 1]) if len(past) else float(w[-1])


def require_held(p, values):
    """What a plan says of the step of its members, from the bound at the start;
    refused if the integrator does not hold a member's frequencies times it."""
    loop = p.loop
    cfl = timestep.default_cfl(p.disc.order) if loop.cfl is None else loop.cfl
    allowed = driver.allowed_step(p.disc, p.system, loop, cfl, backend.get('jax').asarray(p.u0), loop.times[0])
    dt = driver.planned(loop, loop.times[0], loop.times[1], loop.safety * allowed)[1]
    eps0 = 1 / (column.MU0 * p.configuration.equations[2].c0 ** 2)
    plasma = math.sqrt(column.DENSITY * column.E ** 2 / (eps0 * column.ME))
    most = held(loop.integrator)
    both = [math.hypot(plasma, column.E * b / column.ME) * dt for b, _ in values]
    past = [b / column.GAUSS for (b, _), v in zip(values, both) if not v <= most]
    if past:
        raise dataset.SweepError(
            f'the step, {dt:.4g} s, is not held at the drive(s) {sorted(set(past))} G: the plasma frequency '
            f'times the step is {plasma * dt:.3g}, and with the cyclotron frequency '
            f'{max(both):.3g}, where {loop.integrator} holds {most:.3g}')
    return dict(dt=dt, integrator=loop.integrator, holds=most, plasma_frequency_times_step=plasma * dt,
                with_the_cyclotron_frequency_times_step=both)


def run(folder, report=lambda *a: None):
    return dataset.run(folder, observer, NAME, report)


def table(rows):
    """One line for each row."""
    out = [f'{"member":>6} {"G":>6} {"ohm m":>10} {"status":>8} {"to":>4} {"well G":>8} {"steps":>7}  why']
    for r in sorted(rows, key=lambda r: r['member']):
        well = r['frames'].get('well_G', [float('nan')])[-1]
        why = (r['failed']['reason'][:60] if r['failed'] else ' '.join(r['broke']))
        out.append(f'{r["member"]:6d} {r["values"][NAMES[0]] / column.GAUSS:6.0f} {r["values"][NAMES[1]]:10.3g} '
                   f'{r["status"]:>8} {str(r["sound_to"]):>4} {well:8.2f} {r["steps"]:7d}  {why}')
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='what', required=True)
    p = sub.add_parser('plan')
    p.add_argument('folder')
    p.add_argument('--gauss', type=float, nargs='+', required=True)
    p.add_argument('--resistivity', type=float, nargs='+', required=True)
    p.add_argument('--batch', type=int, required=True, dest='size')
    for name, kind, default in (('end', float, 4.2e-6), ('frames', int, 42), ('order', int, 2),
                                ('h', float, 2.5e-3), ('cfl', float, 1.5), ('rise-time', float, column_fit.RISE)):
        p.add_argument('--' + name, type=kind, default=default)
    for what in ('run', 'show'):
        p = sub.add_parser(what)
        p.add_argument('folder')
        if what == 'run':
            p.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    try:
        if a.what == 'plan':
            made = plan(a.folder, a.gauss, a.resistivity, a.size, end=a.end, frames=a.frames, order=a.order,
                        h=a.h, cfl=a.cfl, rise_time=a.rise_time)
            print(json.dumps(dict(prototype=True, members=len(made['members']), batches=len(made['batches']),
                                  mesh_sha256=made['mesh_sha256'])))
            return 0
        if a.what == 'run':
            import jax
            with jax.default_device(backend.device(a.device)):
                rows = run(a.folder, lambda n, of, s: print(f'batch {n + 1} of {of} in {s:.0f} s', flush=True))
        else:
            rows = dataset.read(a.folder)
    except (dataset.SweepError, backend.DeviceError) as e:
        print(f'refused: {e}', file=sys.stderr)
        return 2
    print(table(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main())
