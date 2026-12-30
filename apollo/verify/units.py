"""One right-hand side in SI against the same configuration with reference values.

    python3 -m apollo.verify.units [--only TEXT] [--jobs 4]

For the column of apollo/verify/column.py and for every shipped two-fluid deck that the
core accepts: `problem.build` without `references` and with them, one random state in both,
the right-hand sides and the fastest waves compared in the units of the second. A deck
does not say its reference values. Here n0 is the largest electron density of its initial
state, B0 the field its antenna is asked for, L the radius of its mesh, and the constants
are the real ones, so that Z and A of its ions show how far the deck's own are from them.
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import tempfile
from typing import NamedTuple

import numpy as np

from apollo.config import deck, problem, schema, units
from apollo.verify import column, decks, parity

COLUMN = 'the column of apollo/verify/column.py, 30 G, P2'
VACUUM_DENSITY = 1e20       # 1/m3, for a deck that states no mass: that of the column the antenna is for


class Compared(NamedTuple):
    start: float            # largest difference of the initial state over its largest value, of any component
    off: float              # largest difference of the right-hand side over its largest value, of any component
    nonzero: int            # components whose right-hand side is not zero everywhere
    wave: float             # relative difference of the fastest wave


def with_references(c, folder):
    """Configuration `c` of a deck whose mesh lies in `folder`, with the values said above."""
    masses = {s.InpRange[0]: s.mass for s in c.sources if s.kind == 'lorentzForces'}
    p = problem.build(c, folder, 'numpy')
    n0 = float(p.u0[..., 0].max()) / masses[0] if masses else VACUUM_DENSITY
    B0 = next(s.B_rmf for s in c.sources if s.kind == 'maxwellRMFAntenna')
    L = float(np.hypot(p.mesh.x, p.mesh.y).max())
    return c.model_copy(update=dict(references=schema.References(n0=n0, B0=B0, L=L)))


def random_state(c, u0, seed=1):
    """`parity.two_fluid_state`, whose fields are of the size of the bias field, or, in a
    deck that has none, of the size of its antenna's: with 0 there would be nothing to compare."""
    base = np.array(u0)
    if not base[..., 15].any():
        base[..., 15] = next(s.B_rmf for s in c.sources if s.kind == 'maxwellRMFAntenna')
    return parity.two_fluid_state(np.random.default_rng(seed), base)


def compare(c, folder, seed=1, t_fraction=0.37):
    """Configuration `c`, which has `references`, against itself without them."""
    si = problem.build(c.model_copy(update=dict(references=None)), folder, 'numpy')
    p = problem.build(c, folder, 'numpy')
    r, t = p.units, c.start + t_fraction * (c.end - c.start)
    u = random_state(c, si.u0, seed)
    want = np.asarray(si.disc.rhs(u, t, si.system)) * r.tau / r.state
    off, nonzero = _over_largest(np.asarray(p.disc.rhs(u / r.state, t / r.tau, p.system)), want)
    waves = (float(si.disc.fastest_wave(u, t, si.system)) / r.v0,
             float(p.disc.fastest_wave(u / r.state, t / r.tau, p.system)))
    return Compared(_over_largest(p.u0 * r.state, si.u0)[0], off, nonzero, abs(waves[1] / waves[0] - 1))


def _over_largest(a, b):
    """(largest difference over the largest value of b, component by component, the largest
    of those; how many components of b are not zero everywhere)."""
    size = np.abs(b).max(axis=(0, 1))
    return float((np.abs(a - b).max(axis=(0, 1)) / np.where(size > 0, size, 1)).max()), int((size > 0).sum())


def the_column(work):
    """The column driven at 30 G in the note's units, its mesh written into `work`."""
    c = column.configuration(30.0, end=15e-6, frames=60, order=2, cfl=1.5)
    column.write(work, c, 2.5e-3)
    return c.model_copy(update=dict(references=schema.References(
        n0=column.DENSITY, B0=30.0 * column.GAUSS, L=column.RADIUS)))


def case(source):
    """(name, `Compared`, the line of the table) of COLUMN or a deck; None for a deck that the
    core refuses or that is not of two fluids and a field."""
    if source == COLUMN:
        with tempfile.TemporaryDirectory() as work:
            c = the_column(work)
            return _said(COLUMN, c, compare(c, work))
    c, folder = deck.convert(source).configuration, os.path.dirname(source)
    try:
        problem.check(c)
    except problem.Unsupported:
        return None
    if tuple(e.kind for e in c.equations) != units.TWO_FLUIDS:
        return None
    c = with_references(c, folder)
    return _said(_name(source).replace('multifluid/rmf_frc/', ''), c, compare(c, folder))


def _name(source):
    return source if source == COLUMN else os.path.relpath(source, parity.EXAMPLES)


def cases(only='', jobs=4):
    """`case` of the column and of every shipped deck, in that order, without the Nones."""
    # not forked: a test that ran before may have started JAX's threads
    with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context('spawn')) as pool:
        yield from filter(None, pool.map(case, [s for s in (COLUMN, *decks.shipped()) if only in _name(s)]))


def _said(name, c, r):
    n = units.numbers(c)
    ion = c.equations[1].name
    ions = f'{n["Z"][ion]:6.4f}  {n["A"][ion]:.5g}' if ion in n['A'] else 'no mass or charge stated'
    return name, r, f'{name:58s} {r.off:12.1e} {r.nonzero:4d} {r.wave:9.1e}  {n["L/delta_p"]:9.4f}  {n["V_A/c0"]:.2e}  {ions}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--only', default='', help='cases whose name contains this')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    print('one right-hand side on a random state: largest difference from the SI one over the largest value')
    print(f'{"":58s} {"with":>12s} {"of":>4s} {"fastest":>9s}')
    print(f'{"":58s} {"references":>12s} {"18":>4s} {"wave":>9s}  L/delta_p  V_A/c0    Z_i     A_i')
    done = []
    for _, compared, line in cases(a.only, a.jobs):
        done.append(compared)
        print(line, flush=True)
    if not done:
        ap.error(f'no case has {a.only!r} in its name')
    print(f'{len(done)} cases; the worst: {max(r.off for r in done):.1e}, fastest wave {max(r.wave for r in done):.1e}, '
          f'initial state {max(r.start for r in done):.1e}; '
          f'the fewest components compared: {min(r.nonzero for r in done)}')


if __name__ == '__main__':
    main()
