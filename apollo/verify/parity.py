"""One right-hand side of the core against the frozen C++ solver's.

    python3 -m apollo.verify.parity pulse --work /some/scratch [--orders 1 2 3]

A `Case` is a deck, the same physics written as a `System`, and a way to draw
random admissible states. `differences` puts one state through both operators.
Nothing here decides a tolerance; the tests do.

Triangles and nodes are paired by position, and the pairing is checked against
the solver's own coordinates before anything is compared.
"""

import argparse
import functools
import os
import re
import tempfile
from typing import Callable, NamedTuple

import numpy as np

from apollo.core import backend, dg, mesh
from apollo.core.parts import System
from apollo.core.physics import advection, euler, phmaxwell
from apollo.verify.oracle import REPO, Oracle, replace_once

EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')


class Case(NamedTuple):
    pin: str
    edit: Callable           # order -> (deck text -> deck text), or None
    system: Callable         # Oracle -> System
    random_state: Callable   # (rng, deck's initial state) -> state


def _pulse_system(o):
    return System(equations=(phmaxwell.PHMaxwell(*(float(o.value(k))
                                                   for k in ('c0', 'chi', 'gamma'))),),
                  boundaries={1: phmaxwell.ConductingWall()})


def _vortex_system(o):
    return System(equations=(euler.Euler(_first(o, 'gas_gamma')),),
                  boundaries={1: euler.IsentropicVortex(
                      *(_first(o, k) for k in ('u0', 'v0', 'x0', 'y0', 'gas_gamma')),
                      beta=_first(o, 'beta'))})


def _first(o, key):
    """A number the deck may state in several blocks, all of which must agree."""
    values = {float(v) for v in re.findall(rf'(?m)^\s*{key}\s*=\s*(\S+)\s*$', o.text)}
    if len(values) != 1:
        raise RuntimeError(f'{key} has the values {sorted(values)} in the deck')
    return values.pop()


def scaled(rng, u0):
    """Each component of the base state times 1 + 0.1 xi, xi uniform on
    [-1, 1]: positive density and pressure, with a jump at every edge."""
    return u0 * (1 + 0.1 * rng.uniform(-1, 1, u0.shape))


def _fluid_state(rng, u0):
    """`scaled`, plus a z momentum: the vortex has none, so scaling leaves it 0."""
    u = scaled(rng, u0)
    u[..., 3] = 0.1 * rng.uniform(-1, 1, u.shape[:-1]) * u[..., 0]
    return u


def _advection_system(o):
    # the solver applies the first condition to every tag (notes/T102.md)
    return System(equations=(advection.Advection(_first(o, 'ux'), _first(o, 'uy')),),
                  boundaries={t: advection.FixedValue(_first(o, 'value')) for t in (1, 2, 3, 4)})


def _more_frames(pattern, per_order):
    """Write output earlier at higher order, where the solver takes minutes to
    reach the deck's own first frame. The trajectory is the deck's; only the
    time at which it is looked at changes."""
    def edit(order):
        n = per_order[order]
        return lambda text: replace_once(text, pattern, f'   Output_files = {n}')
    return edit


CASES = {
    'pulse': Case(os.path.join(EXAMPLES, 'maxwell', 'circularPulse', 'circularPulse.pin'),
                  _more_frames(r'^ *Output_files = 5\b.*$', {1: 5, 2: 25, 3: 100}),
                  _pulse_system, lambda rng, u0: rng.standard_normal(u0.shape)),
    'vortex': Case(os.path.join(EXAMPLES, 'euler', 'isentropicVortex', 'isentropicVortex.pin'),
                   _more_frames(r'^ *Output_files = 1\b.*$', {1: 4, 2: 10, 3: 25}),
                   _vortex_system, _fluid_state),
    # the same deck between impermeable walls
    'vortex-in-a-box': Case(
        os.path.join(EXAMPLES, 'euler', 'isentropicVortex', 'isentropicVortex.pin'),
        lambda order: lambda text: replace_once(
            text, r'Kind = isentropicVortexBC', 'Kind = eulerWallBC'),
        lambda o: System(equations=(euler.Euler(_first(o, 'gas_gamma')),),
                         boundaries={1: euler.SlipWall()}), scaled),
    'advection': Case(os.path.join(EXAMPLES, 'advection', 'advection.pin'),
                      None, _advection_system, lambda rng, u0: rng.standard_normal(u0.shape)),
}


@functools.cache
def _compiled():
    import jax
    return jax.jit(dg.Cubature.rhs)


class Parity:
    """A case at one order, ready to be compared at any state and time."""

    def __init__(self, name, order, workdir):
        self.case = CASES[name]
        edit = self.case.edit(order) if self.case.edit else None
        self.oracle = Oracle(self.case.pin, workdir, order=order, edit=edit)
        self.system = self.case.system(self.oracle)
        self.mesh = mesh.load(self.oracle.mesh_path)
        self.order, self.k = order, len(self.mesh.area)
        self.disc = {b: dg.cubature(self.mesh, order, self.system.boundaries, b)
                     for b in ('numpy', 'jax')}
        lay = self.oracle.layout(tuple(
            s.start for e, s in self.system.slices() if isinstance(e, euler.Euler)))
        self.cells = len(lay.triangles)
        d = self.disc['numpy']
        size = max(np.ptp(d.x), np.ptp(d.y))
        if lay.triangles.sum() != self.k or max(
                np.abs(lay.x[:self.k] - d.x).max(), np.abs(lay.y[:self.k] - d.y).max()) > 1e-13 * size:
            raise RuntimeError('the solver orders its triangles or nodes differently')

    def reference(self, state=None, **where):
        """(state, residual, meta) of the solver on the triangles."""
        if state is not None:
            backend.require_float64(state, 'state')
            full = np.ones((self.cells,) + state.shape[1:])     # line cells: never read
            full[:self.k] = state
            state = full
        u, f, meta = self.oracle.evaluate(state=state, **where)
        return u[:self.k], f[:self.k], meta

    def rhs(self, name, u, t, disc=None, system=None):
        disc, system = disc or self.disc[name], system or self.system
        if name == 'numpy':
            return disc.rhs(u, t, system)
        return np.asarray(_compiled()(disc, backend.get('jax').asarray(u), t, system))

    def random_state(self, seed, u0):
        return self.case.random_state(np.random.default_rng(seed), u0)


def differences(ours, theirs):
    """Per component, the largest difference: over the largest residual of any
    component, and over the largest residual of the component itself (NaN where
    that is zero)."""
    d = np.abs(ours - theirs).max(axis=(0, 1))
    own = np.abs(theirs).max(axis=(0, 1))
    return d / own.max(), np.where(own > 0, d / np.where(own > 0, own, 1), np.nan)


def worst(ours, theirs, scale=0):
    """The largest of `differences`; NaN in our residual counts as infinite."""
    if not np.isfinite(ours).all():
        return np.inf
    return np.nanmax(differences(ours, theirs)[scale])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('case', choices=sorted(CASES))
    ap.add_argument('--work')
    ap.add_argument('--orders', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--frames', type=int, nargs='+', default=[0, 1])
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=a.work) as work:
        for p in a.orders:
            c = Parity(a.case, p, os.path.join(work, str(p)))
            states = [(f'frame {n}', c.reference(at=n)) for n in a.frames]
            u0 = states[0][1][0]
            states += [(f'random {s}', c.reference(state=c.random_state(s, u0))) for s in range(3)]
            for label, (u, f, meta) in states:
                for name in ('numpy', 'jax'):
                    over_all, own = differences(c.rhs(name, u, meta['time']), f)
                    print(f'P{p} {label:10s} {name:6s} max|f| {np.abs(f).max():.2e}  '
                          f'worst {over_all.max():.1e}  per component '
                          + ' '.join('  -    ' if np.isnan(v) else f'{v:.1e}' for v in own),
                          flush=True)


if __name__ == '__main__':
    main()
