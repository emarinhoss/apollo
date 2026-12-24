"""Gate G1 review: operator parity on a state the formation deck REACHES.

    python3 specs/001-accelerated-differentiable-core/gates/G1/developed.py WORK OUT.json
    python3 .../developed.py WORK OUT.json --state WORK/frame1_p1.npy --time 1.048218029350105e-07

The delivered tests compare the formation deck at its initial condition and 98
steps in (about 20 and 12 at P2 and P3), where the plasma is still uniform and
nearly every residual is the round-off of terms that cancel. This runs the
frozen solver to the deck's own first output frame, 2934 steps in, where the
antenna has been on for 3.5 rise times, and asks two questions there:

- by how much do the two codes differ, over each component's own largest
  residual (the specification's measure) and over the size of the terms that
  add up to it (`parity.term_size`, the measure T107 was amended to);
- does a planted defect show? Ten are planted, one at a time;
- how much of what is left between the two codes is the solver's own edge
  weights (known-issues 28)? The core is given those weights and compared again.

At P2 and P3 the same P1 state is injected, represented exactly on the higher
order nodes: a developed state both codes evaluate, though not one on the P2 or
P3 trajectory.

The solver run takes 28 minutes on one core. With --state and --time a frame
saved by an earlier run (WORK/frame1_p1.npy) is used again and the run is left
out. Needs the built solver (src/build-opt/apollo, or APOLLO_BIN).
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.abspath(os.path.join(HERE, *['..'] * 4)), HERE]

from apollo.core import element                   # noqa: E402
from apollo.core.parts import part           # noqa: E402
from apollo.core.physics import twofluid    # noqa: E402
from apollo.verify import parity             # noqa: E402
import checks                                # noqa: E402  (beside this file)

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('work')
ap.add_argument('out')
ap.add_argument('--state', help='a P1 frame saved by an earlier run, used instead of running the solver')
ap.add_argument('--time', type=float, help='the time of that frame, in seconds')
args = ap.parse_args()
if (args.state is None) != (args.time is None):
    ap.error('--state and --time go together')
work, out = args.work, args.out
res = {}
NAMES = ['rho_e', 'mx_e', 'my_e', 'mz_e', 'E_e', 'rho_i', 'mx_i', 'my_i', 'mz_i', 'E_i',
         'Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz', 'phi', 'psi']


def save():
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=1)


def compare(c, label, u, f, t):
    size = parity.term_size(c.disc['numpy'], u, t, c.system)
    row = dict(time=t, components=NAMES,
               largest_residual=[float(v) for v in np.abs(f).max(axis=(0, 1))],
               largest_state=[float(v) for v in np.abs(u).max(axis=(0, 1))],
               term_size=[float(v) for v in size])
    for name in ('numpy', 'jax'):
        ours = c.rhs(name, u, t)
        over_all, own = parity.differences(ours, f)
        d = np.abs(ours - f).max(axis=(0, 1))
        row[name] = dict(over_largest=float(over_all.max()),
                         own=[None if np.isnan(v) else float(v) for v in own],
                         over_terms_each=[float(a / b) if b > 0 else None for a, b in zip(d, size)],
                         over_terms=float(parity.over_terms(ours, f, size)))
        print(f'{label} {name}: worst over own residual {np.nanmax(own):.2e}, over the largest '
              f'{over_all.max():.2e}, over the terms {row[name]["over_terms"]:.2e}', flush=True)
    n = 2 * (c.order + 1)
    ratio = checks.gauleg(n)[1] / np.polynomial.legendre.leggauss(n)[1]
    theirs = dataclasses.replace(c.disc['numpy'], edge_w=c.disc['numpy'].edge_w
                                 * np.tile(ratio, 3)[None, :, None])
    row['numpy_with_the_solvers_edge_weights'] = dict(over_terms=float(parity.over_terms(
        c.rhs('numpy', u, t, disc=theirs), f, size)))
    print(f'{label}: with the solver\'s own edge weights (known-issues 28) '
          f'{row["numpy_with_the_solvers_edge_weights"]["over_terms"]:.2e} of the terms', flush=True)
    res[label] = row
    save()
    return row


@part(static=('fluid', 'field'))
class OneSignWrong(twofluid.LorentzForce):
    """The Lorentz force with the sign of one term of m x B reversed."""
    def source(self, q, x, y, t, xp):
        rho, mx, my, mz = (q[..., self.fluid + i] for i in range(4))
        ex, ey, ez, bx, by, bz = (q[..., self.field + i] for i in range(6))
        r, s = self.charge / self.mass, self.fluid
        return twofluid._place(q, {s + 1: r * (rho * ex + my * bz + mz * by),
                                   s + 2: r * (rho * ey + mz * bx - mx * bz),
                                   s + 3: r * (rho * ez + mx * by - my * bx),
                                   s + 4: r * (mx * ex + my * ey + mz * ez)}, xp)


@part(static=('fluids', 'field'))
class WallKeepsEz(twofluid.ConductingWall):
    """The conducting wall without the reversal of the tangential field Ez."""
    def ghost(self, q, nx, ny, x, y, t, xp):
        g = twofluid.ConductingWall.ghost(self, q, nx, ny, x, y, t, xp)
        at = self.field + 2
        return xp.concatenate([g[..., :at], -g[..., at:at + 1], g[..., at + 1:]], axis=-1)


def defects(system):
    """Planted defects, each a system that differs from the deck's in one place."""
    src = list(system.sources)
    kinds = [type(s).__name__ for s in src]

    def swap(i, new):
        s = list(src)
        s[i] = new
        return dataclasses.replace(system, sources=tuple(s))

    def first(kind, fluid=None):
        return next(i for i, s in enumerate(src) if type(s).__name__ == kind
                    and (fluid is None or s.fluid == fluid))
    le, li = first('LorentzForce', 0), first('LorentzForce', 5)
    ce = first('Current', 0)
    qe = first('Charge', 0)
    rs, an = kinds.index('Resistivity'), kinds.index('RMFAntenna')
    eq = system.equations
    yield 'one sign in the electron Lorentz force', swap(
        le, OneSignWrong(**dataclasses.asdict(src[le])))
    yield 'one sign in the ion Lorentz force', swap(
        li, OneSignWrong(**dataclasses.asdict(src[li])))
    yield 'electron current 0.1 % high', swap(
        ce, dataclasses.replace(src[ce], charge=src[ce].charge * 1.001))
    yield 'electron charge source 0.1 % high', swap(
        qe, dataclasses.replace(src[qe], charge=src[qe].charge * 1.001))
    yield 'resistivity 0.1 % high', swap(
        rs, dataclasses.replace(src[rs], resistivity=src[rs].resistivity * 1.001))
    yield 'antenna a quarter period ahead', swap(
        an, dataclasses.replace(src[an], phase=src[an].phase + np.pi / 2))
    yield 'antenna amplitude 0.1 % high', swap(
        an, dataclasses.replace(src[an], B_rmf=src[an].B_rmf * 1.001))
    yield 'electron adiabatic index 5/3 -> 1.667', dataclasses.replace(
        system, equations=(dataclasses.replace(eq[0], gas_gamma=1.667),) + eq[1:])
    yield 'divergence-cleaning speed chi 0.1 % high', dataclasses.replace(
        system, equations=eq[:2] + (dataclasses.replace(eq[2], chi=eq[2].chi * 1.001),))
    yield 'wall leaves Ez unreflected', dataclasses.replace(
        system, boundaries={1: WallKeepsEz()})


def floors(c, u):
    """How far the state is from the density and pressure floors of the deck,
    which the frozen solver applies without saying so (known-issues 26)."""
    rows = {}
    for block, (eq, s) in zip(c.oracle.configuration.equations, c.system.slices()):
        if not getattr(block, 'minDensity', None) or not getattr(block, 'minPressure', None):
            continue
        q = u[..., s]
        p = eq.pressure(q)
        rows[block.name] = dict(least_density_over_floor=float(q[..., 0].min() / block.minDensity),
                                least_pressure_over_floor=float(p.min() / block.minPressure))
        print(f'{block.name}: the least density is {rows[block.name]["least_density_over_floor"]:.1f} '
              f'floors, the least pressure {rows[block.name]["least_pressure_over_floor"]:.1f} floors',
              flush=True)
    res['floors'] = rows
    save()


def detect(c, label, u, f, t, agree):
    size = parity.term_size(c.disc['numpy'], u, t, c.system)
    rows = {}
    for name, system in defects(c.system):
        ours = c.rhs('numpy', u, t, system=system)
        own = parity.differences(ours, f)[1]
        rows[name] = dict(own=float(np.nanmax(own)), over_terms=float(parity.over_terms(ours, f, size)))
        print(f'{label}: {name}: {rows[name]["own"]:.2e} of its own residual, '
              f'{rows[name]["over_terms"]:.2e} of the terms', flush=True)
    res[label + ' / planted defects'] = dict(agreement=agree, defects=rows)
    save()


parity.CASES['formation-own-frames'] = parity._formation(frames={1: 240, 2: 240, 3: 240})
c1 = parity.Parity('formation-own-frames', 1, os.path.join(work, 'p1'))
if args.state:
    u1, f1, meta = c1.reference(state=np.load(args.state), time=args.time)
    res['run'] = dict(reused=os.path.basename(args.state), time=meta['time'], petsc=meta['petsc'],
                      triangles=int(c1.k))
    print(f'the saved frame {args.state} at t = {meta["time"]:.6e} s', flush=True)
else:
    began = time.time()
    u1, f1, meta = c1.reference(at=1)
    took = time.time() - began
    res['run'] = dict(seconds=took, time=meta['time'], dt=meta['dt'], petsc=meta['petsc'],
                      steps=round(meta['time'] / meta['dt']), triangles=int(c1.k))
    print(f'the solver reached its first frame, t = {meta["time"]:.6e} s, in {took:.0f} s; '
          f'dt = {meta["dt"]:.6e}', flush=True)
    np.save(os.path.join(work, 'frame1_p1.npy'), u1)
floors(c1, u1)
row = compare(c1, 'P1, the deck at its first frame', u1, f1, meta['time'])
detect(c1, 'P1, the deck at its first frame', u1, f1, meta['time'], row['numpy'])

e1 = element.reference(1)
for p in (2, 3):
    e = element.reference(p)
    lift = element.vandermonde(1, e.r, e.s) @ np.linalg.inv(element.vandermonde(1, e1.r, e1.s))
    up = np.ascontiguousarray(np.einsum('nj,kjc->knc', lift, u1))
    c = parity.Parity('formation', p, os.path.join(work, f'p{p}'))
    u, f, m = c.reference(state=up, time=meta['time'])
    assert np.array_equal(u, up)
    label = f'P{p}, the same state on its nodes'
    row = compare(c, label, u, f, meta['time'])
    detect(c, label, u, f, meta['time'], row['numpy'])
print('done', flush=True)
