#!/usr/bin/env python3
"""Does the probe's operator equal the frozen C++ solver's, to round-off?

    PETSC_DIR=/usr/lib/petsc python3 parity.py --work /some/scratch --out parity.json

Three questions, in increasing strength:

  1. ONE RIGHT-HAND SIDE. The same state goes through the unmodified C++
     binary (via ../oracle) and through dg_maxwell.rhs on NumPy and on JAX.
     Asked at the deck's initial condition, at states the solver itself reaches
     after 1, 2 and 3 output frames, and at random states - which exercise
     every jump and every boundary edge, where a smooth solution exercises
     almost none.
  2. WOULD THE TEST NOTICE? The comparison is repeated with the operator
     deliberately broken in four small ways. A parity test that still passes
     with a 0.1 % error in the flux dissipation is decoration.
  3. A WHOLE RUN (--whole-run). The solver's own final frame against the
     probe integrating with the same scheme and the same step sequence.

The differences are reported relative to max|RHS| over the whole mesh, per
case. Nothing here decides what tolerance is acceptable; it measures what the
difference IS, so that the tolerance in the specification can be set from a
number instead of a guess.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'oracle'))

import dg_maxwell as dg          # noqa: E402
import mesh as meshlib           # noqa: E402
import oracle                    # noqa: E402

REPO = oracle.REPO
DECK = os.path.join(REPO, 'examples', 'unstructuredDG', 'maxwell', 'circularPulse',
                    'circularPulse.pin')


def match(lay, m):
    """Index array omap [K,3] with u_probe = u_oracle.reshape(-1, neq)[omap].

    Cells and nodes are matched by COORDINATES, the only thing the two codes
    are guaranteed to share. Refuses unless every oracle triangle is matched to
    exactly one probe triangle and every node to within 1e-12 of the extent.
    """
    tri = lay['triangles']
    ox, oy = lay['x'][tri], lay['y'][tri]
    extent = max(m['vx'].max() - m['vx'].min(), m['vy'].max() - m['vy'].min())
    scale = 1e9 / extent

    def keys(x, y, shift):
        return (np.rint(x * scale + shift).astype(np.int64) * (1 << 31)
                + np.rint(y * scale + shift).astype(np.int64))

    vid = np.full(ox.shape, -1, dtype=np.int64)
    for shift in (0.0, 0.25):                 # second pass for nodes on a rounding edge
        vk = keys(m['vx'], m['vy'], shift)
        order = np.argsort(vk)
        todo = vid < 0
        pos = np.minimum(np.searchsorted(vk[order], keys(ox[todo], oy[todo], shift)),
                         len(vk) - 1)
        found = vk[order][pos] == keys(ox[todo], oy[todo], shift)
        vid[todo] = np.where(found, order[pos], -1)
    if (vid < 0).any():
        raise RuntimeError(f'{(vid < 0).sum()} oracle nodes are not mesh vertices')
    err = max(np.abs(m['vx'][vid] - ox).max(), np.abs(m['vy'][vid] - oy).max())
    if err > 1e-12 * extent:
        raise RuntimeError(f'matched nodes differ by {err:.3e}')

    nv = len(m['vx'])

    def tkey(t):
        s = np.sort(t, axis=1)
        return (s[:, 0] * nv + s[:, 1]) * nv + s[:, 2]

    mk, ok = tkey(m['tri']), tkey(vid)
    order = np.argsort(mk)
    pos = np.searchsorted(mk[order], ok)
    if (pos >= len(mk)).any() or (mk[order][np.minimum(pos, len(mk) - 1)] != ok).any():
        raise RuntimeError('an oracle triangle is not in the mesh file')
    cell = order[pos]                                   # oracle triangle -> probe triangle
    if len(np.unique(cell)) != len(m['tri']) or len(cell) != len(m['tri']):
        raise RuntimeError('oracle and mesh triangles are not in one-to-one correspondence')
    omap = np.empty((len(m['tri']), 3), dtype=np.int64)
    ocell = np.where(tri)[0]
    for j in range(3):
        # which oracle local node sits at probe local node j
        local = np.argmax(vid == m['tri'][cell][:, j:j + 1], axis=1)
        omap[cell, j] = 3 * ocell + local
    return omap


def read_petsc_vec(path):
    with open(path, 'rb') as fh:
        classid, n = struct.unpack('>ii', fh.read(8))
        if classid != 1211214:
            raise RuntimeError(f'{path}: not a PETSc binary Vec')
        return np.frombuffer(fh.read(8 * n), dtype='>f8').astype(np.float64)


def diff(a, b):
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale else float(np.abs(a - b).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--whole-run', action='store_true',
                    help='also run the deck to its end and compare the final frame')
    ap.add_argument('--no-jax', action='store_true')
    a = ap.parse_args()

    shim = oracle.build_shim(a.work)
    inp = oracle.preprocess(DECK, a.work)
    text = open(inp).read()
    par = dict(c0=float(oracle.deck_value(text, 'c0')),
               chi=float(oracle.deck_value(text, 'chi')),
               gamma=float(oracle.deck_value(text, 'gamma')))
    lay = oracle.layout(inp, a.work, shim)
    msh = meshlib.read_gmsh22(os.path.join(a.work, oracle.deck_value(text, 'Gridname')))
    m = meshlib.p1_dg(msh)
    omap = match(lay, msh)
    k = len(msh['tri'])
    ncell = lay['x'].shape[0]

    backends = {'numpy': lambda u, mm=m, pp=par: dg.rhs(u, mm, pp, np)}
    if not a.no_jax:
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        mj = {key: jnp.asarray(val) for key, val in m.items()}
        fj = jax.jit(lambda u: dg.rhs(u, mj, par, jnp))
        backends['jax-' + jax.default_backend()] = lambda u: np.asarray(fj(jnp.asarray(u)))

    def to_probe(v):
        return v.reshape(-1, dg.NEQ)[omap]

    def to_oracle(u):
        full = np.zeros((ncell * 3, dg.NEQ))
        full[omap.reshape(-1)] = u.reshape(-1, dg.NEQ)
        return full

    # --- the states to compare at
    cases = []
    u0, f0, meta0 = oracle.evaluate(inp, a.work, shim, tag='ic')
    cases.append(('initial condition', to_probe(u0), to_probe(f0)))
    for frame in (1, 2, 3):
        u, f, _ = oracle.evaluate(inp, a.work, shim, at=frame, tag=f'frame{frame}')
        cases.append((f'after {frame} output frame(s)', to_probe(u), to_probe(f)))
    rng = np.random.default_rng(20261223)
    for i in range(3):
        u = rng.standard_normal((k, 3, dg.NEQ))
        us, f, _ = oracle.evaluate(inp, a.work, shim, state=to_oracle(u), tag=f'random{i}')
        if not np.array_equal(to_probe(us), u):
            raise RuntimeError('the oracle did not evaluate the state it was given')
        cases.append((f'random state {i}', u, to_probe(f)))

    # the initial condition itself, computed here, against the solver's
    ic = dg.initial_pulse(m, 0.35, 0.25, 0.1, np)
    ic_diff = diff(ic, cases[0][1])

    results = []
    print(f'{k} triangles, parameters {par}')
    print(f'initial condition, probe vs oracle: {ic_diff:.2e}\n')
    print(f'{"state":30s}' + ''.join(f'{b:>14s}' for b in backends))
    for name, u, f in cases:
        row = dict(state=name, max_rhs=float(np.abs(f).max()))
        for b, fn in backends.items():
            row[b] = diff(fn(u), f)
        results.append(row)
        print(f'{name:30s}' + ''.join(f'{row[b]:14.2e}' for b in backends))

    # --- would the test notice? Break the operator four ways.
    mutations = []
    name, u, f = cases[-1]                     # a random state: every term is exercised

    def run_mutant(label, patch):
        saved = dict(wall_ghost=dg.wall_ghost, max_speed=dg.max_speed,
                     normal_flux=dg.normal_flux)
        mm = dict(m)
        try:
            patch(mm)
            d = diff(dg.rhs(u, mm, par, np), f)
        finally:
            dg.wall_ghost, dg.max_speed, dg.normal_flux = (
                saved['wall_ghost'], saved['max_speed'], saved['normal_flux'])
        mutations.append(dict(mutation=label, difference=d))
        print(f'  {label:58s} {d:10.2e}')

    print(f'\nmutations, on "{name}" (unbroken: {results[-1]["numpy"]:.2e})')

    def m_lambda(mm):
        orig = dg.max_speed
        dg.max_speed = lambda p, xp: 0.999 * orig(p, xp)
    run_mutant('flux dissipation 0.1 % too small', m_lambda)

    def m_wall(mm):
        orig = dg.wall_ghost

        def ghost(q, nx, ny, xp):
            g = orig(q, nx, ny, xp)
            return xp.concatenate([g[..., :6], -g[..., 6:7], g[..., 7:]], axis=-1)
        dg.wall_ghost = ghost
    run_mutant('wall leaves phi unreflected (boundary edges only)', m_wall)

    def m_flux(mm):
        orig = dg.normal_flux

        def flux(q, nx, ny, p, xp):
            f_ = orig(q, nx, ny, p, xp)
            bz = q[..., 1] * nx + q[..., 0] * ny          # sign of the Ex term flipped
            return xp.concatenate([f_[..., :5], bz[..., None], f_[..., 6:]], axis=-1)
        dg.normal_flux = flux
    run_mutant('one sign wrong in the Bz flux', m_flux)

    def m_nbr(mm):
        mm['nbr_a'], mm['nbr_b'] = mm['nbr_b'], mm['nbr_a']
    run_mutant('neighbour edge traversed the wrong way round', m_nbr)

    out = dict(
        provenance=dict(
            date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            repo_commit=subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'],
                                       capture_output=True, text=True).stdout.strip(),
            deck=os.path.relpath(DECK, REPO), petsc=meta0['petsc'],
            numpy=np.__version__, command=' '.join(sys.argv)),
        triangles=k, parameters=par, initial_condition_difference=ic_diff,
        rhs=results, mutations=mutations)

    if a.whole_run:
        # the solver's own run to the end of the deck, one rank, one thread
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        t0 = time.perf_counter()
        r = subprocess.run([oracle.binary(), '-i', os.path.basename(inp)], cwd=a.work,
                           env=env, capture_output=True, text=True)
        t_cpp = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError('the full oracle run failed')
        # The monitor prints one line per step and one more at the end of each
        # output interval, so the step count is the line count minus the frames.
        nout_deck = int(oracle.deck_value(text, 'Output_files'))
        steps_cpp = (r.stdout + r.stderr).count('Simulation dt') - nout_deck
        ck = os.path.join(a.work, os.path.splitext(os.path.basename(inp))[0] + '.checkpoint')
        final = to_probe(read_petsc_vec(ck).reshape(-1, 3, dg.NEQ))

        tstart, tend = json.loads(oracle.deck_value(text, 'Time'))
        nout = int(oracle.deck_value(text, 'Output_files'))
        dt0 = float(meta0['dt'])

        def integrate(step, dt_full):
            u = cases[0][1].copy()
            f = backends['numpy']
            n = 0
            for i in range(nout):
                t, t1 = tstart + i * (tend - tstart) / nout, tstart + (i + 1) * (tend - tstart) / nout
                while t1 - t > 1e-14 * max(1.0, abs(t1)):
                    dt = min(dt_full, t1 - t)
                    u = step(f, u, dt)
                    t += dt
                    n += 1
            return u, n

        t0 = time.perf_counter()
        same, n_same = integrate(dg.step_rks2, dt0)
        t_np = time.perf_counter() - t0
        d_same = diff(same, final)
        # SSPRK(10,4) at twice the step: the same number of RHS evaluations
        other, n_other = integrate(dg.step_ssprk104, 2 * dt0)
        d_other = diff(other, final)
        print(f'\nwhole run to t = {tend}: C++ {steps_cpp} steps in {t_cpp:.1f} s; '
              f'probe (NumPy, same scheme) {n_same} steps in {t_np:.1f} s')
        print(f'  final frame, same integrator and steps:      {d_same:.2e}')
        print(f'  final frame, SSPRK(10,4) at 2 dt ({n_other} steps): {d_other:.2e}  '
              '(a different discretization in time: differs by its truncation error)')
        out['whole_run'] = dict(t_end=tend, cpp_steps=steps_cpp, cpp_wall_s=round(t_cpp, 2),
                                probe_steps=n_same, probe_numpy_wall_s=round(t_np, 2),
                                final_difference_same_scheme=d_same,
                                ssprk104_steps=n_other, final_difference_ssprk104=d_other)

    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
