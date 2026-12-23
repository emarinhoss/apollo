#!/usr/bin/env python3
"""Ask the frozen C++ solver for one right-hand-side evaluation.

The solver under src/ is the reference and is never edited. This module drives
the UNMODIFIED binary through `oracle_shim.c` (an LD_PRELOAD interposer on
PETSc's TSSolve) and returns what it computed, in the solver's own ordering:

    layout(inp, work)   -> where every degree of freedom is: x, y per node,
                           which cells are real triangles, how the vector is
                           laid out. Found by experiment, not by reading the
                           C++: the deck is run with initial conditions "x",
                           "y" and "component index", and the state vector
                           that comes back IS the answer.
    evaluate(inp, work) -> the state and RHS(state) at the initial condition,
                           after k output frames, or at a state supplied by the
                           caller, optionally at a chosen time.

Facts established with it (Maxwell pulse deck, PETSc 3.19.6), recorded here
because each would otherwise be rediscovered the slow way:

  * the vector is [cell][node][component], node-major;
  * Gmsh boundary LINE elements are cells too. 160 of the 4464 cells of the
    pulse mesh are lines; they come after the triangles, their coordinates read
    as (0, 0), their state is the initial condition evaluated there and their
    RHS is zero. `triangles` masks them out;
  * two runs give bit-identical state and RHS.

One rank and one thread, always: the solver's answer depends on the rank count
(docs/known-issues.md section 15).
"""

import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))


def binary():
    path = os.environ.get('APOLLO_BIN') or os.path.join(REPO, 'src', 'build-opt', 'apollo')
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise RuntimeError(f'no solver at {path}: build it (cd src && '
                           'PETSC_DIR=/usr/lib/petsc scons build-opt) or set APOLLO_BIN')
    return path


def build_shim(outdir):
    """Compile oracle_shim.c into outdir; return the shared object's path."""
    os.makedirs(outdir, exist_ok=True)
    so = os.path.join(outdir, 'liboracle_shim.so')
    src = os.path.join(HERE, 'oracle_shim.c')
    if os.path.exists(so) and os.path.getmtime(so) >= os.path.getmtime(src):
        return so
    petsc = os.environ.get('PETSC_DIR', '/usr/lib/petsc')
    inc = os.path.join(petsc, 'include')
    if not os.path.isfile(os.path.join(inc, 'petscts.h')):
        raise RuntimeError(f'petscts.h not found under {inc}: set PETSC_DIR')
    cmd = ['mpicc', '-shared', '-fPIC', '-O2', '-Wall', f'-I{inc}', src, '-o', so, '-ldl']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('building the shim failed:\n' + r.stdout + r.stderr)
    return so


def preprocess(pin, workdir):
    """Copy a .pin deck into workdir and preprocess it; return the .inp path.
    The mesh it names is copied alongside."""
    import shutil
    os.makedirs(workdir, exist_ok=True)
    shutil.copy(pin, workdir)
    name = os.path.basename(pin)
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, 'scripts'))
    r = subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'wxinpparse.py'),
                        '-i', name], cwd=workdir, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'preprocessing {pin} failed:\n{r.stdout}{r.stderr}')
    inp = os.path.join(workdir, os.path.splitext(name)[0] + '.inp')
    mesh = deck_value(open(inp).read(), 'Gridname')
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(pin)), mesh), workdir)
    return inp


def deck_value(text, key):
    m = re.findall(r'(?m)^\s*%s\s*=\s*(.*?)\s*$' % re.escape(key), text)
    if len(m) != 1:
        raise RuntimeError(f'expected exactly one "{key} =" in the deck, found {len(m)}')
    return m[0].strip('\'"')


def deck_shape(inp):
    """(nodes per element, components) from a preprocessed deck."""
    text = open(inp).read()
    order = int(deck_value(text, 'polynomialOrder'))
    nodes = (order + 1) * (order + 2) // 2
    block = int(re.search(r'DataStructure = \[0, dg, (\d+)\]', text).group(1))
    if block % nodes:
        raise RuntimeError(f'DataStructure block {block} is not a multiple of {nodes} nodes')
    return nodes, block // nodes


def evaluate(inp, workdir, shim, at=0, state=None, time=None, tag='eval'):
    """Run the deck through the shim. Returns (state, rhs, meta) with the two
    vectors shaped [cells, nodes, components]."""
    nodes, neq = deck_shape(inp)
    out = os.path.join(workdir, tag)
    os.makedirs(out, exist_ok=True)
    for f in ('state.f64', 'rhs.f64', 'meta.txt'):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    env = dict(os.environ, LD_PRELOAD=shim, APOLLO_ORACLE_DIR=out,
               APOLLO_ORACLE_AT=str(at), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.pop('APOLLO_ORACLE_STATE', None)
    env.pop('APOLLO_ORACLE_TIME', None)
    if state is not None:
        path = os.path.join(out, 'state_in.f64')
        np.ascontiguousarray(state, dtype='<f8').tofile(path)
        env['APOLLO_ORACLE_STATE'] = path
    if time is not None:
        env['APOLLO_ORACLE_TIME'] = repr(float(time))
    r = subprocess.run([binary(), '-i', os.path.basename(inp)],
                       cwd=os.path.dirname(os.path.abspath(inp)),
                       env=env, capture_output=True, text=True)
    with open(os.path.join(out, 'solver.txt'), 'w') as fh:
        fh.write(r.stdout + r.stderr)
    meta_path = os.path.join(out, 'meta.txt')
    if r.returncode != 0 or not os.path.exists(meta_path):
        tail = '\n'.join((r.stdout + r.stderr).splitlines()[-15:])
        raise RuntimeError(f'the oracle did not produce a dump (exit {r.returncode}):\n{tail}')
    meta = dict(line.split(None, 1) for line in open(meta_path).read().splitlines())
    u = np.fromfile(os.path.join(out, 'state.f64'), dtype='<f8')
    f = np.fromfile(os.path.join(out, 'rhs.f64'), dtype='<f8')
    if u.size != int(meta['size']) or f.size != u.size or u.size % (nodes * neq):
        raise RuntimeError(f'dump sizes do not add up: {u.size}, {f.size}, meta {meta["size"]}')
    shape = (-1, nodes, neq)
    return u.reshape(shape), f.reshape(shape), meta


def _with_initial_condition(inp, exprs, name):
    text = open(inp).read()
    lst = '[' + ', '.join('"%s"' % e for e in exprs) + ']'
    text, n = re.subn(r'(?m)^(\s*exprList\s*=\s*)\[.*\]\s*$', lambda m: m.group(1) + lst, text)
    if n != 1:
        raise RuntimeError(f'expected exactly one exprList in {inp}, found {n}')
    text, n = re.subn(r'(?m)^(\s*progn\s*=\s*)\[.*\]\s*$',
                      lambda m: m.group(1) + '["unused = 0.0"]', text)
    if n > 1:
        raise RuntimeError(f'more than one progn in {inp}')
    out = os.path.join(os.path.dirname(os.path.abspath(inp)), name + '.inp')
    with open(out, 'w') as fh:
        fh.write(text)
    return out


def layout(inp, workdir, shim):
    """Node coordinates in the oracle's own ordering.

    Returns dict(x, y: [cells, nodes]; triangles: bool [cells]; nodes, neq).
    Refuses if the vector is not node-major with the components in deck order,
    because every caller assumes that.
    """
    nodes, neq = deck_shape(inp)
    X, _, _ = evaluate(_with_initial_condition(inp, ['x'] * neq, '_layout_x'),
                       workdir, shim, tag='_layout_x')
    Y, _, _ = evaluate(_with_initial_condition(inp, ['y'] * neq, '_layout_y'),
                       workdir, shim, tag='_layout_y')
    K, _, _ = evaluate(_with_initial_condition(inp, ['%d.0' % k for k in range(neq)],
                                               '_layout_k'), workdir, shim, tag='_layout_k')
    if not np.array_equal(K, np.broadcast_to(np.arange(neq, dtype=float), K.shape)):
        raise RuntimeError('the state vector is not [cell][node][component]')
    if np.abs(X - X[:, :, :1]).max() != 0 or np.abs(Y - Y[:, :, :1]).max() != 0:
        raise RuntimeError('coordinates differ between components of one node')
    x, y = X[:, :, 0], Y[:, :, 0]
    # P1..P3 nodal sets all start with the three vertices in H&W ordering only
    # for P1; for the mask a bounding-box test is enough and order-independent.
    extent = (x.max(axis=1) - x.min(axis=1)) + (y.max(axis=1) - y.min(axis=1))
    triangles = extent > 0
    if triangles.sum() and not triangles[:triangles.sum()].all():
        raise RuntimeError('degenerate cells are not all at the end of the vector')
    return dict(x=x, y=y, triangles=triangles, nodes=nodes, neq=neq)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Dump one RHS evaluation of the frozen solver.')
    ap.add_argument('pin', help='a .pin deck')
    ap.add_argument('--work', required=True)
    ap.add_argument('--at', type=int, default=0)
    a = ap.parse_args()
    shim = build_shim(a.work)
    inp = preprocess(a.pin, a.work)
    lay = layout(inp, a.work, shim)
    u, f, meta = evaluate(inp, a.work, shim, at=a.at)
    tri = lay['triangles']
    print(f'{tri.sum()} triangles + {(~tri).sum()} line cells, {lay["nodes"]} nodes, '
          f'{lay["neq"]} components; t = {meta["time"]}, dt = {meta["dt"]}')
    print('max |state| per component:', np.abs(u[tri]).max(axis=(0, 1)))
    print('max |rhs|   per component:', np.abs(f[tri]).max(axis=(0, 1)))
