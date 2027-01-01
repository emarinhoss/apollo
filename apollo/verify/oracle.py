"""One right-hand-side evaluation from the frozen C++ solver.

    o = Oracle(pin, workdir, order=2)      # preprocess the deck, build the hook
    u, f, meta = o.evaluate()              # state and residual, [cell, node, component]
    u, f, meta = o.evaluate(state=v, time=1e-7)
    lay = o.layout()                       # where every degree of freedom is

`oracle_shim.c` is preloaded into the unmodified binary, so what comes back is
the solver's production right-hand side. The first version of this module, and
the measurements behind it, are in
specs/001-accelerated-differentiable-core/evidence/oracle/.

The vector is [cell][node][component]. Gmsh boundary lines are cells too, after
the triangles, with zero residual. One rank and one thread: the solver's answer
depends on the rank count (docs/known-issues.md, section 15).
"""

import os
import re
import shutil
import subprocess
from typing import NamedTuple

import numpy as np

from apollo.config.deck import DeckError, from_text, preprocess
from apollo.core.backend import require_float64

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SHIM = os.path.join(HERE, 'oracle_shim.c')


class OracleError(RuntimeError):
    """The solver could not be asked, or did not answer; the message says why."""


class Layout(NamedTuple):
    x: np.ndarray            # [cells, nodes]
    y: np.ndarray
    triangles: np.ndarray    # [cells] False for boundary line cells


def require_history(commit, repo=REPO):
    """Stop, saying what is missing, if this clone does not hold `commit`: a gate's
    evidence compares src/ with it and reads the order of later commits."""
    there = subprocess.run(['git', 'cat-file', '-e', f'{commit}^{{commit}}'], cwd=repo, capture_output=True)
    if there.returncode:
        raise SystemExit(f'history is missing: this clone does not hold commit {commit}, which src/ is compared '
                         'with. A shallow clone cannot reproduce this: git fetch --unshallow')


def binary():
    path = os.path.abspath(os.environ.get('APOLLO_BIN')
                           or os.path.join(REPO, 'src', 'build-opt', 'apollo'))
    if not os.access(path, os.X_OK) or os.path.isdir(path):
        raise OracleError(f'no solver at {path}: build it (cd src && PETSC_DIR=/usr/lib/petsc '
                          'scons build-opt) or set APOLLO_BIN')
    return path


def unavailable():
    """Why the oracle cannot run on this machine, or None if it can."""
    if not os.environ.get('APOLLO_BIN'):
        try:
            binary()
        except OracleError as e:
            return str(e)
    return None     # a set but wrong APOLLO_BIN is an error, not a skip


def build_shim(outdir, source=SHIM):
    petsc = os.path.join(os.environ.get('PETSC_DIR', '/usr/lib/petsc'), 'include')
    if not os.path.isfile(os.path.join(petsc, 'petscts.h')):
        raise OracleError(f'petscts.h not found under {petsc}: set PETSC_DIR')
    so = os.path.join(outdir, 'liboracle_shim.so')
    r = subprocess.run(['mpicc', '-shared', '-fPIC', '-O2', '-Wall', f'-I{petsc}', source,
                        '-o', so, '-ldl'], capture_output=True, text=True)
    if r.returncode != 0:
        raise OracleError('building the hook failed:\n' + r.stdout + r.stderr)
    return so


def deck_value(text, key):
    """The one value of `key` in a deck; refuses if it occurs twice."""
    m = re.findall(r'(?m)^\s*%s\s*=\s*(.*?)\s*$' % re.escape(key), text)
    if len(m) != 1:
        raise OracleError(f'expected exactly one "{key} =" in the deck, found {len(m)}')
    return m[0].strip('\'"')


def replace_once(text, pattern, new):
    """Edit a deck, refusing unless the pattern matches exactly once."""
    text, n = re.subn(pattern, lambda m: new, text, flags=re.M)
    if n != 1:
        raise OracleError(f'the pattern {pattern!r} matches {n} times in the deck, not once')
    return text


class Deck:
    """A shipped deck, or a variant of it, preprocessed in a directory of its own."""

    def __init__(self, pin, workdir, order=None, edit=None):
        """`order` replaces the deck's P_ORDER; `edit` maps the .pin text to a
        variant of it. The shipped deck is never written to."""
        self.work = os.path.abspath(workdir)
        os.makedirs(self.work, exist_ok=True)
        with open(pin) as fh:
            text = fh.read()
        if order is not None:
            text = replace_once(text, r'^P_ORDER\s*=\s*\d+', f'P_ORDER = {int(order)}')
        if edit is not None:
            text = edit(text)
        copy = os.path.join(self.work, os.path.basename(pin))
        with open(copy, 'w') as fh:
            fh.write(text)
        try:
            self.inp = preprocess(copy, self.work)
        except DeckError as e:
            raise OracleError(str(e)) from None
        self.pin = pin
        with open(self.inp) as fh:
            self.text = fh.read()
        mesh = deck_value(self.text, 'Gridname')
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(pin)), mesh), self.work)
        self.mesh_path = os.path.join(self.work, os.path.basename(mesh))
        self.order = int(deck_value(self.text, 'polynomialOrder'))
        self.nodes = (self.order + 1) * (self.order + 2) // 2
        m = re.search(r'DataStructure\s*=\s*\[0,\s*dg,\s*(\d+)\]', self.text)
        if not m or int(m.group(1)) % self.nodes:
            raise OracleError(f'DataStructure does not hold a multiple of {self.nodes} nodes')
        self.neq = int(m.group(1)) // self.nodes

    def value(self, key):
        return deck_value(self.text, key)

    @property
    def configuration(self):
        return from_text(self.text, self.pin).configuration


class Oracle(Deck):
    """A deck with the solver behind it."""

    def __init__(self, pin, workdir, order=None, edit=None):
        super().__init__(pin, workdir, order, edit)
        self.shim = build_shim(self.work)

    def evaluate(self, at=0, state=None, time=None, inp=None, ranks=1):
        """(state, residual, meta): at the initial condition, after `at` output
        frames, or at `state`; at the solver's own time or at `time`. More than
        one rank is refused, by the hook itself."""
        out = os.path.join(self.work, 'dump')
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        env = {k: v for k, v in os.environ.items() if not k.startswith('APOLLO_ORACLE_')}
        env.update(LD_PRELOAD=self.shim, APOLLO_ORACLE_DIR=out, APOLLO_ORACLE_AT=str(int(at)),
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        if state is not None:
            path = os.path.join(out, 'state_in.f64')
            np.ascontiguousarray(require_float64(state, 'state')).tofile(path)
            env['APOLLO_ORACLE_STATE'] = path
        if time is not None:
            env['APOLLO_ORACLE_TIME'] = repr(float(time))
        launcher = [] if ranks == 1 else ['mpirun', '--allow-run-as-root', '--oversubscribe',
                                          '-n', str(ranks)]
        r = subprocess.run(launcher + [binary(), '-i', os.path.basename(inp or self.inp)],
                           cwd=self.work, env=env, capture_output=True, text=True)
        log = r.stdout + r.stderr
        if r.returncode != 0 or not os.path.exists(os.path.join(out, 'meta.txt')):
            said = [ln for ln in log.splitlines() if 'oracle_shim' in ln]
            raise OracleError(f'the solver did not return a residual (exit {r.returncode}):\n'
                              + '\n'.join(said or log.splitlines()[-15:]))
        with open(os.path.join(out, 'meta.txt')) as fh:
            meta = dict(ln.split(None, 1) for ln in fh.read().splitlines())
        u, f = (np.fromfile(os.path.join(out, n), dtype=np.float64)
                for n in ('state.f64', 'rhs.f64'))
        if not u.size == f.size == int(meta['size']) or u.size % (self.nodes * self.neq):
            raise OracleError(f'dump sizes do not add up: {u.size}, {f.size}, {meta["size"]}')
        shape = (-1, self.nodes, self.neq)
        return u.reshape(shape), f.reshape(shape), dict(
            time=float(meta['time']), dt=float(meta['dt']), petsc=meta['petsc'])

    def run_to_end(self):
        """(final state, number of steps) of the deck's whole run, unhooked. The
        state is read from the checkpoint, which holds every bit of it."""
        name = os.path.splitext(os.path.basename(self.inp))[0]
        path = os.path.join(self.work, name + '.checkpoint')
        if os.path.exists(path):
            os.remove(path)
        env = {k: v for k, v in os.environ.items() if not k.startswith('APOLLO_ORACLE_')}
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        r = subprocess.run([binary(), '-i', os.path.basename(self.inp)], cwd=self.work,
                           env=env, capture_output=True, text=True)
        log = r.stdout + r.stderr
        if r.returncode != 0 or not os.path.exists(path):
            raise OracleError(f'the run did not finish (exit {r.returncode}):\n'
                              + '\n'.join(log.splitlines()[-15:]))
        with open(path, 'rb') as fh:
            kind, size = np.fromfile(fh, '>i4', 2)
            u = np.fromfile(fh, '>f8').astype(np.float64)
        if kind != 1211214 or u.size != size:     # PETSc's VEC_FILE_CLASSID
            raise OracleError(f'{path} is not one PETSc vector of {size} values')
        # one line per step and one more at the end of each output interval
        steps = log.count('Simulation dt') - int(self.value('Output_files'))
        return u.reshape(-1, self.nodes, self.neq), steps

    def _initial(self, exprs):
        """The state the solver builds from the given initial-condition strings."""
        text = replace_once(self.text, r'^\s*exprList\s*=\s*\[.*\]\s*$',
                            'exprList = [%s]' % ', '.join(f'"{e}"' for e in exprs))
        if re.search(r'(?m)^\s*progn\s*=', text):
            text = replace_once(text, r'^\s*progn\s*=\s*\[.*\]\s*$', 'progn = ["unused = 0.0"]')
        inp = os.path.join(self.work, '_layout.inp')
        with open(inp, 'w') as fh:
            fh.write(text)
        return self.evaluate(inp=inp)[0]

    def layout(self, fluids=()):
        """Node coordinates in the solver's own order, found by running it with
        an initial condition that is x in one component, y in another and a
        different constant in each of the rest. `fluids` holds the first
        component of each five-moment fluid, which needs a positive density and
        pressure: there x and y are the momenta."""
        exprs = [f'{c + 1}.0' for c in range(self.neq)]
        for s in fluids:
            exprs[s + 4] = f'{s + 100}.0 + x*x + y*y'
        at = fluids[0] + 1 if fluids else 0
        probes = [(at, 'x'), (at + 1, 'y')]
        if self.neq == 1:
            states = [self._initial([e]) for _, e in probes]
            x, y = (u[:, :, 0] for u in states)
        else:
            for c, e in probes:
                exprs[c] = e
            u = self._initial(exprs)
            x, y = u[:, :, at], u[:, :, at + 1]
            for c in range(self.neq):
                want = {at: x, at + 1: y}.get(c, c + 1.0)
                if c - 4 in fluids:
                    want = c + 96.0 + x * x + y * y
                if np.abs(u[:, :, c] - want).max() > 1e-12 * np.abs(want).max():
                    raise OracleError('the state vector is not [cell][node][component]: '
                                      f'component {c} is out of place')
        triangles = np.ptp(x, axis=1) + np.ptp(y, axis=1) > 0
        if not triangles[:triangles.sum()].all():
            raise OracleError('line cells are not all at the end of the vector')
        return Layout(x, y, triangles)
