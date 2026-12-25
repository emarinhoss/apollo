"""The formation run against the frozen solver's own frames (T305).

    python3 -m apollo.verify.formation solver RUN HALF [QUARTER] --out FILE
    python3 -m apollo.verify.formation window RUN HALF --last N --out WINDOW
    python3 -m apollo.verify.formation rhs WINDOW RUN --work FOLDER --out FILE
    python3 -m apollo.verify.formation compare WINDOW RUN CORE [--out FILE]

RUN, HALF and QUARTER are folders of evidence/formation/cpp_frames.py: the
solver at the deck's step, at half and at a quarter of it. CORE is a run folder
of the new core.

The two codes evaluate one operator, to round-off. Along a run they differ by
their time integration, and what that is worth in the solver can be read off
the solver alone: its scheme is of second order, so its frame at the deck's
step differs from its frame at half of it by three quarters of the error the
step makes, and from the exact solution of the semi-discrete equations by four
thirds of that difference. The core's scheme is of fourth order. So `window`
takes the tolerance of each component at each frame to be TWICE the solver's
own difference between its two steps, and writes it down; no frame of the core
is read by it, or by `solver`. `compare` reads the file and changes nothing.

Differences are the largest over the nodes, over the size of the component
(independence.sizes) in the solver's frame.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

from apollo.config import deck as decks
from apollo.config import problem as problems
from apollo.config import schema
from apollo.core import mesh as meshes
from apollo.io import provenance
from apollo.verify import folders, independence, oracle, parity

FACTOR = 2.0


class Incomparable(ValueError):
    """The frames are not of the run they would be compared with."""


def _reader():
    here = os.path.join(oracle.REPO, 'test')
    if here not in sys.path:
        sys.path.insert(0, here)
    import vtu
    return vtu


class SolverRun:
    """The frames of a folder of cpp_frames.py."""

    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        with open(os.path.join(folder, 'what.json')) as fh:
            self.what = json.load(fh)
        inp, = (f for f in os.listdir(folder) if f.endswith('.inp') and not f.startswith('_'))
        self.name = inp[:-4]
        with open(os.path.join(folder, inp)) as fh:
            self.configuration = decks.from_text(fh.read(), inp).configuration
        self.mesh = os.path.join(folder, self.configuration.mesh)
        self.mesh_sha256 = provenance.sha256(self.mesh)
        m = meshes.load(self.mesh)
        tags = set(np.unique(m.tag).tolist()) - {meshes.INTERIOR}
        self.system = problems.system(self.configuration, tags)
        self.triangles = len(m.area)

    def frames(self):
        """The numbers of the frames that are complete, the last being written over
        until the checkpoint names it."""
        with open(os.path.join(self.folder, self.name + '.checkpoint.meta')) as fh:
            last = next(int(ln.split()[1]) for ln in fh if ln.startswith('frame '))
        return list(range(last + 1))

    def time(self, n):
        c = self.configuration
        return c.start + (c.end - c.start) * n / c.frames

    def path(self, n):
        return os.path.join(self.folder, f'{self.name}_{n}.vtu')

    def state(self, n):
        data = _reader().read(self.path(n))
        neq = self.system.neq
        u = np.stack([[data[f'solutiondg.{node * neq + c}'] for c in range(neq)] for node in range(3)])
        u = np.ascontiguousarray(u.transpose(2, 0, 1)).astype(np.float64)
        if u.shape != (self.triangles, 3, neq):
            raise Incomparable(f'{self.path(n)} holds {u.shape}')
        return u

    def same_problem(self, configuration):
        """The keys in which two configurations differ that make them different
        problems: not the step, the integrator, what the solver has instead of
        positivity, nor how far the run goes."""
        ours, theirs = (c.canonical() for c in (self.configuration, configuration))
        for d in (ours, theirs):
            for key in ('cfl', 'safety', 'integrator', 'positivity', 'dt', 'end', 'frames', 'name'):
                d.pop(key)
        return schema.changed(ours, theirs)


def _names(run):
    return problems.names(run.configuration, run.system)


def _over(size, a, b):
    return np.abs(a - b).max(axis=(0, 1)) / size


def floors(run, u):
    """{fluid: (least density, least pressure) over the deck's floors}, at the
    points where the solver evaluates a flux as well as at the nodes: at P1 the
    nodes have the least."""
    said = {}
    for block, (e, s) in zip(run.configuration.equations, run.system.slices()):
        if getattr(block, 'minDensity', None) and getattr(block, 'minPressure', None):
            q = u[..., s]
            said[block.name] = [float(q[..., 0].min() / block.minDensity),
                                float(e.pressure(q).min() / block.minPressure)]
    return said


def solver_alone(run, half, quarter=None):
    """[row per frame] of what the solver's own runs say."""
    others = [r for r in (half, quarter) if r is not None]
    for r in others:
        if r.same_problem(run.configuration) or r.mesh_sha256 != run.mesh_sha256:
            raise Incomparable(f'{r.folder} is not the same problem as {run.folder}')
    if half.what['divide_step'] != 2 * run.what['divide_step'] or (
            quarter and quarter.what['divide_step'] != 4 * run.what['divide_step']):
        raise Incomparable('the second run has to have half the step of the first, the third a '
                           'quarter')
    rows = []
    for n in run.frames():
        u = run.state(n)
        size = independence.sizes(run.system, u)
        row = dict(frame=n, time=run.time(n), over_the_floors=floors(run, u),
                   size=size.tolist(), largest=np.abs(u).max(axis=(0, 1)).tolist())
        if n in half.frames():
            v = half.state(n)
            row['step_error'] = _over(size, u, v).tolist()
            if quarter and n in quarter.frames():
                w = quarter.state(n)
                row['step_error_at_half'] = _over(size, v, w).tolist()
        rows.append(row)
    return rows


def window(run, half, last):
    rows = [r for r in solver_alone(run, half) if 1 <= r['frame'] <= last]
    if [r['frame'] for r in rows if 'step_error' in r] != list(range(1, last + 1)):
        raise Incomparable(f'both runs need the frames 1 to {last}')
    if min(min(v) for r in rows for v in r['over_the_floors'].values()) < 1:
        raise Incomparable('the solver is below a floor of its deck inside this window: from '
                           'there on the two codes solve different equations (known-issues 26)')
    return dict(deck=run.what['deck'], mesh_sha256=run.mesh_sha256, components=_names(run),
                configuration_hash=run.configuration.hash(), last=last, factor=FACTOR,
                frames=[dict(frame=r['frame'], time=r['time'], sha256=_digest(run, r['frame']),
                             tolerance=[FACTOR * e for e in r['step_error']]) for r in rows])


def _digest(run, n):
    return hashlib.sha256(run.state(n).tobytes()).hexdigest()


def compare(w, run, core, last=None):
    """[row per frame of the window]; refused unless `core` is a run of the deck
    the window is for and `run` holds the very frames it was made from."""
    if run.configuration.hash() != w['configuration_hash'] or run.mesh_sha256 != w['mesh_sha256']:
        raise Incomparable(f'the window is for {w["deck"]}, and {run.folder} is of another deck, '
                           'step or mesh')
    if core.status['mesh_sha256'] != w['mesh_sha256']:
        raise Incomparable(f'{core.folder} is on another mesh')
    changed = run.same_problem(core.configuration)
    if changed:
        raise Incomparable(f'{core.folder} is a run of another problem: {", ".join(changed)} differ')
    rows = []
    for f in w['frames'][:last]:
        n = f['frame']
        if _digest(run, n) != f['sha256']:
            raise Incomparable(f'{run.path(n)} is not the frame the window was made from')
        ours = core.frame(n)
        if not np.isclose(ours.t, f['time'], rtol=1e-12, atol=0):
            raise Incomparable(f'frame {n} of {core.folder} is at t = {ours.t!r}, the solver\'s at '
                               f'{f["time"]!r}')
        theirs = run.state(n)
        over = _over(independence.sizes(run.system, theirs), ours.u, theirs)
        allowed = np.array(f['tolerance'])
        share = np.where(over == 0, 0, np.where(allowed > 0, over / np.where(allowed > 0, allowed, 1),
                                                np.inf))
        worst = int(share.argmax())
        rows.append(dict(frame=n, time=ours.t, difference=over.tolist(), of_the_tolerance=
                         share.tolist(), worst=w['components'][worst], worst_share=float(share[worst]),
                         within=bool((share <= 1).all()), limited=ours.limited))
    return rows


def right_hand_sides(w, run, work):
    """At each frame of the window, one right-hand side of both codes at the
    solver's state, over the size of its terms, with the antenna's time."""
    parity.CASES['formation-window'] = parity._formation(frames={1: 240})
    c = parity.Parity('formation-window', 1, work)
    rows = []
    for f in w['frames']:
        u = run.state(f['frame'])
        if hashlib.sha256(u.tobytes()).hexdigest() != f['sha256']:
            raise Incomparable(f'{run.path(f["frame"])} is not the frame the window was made from')
        back, theirs, meta = c.reference(state=u, time=f['time'])
        if not np.array_equal(back, u):
            raise Incomparable('the solver did not take the state it was given')
        size = parity.term_size(c.disc['numpy'], u, f['time'], c.system)
        row = dict(frame=f['frame'], time=meta['time'],
                   residual_over_terms=float((np.abs(theirs).max(axis=(0, 1)) / size).max()))
        for name in ('numpy', 'jax'):
            row[name] = float(parity.over_terms(c.rhs(name, u, f['time']), theirs, size))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('solver', 'window', 'rhs', 'compare'))
    ap.add_argument('folders', nargs='+')
    ap.add_argument('--last', type=int)
    ap.add_argument('--work')
    ap.add_argument('--out')
    a = ap.parse_args()
    status = 0
    if a.what in ('solver', 'window'):
        given = [SolverRun(f) for f in a.folders]
        if a.what == 'window':
            said = window(*given, a.last)
        else:
            said = dict(components=_names(given[0]), frames=solver_alone(*given))
            for r in said['frames']:
                e = r.get('step_error')
                print(f"frame {r['frame']:3d}  floors " + ' '.join(
                    f'{min(v):.3g}' for v in r['over_the_floors'].values()) + ('' if not e else
                    '  step error ' + ' '.join(f'{v:.1e}' for v in e)))
                if 'step_error_at_half' in r:
                    print('                 ratio     ' + ' '.join(
                        f'{x / y if y else np.nan:7.2f}' for x, y in zip(e, r['step_error_at_half'])))
    else:
        with open(a.folders[0]) as fh:
            w = json.load(fh)
        run = SolverRun(a.folders[1])
        if a.what == 'rhs':
            rows = right_hand_sides(w, run, a.work)
            for r in rows:
                print(json.dumps(r))
            status = int(max(r[n] for r in rows for n in ('numpy', 'jax')) > 1e-13)
        else:
            rows = compare(w, run, folders.Folder(a.folders[2]), a.last)
            for r in rows:
                print(f"frame {r['frame']:3d}  worst {r['worst_share']:.2f} of the tolerance, in "
                      f"{r['worst']}; {'within' if r['within'] else 'NOT WITHIN'}")
            status = int(not all(r['within'] for r in rows))
        said = rows
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(said, fh, indent=1)
    return status


if __name__ == '__main__':
    sys.exit(main())
