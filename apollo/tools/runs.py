"""Validate, estimate, run, resume, compare and diagnose: what a person or a
program does with the solver. `python3 -m apollo` is the same from a shell.

A source is an input deck (.pin, .inp) or a configuration (.json); its mesh is
looked for beside it, or in `meshes`. A run is a folder that holds everything
needed to go on with it: configuration.json, the mesh, estimate.json, one
frame_NNNN.npz (and .vtu) per output time, and run.json, how it went: among
other things the seconds each frame took, its file included, how many times an
element was scaled to keep a density or pressure positive (`limited`), and the
device's own peak of memory beside the estimate's.

`device`, 'cpu' or 'gpu', is a request: without that device there is no run.
Left out, JAX's default device is used, and every output names it.

Every function returns a dict of plain JSON values. What cannot be done is a
`Refusal`, whose `code` is for programs and whose message is for people.
"""

import collections
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import shutil
import time

import numpy as np
from pydantic import ValidationError

from apollo.config import deck, estimate as costs, expressions, problem as problems, schema
from apollo.core import backend, driver, mesh as meshes_, timestep
from apollo.io import frames as frames_, provenance, vtu as vtu_

CODES = {
    'missing_source': 'the deck or configuration cannot be read',
    'invalid_deck': 'the deck has no configuration',
    'invalid_configuration': 'the JSON file is not a configuration',
    'unsupported': 'the core has no part for something the configuration asks for',
    'inconsistent': 'the parts of the configuration, or it and its mesh, do not fit together',
    'missing_mesh': 'the mesh is not where it should be',
    'invalid_mesh': 'the mesh cannot be read',
    'no_such_device': 'the device asked for is not on this machine, or JAX cannot use it',
    'not_double': 'an array of the problem is not in double precision',
    'no_estimate': 'the cost cannot be estimated',
    'over_budget': 'the run would take longer than was allowed',
    'invalid_budget': 'a budget is a number of seconds above zero',
    'folder_in_use': 'the folder is not empty, or another run is going on in it',
    'cannot_write': 'the folder or a file in it cannot be written',
    'no_provenance': 'the commit or the device cannot be recorded, so no result can be',
    'not_a_run': 'the folder does not hold a run',
    'cannot_resume': 'the run is finished, or its files are not those it wrote',
    'run_failed': 'the solver could not go on; the frames written so far are kept',
    'missing_frame': 'the run has no such frame',
    'different_meshes': 'the two runs have different meshes',
    'different_orders': 'the two runs have different polynomial orders',
    'different_components': 'the two runs do not solve for the same quantities',
    'different_times': 'the two frames are not at the same time',
    # of the server only
    'outside_root': 'a path is not in the folder the server works in',
    'over_limit': 'the budget is above what the server allows for one run'}


LOCK = '.lock'


class Refusal(ValueError):
    """`code` is one of CODES; `details` are plain values that belong to it."""

    def __init__(self, code, message, **details):
        if code not in CODES:
            raise KeyError(code)
        self.code, self.message, self.details = code, message, details
        super().__init__(f'{code}: {message}')

    def as_dict(self):
        return {'refused': self.code, 'message': self.message, **self.details}


# reading ----------------------------------------------------------------------

def _no_repeats(pairs):
    repeated = [k for k, n in collections.Counter(k for k, _ in pairs).items() if n > 1]
    if repeated:
        raise ValueError(f"the key '{repeated[0]}' is given twice")
    return dict(pairs)


_TABLES = {'equations': schema.EQUATIONS, 'boundaries': schema.BOUNDARIES,
           'sources': schema.SOURCES, 'limiters': schema.LIMITERS, 'integrals': schema.INTEGRALS}


def _explain(error, data):
    """One pydantic error as 'where: what; the fix'."""
    # a misspelt key is also a missing one: name the misspelling
    e = min(error.errors(), key=lambda e: e['type'] != 'extra_forbidden')
    loc = e['loc']
    # the block that is wrong, and the table of what it could have been
    block, table, model = data, None, schema.Configuration
    for part in loc:
        if isinstance(block, dict) and part in block and part != loc[-1]:
            block = block[part]
            table = (schema.EQUATIONS if part == 'Equations' else
                     schema.Initial if part == 'initial' else _TABLES.get(part, table))
        elif isinstance(block, list) and isinstance(part, int) and part < len(block):
            block = block[part]
    if table is schema.Initial:
        table, model = None, schema.Initial
    kind = block.get('kind') if isinstance(block, dict) else None
    where = '.'.join(str(p) for p in loc) or 'the whole'
    if e['type'] == 'extra_forbidden':
        if table:
            model = table[kind if isinstance(kind, str) and kind in table else list(table)[0]].model
        return f"unknown key '{loc[-1]}' at {where}" + deck.nearest(loc[-1], list(model.model_fields))
    if e['type'] == 'union_tag_invalid' and table:
        return f"unknown kind '{kind}' at {where}" + deck.nearest(kind, list(table))
    return f"{where}: {e['msg'].removeprefix('Value error, ')}"


def read_configuration(path):
    with open(path, encoding='utf-8') as fh:
        try:
            data = json.load(fh, object_pairs_hook=_no_repeats)
        except (ValueError, RecursionError) as e:
            raise Refusal('invalid_configuration', f'{path}: not JSON: {e}') from None
    try:
        return schema.Configuration.model_validate(data)
    except ValidationError as e:
        raise Refusal('invalid_configuration', f'{path}: {_explain(e, data)}') from None


def _load(source):
    """(configuration, notes) of a deck or a configuration file."""
    source = os.fspath(source)
    if not os.path.isfile(source):
        raise Refusal('missing_source', f'there is no file {source}')
    if source.endswith('.json'):
        return read_configuration(source), ()
    if not source.endswith(('.pin', '.inp')):
        raise Refusal('missing_source', f'{source} is neither a deck (.pin, .inp) nor a '
                                        'configuration (.json)')
    try:
        return deck.convert(source)
    except deck.DeckError as e:
        raise Refusal('invalid_deck', str(e)) from None


def mesh_of(source):
    """The file name of the mesh that a source asks for."""
    return _load(source)[0].mesh


def _build(c, folder, where, check_only=False):
    try:
        problems.check(c)
        if not os.path.isfile(os.path.join(folder, c.mesh)):
            raise Refusal('missing_mesh', f'{where}: the mesh {c.mesh} is not in {folder}')
        return problems.build(c, folder, 'numpy' if check_only else 'jax')
    except problems.Unsupported as e:
        raise Refusal('unsupported', f'{where}: {e}', block=e.block, key=e.key, value=e.value,
                      supported=list(e.supported)) from None
    except meshes_.MeshError as e:
        raise Refusal('invalid_mesh', str(e)) from None
    except Refusal:
        raise
    except (expressions.ExpressionError, ValueError) as e:
        raise Refusal('inconsistent', f'{where}: {e}') from None


def _problem(source, meshes, check_only=False):
    c, notes = _load(source)
    folder = os.fspath(meshes) if meshes else os.path.dirname(os.path.abspath(source))
    return _build(c, folder, source, check_only), notes, os.path.join(folder, c.mesh)


def _names(c, system):
    return [f'{b.name}.{q}' for b, (e, _) in zip(c.equations, system.slices())
            for q in e.components]


def _sha256(path):
    with open(path, 'rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def _write_json(path, data):
    text = json.dumps(data, indent=1, allow_nan=False) + '\n'
    frames_.atomically(path, lambda fh: fh.write(text.encode()))


# the operations ---------------------------------------------------------------

def validate(source, meshes=None):
    """Check a source completely, its mesh and initial state included."""
    p, notes, _ = _problem(source, meshes, check_only=True)
    c = p.configuration
    with np.errstate(all='ignore'):
        bound = timestep.bound(p.disc, p.u0, c.start, p.system, c.cfl)
    if not bound > 0:
        raise Refusal('inconsistent', f'{source}: the initial state is not admissible: a density '
                                      'or pressure is not positive')
    return {'configuration': c.canonical(), 'configuration_hash': c.hash(),
            'triangles': len(p.mesh.area), 'unknowns': int(p.u0.size),
            'components': _names(c, p.system), 'notes': list(notes),
            'differences_from_the_cpp_solver': list(p.differences)}


@contextlib.contextmanager
def _on(device):
    """Everything inside is on the device asked for, or on JAX's default one."""
    if device is None:
        yield
        return
    try:
        chosen = backend.device(device)
    except backend.DeviceError as e:
        raise Refusal('no_such_device', str(e), device=device) from None
    import jax
    with jax.default_device(chosen):
        yield


def _doubles(p):
    try:
        backend.require_double((p.disc, p.system, p.u0), 'problem')
    except backend.PrecisionError as e:
        raise Refusal('not_double', str(e)) from None


def _estimate(p):
    _doubles(p)
    try:
        return costs.estimate(p)
    except costs.EstimateError as e:
        raise Refusal('no_estimate', str(e)) from None


def estimate(source, meshes=None, device=None):
    """Steps, memory and wall time of a run on this device; takes a few steps."""
    with _on(device):
        return dataclasses.asdict(_estimate(_problem(source, meshes)[0]))


def _frame_path(folder, index):
    return os.path.join(folder, f'frame_{index:04d}.npz')


@contextlib.contextmanager
def _claimed(folder):
    """Nobody else runs in `folder` meanwhile. The system gives the lock back
    when the process ends, however it ends."""
    try:
        fh = open(os.path.join(folder, LOCK), 'a')      # a file that is there stays as it is
    except OSError as e:
        raise Refusal('cannot_write', str(e)) from None
    with fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refusal('folder_in_use', f'another run is going on in {folder}') from None
        yield


@contextlib.contextmanager
def _new_folder(folder):
    """An empty folder of our own; as it was before if nothing was put into it."""
    def look():
        if set(os.listdir(folder)) - {LOCK}:
            raise Refusal('folder_in_use', f'{folder} exists and is not empty')
    made = not os.path.exists(folder)
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        raise Refusal('folder_in_use' if os.path.exists(folder) else 'cannot_write',
                      str(e)) from None
    look()                              # before the lock is opened, which makes the file
    locked = os.path.exists(os.path.join(folder, LOCK))
    with _claimed(folder):
        look()                          # and again, now that nobody else can write into it
        try:
            yield
        finally:
            if set(os.listdir(folder)) == {LOCK} and not locked:
                os.remove(os.path.join(folder, LOCK))
                if made:
                    os.rmdir(folder)


def _recordable(p):
    """Refuse now what the writer of the first frame would refuse."""
    try:
        provenance.require_complete(provenance.gather(
            p.configuration.canonical(), backend.get('jax').asarray(p.u0[:1])))
    except provenance.ProvenanceError as e:
        raise Refusal('no_provenance', str(e)) from None


def _budget(seconds):
    if seconds is not None and not seconds > 0:
        raise Refusal('invalid_budget', f'a budget has to be above 0 s, not {seconds}')


def _within(budget_seconds, seconds):
    if budget_seconds is not None and seconds > budget_seconds:
        raise Refusal('over_budget', f'the run is estimated at {seconds:.3g} s, the budget is '
                      f'{budget_seconds:g} s', estimated_seconds=seconds,
                      budget_seconds=budget_seconds)


def _go_on(p, frames, folder, vtu, status, start):
    """Write the frames as they come, and run.json on failure; returns run.json
    as it should be at the end, what was taken and the device's peak of memory.
    The .vtu goes first, since
    `resume` starts from the last .npz. run.json has the seconds of each frame
    as soon as the frame is there, so they add up over an interrupted run."""
    c = p.configuration.canonical()
    steps = refusals = 0
    path, began = os.path.join(folder, 'run.json'), start
    try:
        for f in frames:
            block = provenance.gather(c, f.u)
            if vtu:
                vtu_.write(_frame_path(folder, f.index)[:-4] + '.vtu', p.mesh, f.u, c, block)
            frames_.write(_frame_path(folder, f.index), f, c, block)
            steps, refusals, last = steps + f.steps, refusals + f.refusals, f
            now = time.perf_counter()
            status.setdefault('frame_seconds', []).append(now - began)
            status['limited'] = status.get('limited', 0) + f.limited
            _write_json(path, status)
            began = now
    except driver.RunFailure as e:
        _write_json(path, dict(status, status='failed', reason=str(e)))
        raise Refusal('run_failed', str(e), folder=folder) from None
    except OSError as e:                # a full disk; run.json still says running
        raise Refusal('cannot_write', str(e), folder=folder) from None
    except provenance.ProvenanceError as e:
        raise Refusal('no_provenance', str(e), folder=folder) from None
    device, cores = costs.here(last.u)
    actual = costs.Actual(p.configuration.hash(), device, cores, steps, refusals,
                          time.perf_counter() - start)
    return dict(status, status='finished'), actual, costs.peak_memory(last.u)


def run(source, folder, meshes=None, budget_seconds=None, vtu=True, device=None):
    """Run a source in a new folder. With `budget_seconds`, refuse if the
    estimate is above it."""
    folder = os.path.abspath(folder)
    _budget(budget_seconds)
    with _on(device):
        p, notes, mesh = _problem(source, meshes)
        _doubles(p)
        _recordable(p)
        with _new_folder(folder):
            e = _estimate(p)
            _within(budget_seconds, e.seconds)
            return _run(p, notes, mesh, folder, vtu, e)


def _run(p, notes, mesh, folder, vtu, e):
    c = p.configuration
    copy = os.path.join(folder, c.mesh)
    shutil.copy(mesh, copy)
    _write_json(os.path.join(folder, 'configuration.json'), c.canonical())
    _write_json(os.path.join(folder, 'estimate.json'), dataclasses.asdict(e))
    status = {'status': 'running', 'mesh_sha256': _sha256(copy), 'vtu': bool(vtu),
              'resumed': [], 'notes': list(notes), 'differences_from_the_cpp_solver':
              list(p.differences)}
    _write_json(os.path.join(folder, 'run.json'), status)
    done, actual, peak = _go_on(p, p.run(), folder, vtu, status, time.perf_counter())
    actual = dataclasses.replace(actual, after_estimate=True)
    done.update(actual=dataclasses.asdict(actual), score=costs.score(e, actual),
                memory={'estimated_bytes': e.memory_bytes, 'device_peak_bytes': peak})
    _write_json(os.path.join(folder, 'run.json'), done)
    return dict(done, folder=folder, frames=c.frames + 1)


class _Run:
    """The files of a run folder."""

    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.configuration = read_configuration(self._need('configuration.json'))
        path = self._need('run.json')
        try:
            with open(path, encoding='utf-8') as fh:
                self.status = json.load(fh)
        except (ValueError, RecursionError):
            self.status = None
        kinds = {'status': str, 'mesh_sha256': str, 'vtu': bool, 'resumed': list}
        if not isinstance(self.status, dict) or not all(
                isinstance(self.status.get(k), t) for k, t in kinds.items()):
            raise Refusal('not_a_run', f'{path} is not the record of a run')
        self.mesh = self._need(self.configuration.mesh)
        self.indices = sorted(int(m[1]) for f in os.listdir(self.folder)
                              if (m := re.fullmatch(r'frame_(\d{4,})\.npz', f)))

    def _need(self, name):
        path = os.path.join(self.folder, name)
        if not os.path.isfile(path):
            raise Refusal('not_a_run', f'{self.folder} holds no {name}')
        return path

    def problem(self, check_only=True):
        if _sha256(self.mesh) != self.status['mesh_sha256']:
            raise Refusal('not_a_run', f'the mesh in {self.folder} is not the one the run '
                                       'began with')
        return _build(self.configuration, self.folder, self.folder, check_only)

    def frame(self, index=None):
        if not self.indices or (index is not None and index not in self.indices):
            raise Refusal('missing_frame', f'{self.folder} has the frames {self.indices}'
                          + ('' if index is None else f', not {index}'))
        path = _frame_path(self.folder, self.indices[-1] if index is None else index)
        try:
            stored = frames_.read(path)
        except (frames_.FrameError, provenance.ProvenanceError) as e:
            raise Refusal('missing_frame', str(e)) from None
        if stored.provenance['configuration_hash'] != self.configuration.hash():
            raise Refusal('not_a_run', f'{path} was written for another configuration than '
                                       'the configuration.json beside it')
        if stored.frame.index != int(re.search(r'(\d+)\.npz$', path)[1]):
            raise Refusal('not_a_run', f'{path} holds frame {stored.frame.index}')
        return stored.frame


def resume(folder, budget_seconds=None, device=None):
    """Go on with a run from its last frame; the result is that of a run that
    was never interrupted. The budget is held against the part of the estimate
    that the missing frames are of all frames."""
    _budget(budget_seconds)
    folder = _Run(folder).folder        # refuses a folder without a run, before the lock
    with _on(device), _claimed(folder):
        return _resume(_Run(folder), budget_seconds)


def _resume(r, budget_seconds):
    if not r.indices:
        raise Refusal('cannot_resume', f'{r.folder} has no frame to go on from')
    p = r.problem(check_only=False)
    _doubles(p)
    _recordable(p)
    first = r.indices[-1]
    try:
        rest = frames_.resume(_frame_path(r.folder, first), p.disc, p.system, p.loop,
                              p.configuration.canonical())
    except (frames_.RestartError, frames_.FrameError, provenance.ProvenanceError) as e:
        raise Refusal('cannot_resume', str(e)) from None
    if budget_seconds is not None:
        _within(budget_seconds, _estimate(p).seconds * (1 - first / p.configuration.frames))
    start = time.perf_counter()
    status = {k: v for k, v in r.status.items() if k not in ('reason', 'actual', 'score')}
    status.update(status='running', resumed=r.status['resumed'] + [first],
                  frame_seconds=r.status.get('frame_seconds', [])[:first + 1],
                  limited=sum(r.frame(i).limited for i in r.indices))
    _write_json(os.path.join(r.folder, 'run.json'), status)
    done, actual, _ = _go_on(p, rest, r.folder, status['vtu'], status, start)
    # what the interrupted part took is not known, so nothing is scored
    done['actual_since_resume'] = dataclasses.asdict(actual)
    _write_json(os.path.join(r.folder, 'run.json'), done)
    return dict(done, folder=r.folder, frames=p.configuration.frames + 1)


def _changed(a, b, at=''):
    """The places at which two plain values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [w for k in sorted(a.keys() | b.keys())
                for w in _changed(a.get(k), b.get(k), f'{at}.{k}' if at else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [w for k, (x, y) in enumerate(zip(a, b)) for w in _changed(x, y, f'{at}[{k}]')]
    return [] if a == b else [at]


def _ratio(a, b):
    return float(a / b) if b > 0 else (0.0 if a == 0 else None)


def compare(first, second, frame=None):
    """Two runs, component by component, at their last frames or at `frame`.
    `relative` is over the first run; null where that is zero."""
    a, b = _Run(first), _Run(second)
    ca, cb = a.configuration, b.configuration
    if a.status['mesh_sha256'] != b.status['mesh_sha256']:
        raise Refusal('different_meshes', f'{ca.mesh} and {cb.mesh} are not the same mesh: a '
                                          'difference at the nodes would mean nothing')
    if ca.order != cb.order:
        raise Refusal('different_orders', f'order {ca.order} and order {cb.order}')
    p, q = a.problem(), b.problem()
    names, others = _names(ca, p.system), _names(cb, q.system)
    if names != others:
        raise Refusal('different_components', f'{names} and {others}')
    fa, fb = a.frame(frame), b.frame(frame)
    if not np.isclose(fa.t, fb.t, rtol=1e-12, atol=0):
        raise Refusal('different_times', f't = {fa.t:g} (frame {fa.index}) and t = {fb.t:g} '
                                         f'(frame {fb.index})')
    d, w = p.disc, np.asarray(p.disc.cub_w * p.disc.J)

    def l2(u):
        return np.sqrt((w * (d.V @ u) ** 2).sum(axis=(0, 1)))
    diff, base = fb.u - fa.u, fa.u
    most, size = np.abs(diff).max(axis=(0, 1)), np.abs(base).max(axis=(0, 1))
    norm, own = l2(diff), l2(base)
    return {'time': fa.t, 'frames': [fa.index, fb.index],
            'changed_in_the_configuration': _changed(ca.canonical(), cb.canonical()),
            'identical': bool(np.array_equal(fa.u, fb.u)),
            'components': {n: {'max': float(most[i]), 'max_relative': _ratio(most[i], size[i]),
                               'l2': float(norm[i]), 'l2_relative': _ratio(norm[i], own[i])}
                           for i, n in enumerate(names)}}


def diagnose(folder):
    """What the frames of a run hold: range, integral and place of the largest
    value of each component, the lowest density and pressure of each fluid, and
    how the steps went."""
    r = _Run(folder)
    p = r.problem()
    c, d = p.configuration, p.disc
    w, names = np.asarray(d.cub_w * d.J), _names(c, p.system)
    said = []
    for index in r.indices:
        f = r.frame(index)
        entry = {'index': index, 'time': f.t, 'steps': f.steps, 'dt': f.dt,
                 'refusals': f.refusals, 'bound': f.bound, 'limited': f.limited,
                 'components': {}, 'fluids': {}}
        for i, n in enumerate(names):
            v = f.u[..., i]
            at = np.unravel_index(np.abs(v).argmax(), v.shape)
            entry['components'][n] = {
                'min': float(v.min()), 'max': float(v.max()),
                'integral': float((w[..., 0] * (d.V @ f.u)[..., i]).sum()),
                'peak_at': [float(d.x[at]), float(d.y[at])]}
        for b, (e, s) in zip(c.equations, p.system.slices()):
            if hasattr(e, 'pressure'):
                q = f.u[..., s]
                entry['fluids'][b.name] = {'min_density': float(q[..., 0].min()),
                                           'min_pressure': float(np.min(e.pressure(q)))}
        said.append(entry)
    return {'folder': r.folder, 'status': r.status['status'],
            'complete': r.indices == list(range(c.frames + 1)),
            **({'reason': r.status['reason']} if 'reason' in r.status else {}), 'frames': said}
