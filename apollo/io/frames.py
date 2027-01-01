"""The native frame, one .npz file holding a driver.Frame with its configuration
and provenance, and restart from it."""

import dataclasses
import itertools
import json
import os
import zipfile
from typing import NamedTuple

import numpy as np

from apollo.core import backend, driver, timestep
from apollo.io import provenance

_SCALARS = tuple(f.name for f in dataclasses.fields(driver.Frame) if f.name != 'u')
_ENTRIES = ('u', 'configuration', 'provenance') + _SCALARS


class FrameError(ValueError):
    """A file that is not a complete frame."""


class RestartError(ValueError):
    """A frame that this run cannot continue from."""


class Stored(NamedTuple):
    frame: driver.Frame       # u is a numpy array
    configuration: dict
    provenance: dict


def _remove_left_over(path):
    """Remove what a write of `path` that was killed left: its temporary file is
    named for a process that is not running, or for this one, which is not in the
    middle of a write."""
    folder, name = os.path.split(path)
    for other in os.listdir(folder or '.'):
        pid = other[len(name) + 1:-4] if other.startswith(name + '.') and other.endswith('.tmp') else ''
        if not pid.isdigit():
            continue
        if int(pid) != os.getpid():
            try:
                os.kill(int(pid), 0)
                continue                        # a process that is running may be writing it
            except ProcessLookupError:
                pass
            except (OSError, OverflowError):
                continue
        try:
            os.remove(os.path.join(folder, other))
        except FileNotFoundError:
            pass


def atomically(path, fill):
    """Have `fill` write a file object, and give it the name `path` only when it
    is complete."""
    temporary = f'{os.fspath(path)}.{os.getpid()}.tmp'
    _remove_left_over(os.fspath(path))
    try:
        with open(temporary, 'xb') as fh:
            fill(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write(path, frame, configuration, block):
    """Write one frame. Everything is checked before a file is created."""
    text, prov = provenance.stamp(configuration, block)
    u = np.asarray(backend.require_float64(frame.u, 'state'))
    entries = {'u': u, 'configuration': text, 'provenance': prov}
    for name in _SCALARS:
        value = getattr(frame, name)
        entries[name] = np.empty(0) if value is None else value      # None: an empty array
    atomically(path, lambda fh: np.savez(fh, allow_pickle=False, **entries))


def read(path):
    """The frame, configuration and provenance that `write` was given."""
    try:
        with open(path, 'rb') as fh, np.load(fh, allow_pickle=False) as z:
            missing = [n for n in _ENTRIES if n not in z.files]
            if missing:
                raise FrameError(f"{path}: not a complete frame, no entry {', '.join(missing)}")
            data = {n: z[n] for n in _ENTRIES}
    except FrameError:
        raise
    except (ValueError, TypeError, EOFError, zipfile.BadZipFile) as e:
        raise FrameError(f'{path}: cannot be read as a frame: {e}') from None
    configuration = json.loads(data['configuration'].item())
    block = json.loads(data['provenance'].item())
    provenance.stamp(configuration, block)
    scalars = {n: data[n].item() if data[n].size else None for n in _SCALARS}
    u = backend.require_float64(data['u'], f'{path}: state')
    return Stored(driver.Frame(u=u, **scalars), configuration, block)


def resume(path, disc, system, loop, configuration):
    """Continue driver.run from the frame stored at `path`: an iterator over the
    frames after it, numbered on. Refused unless configuration, state and loop
    are those of the run that wrote it."""
    stored = read(path)
    f = stored.frame

    def refuse(why):
        raise RestartError(f'cannot resume from {path}: {why}')

    if provenance.configuration_hash(configuration) != stored.provenance['configuration_hash']:
        refuse('it was written for another configuration (the hashes differ)')
    shape = disc.x.shape + (system.neq,)
    if f.u.shape != shape:
        refuse(f'its state has shape {f.u.shape}, this discretization and system need {shape}')
    times = [float(t) for t in loop.times]
    if f.t not in times:
        refuse(f'its time {f.t!r} is not one of the output times')
    if times.index(f.t) != f.index:
        refuse(f'it is frame {f.index}, but its time is number {times.index(f.t)} of the '
               'output times')
    if f.index == len(times) - 1:
        refuse('it is the last frame: the run is finished')
    cfl = timestep.default_cfl(disc.order) if loop.cfl is None else loop.cfl
    for name, wanted in (('integrator', loop.integrator), ('cfl', cfl),
                         ('safety', loop.safety), ('fixed_dt', loop.fixed_dt),
                         ('positivity', loop.positivity)):
        if getattr(f, name) != wanted:
            refuse(f'it was run with {name} = {getattr(f, name)!r}, not {wanted!r}')
    # the first that run yields is the stored frame itself
    return itertools.islice(driver.run(disc, system, f.u, loop, first=f.index), 1, None)
