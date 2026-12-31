"""Members per GPU-hour, one after another and together (T503). PROTOTYPE.

    python3 -m apollo.sweep.throughput run OUT [--device gpu] [--batches 1 4 16 64] [--frames 2]
    python3 -m apollo.sweep.throughput show OUT

The member is that of the sweep: T404's column at P2 on triangles of 2.5 mm, its
drive and resistivity those of MEMBERS in turn, for `frames` frames of 0.1 us.
`run` measures each item in a process of its own and writes OUT/<item>.json as soon
as it has it, so a job that is stopped has lost one item, and leaves what is
there alone. The items:

    alone       members run one after another by driver.run
    batch-N     N members together (apollo/sweep/batch.py)
    forward     a derivative of one whole frame, forward, by both parameters
    reverse     the same, reverse

A time is of a second pass, the first having compiled; the first is given too.
Memory is in bytes: `named` is the compiled program's own account with the states
held beside it, `peak` the most the device had in use in that process, which only
a GPU says.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from apollo.config import estimate, parameters, problem
from apollo.core import backend, driver, grad
from apollo.io import frames, provenance
from apollo.sweep import batch, column as swept
from apollo.verify import column, column_fit
from apollo.verify.oracle import REPO

# [drive in G, resistivity in ohm m], taken in turn
MEMBERS = [(g, r) for g in (30, 60, 90, 120) for r in (3e-5, 5.03e-5, 7e-5, 1e-4)]
FRAME = 1e-7                        # s: a whole frame of the sweep's member
ALONE = 4


def members(n):
    """[n, 2] of values, MEMBERS in turn."""
    return np.array([(g * column.GAUSS, r) for g, r in (MEMBERS[k % len(MEMBERS)] for k in range(n))])


def case(folder, frames_, h=2.5e-3):
    c = column.configuration(MEMBERS[0][0], MEMBERS[0][1], end=frames_ * FRAME, frames=frames_, order=2, cfl=1.5,
                             rise_time=column_fit.RISE)
    column.write(folder, c, h)
    return problem.build(c, folder)


def _peak():
    return estimate.peak_memory(backend.get('jax').zeros(1))


def _block(p):
    return provenance.gather(p.configuration.canonical(), backend.get('jax').zeros(1))


def alone(p, work, values):
    c, names = p.configuration, list(swept.NAMES)
    times, steps = [], []
    for v in np.concatenate([values[:1], values]):              # the first member twice: once to compile
        q = problem.build(parameters.written(c, names, v), work)
        began = time.perf_counter()
        made = list(q.run())
        times.append(time.perf_counter() - began)
        steps.append(sum(f.steps for f in made))
    run = times[1:]
    return dict(members=len(values), steps=steps[1:], first_pass_seconds=times[0], seconds=run,
                members_per_hour=3600 * len(run) / sum(run), named=None, peak=_peak())


def together(p, values):
    import jax
    jnp = jax.numpy
    _, make = parameters.of(p, list(swept.NAMES))
    taken = []
    for _ in range(2):
        began = time.perf_counter()
        out = list(batch.run(p.disc, make, values, p.loop))
        taken.append(time.perf_counter() - began)
    failed = [k for k, f in enumerate(out[-1]) if not isinstance(f, driver.Frame)]
    steps = [sum(f[k].steps for f in out[1:] if isinstance(f[k], driver.Frame)) for k in range(len(values))]
    system = make(jnp.asarray(values[0]))[0]
    u = jnp.stack([jnp.asarray(p.u0)] * len(values))
    mapped = batch._mapped(p.loop.integrator, batch.limiter.acts(system, p.loop.positivity), make)
    program = estimate._memory(mapped.lower(p.disc, jnp.asarray(values), u, 0.0, jnp.ones(len(values)), jnp.ones(len(values)),
                                 jnp.ones(len(values), int)).compile())
    beside = 3 * u.nbytes                            # batch.run: the states before, reached and new
    return dict(members=len(values), steps=steps, failed=failed, first_pass_seconds=taken[0], seconds=taken[1],
                members_per_hour=3600 * len(values) / taken[1], named=dict(program=program, beside=int(beside)),
                peak=_peak())


def derivative(p, work, values, reverse):
    """One whole frame of the first member, differentiated by both parameters."""
    import jax
    jnp = jax.numpy
    q = problem.build(parameters.written(p.configuration, list(swept.NAMES), values[0]), work)
    _, make = parameters.of(q, list(swept.NAMES))
    v = jnp.asarray(values[0])
    record = grad.held(list(driver.run(q.disc, *make(v), q.loop))[:2])      # the first frame
    run = grad.Run(q.disc, make, record)
    depth = column.well(q.disc, q.mesh, q.configuration.boundaries[0].B_axial)
    taken = []
    for _ in range(2):
        began = time.perf_counter()
        if reverse:
            run.reverse(v, lambda i, u: depth(u) if i else 0.0 * u.sum())
        else:
            for u, du, _ in run.forward(v):
                jax.block_until_ready(du)
        taken.append(time.perf_counter() - began)
    u = make(v)[1]
    if reverse:
        m = run.memory(v)
        named = dict(program=m.program, beside=m.beside)
    else:
        seeds = jnp.eye(len(v))
        du = jnp.zeros((len(v),) + u.shape)
        program = estimate._memory(run._pushed.lower(run.disc, v, u, seeds, du, *record.intervals()[0]).compile())
        named = dict(program=program, beside=int(u.nbytes + du.nbytes))
    return dict(steps=int(record.steps[0]), first_pass_seconds=taken[0], seconds=taken[1], named=named,
                peak=_peak())


def measure(item, frames_, h=2.5e-3):
    """What the item says, on the default device, with its provenance."""
    with tempfile.TemporaryDirectory() as work:
        p = case(work, frames_, h)
        if item == 'alone':
            said = alone(p, work, members(ALONE))
        elif item.startswith('batch-'):
            said = together(p, members(int(item[6:])))
        elif item in ('forward', 'reverse'):
            said = derivative(p, work, members(1), item == 'reverse')
        else:
            raise ValueError(f'unknown item {item!r}: alone, batch-N, forward or reverse')
        return dict(item=item, frames=frames_, frame_seconds_of_the_column=FRAME, triangles=len(p.mesh.area),
                    provenance=_block(p), **said)


def items(batches):
    return ['alone', *(f'batch-{n}' for n in batches), 'forward', 'reverse']


def run(out, device, batches, frames_, h=2.5e-3, report=print):
    """Each item in a process of its own; one that is there is left alone."""
    os.makedirs(out, exist_ok=True)
    failed = []
    for item in items(batches):
        path = os.path.join(out, item + '.json')
        if os.path.exists(path):
            continue
        r = subprocess.run([sys.executable, '-m', 'apollo.sweep.throughput', 'item', path, item, '--device', device,
                            '--frames', str(frames_), '--h', repr(h)], cwd=REPO)
        report(f'{item}: {"done" if r.returncode == 0 else "failed"}')
        if r.returncode:
            failed.append(item)
    return failed


def show(out):
    rows = []
    for name in sorted(n for n in os.listdir(out) if n.endswith('.json')):
        with open(os.path.join(out, name)) as fh:
            r = json.load(fh)
        provenance.require_complete(r['provenance'])
        seconds = r['seconds'] if isinstance(r['seconds'], float) else sum(r['seconds']) / len(r['seconds'])
        named = None if r['named'] is None else (r['named']['program'] + r['named']['beside']) / 1e6
        steps = r['steps'] if isinstance(r['steps'], int) else max(r['steps'])
        rows.append((r['item'], steps, seconds, r.get('members_per_hour'), named,
                     None if r['peak'] is None else r['peak'] / 1e6, r['provenance']['device']))
    if not rows:
        raise ValueError(f'{out} holds no measurement')
    said = [f'{"item":<10} {"steps":>7} {"seconds":>9} {"members/h":>10} {"named MB":>9} {"peak MB":>8}  device']
    for item, steps, s, rate, named, peak, device in rows:
        def cell(v, f):
            return format(v, f) if v is not None else '-'
        said.append(f'{item:<10} {steps:7d} {s:9.2f} {cell(rate, "10.1f"):>10} {cell(named, "9.1f"):>9} '
                    f'{cell(peak, "8.1f"):>8}  {device}')
    return '\n'.join(said)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='what', required=True)
    p = sub.add_parser('run')
    p.add_argument('out')
    p.add_argument('--batches', type=int, nargs='+', default=[1, 4, 16, 64])
    q = sub.add_parser('item')
    q.add_argument('out')
    q.add_argument('item')
    for s in (p, q):
        s.add_argument('--device', default='cpu')
        s.add_argument('--frames', type=int, default=2)
        s.add_argument('--h', type=float, default=2.5e-3)
    sub.add_parser('show').add_argument('out')
    a = ap.parse_args(argv)
    if a.what == 'show':
        print(show(a.out))
        return 0
    if a.what == 'run':
        return 1 if run(a.out, a.device, a.batches, a.frames, a.h) else 0
    import jax
    with jax.default_device(backend.device(a.device)):
        said = measure(a.item, a.frames, a.h)
    frames.atomically(a.out, lambda fh: fh.write(json.dumps(said, indent=1, allow_nan=False).encode()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
