"""Does a result depend on the threads, the batch position or the device? (FR-009)

    python3 -m apollo.verify.independence threads [CASE ...] [--out FILE]
    python3 -m apollo.verify.independence batch [CASE ...] [--out FILE]
    python3 -m apollo.verify.independence devices [CASE ...] [--out FILE]

`threads` runs a case through `python3 -m apollo run` in a process that may use
one core and in one that may use every core, `devices` on the CPU and on the
GPU of one machine; `runs.compare` says whether the two are identical. `batch`
advances four different states together (vmap) and each of them alone.

What is reported beside `identical` is the largest difference of any component
over the SIZE of that component (`sizes`): of the density and the energy their
own largest value, of a momentum the density times the sound speed, of a field
the largest field of its kind, electric and magnetic being compared through the
speed of light. A component that is only round-off has no size of its own.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from apollo.config import problem as problems, schema
from apollo.core import backend, driver, timestep
from apollo.core.physics import euler, phmaxwell
from apollo.tools import runs
from apollo.verify.oracle import REPO

EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')
_FORMATION = 'multifluid/rmf_frc/phase3/03-formation/formation.json'
_VORTEX = 'euler/isentropicVortex/isentropicVortex.json'
# name: (configuration, the share of its duration, frames, other changes)
CASES = {
    'pulse': ('maxwell/circularPulse/circularPulse.json', 0.1, 1, {}),
    'vortex': (_VORTEX, 0.2, 1, {}),
    'vortex-P3': (_VORTEX, 0.02, 1, {'order': 3, 'cfl': 1 / 7}),
    'formation-few': (_FORMATION, 1 / 240 / 500, 1, {}),
    'formation': (_FORMATION, 1 / 240 / 100, 1, {}),
    'formation-long': (_FORMATION, 1 / 240 / 10, 1, {}),
    'formation-frame': (_FORMATION, 1 / 240, 1, {}),
    # with an edge so steep that the limiter acts from the first step (T303)
    'gap': ('multifluid/rmf_frc/phase3/04-vacuum-gap/frc2d.json', 1 / 240 / 10, 1, {'steep': 1e-4})}
QUICK = ('pulse', 'vortex', 'vortex-P3', 'formation', 'gap')


def configuration(name):
    """(Configuration, the folder of its mesh)."""
    path, share, frames, more = CASES[name]
    path = os.path.join(EXAMPLES, path)
    c = runs.read_configuration(path).canonical()
    more = dict(more)
    if 'steep' in more:
        c['initial']['constants'].update(w=more.pop('steep'), fvac=1e-4)
    c.update(end=c['start'] + share * (c['end'] - c['start']), frames=frames, **more)
    return schema.Configuration.model_validate(c), os.path.dirname(path)


def sizes(system, u):
    """[Neq] what a difference in each component is to be measured against."""
    u = np.asarray(u)
    most, out = np.abs(u).max(axis=(0, 1)), np.zeros(u.shape[-1])
    for e, s in system.slices():
        if isinstance(e, euler.Euler):
            q = u[..., s]
            sound = np.sqrt(e.gas_gamma * np.abs(e.pressure(q)) / q[..., 0])
            momentum = max(most[s.start + 1:s.start + 4].max(), (q[..., 0] * sound).max())
            out[s] = [most[s.start], *[momentum] * 3, most[s.start + 4]]
        elif isinstance(e, phmaxwell.PHMaxwell):
            c = float(e.c0)
            ex, bx = most[s.start:s.start + 3].max(), most[s.start + 3:s.start + 6].max()
            field = max(ex, c * bx, c * most[s.start + 6], most[s.start + 7])
            out[s] = [field] * 3 + [field / c] * 4 + [field]
        else:
            out[s] = most[s]
    return np.where(out > 0, out, 1.0)


def difference(system, ours, theirs):
    """(whether every value is the same, the largest difference over the sizes)."""
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    d = np.abs(ours - theirs).max(axis=(0, 1)) / sizes(system, theirs)
    return bool(np.array_equal(ours, theirs)), float(d.max() if np.isfinite(d).all() else np.inf)


def _run(name, work, label, device='cpu', cores=None):
    """The folder of a case run by the command line in a process of its own."""
    c, meshes = configuration(name)
    source, folder = (os.path.join(work, f'{name}{end}') for end in ('.json', f'-{label}'))
    with open(source, 'w') as fh:
        json.dump(c.canonical(), fh)
    alone = ['taskset', '-c', ','.join(map(str, cores))] if cores else []
    r = subprocess.run([*alone, sys.executable, '-m', 'apollo', 'run', source, '--meshes', meshes, '--out',
                        folder, '--device', device, '--no-vtu'], cwd=REPO, capture_output=True,
                       text=True)
    if r.returncode:
        raise RuntimeError(f'{name} on {label}: {r.stdout[-600:]}{r.stderr[-600:]}')
    return folder


def _compared(name, one, two):
    said, (a, b) = runs.compare(one, two), (runs._Run(f) for f in (one, two))
    same, most = difference(a.problem().system, b.frame().u, a.frame().u)
    if same != said['identical']:
        raise RuntimeError('compare and this module do not agree on what is identical')
    acts = [r.status['actual'] for r in (a, b)]
    return dict(case=name, steps=[x['steps'] for x in acts], on=[x['device'] for x in acts],
                cores=[x['cores'] for x in acts], limited=[r.status['limited'] for r in (a, b)],
                identical=same, over_the_size=most)


def threads(name, work):
    every = sorted(os.sched_getaffinity(0))
    if len(every) < 2:
        raise RuntimeError('this process may use one core only: there is nothing to compare')
    return _compared(name, _run(name, work, 'one', cores=every[:1]),
                     _run(name, work, 'all', cores=every))


def devices(name, work):
    return _compared(name, _run(name, work, 'cpu'), _run(name, work, 'gpu', 'gpu'))


def members(p, n):
    """`n` different admissible states: the initial one, each component scaled at
    each node by a factor within 1 % that is the member's own."""
    return np.stack([p.u0 * (1 + 0.01 * (k > 0) * np.random.default_rng(k).uniform(-1, 1, p.u0.shape))
                     for k in range(n)])


def batch(name, n=4, steps=None, advance=None):
    """Four states advanced together against each alone, and one state in every
    position. `advance(loop, n)` stands for the compiled loop in the tests."""
    import jax
    jnp = backend.get('jax')
    c, meshes = configuration(name)
    p = problems.build(c, meshes)
    t0, t1 = p.loop.times[0], p.loop.times[1]
    states = jnp.asarray(members(p, n))
    bound = min(float(timestep.bound(p.disc, u, t0, p.system, p.loop.cfl)) for u in states)
    steps = steps or driver.steps_for(t1 - t0, p.loop.safety * bound)
    dt = p.loop.safety * bound
    loop = driver.frame_loop(p.system, p.loop, steps)

    def single(u):
        u = loop(p.disc, p.system, u, t0, dt, dt)
        return u[0] if isinstance(u, tuple) else u
    together = advance(single) if advance else jax.jit(jax.vmap(single))
    alone = [single(u) for u in states]
    seen = [difference(p.system, a, b) for a, b in zip(together(states), alone)]
    same = together(jnp.stack([states[1]] * n))
    places = [difference(p.system, a, same[0]) for a in same]
    return dict(case=name, steps=steps, members=n, on=str(states.device.device_kind),
                identical=all(s for s, _ in seen), over_the_size=max(d for _, d in seen),
                position_identical=all(s for s, _ in places),
                position_over_the_size=max(d for _, d in places))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('threads', 'batch', 'devices'))
    ap.add_argument('cases', nargs='*', default=QUICK)
    ap.add_argument('--out')
    ap.add_argument('--work', help='keep the run folders here')
    a = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for name in a.cases:
            rows.append(batch(name) if a.what == 'batch' else
                        {'threads': threads, 'devices': devices}[a.what](name, a.work or work))
            print(json.dumps(rows[-1]), flush=True)
            if a.out:
                import jax
                with open(a.out, 'w') as fh:
                    json.dump({'what': a.what, 'jax': jax.__version__, 'commit':
                               runs.provenance._commit(), 'rows': rows}, fh, indent=1)


if __name__ == '__main__':
    main()
