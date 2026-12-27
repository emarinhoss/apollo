"""Derivatives of runs, three ways: forward mode, reverse mode, central differences.

    python3 -m apollo.verify.derivatives table [CASE ...] [--out FILE]
    python3 -m apollo.verify.derivatives cost [CASE ...] [--out FILE]
    python3 -m apollo.verify.derivatives memory [CASE ...] [--steps N] [--chunk C] [--out FILE]
    python3 -m apollo.verify.derivatives horizon [CASE] --steps N [N ...] [--over H ...] [--only NAME ...] [--device gpu]

A case is a deck, some numbers of its configuration (config/parameters.py) and the
one number at the end that is differentiated: the mean over the nodes of the square
of some components, each over its size (independence.sizes). Every run of a case
takes the steps of one record, so the differences are of the function the derivative
is of (core/grad.py).

`table` gives each derivative and how far a central difference is from it, over the
step of the difference as a share of the parameter. `horizon` is the same over N
steps. `memory` runs a reverse pass and says what the process grew by, or on a GPU
the card's own peak, beside the figure named before it. `cost` times the run alone
and with one derivative, by turns: a time taken beside other work is not a timing.
"""

import argparse
import dataclasses
import json
import sys
import time

import numpy as np

from apollo.config import estimate, parameters, problem as problems
from apollo.core import backend, driver, grad, timestep
from apollo.io import provenance
from apollo.verify import independence

# case of independence.py: (parameters, the components that are asked for, steps)
CASES = {
    'pulse': (('maxwell.c0',), ('maxwell.Bz', 'maxwell.phi'), 40),
    'vortex': (('euler.gas_gamma', 'allSides.u0'), ('euler.rho_u', 'euler.E'), 17),
    'formation': (('Resistivity.resistivity', 'rmfAntenna.B_rmf', 'maxwell.c0'), ('eulerElc.rho_w',), 30),
    'gap': (('Resistivity.resistivity', 'rmfAntenna.B_rmf'), ('eulerElc.rho_w',), 5)}
STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


class Case:
    def __init__(self, name, steps=None, only=None):
        self.name = name
        c, meshes = independence.configuration(name)
        self.problem = p = problems.build(c, meshes)
        self.names, wanted, few = CASES[name]
        self.names = tuple(only or self.names)
        self.values, self.make = parameters.of(p, self.names)
        jnp = backend.get('jax')
        loop, u = p.loop, jnp.asarray(p.u0)
        dt = loop.safety * float(timestep.bound(p.disc, u, loop.times[0], p.system, loop.cfl))
        n = steps or few
        # a run of its own of that many steps, which chooses them and may refuse them
        self.loop = dataclasses.replace(loop, times=(loop.times[0], loop.times[0] + n * dt * (1 - 1e-9)))
        frames = list(p_run(p, self.loop))
        self.frames, self.record = frames, grad.held(frames)
        index = [problems.names(c, p.system).index(w) for w in wanted]
        size = jnp.asarray(independence.sizes(p.system, np.asarray(frames[-1].u))[index])
        self.number = lambda u: ((u[..., jnp.asarray(index)] / size) ** 2).mean()

    def run(self, **k):
        return grad.Run(self.problem.disc, self.make, self.record, **k)


def p_run(p, loop):
    return driver.run(p.disc, p.system, p.u0, loop)


def forward(case, run, values):
    """(the number, its derivative along each value, how often the limiter acted)."""
    import jax
    count = 0
    for u, du, n in run.forward(values):
        count += n
    said, slopes = case.number(u), [jax.jvp(case.number, (u,), (d,))[1] for d in du]
    return float(said), np.array([float(s) for s in slopes]), count


def differences(case, run, values, steps=STEPS):
    """{step: the central difference along each value}, all with the record of `run`."""
    def at(v):
        for u, _ in run.states(v):
            pass
        return float(case.number(u))
    out = {}
    for h in steps:
        row = []
        for k in range(len(values)):
            d = np.zeros(len(values))
            d[k] = h * abs(float(values[k]))
            row.append((at(values + d) - at(values - d)) / (2 * d[k]))
        out[h] = np.array(row)
    return out


def table(name, steps=None, over=STEPS, chunk=8, reverse=True, only=None):
    case = Case(name, steps, only)
    run = case.run(chunk=chunk)
    last = [u for u, _ in run.states(case.values)][-1]
    number, slopes, count = forward(case, run, case.values)
    apart = {f'{h:g}': np.abs(d / slopes - 1).tolist()
             for h, d in differences(case, run, case.values, over).items()}
    row = dict(case=name, parameters=list(case.names), values=np.asarray(case.values).tolist(),
               steps=list(case.record.steps), limited=count, triangles=int(last.shape[0]),
               the_run_itself=bool(np.array_equal(last, case.frames[-1].u)), number=number,
               forward=slopes.tolist(), differences_against_forward=apart,
               best=[min(a[k] for a in apart.values()) for k in range(len(slopes))])
    if reverse:
        said, back = run.reverse(case.values, lambda i, u: case.number(u) if i == len(case.record.steps) else 0.0)
        row.update(reverse=np.asarray(back).tolist(),
                   reverse_against_forward=np.abs(np.asarray(back) / slopes - 1).tolist())
    return row


def cost(name, steps=None, repeats=3):
    import jax
    case = Case(name, steps)
    one = Case(name, steps)
    one.values, one.make = parameters.of(one.problem, one.names[:1])
    runs = {'run': lambda: list(alone.states(one.values)), 'forward, one parameter':
            lambda: list(single.forward(one.values)), f'forward, {len(case.names)} parameters':
            lambda: list(every.forward(case.values))}
    alone, single, every = one.run(), one.run(), case.run()
    seconds = {k: [] for k in runs}
    for f in runs.values():
        jax.block_until_ready(f()[-1][0])
    for _ in range(repeats):
        for k, f in runs.items():
            start = time.perf_counter()
            jax.block_until_ready(f()[-1][:2])
            seconds[k].append(time.perf_counter() - start)
    least = {k: min(v) for k, v in seconds.items()}
    return dict(case=name, steps=list(case.record.steps), seconds=seconds,
                over_the_run={k: v / least['run'] for k, v in least.items()})


def _resident(peak=False):
    with open('/proc/self/status') as fh:
        return next(int(ln.split()[1]) * 1024 for ln in fh if ln.startswith('VmHWM' if peak else 'VmRSS'))


def memory(name, steps=None, chunk=grad.CHUNK):
    """A reverse pass, measured. The programs are compiled before the measurement
    begins, by a pass over one chunk: what a compiler needs is not the run's."""
    case = Case(name, steps)
    run = case.run(chunk=chunk)
    last = len(case.record.steps)

    def loss(i, u):
        return case.number(u) if i == last else 0.0
    named = run.memory(case.values)
    few = dataclasses.replace(case.record, steps=(1,) * last)
    warm = case.run(chunk=chunk)
    warm.record = few
    warm.reverse(case.values, loss)
    run.__dict__.update({k: warm.__dict__[k] for k in ('_onward', '_back')})
    state = int(np.asarray(case.problem.u0).nbytes)
    row = dict(case=name, steps=list(case.record.steps), chunk=chunk, state_bytes=state,
               named=dict(dataclasses.asdict(named), total=named.total))
    if backend.get('jax').asarray(0.0).device.platform == 'cpu':
        with open('/proc/self/clear_refs', 'w') as fh:
            fh.write('5')
        before = _resident()
        start = time.perf_counter()
        run.reverse(case.values, loss)
        row.update(grew_by=_resident(peak=True) - before, within=_resident(peak=True) - before <= named.total)
    else:
        start = time.perf_counter()
        run.reverse(case.values, loss)
        peak = estimate.peak_memory(case.frames[-1].u)
        row.update(device_peak=peak, within=peak <= named.device)
    return dict(row, seconds=time.perf_counter() - start)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('table', 'cost', 'memory', 'horizon'))
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--steps', type=int, nargs='*', default=[None])
    ap.add_argument('--over', type=float, nargs='*', default=STEPS, help='the steps of the differences')
    ap.add_argument('--chunk', type=int, default=grad.CHUNK)
    ap.add_argument('--only', nargs='*', help='of the parameters of a horizon, these')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out')
    a = ap.parse_args()
    import jax
    rows = []
    with jax.default_device(backend.device(a.device)):
        for name in a.cases or (['formation'] if a.what == 'horizon' else list(CASES)):
            for n in a.steps:
                rows.append({'table': lambda: table(name, n, a.over), 'cost': lambda: cost(name, n),
                             'memory': lambda: memory(name, n, a.chunk), 'horizon': lambda: table(
                                 name, n, a.over, reverse=False, only=a.only)}[a.what]())
                print(json.dumps(rows[-1]), flush=True)
                if a.out:
                    u = jax.numpy.zeros(1)
                    said = {k: v for k, v in provenance.gather({'case': name}, u).items()
                            if k != 'configuration_hash'}
                    with open(a.out, 'w') as fh:
                        json.dump(dict(what=a.what, provenance=said, rows=rows), fh, indent=1)


if __name__ == '__main__':
    sys.exit(main())
