"""Regenerate the evidence for Gate G1.

    python3 -m apollo.verify.gate_g1 [--jobs 2] [--check]
        [--cpp-here BASELINE.json]

Writes specs/001-accelerated-differentiable-core/gates/G1-evidence.md: parity
with the C++ solver for three systems at three orders, the order of accuracy on
two exact solutions, two tests with their mutations, and the CPU time of one
right-hand side. It needs a built
solver. Everything above the line TIMINGS is reproducible; `--check` computes it
again, compares it with the committed file and writes nothing.

The committed C++ baseline was measured on one machine. `--cpp-here` takes a
second one, measured on this machine with evidence/baseline/run_baseline.py.
"""

import argparse
import difflib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np

from apollo.core import backend, dg, integrate
from apollo.io import provenance
from apollo.verify import convergence, parity
from apollo.verify.oracle import REPO

SPEC = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core')
OUT = os.path.join(SPEC, 'gates', 'G1-evidence.md')
BASELINE = os.path.join(SPEC, 'evidence', 'baseline', 'results', 'container-4core-xeon.json')
TIMINGS = '## Timings (these differ from run to run)'
ORDERS = (1, 2, 3)
# our case, its name in the baseline, a later time for the deck's last state
SYSTEMS = (('pulse', 'maxwell_pulse', None), ('vortex', 'euler_vortex', 4.0),
           ('formation', 'formation_short', 1e-7))


def parity_row(job):
    """One line of the parity table: the worst of NumPy and JAX, and of the
    states of each kind."""
    name, order, later = job
    with tempfile.TemporaryDirectory() as work:
        c = parity.Parity(name, order, work)
        reached = [c.reference(), c.reference(at=1)]
        if later is not None:
            reached.append(c.reference(state=reached[-1][0], time=later))
        drawn = [c.reference(state=c.random_state(s, reached[0][0]), time=later)
                 for s in range(3)]
        two_fluid = name == 'formation'

        def difference(u, f, meta, random):
            t = meta['time']
            ours = [c.rhs(b, u, t) for b in ('numpy', 'jax')]
            if two_fluid and not random:
                size = parity.term_size(c.disc['numpy'], u, t, c.system)
                return max(parity.over_terms(r, f, size) for r in ours)
            return max(parity.worst(r, f, scale=int(two_fluid)) for r in ours)
        a = max(difference(*r, False) for r in reached)
        b = max(difference(*r, True) for r in drawn)
    bound = 1e-13 if two_fluid else 1e-9
    verdict = 'yes' if a <= bound and b <= 1e-11 else '**NO**'
    return (f'| {name} | P{order} | {c.k} | {c.system.neq} | {a:.0e} | {bound:.0e} | '
            f'{b:.0e} | 1e-11 | {verdict} |')


def order_rows(job):
    name, order = job
    rows = convergence.study(name, order)
    out = []
    for r in rows:
        last = r is rows[-1]
        seen = '' if np.isnan(r.order) else f'{r.order:.2f}'
        out.append(f'| {name} | P{order} | {r.triangles} | {r.steps} | {r.error:.3e} | {seen} | '
                   + (f'{order + 0.75} | {"yes" if r.order >= order + 0.75 else "**NO**"} |'
                      if last else '| |'))
    return '\n'.join(out)


def last_listed(self, u, t, system):
    """The wave speed of the C++ solver: that of the equation listed last."""
    xp = backend.get(self.xp_name)
    e, s = list(system.slices())[-1]
    return xp.max(e.max_speed(xp.matmul(self.V, u)[..., s], xp))


GUARDS = (
    ('equations listed in another order: the same dt and answer',
     'test_driver.Loop.test_order_of_the_equations_does_not_matter',
     'speed of the last-listed equation'),
    ('an undamped plasma oscillation does not grow',
     'test_oscillation', '`rks2` as the default integrator'))


def guard_row(job):
    """Run a test as it is, then with its mutation applied in this process."""
    import jax
    what, name, mutation = job

    def failures():
        suite = unittest.defaultTestLoader.loadTestsFromName('apollo.tests.' + name)
        result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        return result.testsRun, len(result.failures), len(result.errors) + len(result.skipped)
    ran, failed, other = failures()
    jax.clear_caches()             # or the compiled bound would hide the mutation
    if name == 'test_oscillation':
        patch = mock.patch.object(integrate, 'DEFAULT', 'rks2')
    else:
        patch = mock.patch.object(dg.Cubature, 'fastest_wave', last_listed)
    with patch:
        _, seen, broken = failures()
    good = ran and not failed and not other and seen and not broken
    return (f'| {what} | {ran - failed - other} of {ran} pass | {mutation} | '
            f'{seen} failure(s) | {"yes" if good else "**NO**"} |')


def evidence(jobs):
    """The reproducible part."""
    with ProcessPoolExecutor(jobs, multiprocessing.get_context('spawn')) as pool:
        table = pool.map(parity_row, [(n, p, later) for n, _, later in SYSTEMS for p in ORDERS])
        orders = pool.map(order_rows, [(n, p) for n in convergence.CASES for p in ORDERS])
        guards = pool.map(guard_row, GUARDS)
        table, orders, guards = list(table), list(orders), list(guards)
    return '\n'.join([
        '# Gate G1 — evidence', '',
        'Generated by `python3 -m apollo.verify.gate_g1`; not edited by hand.', '',
        '## Operator parity with the frozen C++ solver (SC-001)', '',
        'One right-hand side, the same state in both codes; the larger of the NumPy and the',
        'JAX difference. *Deck states*: the initial condition, a later output frame and, where a',
        'boundary or source depends on time, that frame at a later time. *Random states*: the',
        'worst of three. Differences are over the largest residual of the pulse and the vortex.',
        'For the formation deck they are per component: over its own largest residual on random',
        'states and over the terms that add up to it on deck states (`notes/T107.md`).', '',
        '| deck | order | triangles | components | deck states | bound | random states | bound | met |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |', *table, '',
        '## Order of accuracy (SC-002)', '',
        'L2 error of the whole state against the exact solution, nested meshes, `ssprk104`.', '',
        '| problem | order | triangles | steps | L2 error | observed | needed | met |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |', *orders, '',
        '## Two tests and their mutations', '',
        '| test | as it is | mutation | with the mutation | met |',
        '| --- | --- | --- | --- | --- |', *guards, '', ''])


def seconds_per_rhs(name):
    """Best of five batches on this process's cores, on the deck's initial state."""
    with tempfile.TemporaryDirectory() as work:
        c = parity.Parity(name, 1, work)
        u, _, meta = c.reference()
    import jax
    u = jax.numpy.asarray(u)
    f = parity._compiled()

    def batch(n):
        start = time.perf_counter()
        for _ in range(n):
            f(c.disc['jax'], u, meta['time'], c.system).block_until_ready()
        return (time.perf_counter() - start) / n
    batch(1)                                      # compile
    n = max(3, int(1.0 / batch(3)))
    return min(batch(n) for _ in range(5))


def timed(name, cores):
    r = subprocess.run(['taskset', '-c', f'0-{cores - 1}', sys.executable, '-m',
                        'apollo.verify.gate_g1', '--time', name],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'timing {name} failed:\n{r.stderr}')
    return float(r.stdout)


def baseline(path):
    with open(path) as fh:
        d = json.load(fh)
    return d['provenance']['cpu'], {c['name']: c['summary']['s_per_rhs'] for c in d['cases']}


def timings(cpp_here):
    load, cores = os.getloadavg()[0], len(os.sched_getaffinity(0))
    measured = [baseline(BASELINE)] + ([baseline(cpp_here)] if cpp_here else [])
    rows = []
    for name, theirs, _ in SYSTEMS:
        one, every = timed(name, 1), timed(name, cores)
        rows.append(f'| {name} | ' + ' | '.join(f'{t[theirs] * 1e3:.1f}' for _, t in measured)
                    + f' | {one * 1e3:.1f} | {every * 1e3:.1f} | '
                    f'{measured[-1][1][theirs] / one:.1f} |')
    block = provenance.gather({'gate': 'G1'}, backend.get('jax').zeros(1))
    provenance.stamp({'gate': 'G1'}, block)       # complete, and float64
    heads = ['C++, committed baseline'] + ['C++, this machine'] * bool(cpp_here)
    text = [TIMINGS, '', 'Milliseconds per right-hand side at P1; the C++ on one core. The ratio is '
            f'"{heads[-1]}" over the new core on one core.', '',
            '| deck | ' + ' | '.join(heads) + f' | new, 1 core | new, {cores} cores | ratio |',
            '| --- ' * (len(heads) + 4) + '|', *rows, '',
            f'- C++ committed baseline: {measured[0][0]}']
    if cpp_here:
        text.append(f'- C++ on this machine: {measured[1][0]}')
    elif measured[0][0] not in block['device']:
        text.append('- **The baseline is from another CPU: the ratio compares two machines.**')
    text += [f'- load average when the timing began: {load:.2f}'
             + ('' if load < 0.6 else ' — **the machine was not idle**')]
    text += [f'- {k}: {json.dumps(v) if isinstance(v, dict) else v}' for k, v in block.items()
             if k != 'configuration_hash']
    return '\n'.join(text) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--cpp-here')
    ap.add_argument('--time', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.time:
        print(seconds_per_rhs(a.time))
        return 0
    if a.check:
        with open(OUT) as fh:
            old = fh.read().split(TIMINGS)[0]
        changed = list(difflib.unified_diff(old.splitlines(), evidence(a.jobs).splitlines(),
                                            'committed', 'regenerated', lineterm=''))
        print('\n'.join(changed) or 'the evidence is reproduced')
        return 1 if changed else 0
    clock = timings(a.cpp_here)                   # first, while nothing else runs
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    text = evidence(a.jobs)
    with open(OUT, 'w') as fh:
        fh.write(text + clock)
    print(f'wrote {OUT}')
    return 1 if '**NO**' in text else 0


if __name__ == '__main__':
    sys.exit(main())
