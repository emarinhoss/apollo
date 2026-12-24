#!/usr/bin/env python3
"""Does a run pay again for the loop its estimate compiled?

    python3 compile_reuse.py --root CHECKOUT --out results/<device>-compile-reuse.json

`python3 -m apollo run` makes its estimate and then runs, in one process. The
estimate compiles the loop of the run's first interval, to read the memory it
needs, and adds the time that took to the time it estimates. This file times
the first call of that loop, and two calls after it, in three situations, each
in a process of its own:

    after the estimate    the loop of the first interval, as a run finds it
    after the estimate    a loop one step longer, which the estimate never saw
    with no estimate      the loop of the first interval

What a first call costs more than the calls after it is what compiling cost
that call. If the first row's is near nothing while the other two are near
what the estimate counted for the compiler, the run used the estimate's loop
again, and the estimate counted a cost the run's own clock never sees.

It has no bar and gives no verdict. The deck is the Maxwell pulse. The last
line is `REUSE DONE <file>` or `REUSE FAILED <why>`.
"""

import argparse
import json
import os
import subprocess
import sys
import time

PULSE = 'examples/unstructuredDG/maxwell/circularPulse/circularPulse.pin'
CALLS = 3


def measure(root, deck, order):
    """One process's rows. `order` is 'estimate first' or 'no estimate'."""
    sys.path.insert(0, root)
    from apollo.config import estimate as est
    from apollo.core import backend, driver, timestep
    from apollo.tools import runs

    jnp = backend.get('jax')
    p = runs._problem(os.path.join(root, deck), None)[0]
    loop = p.loop
    u, t0 = jnp.asarray(p.u0), loop.times[0]
    target = loop.safety * float(timestep.bound(p.disc, u, t0, p.system, loop.cfl))
    counts = [driver.steps_for(b - a, target) for a, b in zip(loop.times, loop.times[1:])]
    dt = (loop.times[1] - t0) / counts[0]
    device, cores = est.here(u)
    out = {'device': device, 'cores': cores, 'steps_of_the_first_interval': counts[0], 'rows': []}

    def clock(n, what):
        advance = driver._compiled(loop.integrator, n)
        seconds = []
        for _ in range(CALLS):
            start = time.perf_counter()
            advance(p.disc, p.system, u, t0, dt, dt).block_until_ready()
            seconds.append(time.perf_counter() - start)
        out['rows'].append({'what': what, 'steps': n, 'seconds': seconds,
                            'first_call_costs_more': seconds[0] - min(seconds[1:])})

    if order == 'estimate first':
        start = time.perf_counter()
        e = est.estimate(p)
        out['estimate'] = {'took_seconds': time.perf_counter() - start, 'seconds': e.seconds,
                           'seconds_per_step': e.seconds_per_step, 'steps': e.steps,
                           'seconds_for_the_compiler': e.seconds - e.seconds_per_step * e.steps}
        clock(counts[0], 'after the estimate, the loop of the first interval')
        clock(counts[0] + 1, 'after the estimate, a loop one step longer')
    else:
        clock(counts[0], 'with no estimate, the loop of the first interval')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--root', default=os.path.abspath(os.path.join(here, '..', '..', '..', '..')),
                    help='the checkout whose core runs (default: the one this file is in)')
    ap.add_argument('--deck', default=PULSE, help='relative to the checkout (default: the pulse deck)')
    ap.add_argument('--out')
    ap.add_argument('--one-process', choices=['estimate first', 'no estimate'], help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.one_process:
        print(json.dumps(measure(a.root, a.deck, a.one_process), allow_nan=False))
        return 0
    if not a.out:
        ap.error('--out is required')

    parts = {}
    for order in ('estimate first', 'no estimate'):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--root', a.root,
                            '--deck', a.deck, '--one-process', order],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f'REUSE FAILED the process "{order}" ended with status {r.returncode}: '
                  f'{(r.stderr or r.stdout)[-400:]}')
            return 1
        parts[order] = json.loads(r.stdout.strip().splitlines()[-1])
        for row in parts[order]['rows']:
            print('%-52s %4d steps: %s s; the first costs %.2f s more'
                  % (row['what'], row['steps'], ', '.join('%.2f' % s for s in row['seconds']),
                     row['first_call_costs_more']), flush=True)
    counted = parts['estimate first']['estimate']['seconds_for_the_compiler']
    print(f'the estimate counted {counted:.2f} s for the compiler')
    commit = subprocess.run(['git', '-C', a.root, 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump({'commit': commit, 'deck': a.deck, 'command': ' '.join(sys.argv),
                   'date_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **parts},
                  fh, indent=1, allow_nan=False)
    print(f'REUSE DONE {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
