#!/usr/bin/env python3
"""Gate G2 review: the memory a cost estimate names, against what the system sees.

    python3 specs/001-accelerated-differentiable-core/gates/G2/memory.py [deck ...]

apollo.config.estimate takes `memory_bytes` from the compiler's own account of a
compiled run (arguments, results and what it needs in between). The milestone's
report says that number was never compared with a measurement. This compiles the
program of the first frame as the estimate does, then lets it run once and reads
from /proc how far the resident memory of the process rose while it ran. The
arguments are in memory before the run begins, so the rise is to be compared
with the results and the temporaries, not with the whole. What the process
holds before the run begins (the libraries, the compiler's work, the problem)
is printed beside it: the estimate does not count that, and says so.

On a CPU only. What a GPU holds for the same program is not measured here.
Each deck is measured in a process of its own.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)


def resident():
    """(resident memory now, its highest value since the last reset), bytes."""
    with open('/proc/self/status') as fh:
        v = dict(ln.split(':', 1) for ln in fh)
    return int(v['VmRSS'].split()[0]) * 1024, int(v['VmHWM'].split()[0]) * 1024


def one(name):
    from apollo.config import estimate
    from apollo.core import backend, driver
    from apollo.verify import costs
    p = costs.shortened(name)
    jnp = backend.get('jax')
    e = estimate.estimate(p, probe_seconds=0.2)
    loop, u, t0 = p.loop, jnp.asarray(p.u0), p.loop.times[0]
    steps = driver.steps_for(loop.times[1] - t0, e.dt)
    dt = (loop.times[1] - t0) / steps
    compiled = driver._compiled(loop.integrator, steps).lower(p.disc, p.system, u, t0, dt, dt).compile()
    m = compiled.memory_analysis()
    with open('/proc/self/clear_refs', 'w') as fh:      # the highest value starts again from here
        fh.write('5')
    before, _ = resident()
    out = compiled(p.disc, p.system, u, t0, dt, dt)
    for leaf in (out if isinstance(out, (tuple, list)) else [out]):
        getattr(leaf, 'block_until_ready', lambda: None)()
    _, highest = resident()
    return dict(deck=name, triangles=int(len(p.mesh.area)), unknowns=int(p.u0.size),
                steps_in_the_program=int(steps), estimate_memory_bytes=int(e.memory_bytes),
                arguments=int(m.argument_size_in_bytes), results=int(m.output_size_in_bytes),
                temporaries=int(m.temp_size_in_bytes), resident_before=before,
                rise_while_it_ran=highest - before)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--one':
        print(json.dumps(one(sys.argv[2])))
        return
    names = sys.argv[1:] or ['advection', 'pulse', 'vortex', 'formation']
    print('| deck | unknowns | estimate | of which arguments | results + temporaries | resident '
          'before the run | rise of resident memory while it ran | rise / (results + temporaries) '
          '| rise / estimate |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name in names:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', name],
                           capture_output=True, text=True, cwd=REPO)
        if r.returncode:
            print(f'| {name} | failed: {r.stderr.strip().splitlines()[-1][:120]} |')
            continue
        d = json.loads(r.stdout.strip().splitlines()[-1])
        rest = d['results'] + d['temporaries']
        mb = lambda b: f'{b / 1e6:.1f} MB'      # noqa: E731
        print(f"| {name} | {d['unknowns']} | {mb(d['estimate_memory_bytes'])} | "
              f"{mb(d['arguments'])} | {mb(rest)} | {mb(d['resident_before'])} | "
              f"{mb(d['rise_while_it_ran'])} | "
              f"{d['rise_while_it_ran'] / rest:.2f} | "
              f"{d['rise_while_it_ran'] / d['estimate_memory_bytes']:.2f} |")


if __name__ == '__main__':
    main()
