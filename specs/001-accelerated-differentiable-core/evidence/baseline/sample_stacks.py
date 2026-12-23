#!/usr/bin/env python3
"""Where the unmodified C++ solver spends its time, by sampling its call stack.

    python3 sample_stacks.py <preprocessed.inp> --work DIR --out stacks.json
                             [--samples 80] [--interval 1.0] [--skip 5.0]

Why sampling with gdb and not a profiler: the optimized build is compiled with
`-march=native`, and on an AVX-512 machine valgrind 3.22 stops at the first
such instruction ("Unrecognised instruction", in the deck parser, before the
solver has started). `perf` is not installed in the development container. gdb
needs neither a rebuild nor a special flag, so nothing under `src/` and nothing
about the binary changes: the program that is sampled is the program that was
timed.

The run is started normally (one rank, one thread), left alone for `--skip`
seconds so that start-up is not sampled, then stopped `--samples` times and
asked for a backtrace. Two tables come out:

  self       the function the program counter was in
  inclusive  every function that was somewhere on the stack

A sample is a point estimate: with N samples a share p is known to about
sqrt(p(1-p)/N), so 80 samples give +-5 points at 50 %. The table prints that.
"""

import argparse
import collections
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
FRAME = re.compile(r'^#(\d+)\s+(?:0x[0-9a-f]+ in )?(.+?) \(.*?\)(?: from (\S+))?', re.M)


def short(name):
    """Drop template arguments and parameter lists so a row fits on a line."""
    name = re.sub(r'<[^<>]*>', '', name)
    name = re.sub(r'<[^<>]*>', '', name)
    return name.split('(')[0].strip()


def backtrace(pid):
    r = subprocess.run(['gdb', '-p', str(pid), '-batch', '-nx', '-ex', 'bt'],
                       capture_output=True, text=True, timeout=120)
    frames = []
    for m in FRAME.finditer(r.stdout):
        fn = short(m.group(2))
        lib = os.path.basename(m.group(3)) if m.group(3) else ''
        frames.append((fn, lib))
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('inp', help='a preprocessed deck (.inp); its mesh must sit beside it')
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--binary', default=os.path.join(REPO, 'src', 'build-opt', 'apollo'))
    ap.add_argument('--samples', type=int, default=80)
    ap.add_argument('--interval', type=float, default=1.0)
    ap.add_argument('--skip', type=float, default=5.0)
    a = ap.parse_args()
    if shutil.which('gdb') is None:
        raise SystemExit('gdb is not installed')

    os.makedirs(a.work, exist_ok=True)
    src = os.path.dirname(os.path.abspath(a.inp))
    for f in os.listdir(src):
        if f.endswith(('.inp', '.msh')):
            shutil.copy(os.path.join(src, f), a.work)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    log = open(os.path.join(a.work, 'run.log'), 'w')
    proc = subprocess.Popen([a.binary, '-i', os.path.basename(a.inp)], cwd=a.work, env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    stacks = []
    try:
        time.sleep(a.skip)
        for _ in range(a.samples):
            if proc.poll() is not None:
                break
            fr = backtrace(proc.pid)
            if fr:
                stacks.append(fr)
            time.sleep(a.interval)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    if len(stacks) < 20:
        raise SystemExit(f'only {len(stacks)} samples: the run ended before it could be '
                         f'sampled; give it a longer end time')

    n = len(stacks)
    self_ = collections.Counter()
    incl = collections.Counter()
    for fr in stacks:
        fn, lib = fr[0]
        self_[f'{fn}  [{lib}]' if lib else fn] += 1
        for name in {f for f, _ in fr}:
            incl[name] += 1

    def table(counter, top):
        rows = []
        for name, c in counter.most_common(top):
            p = c / n
            rows.append(dict(function=name, share=p, plus_minus=math.sqrt(p * (1 - p) / n)))
        return rows

    out = dict(samples=n, deck=os.path.basename(a.inp), binary=os.path.relpath(a.binary, REPO),
               interval_s=a.interval, threads='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1',
               date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               self=table(self_, 25), inclusive=table(incl, 40))
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')
    for title, rows in (('self', out['self'][:14]), ('inclusive', out['inclusive'][:22])):
        print(f'\n{title} ({n} samples)')
        for r in rows:
            print(f'  {100 * r["share"]:5.1f} % +-{100 * r["plus_minus"]:4.1f}   {r["function"][:100]}')
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
