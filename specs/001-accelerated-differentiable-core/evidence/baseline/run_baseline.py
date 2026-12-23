#!/usr/bin/env python3
"""Time the frozen C++ solver on one rank and one thread, with provenance.

This is the "before" number that every speed claim in specification 001 is
measured against. It runs shipped decks with the unmodified binary and reads
PETSc's own event log, so the split between time stepping and right-hand-side
evaluation is PETSc's count and not an estimate.

    python3 run_baseline.py --work /some/scratch/dir --out baseline.json

Three things here were each got wrong once while writing it:

  * ONE THREAD HAS TO BE ASKED FOR. The binary is "one rank" but the BLAS that
    Debian's PETSc links is the pthread build of OpenBLAS, whose idle workers
    spin. The first run of the Maxwell pulse here used 422 CPU-seconds in 146
    wall-seconds, 232 of them system time. OMP_NUM_THREADS=1 and
    OPENBLAS_NUM_THREADS=1 make "one core" true.
  * The solver's own "Advance completed in N seconds" is CPU time summed over
    threads, not wall time. Do not read it as elapsed time.
  * A quiet machine. Timings taken while other jobs share the cores are
    recorded with the load average so that they can be recognised and
    discarded; --max-load refuses to start above a threshold.

Nothing under src/ is touched. Decks are copied into --work and only the copy
of a preprocessed .inp is edited (to shorten the formation run).
"""

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
EX = os.path.join(REPO, 'examples', 'unstructuredDG')

# name, deck directory, deck, mesh, edits to the preprocessed .inp
#
# The formation deck is run for a fixed, short span: its full length is 140 h.
# 7.2e-9 s is about 200 of its 3.57e-11 s steps; the step count actually taken
# is read back from the log, never assumed.
CASES = [
    dict(name='maxwell_pulse', dir='maxwell/circularPulse',
         deck='circularPulse.pin', mesh='square.msh', edits={}),
    dict(name='euler_vortex', dir='euler/isentropicVortex',
         deck='isentropicVortex.pin', mesh='grid2.msh', edits={}),
    dict(name='formation_short', dir='multifluid/rmf_frc/phase3/03-formation',
         deck='formation.pin', mesh='disc.msh',
         edits={'Time': '[0.0, 7.2e-09]', 'Output_files': '1'}),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cpu_model():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def git(*args):
    r = subprocess.run(['git', '-C', REPO] + list(args), capture_output=True, text=True)
    return r.stdout.strip()


def count_cells(msh):
    """(triangles, lines) in a Gmsh 2.2 ASCII mesh."""
    lines = open(msh).read().split('\n')
    i = lines.index('$Elements')
    n = int(lines[i + 1])
    tri = line2 = 0
    for ln in lines[i + 2:i + 2 + n]:
        kind = ln.split()[1]
        tri += kind == '2'
        line2 += kind == '1'
    return tri, line2


def edit_inp(path, edits):
    """Replace `Key = value` lines in a preprocessed deck. Each key must occur
    exactly once at solver level: a silent no-op here would time the wrong
    problem, which is the failure this script exists to avoid."""
    text = open(path).read()
    for key, value in edits.items():
        text, n = re.subn(r'(?m)^(\s*%s\s*=\s*).*$' % re.escape(key),
                          lambda m: m.group(1) + value, text)
        if n != 1:
            raise SystemExit(f'{path}: expected exactly one "{key} =" line, found {n}')
    open(path, 'w').write(text)


def event(log, name):
    """(count, seconds) of one PETSc -log_view event, or (None, None)."""
    m = re.search(r'(?m)^%s\s+(\d+)\s+[\d.]+\s+([\d.eE+-]+)' % re.escape(name), log)
    if not m:
        return None, None
    return int(m.group(1)), float(m.group(2))


def run_case(case, work, binary, repeats):
    src = os.path.join(EX, case['dir'])
    cdir = os.path.join(work, case['name'])
    os.makedirs(cdir, exist_ok=True)
    for name in (case['deck'], case['mesh']):
        shutil.copy(os.path.join(src, name), cdir)

    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, 'scripts'))
    pre = subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'wxinpparse.py'),
                          '-i', case['deck']], cwd=cdir, env=env,
                         capture_output=True, text=True)
    if pre.returncode != 0:
        raise SystemExit(f'preprocessing {case["deck"]} failed:\n{pre.stdout}{pre.stderr}')
    inp = os.path.splitext(case['deck'])[0] + '.inp'
    edit_inp(os.path.join(cdir, inp), case['edits'])

    tri, line2 = count_cells(os.path.join(cdir, case['mesh']))
    text = open(os.path.join(cdir, inp)).read()
    block = int(re.search(r'DataStructure = \[0, dg, (\d+)\]', text).group(1))
    order = int(re.search(r'polynomialOrder = (\d+)', text).group(1))
    nodes = (order + 1) * (order + 2) // 2
    neq = block // nodes

    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PETSC_OPTIONS='-log_view')
    runs = []
    for rep in range(repeats):
        # A fresh run each time: remove the previous run's frames and
        # checkpoint so nothing is resumed or appended to.
        for f in os.listdir(cdir):
            if f.endswith(('.vtu', '.checkpoint', '.meta', '.info', '.log')):
                os.remove(os.path.join(cdir, f))
        load = os.getloadavg()[0]
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        p = subprocess.run([binary, '-i', inp], cwd=cdir, env=env,
                           capture_output=True, text=True)
        wall = time.perf_counter() - t0
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        log = p.stdout + p.stderr
        with open(os.path.join(cdir, f'solver.{rep}.txt'), 'w') as fh:
            fh.write(log)
        if p.returncode != 0:
            raise SystemExit(f'{case["name"]}: solver exited {p.returncode}; see {cdir}')
        for bad in ('NaN', 'Negative pressure', 'Negative density'):
            if bad in log:
                raise SystemExit(f'{case["name"]}: solver reported "{bad}"; see {cdir}')
        steps = log.count('Simulation dt')
        n_step, t_step = event(log, 'TSStep')
        n_rhs, t_rhs = event(log, 'TSFunctionEval')
        if not n_step or not n_rhs:
            raise SystemExit(f'{case["name"]}: no TSStep/TSFunctionEval in the PETSc log')
        dts = re.findall(r'Simulation dt = (\S+)', log)
        runs.append(dict(
            load_before=round(load, 2), wall_s=round(wall, 3),
            user_s=round(r1.ru_utime - r0.ru_utime, 3),
            sys_s=round(r1.ru_stime - r0.ru_stime, 3),
            ts_steps=n_step, ts_step_s=t_step, rhs_calls=n_rhs, rhs_s=t_rhs,
            monitor_lines=steps, dt_first=float(dts[0]), dt_last=float(dts[-1])))
        print(f'  {case["name"]} run {rep}: {n_step} steps, {n_rhs} RHS in '
              f'{t_rhs:.2f} s, wall {wall:.1f} s, load {load:.2f}', flush=True)

    best = min(runs, key=lambda r: r['rhs_s'])
    per_rhs = best['rhs_s'] / best['rhs_calls']
    summary = dict(
        triangles=tri, boundary_lines=line2, order=order, nodes_per_element=nodes,
        components=neq, unknowns=tri * nodes * neq,
        steps=best['ts_steps'], rhs_per_step=best['rhs_calls'] / best['ts_steps'],
        s_per_step=best['ts_step_s'] / best['ts_steps'],
        s_per_rhs=per_rhs,
        us_per_element_rhs=1e6 * per_rhs / tri,
        ns_per_unknown_rhs=1e9 * per_rhs / (tri * nodes * neq),
        rhs_fraction_of_step=best['rhs_s'] / best['ts_step_s'],
        rhs_s_spread=[round(min(r['rhs_s'] for r in runs), 3),
                      round(statistics.median(r['rhs_s'] for r in runs), 3),
                      round(max(r['rhs_s'] for r in runs), 3)])
    return dict(name=case['name'], deck=os.path.join(case['dir'], case['deck']),
                mesh=case['mesh'], edits=case['edits'], best_of=repeats,
                summary=summary, runs=runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True, help='scratch directory for the runs')
    ap.add_argument('--out', required=True, help='JSON results file to write')
    ap.add_argument('--binary', default=os.path.join(REPO, 'src', 'build-opt', 'apollo'))
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--only', action='append', help='case name; may be repeated')
    ap.add_argument('--max-load', type=float, default=0.5,
                    help='refuse to start when the 1-minute load average is above this')
    a = ap.parse_args()

    if not (os.path.isfile(a.binary) and os.access(a.binary, os.X_OK)):
        raise SystemExit(f'no solver at {a.binary}; build it first')
    load = os.getloadavg()[0]
    if load > a.max_load:
        raise SystemExit(f'1-minute load average is {load:.2f} > {a.max_load}: something '
                         'else is using this machine and the timings would not mean '
                         'one core. Wait, or raise --max-load and say so in the report.')
    os.makedirs(a.work, exist_ok=True)

    banner = subprocess.run([a.binary, '-h'], capture_output=True, text=True)
    prov = dict(
        date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        repo_commit=git('rev-parse', 'HEAD'),
        src_tree_clean=(git('status', '--porcelain', '--', 'src') == ''),
        binary=os.path.relpath(a.binary, REPO), binary_sha256=sha256(a.binary),
        binary_banner=next((ln.strip() for ln in (banner.stdout + banner.stderr).splitlines()
                            if ln.startswith('Apollo ') and 'built' in ln), 'unknown')[:200],
        cpu=cpu_model(), cores=os.cpu_count(), machine=platform.machine(),
        kernel=platform.release(),
        threads='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1', ranks=1,
        petsc_options='-log_view', command=' '.join(sys.argv))

    results = []
    for case in CASES:
        if a.only and case['name'] not in a.only:
            continue
        results.append(run_case(case, a.work, a.binary, a.repeats))

    with open(a.out, 'w') as fh:
        json.dump(dict(provenance=prov, cases=results), fh, indent=1)
        fh.write('\n')
    print(f'\nwrote {a.out}')
    for r in results:
        s = r['summary']
        print(f'{r["name"]:16s} {s["triangles"]:6d} tri x {s["nodes_per_element"]} nodes x '
              f'{s["components"]:2d} comp: {1e3 * s["s_per_rhs"]:8.2f} ms/RHS  '
              f'{s["us_per_element_rhs"]:6.2f} us/element-RHS  '
              f'{1e3 * s["s_per_step"]:8.2f} ms/step ({s["rhs_per_step"]:.0f} RHS/step)')


if __name__ == '__main__':
    main()
