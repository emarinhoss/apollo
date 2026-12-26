"""Gate G3 review: the milestone's quoted numbers, computed again from its files.

    python3 specs/001-accelerated-differentiable-core/gates/G3/review/traced.py [OUT.json]

Reads the result files of gates/G3/results, the window and the two baseline
files, and the history of the branch. It uses none of the milestone's code:
what gates/G3-evidence.md and the notes say is written here as a number, and
beside it what this program gets from the same files by its own arithmetic.
Exit status 1 if one of them is not found again.

It also works out what the milestone's files say and its documents do not:
where the minutes of the timed runs go, how many right-hand sides each code
evaluates, and the time over the comparison window alone.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
SPEC = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core')
RESULTS = os.path.join(SPEC, 'gates', 'G3', 'results')
WINDOW = 'specs/001-accelerated-differentiable-core/evidence/formation/window.json'
PERIOD, TO = 1 / 7.95e5, 1.73

ROWS, BAD = [], []


def load(*path):
    with open(os.path.join(RESULTS, *path)) as fh:
        return json.load(fh)


def said(what, quoted, found, tolerance=0.0):
    """One quoted number against what is found; `tolerance` is the rounding of the quote."""
    same = (quoted == found) if isinstance(quoted, (str, bool)) else abs(quoted - found) <= tolerance
    ROWS.append({'what': what, 'quoted': quoted, 'found': found, 'found_again': bool(same)})
    if not same:
        BAD.append(what)
    print(f'{"same " if same else "NOT  "} {what}: quoted {quoted}, found {found}')


def also(what, found):
    ROWS.append({'what': what, 'found': found})
    print(f'      {what}: {found}')


def git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def minutes_to(run, periods):
    seconds = run['frame_seconds']
    times = np.linspace(0, run['end'], run['frames'] + 1)[:len(seconds)]
    return float(np.interp(periods * PERIOD, times, np.cumsum(seconds))) / 60


def the_order_of_the_commits():
    first = git('log', '--diff-filter=A', '--format=%H', '--', WINDOW).split()[-1]
    said('the window was first committed in', '17fb427', first[:7])
    said('times the window file was changed after that', 0, len(git('log', '--format=%H', '--', WINDOW).split()) - 1)
    rule = git('log', '--diff-filter=A', '--format=%H', '--',
               'specs/001-accelerated-differentiable-core/evidence/formation/WINDOW.md').split()[-1]
    said('the rule for the window was committed before the window',
         True, subprocess.run(['git', 'merge-base', '--is-ancestor', rule, first + '^'], cwd=REPO).returncode == 0)
    then = git('show', f'{rule}:specs/001-accelerated-differentiable-core/evidence/formation/WINDOW.md')
    said('the rule as first committed says twice the difference of the two steps, and frame 6',
         True, 'twice the largest' in then and 'frame 6' in then)
    for path in sorted(glob.glob(os.path.join(RESULTS, 'T305', 'compare-*.json'))):
        rel = os.path.relpath(path, REPO)
        sha = git('log', '--diff-filter=A', '--format=%H', '--', rel).split()[-1]
        after = subprocess.run(['git', 'merge-base', '--is-ancestor', first, sha + '^'], cwd=REPO).returncode == 0
        said(f'{os.path.basename(path)} ({sha[:7]}) was committed after the window', True, after)
    # no file that holds a frame of the core beside the solver's is older than the window
    older = [p for p in git('ls-tree', '-r', '--name-only', first + '^').split('\n')
             if '/T305/' in p and ('compare' in p or 'run-' in p or 'cfl' in p)]
    said('result files of a core run of this deck in the tree before the window', 0, len(older))


def the_comparisons():
    with open(os.path.join(REPO, WINDOW)) as fh:
        w = json.load(fh)
    said('the factor of the window', 2.0, w['factor'])
    said('the last frame of the window', 6, w['last'])
    solver = {f['frame']: f for f in load('T305', 'solver.json')['frames']}
    worst = 0.0
    for f in w['frames']:
        mine = [2.0 * e for e in solver[f['frame']]['step_error']]
        worst = max(worst, max(abs(a - b) for a, b in zip(mine, f['tolerance'])))
    said('the tolerances of the window are twice the step errors of solver.json: largest difference', 0.0, worst)
    floors = min(min(v) for f in w['frames'] for v in solver[f['frame']]['over_the_floors'].values())
    said('least density or pressure of the solver over its floor, frames 1 to 6', 48, int(floors), 0)
    quoted = {'compare-run-L4': [0.815, 0.701, 0.692, 0.637, 0.680, 0.641],
              'compare-run-T4': [0.815, 0.701, 0.692, 0.637, 0.680, 0.641],
              'compare-run-cpu': [0.815, 0.701, 0.692, 0.637, 0.680, 0.641],
              'compare-larger-L4': [1.438, 0.888, 0.741, 0.637, 0.680, 0.641]}
    for name, shares in quoted.items():
        rows = load('T305', name + '.json')
        for r, q, f in zip(rows, shares, w['frames']):
            mine = max(d / t for d, t in zip(r['difference'], f['tolerance']) if t > 0)
            if name != 'compare-larger-L4' or r['frame'] == 1:
                said(f'{name}, frame {r["frame"]}: largest difference over the tolerance', q, round(mine, 3), 0.0005)
            if r['within'] != (mine <= 1):
                BAD.append(f'{name} frame {r["frame"]}: within is {r["within"]}')
    one, two, three = (load('T305', f'compare-run-{n}.json') for n in ('L4', 'T4', 'cpu'))
    spread = max(abs(a / b - 1) for x, y in ((one, two), (one, three)) for r, s in zip(x, y)
                 for a, b in zip(r['difference'], s['difference']) if b > 0)
    also('the 108 differences of the L4 run against those of the T4 and CPU runs, largest relative difference', spread)
    own = load('T305', 'compare-solver-steps-T4.json')
    also('the core with the solver\'s own integrator and step: largest difference over the tolerance',
         max(r['worst_share'] for r in own))
    also('and over the size of the component', max(max(r['difference']) for r in own))
    rhs = load('T305', 'rhs.json')
    said('one right-hand side at each frame of the window, over its terms: largest', 2.4e-15,
         max(max(r['numpy'], r['jax']) for r in rhs), 0.05e-15)
    # what an exact core would show: the solver's error is 4/3 of its step difference
    also('what a core with no time error would show against a second-order solver, of the tolerance', (4 / 3) / 2)


def the_timings():
    quoted = {'run-L4-jax0.12.2': (75.8, 101765), 'run-L4-larger-jax0.12.2': (20.5, 17068),
              'run-T4-jax0.11.1': (291.4, 101065), 'run-cpu-jax0.12.2': (1409.1, 101327)}
    runs = {}
    for name, (minutes, steps) in quoted.items():
        r = runs[name] = load('T305', name + '.json')
        said(f'{name}: minutes to 1.73 periods', minutes, round(minutes_to(r, TO), 1), 0.05)
        said(f'{name}: steps', steps, r['steps'])
        also(f'{name}: minutes at 1.67 periods, at 1.75, and for the six intervals of the window',
             [round(minutes_to(r, 20 / 12), 1), round(sum(r['frame_seconds']) / 60, 1),
              round(sum(r['frame_seconds'][:7]) / 60, 1)])
        also(f'{name}: on {r["hardware"]}, {r["cores"]} cores, JAX {r["versions"]["jax"]}, commit {r["commit"][:7]}, '
             f'refusals {r["refusals"]}, scalings', r['limited'])
    base = {}
    for name, minutes, each in (('container-4core-xeon', 827, 0.814),
                                ('container-4core-xeon-2.3GHz-clean-src', 560, 0.551)):
        with open(os.path.join(SPEC, 'evidence', 'baseline', 'results', name + '.json')) as fh:
            b = json.load(fh)
        case, = (c for c in b['cases'] if c['name'] == 'formation_short')
        n = round(TO * PERIOD / case['runs'][0]['dt_first'])
        base[name] = case['summary']['s_per_step'] * n / 60
        said(f'the C++ solver, {b["provenance"]["cpu"]}: steps to 1.73 periods', 60916, n)
        said(f'the C++ solver, {b["provenance"]["cpu"]}: seconds a step', each, round(case['summary']['s_per_step'], 3), 0.0005)
        said(f'the C++ solver, {b["provenance"]["cpu"]}: minutes, calculated', minutes, round(base[name]), 0.5)
        also(f'the C++ solver, {b["provenance"]["cpu"]}: steps it was measured over, and right-hand sides a step',
             [case['summary']['steps'], case['summary']['rhs_per_step']])
    l4, cpu = runs['run-L4-jax0.12.2'], runs['run-cpu-jax0.12.2']
    fast, slow = base['container-4core-xeon-2.3GHz-clean-src'], base['container-4core-xeon']
    also('the L4 run against the C++ figure of the 2.3 GHz machine, and of the 2.1 GHz one: times faster',
         [round(fast / minutes_to(l4, TO), 1), round(slow / minutes_to(l4, TO), 1)])
    also('the CPU run on four cores against the C++ figure of the same processor on one: times slower',
         round(minutes_to(cpu, TO) / fast, 2))
    also('SC-005 asks for 20 times the 13.8 hours: minutes', round(13.8 * 60 / 20, 1))
    also('right-hand sides to 1.73 periods: the solver (5 a step), the core (10 a step, kept steps only), ratio',
         [5 * 60916, 10 * l4['steps'], round(10 * l4['steps'] / (5 * 60916), 2)])
    # where the L4's minutes go; the file has the steps of the intervals 1 to 6 and of the last
    n, s = {int(k): v for k, v in l4['frame_steps'].items()}, l4['frame_seconds']
    each = s[1] / n[1]
    kept = each * l4['steps'] / 60
    beyond = [s[i] - each * n[i] for i in range(2, 7)]
    whole = sum(s) / 60
    also('the L4 run: intervals whose number of steps the file has', sorted(n))
    also('the L4 run: seconds a step in its first interval', round(each, 5))
    also('the L4 run: seconds beyond their steps of the intervals 2 to 6, each with a new number of steps',
         [round(b, 1) for b in beyond])
    also('the L4 run to 1.75 periods: minutes in all, of the kept steps at that rate, and the rest '
         '(compiling again, and attempts thrown away)', [round(whole, 1), round(kept, 1), round(whole - kept, 1)])
    also('if each of the 20 later intervals and each of the 4 refusals compiled once: minutes of compiling',
         round(24 * float(np.mean(beyond)) / 60, 1))
    also('the L4 run: minutes of its last four intervals, of 21', round(sum(s[18:]) / 60, 1))
    said('41 minutes at the plan\'s 67,700 steps ask for seconds a step', 0.036, round(41 * 60 / 67700, 3), 0.0005)
    also('41 minutes at the steps this run took ask for seconds a step, with nothing else in them',
         round(41 * 60 / l4['steps'], 4))


def the_other_tasks():
    for card, q in (('NVIDIA-L4-jax0.12.2', {'pulse': 1.26, 'formation-first-frame': 1.04}),
                    ('Tesla-T4-jax0.11.1', {'pulse': 1.06, 'formation-first-frame': 1.02})):
        for case, score in q.items():
            r = load('T301', f'runs-{card}.json')[case]
            said(f'T301 {card} {case}: seconds taken over estimated', score, round(r['score']['seconds'], 2), 0.005)
            also(f'T301 {card} {case}: memory estimated and the card\'s own peak, MB',
                 [round(r['memory']['estimated_bytes'] / 1e6), round(r['memory']['device_peak_bytes'] / 1e6)])
    # T302: every difference between two devices is within twice what rounding does to the same
    # case. The note reads `devices` against `rounding-run`, which goes through the driver as it
    # does, and against `rounding`, one compiled loop, where there is no such run.
    through, loop = ({(r['case'], r['steps']): r for r in load('T302', name + '.json')['rows']}
                     for name in ('rounding-run-T4', 'rounding-T4'))
    for r in load('T302', 'devices-T4.json')['rows']:
        key = (r['case'], r['steps'][0])
        if key not in through and key not in loop:
            also(f'T302 {r["case"]}, {key[1]} steps: CPU against T4, no rounding of that length', r['over_the_size'])
            continue
        measure = (through.get(key) or loop[key])['over_the_size']
        said(f'T302 {r["case"]}, {key[1]} steps: CPU against T4 {r["over_the_size"]:.1e} is within twice '
             f'what rounding does ({measure:.1e})', True, r['over_the_size'] <= 2 * measure)
        also(f'T302 {r["case"]}, {key[1]} steps: CPU against T4 over what rounding does', round(r['over_the_size'] / measure, 2))
        if key in through and key in loop:
            also(f'T302 {r["case"]}, {key[1]} steps: the two measures of rounding, through the driver (each set '
                 'of signs) and in one loop', [through[key]['each'], loop[key]['over_the_size']])
    for name in ('threads-four-cores', 'threads-two-cores'):
        said(f'T302 {name}: every case identical', True, all(r['identical'] for r in load('T302', name + '.json')['rows']))
    for name in ('batch-T4', 'batch-cpu'):
        rows = load('T302', name + '.json')['rows']
        said(f'T302 {name}: the position in a batch never matters', True, all(r['position_identical'] for r in rows))
        also(f'T302 {name}: a member in a batch against itself alone, largest difference',
             max(r['over_the_size'] for r in rows))
    gap = next(r for r in load('T302', 'devices-T4.json')['rows'] if r['case'] == 'gap')
    said('T302 gap: CPU against T4 after 145 steps', 9.1e-4, gap['over_the_size'], 0.05e-4)
    lim = load('T304', 'limited.json')
    said('T304 limited: steps', 2830, lim['steps'])
    said('T304 limited: scalings', 1424411, lim['limited'])
    said('T304 limited: least electron pressure, Pa', 1.3e-4, lim['least_electron_pressure'], 0.05e-4)
    said('T304 limited: greatest electron speed over c0', 3.05, round(lim['greatest_electron_speed_over_c0'], 2), 0.005)
    said('T304 limited: frames in which it does nothing, of 60', 35,
         sum(1 for f in lim['frames'][1:] if f['limited'] == 0))
    said('T304 limited: frames in which electrons are above c0, of 61', 52,
         sum(1 for f in lim['frames'] if f['electrons']['max_speed_over_c0'] > 1))
    also('T304 limited: the status its record has', lim['status'])
    un = load('T304', 'unlimited.json')
    also('T304 unlimited: status, last frame at, and why', [un['status'], un['frames'][-1]['t'], (un['reason'] or '')[:200]])
    for card, before, after in (('NVIDIA-L4-jax0.12.2', (0.0512, 0.0522), (0.0302, 0.0305)),):
        rows = [r for r in load('T306', f'estimate-{card}.json') if 'formation' in r['deck']]
        for core, (lo, hi) in (('before', before), ('after', after)):
            s = sorted(r['seconds_per_step'] for r in rows if r['core'] == core)
            said(f'T306 {card} {core}: least seconds a step', lo, round(s[0], 4), 0.00005)
            said(f'T306 {card} {core}: greatest seconds a step', hi, round(s[-1], 4), 0.00005)
    seen = missed = 0
    for path in glob.glob(os.path.join(RESULTS, '*', 'mutations*.json')) + glob.glob(
            os.path.join(RESULTS, 'mutations', '*.json')):
        with open(path) as fh:
            for name, r in json.load(fh).items():
                if not name.startswith('control'):
                    seen, missed = seen + (r['exit'] != 0), missed + (r['exit'] == 0)
    said('mutations seen', 76, seen)
    said('mutations not seen', 0, missed)


def main():
    the_order_of_the_commits()
    the_comparisons()
    the_timings()
    the_other_tasks()
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as fh:
            json.dump({'commit': git('rev-parse', 'HEAD').strip(), 'rows': ROWS, 'not_found_again': BAD}, fh, indent=1)
    print(f'{sum(1 for r in ROWS if "quoted" in r)} quoted numbers, {len(BAD)} not found again')
    sys.exit(1 if BAD else 0)


if __name__ == '__main__':
    main()
