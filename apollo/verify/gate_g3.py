"""Regenerate the evidence for Gate G3.

    python3 -m apollo.verify.gate_g3 [--check]

Writes specs/001-accelerated-differentiable-core/gates/G3-evidence.md. The
first part is computed here: the gas that expands into a near vacuum, and the
two forms of the operator against each other. The rest is read from the result
files in gates/G3/results, which the commands named in them wrote on the
machines named in them; and from the history of the branch, which says what was
committed first. `--check` does all of that again, compares it with the
committed file and writes nothing.
"""

import argparse
import difflib
import glob
import json
import os
import subprocess
import sys

import numpy as np

from apollo.core import dg, driver
from apollo.tests import test_limiter as gas
from apollo.verify import independence, parity
from apollo.verify.oracle import REPO, require_history

SPEC = 'specs/001-accelerated-differentiable-core'
RESULTS = os.path.join(REPO, SPEC, 'gates', 'G3', 'results')
OUT = os.path.join(REPO, SPEC, 'gates', 'G3-evidence.md')
WINDOW = f'{SPEC}/evidence/formation/window.json'
CORE_IN_PERIODS = 1.73                  # where the solver's own run ends (known-issues 19)
PERIOD = 1 / 7.95e5


def load(*path):
    with open(os.path.join(RESULTS, *path)) as fh:
        return json.load(fh)


def every(pattern):
    """[(what the * stood for, the file read)], by name."""
    before, after = os.path.join(RESULTS, pattern).split('*')
    return [(p[len(before):len(p) - len(after)], load(os.path.relpath(p, RESULTS)))
            for p in sorted(glob.glob(os.path.join(RESULTS, pattern)))]


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head),
            *('| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows)]


def near_vacuum():
    rows = []
    for order in (1, 2):
        d, u = gas.into_a_vacuum(order)
        for name in ('none', 'zhang-shu'):
            loop = driver.TimeLoop(times=(0.0, 0.5, 1.0), positivity=name, max_refusals=2)
            try:
                f = list(driver.run(d, gas.GAS, u, loop))[-1]
            except driver.RunFailure as e:
                rows.append((f'P{order}', f'`{name}`', 'refused at the start' if 'at the start' in str(e)
                             else 'refused on the way'))
                continue
            q = gas.everywhere(d, np.asarray(f.u))
            least = min(q[..., 0].min(), gas.GAS.equations[0].pressure(q).min())
            kept = gas.totals(d, np.asarray(f.u))[[0, 4]] / gas.totals(d, u)[[0, 4]] - 1
            rows.append((f'P{order}', f'`{name}`', f'reaches the end, {"positive" if least > 0 else "NEGATIVE"} '
                         f'everywhere; mass and energy kept to 1e-11: {bool(np.abs(kept).max() < 1e-11)}'))
    return ['## T303 — a gas into a near vacuum, computed here', '',
            *table(('order', 'positivity', 'outcome'), rows)]


def two_forms():
    import jax
    c, meshes = independence.configuration('formation')
    p = independence.problems.build(c, meshes)
    u, t = independence.members(p, 2)[1], 1e-7
    held = np.asarray(jax.jit(dg.Cubature.rhs)(p.disc, u, t, p.system))
    plain = np.asarray(jax.jit(lambda d, v: d._rhs(v, t, p.system, jax.numpy, jax.numpy))(p.disc, u))
    size, over = parity.term_size(p.disc, u, t, p.system), np.abs(held - plain).max(axis=(0, 1))
    return ['## T306 — the operator with the component first', '',
            'One right-hand side of the formation deck against the same lines on plain arrays, '
            f'computed here: within 1e-15 of the size of its terms: {bool((over <= 1e-15 * size).all())}.']


def steps():
    out = []
    for card, rows in every('T306/estimate-*.json'):
        decks = list(dict.fromkeys(r['deck'] for r in rows))
        body = []
        for deck in decks:
            for core in ('before', 'after', 'after, no limiter'):
                mine = [r for r in rows if (r['deck'], r['core']) == (deck, core)]
                if mine:
                    s = sorted(r['seconds_per_step'] for r in mine)
                    body.append((deck, core, mine[0]['commit'][:7], ', '.join(f'{x:.4f}' for x in s),
                                 f'{mine[0]["memory_bytes"] / 1e6:.0f}'))
        out += ['', f'Seconds per step on {rows[0]["device"]} ({card}), `python3 -m apollo estimate`:', '',
                *table(('deck', 'core', 'commit', 's per step, each time', 'memory of the loop, MB'), body)]
    return out + forms()


def forms():
    rows = []
    for name, d in every('T306/steps-*.json'):
        for deck, said in d['decks'].items():
            rows += [(name, d['provenance']['repo_commit'][:7], deck, r['form'], f'{r["ms"]:.1f}')
                     for r in said['rows'] if r['kind'] == 'step']
    return ['', 'A step with the operator written in other ways, `evidence/probe/core_pieces.py`:', '',
            *table(('file', 'core', 'deck', 'form', 'ms per step'), rows)]


def short_runs():
    rows = []
    for card, runs in every('T301/runs-*.json'):
        for name, r in runs.items():
            a, m = r['actual'], r['memory']
            rows.append((card, name, a['steps'], f'{a["seconds"]:.1f}', f'{r["score"]["seconds"]:.2f}',
                         f'{m["estimated_bytes"] / 1e6:.0f}', f'{m["device_peak_bytes"] / 1e6:.0f}'))
    return ['## T301 — runs on a GPU against their estimates', '',
            *table(('card', 'case', 'steps', 'seconds', 'taken / estimated', 'memory estimated, MB',
                    "the card's own peak, MB"), rows)]


def independent():
    out = ['## T302 — threads, devices, batch position', '']
    rows = []
    for name, said in every('T302/*.json'):
        for r in said['rows']:
            rows.append((name, r['case'], r['steps'] if isinstance(r['steps'], int) else r['steps'][0],
                         {True: 'yes', False: 'no'}.get(r.get('identical'), ''), f'{r["over_the_size"]:.1e}',
                         {True: 'yes', False: 'no'}.get(r.get('position_identical'), '')))
    return out + table(('file', 'case', 'steps', 'identical', 'largest difference over the size',
                        'the position in a batch: identical'), rows)


def edge():
    rows = []
    for name in ('limited', 'unlimited'):
        d = load('T304', f'{name}.json')
        rows.append((f'`{d["positivity"]}`', d['steps'], d['limited'], f'{d["frames"][-1]["t"]:.3g}',
                     f'{d["least_electron_pressure"]:.1e}',
                     f'{d["greatest_electron_speed_over_c0"]:.2f}', d['reason'] or 'the end time'))
    return ['## T304 — the plasma edge of known-issues 22', '',
            'The C++ solver: NaN at 5.3475e-09 s. The core, to 3.0e-08 s:', '',
            *table(('positivity', 'steps', 'scalings', 'last frame at, s', 'least electron pressure, Pa',
                    'greatest electron speed / c0', 'ended by'), rows)]


def first_commit(path):
    said = subprocess.run(['git', 'log', '--diff-filter=A', '--format=%H %ct', '--', path], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.split('\n')[-2]
    return said.split()


def order_of_commits():
    window, _ = first_commit(WINDOW)
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, 'T305', 'compare-*.json'))):
        path = os.path.relpath(path, REPO)
        sha, _ = first_commit(path)
        before = subprocess.run(['git', 'merge-base', '--is-ancestor', window, sha + '^'],
                                cwd=REPO).returncode == 0
        rows.append((os.path.basename(path), sha[:7], 'after' if before else 'NOT AFTER'))
    changed = subprocess.run(['git', 'log', '--format=%h', '--', WINDOW], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.split()
    return [f'The window, `{WINDOW}`, was committed in {window[:7]} and changed '
            f'{len(changed) - 1} times since. The comparisons:', '',
            *table(('file', 'committed in', 'after the window'), rows)]


def formation():
    with open(os.path.join(REPO, WINDOW)) as fh:
        w = json.load(fh)
    rhs = load('T305', 'rhs.json')
    rows = []
    for name, frames in every('T305/compare-*.json'):
        for r in frames:
            rows.append((name, r['frame'], f'{r["worst_share"]:.3f}', r['worst'],
                         'yes' if r['within'] else 'NO', r['limited']))
    return ['## T305 — the formation run', '', *order_of_commits(), '',
            f'Tolerance: {w["factor"]:g} times the solver\'s own difference between its step and half of it, '
            f'for each component at each of the frames 1 to {w["last"]}. The largest difference, over it:', '',
            *table(('core run', 'frame', 'of the tolerance', 'in', 'within', 'scalings'), rows), '',
            'One right-hand side of the core at each of the solver\'s frames, against the solver\'s, '
            'over the size of its terms (bound 1e-13): largest '
            f'{max(max(r["numpy"], r["jax"]) for r in rhs):.1e}.', '', *largest_cfl(), *timings()]


def largest_cfl():
    out = []
    for name, d in every('T305/cfl-*.json'):
        rows = [(f'{r["cfl"]:.4g}', r.get('steps', ''), f'{r["worst_share"]:.3f}' if 'worst_share' in r else '',
                 r.get('worst', ''), 'yes' if r.get('same') else 'NO', r.get('refused', '')) for r in d['rows']]
        out += [f'The first tenth of a period at larger steps ({name}), against itself at the deck\'s cfl, '
                f'the tolerance being that of frame 1. Largest cfl with the same answer: {d["largest"]:.4g}.', '',
                *table(('cfl', 'steps', 'of the tolerance', 'in', 'the same', 'refused'), rows), '']
    return out


def to_the_end(seconds, times):
    """Seconds of a run to 1.73 periods, from the seconds of each frame."""
    return float(np.interp(CORE_IN_PERIODS * PERIOD, times, np.cumsum(seconds)))


def timings():
    rows = []
    for name, r in every('T305/run-*.json'):
        seconds = r['frame_seconds']
        times = np.linspace(0, r['end'], r['frames'] + 1)[:len(seconds)]
        reached = times[-1] / PERIOD
        whole = reached >= CORE_IN_PERIODS
        rows.append((r['hardware'], r['versions']['jax'], f'{r["cfl"]:.4g}', r['commit'][:7], f'{r["steps"]}',
                     f'{reached:.2f}', f'{to_the_end(seconds, times) / 60:.1f}' if whole else
                     f'not reached: {sum(seconds) / 60:.1f} to {reached:.2f}', r['limited']))
    for name in ('container-4core-xeon', 'container-4core-xeon-2.3GHz-clean-src'):
        with open(os.path.join(REPO, SPEC, 'evidence', 'baseline', 'results', name + '.json')) as fh:
            b = json.load(fh)
        case, = (c for c in b['cases'] if c['name'] == 'formation_short')
        dt, each = case['runs'][0]['dt_first'], case['summary']['s_per_step']
        n = round(CORE_IN_PERIODS * PERIOD / dt)
        rows.append((f'the C++ solver, 1 core, {b["provenance"]["cpu"]}', '', '', '', n, 'none',
                     f'{each * n / 60:.0f}, **not a run**: {each:.3f} s per step, measured over '
                     f'{case["summary"]["steps"]} steps, times {n}', ''))
    return ['Wall time to 1.73 RMF periods, which fall inside the last of 21 output intervals and are '
            'interpolated there:', '',
            *table(('hardware', 'JAX', 'cfl', 'commit', 'steps taken', 'periods reached', 'minutes to 1.73 periods',
                    'scalings'), rows), '', *compiling()]


def compiling():
    """The first interval's loop was compiled by the estimate, before the clock: it gives
    the time of a step. What a later interval takes beyond its steps is its compilation."""
    rows = []
    for name, r in every('T305/run-*.json'):
        if not r['hardware'].startswith('gpu'):     # there a step's time varies by more than this
            continue
        n, s = {int(k): v for k, v in r['frame_steps'].items()}, r['frame_seconds']
        each = s[1] / n[1]
        for i in range(2, 7):
            rows.append((name, i, n[i], f'{s[i]:.1f}', f'{s[i] - each * n[i]:.1f}',
                         'yes' if n[i] in [n[k] for k in range(1, i)] else 'no'))
    return ['The number of steps is a constant of the compiled loop, so an interval with a new number is '
            'compiled again. Seconds beyond the steps, at the first interval\'s seconds per step:', '',
            *table(('run', 'interval', 'steps', 'seconds', 'beyond its steps', 'number of steps seen before'),
                   rows)]


def mutations():
    seen = missed = 0
    for path in glob.glob(os.path.join(RESULTS, '*', 'mutations*.json')) + glob.glob(
            os.path.join(RESULTS, 'mutations', '*.json')):
        with open(path) as fh:
            for name, r in json.load(fh).items():
                if not name.startswith('control'):
                    seen, missed = seen + (r['exit'] != 0), missed + (r['exit'] == 0)
    return ['## Mutations', '', f'{seen} seen, {missed} not, over the files of `gates/G3/results`.']


def evidence():
    lines = ['# Gate G3 — evidence', '',
             'Generated by `python3 -m apollo.verify.gate_g3`; not edited by hand.', '']
    for part in (short_runs(), independent(), near_vacuum(), edge(), formation(),
                 two_forms() + steps(), mutations()):
        lines += [*part, '']
    return lines[:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    require_history('5675766')
    lines = evidence()
    if a.check:
        with open(OUT) as fh:
            difference = list(difflib.unified_diff(fh.read().splitlines(), lines, 'committed', 'now',
                                                   lineterm=''))
        print('\n'.join(difference) or 'the committed evidence is reproduced')
        sys.exit(bool(difference))
    with open(OUT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
