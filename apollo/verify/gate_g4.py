"""Regenerate the evidence for Gate G4.

    python3 -m apollo.verify.gate_g4 [--check]

Writes specs/001-accelerated-differentiable-core/gates/G4-evidence.md. Computed here,
in a minute or two: a derivative of the vortex by three routes, the score of the fit of
T404 from its stored runs, the verdicts of T405's runs from their stored frames, and how
fast the start of those runs falls apart, by the linear problem. The rest is read from
the files in gates/G4/results, which the commands named in the notes wrote on the
machines named in them. `--check` does all of that again, compares it with the committed
file and writes nothing.
"""
import argparse
import difflib
import glob
import json
import os
import subprocess
import sys

import numpy as np

from apollo.verify import column_fit, derivatives, independence
from apollo.verify.gate_g3 import table
from apollo.verify.oracle import REPO, require_history

SPEC = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core')
RESULTS = os.path.join(SPEC, 'gates', 'G4', 'results')
OUT = os.path.join(SPEC, 'gates', 'G4-evidence.md')


def load(*path):
    with open(os.path.join(RESULTS, *path)) as fh:
        return json.load(fh)


def yes(x):
    return 'yes' if x else 'NO'


def rows_of(name):
    return load('T401', name + '.json')['rows']


def derivative_tables():
    rows = []
    for name in ('table-smooth', 'table-formation', 'table-limited', 'horizon-300', 'horizon-L4'):
        for r in rows_of(name):
            for k, p in enumerate(r['parameters']):
                back = r.get('reverse_against_forward')
                rows.append((name, r['case'], sum(r['steps']), p, r['limited'], f'{r["best"][k]:.1e}',
                             f'{back[k]:.1e}' if back else ''))
    memory = []
    for name in ('memory', 'memory-L4', 'memory-L4-recheck', 'memory-L4-48-steps', 'frame-L4'):
        for r in rows_of(name):
            if r.get('device_peak'):
                memory.append((name, sum(r['steps']), r['chunk'], f'{r["named"]["device"] / 1e6:.0f}', f'{r["device_peak"] / 1e6:.0f}', yes(r['within'])))
    once = [(r['case'], r['steps_now'], yes(r['identical']), f'{r["over_the_size"]:.1e}') for r in load('T401', 'loop-once.json')['rows']]
    r = derivatives.table('vortex', over=(1e-5, 1e-7))
    good = max(r['best']) < 1e-7 and max(r['reverse_against_forward']) < 1e-12
    return ['## T401 — derivatives through the loop', '',
            f'Computed here, the vortex over {sum(r["steps"])} steps: forward within 1e-7 of the better of differences at steps of 1e-5 and 1e-7, and within 1e-12 of reverse: {yes(good)}.', '',
            'Forward mode against central differences, the best over their steps, and reverse against forward:', '',
            *table(('file', 'case', 'steps', 'parameter', 'scalings', 'forward against differences', 'reverse against forward'), rows), '',
            'The speed of the waves is max(chi, gamma, 1), a corner at the pulse\'s chi of 1: a derivative there is now refused by name.', '',
            "A reverse pass on an L4: the memory named beforehand against the card's own peak, MB. The first two and the frame were made "
            'before what is named was put right:', '',
            *table(('file', 'steps', 'chunk', 'named', 'peak', 'within'), memory), '',
            'The loop that is compiled once against the one before it, two intervals each:', '',
            *table(('case', 'steps', 'identical', 'largest difference over the size'), once)]


def vortex():
    rows = []
    for r in load('T402', 'inverse.json')['rows']:
        rows.append((f'P{r["order"]}', r['triangles'], f'{max(r["errors"]):.2e}', f'{r["apart"]:.0e}', yes(r['converged']), r['limited']))
    sets = load('T402', 'inverse-sets.json')['rows']
    many = []
    for a, b in zip([None] + sets[:-1], sets):
        fell = '' if a is None or a['order'] != b['order'] else f'{np.log2(a["rms_of_all"] / b["rms_of_all"]):.2f}'
        many.append((f'P{b["order"]}', b['triangles'], b['sets'], f'{b["rms_of_all"]:.2e}', fell))
    return ['## T402 — the vortex from samples of its formula', '', 'Five starts, one set of 60 points:', '',
            *table(('order', 'triangles', 'largest error over its scale', 'five starts apart', 'all converged', 'scalings'), rows), '',
            'Many sets of points:', '', *table(('order', 'triangles', 'sets', 'rms error', 'observed order'), many)]


def least_squares():
    r = load('T403', 'fit-cost.json')
    return ['## T403 — least squares', '',
            f'The coverage and the parameter that is not identified are tests (`test_fit.Uncertainty`). A fit on the formation deck, {sum(r["steps"])} steps: '
            f'{r["named_seconds"]:.0f} s named for {r["guessed_evaluations"]} evaluations, {r["taken_seconds"]:.0f} s taken for {r["evaluations"]}.']


def the_column():
    out = ['## T404 — the column of LA-8516-MS', '', 'Scored here from the stored runs, `column_fit.score`:', '']
    rows = []
    for name, note in (('fit', 'rise 0.1 us, first round'), ('fit-1us', 'rise 1 us, second round')):
        s = column_fit.score(column_fit.Folder(os.path.join(RESULTS, 'T404', name)))
        p = s['parts']
        rows.append((note, f'{s["resistivity"] * 1e5:.3f} +- {s["sigma"] * 1e5:.3f}',
                     '{:.2f} to {:.2f}'.format(*(x * 1e5 for x in s['allowed'])), yes(s['agrees']), yes(s['mesh_converged']),
                     f'{s["sigmas_from"]["5.2e-5"]:.1f}', f'{s["residual_rms_G"]:.1f}', f'{p["of_the_mesh"] / s["sigma"]:.2f}',
                     f'{p["of_the_mesh"] / np.hypot(p["of_the_residuals"], p["of_the_digitization"]):.2f}'))
    out += table(('fit', 'resistivity, 1e-5 ohm m', 'what rounds to 1.7 allows', 'agrees', 'the two refinements agree to within half the larger shift',
                  'sigmas from 5.2e-5', 'rms from Fig. 4, G', 'the larger shift over the sigma', 'over the sigma without its part for the mesh'), rows)
    rows = []
    for name in ('predict', 'predict-P3'):
        r = s[name]
        rows.append((name, r['limited'], r['refusals'], '{:.2f}, {:.2f}'.format(*r['half_height_us']), '{:.1f}, {:.1f}'.format(*r['plateau_G']),
                     f'{r["late_most_G"]:.1f}', f'{r["rms_G"]:.1f}, {r["most_G"]:.1f}', yes(r['holds'])))
    out += ['', 'The 160 G history with that value and nothing refitted; bars: 0, 0, 0.2 us, 5 %, 32 G:', '',
            *table(('run', 'scalings', 'refusals', 'half height, us: run, figure', 'mean of 2.5 to 4.2 us, G: run, figure', 'most, 2.1 to 4.2 us, G',
                    'rms and most over all, G', 'holds'), rows)]
    rows = [(k, f'{s[k]["last"] * 1e5:.3f}', yes(s[k]['converged']), yes(s[k]['sound']), f'{s[k]["sigmas_from_the_fit"]:.0f}', yes(s[k]['seen']))
            for k in ('mutation-15', 'mutation-15-bracketed')]
    return out + ['', 'The mutation, Fig. 4 with the column driven at 15 G:', '',
                  *table(('search', 'last value, 1e-5 ohm m', 'converged', 'runs sound', 'sigmas from the fit', 'seen'), rows)]


def stx():
    sys.path.insert(0, os.path.join(SPEC, 'evidence', 'stx'))
    import ripple
    import setup
    rows = []
    for name in ('open-0.05', 'open-0.3', 'mesh-14', 'mesh-7', 'coils-1'):
        d = load('T405', name + '.json')
        to, bad = setup.sound_to(d['frames'])
        last = d['frames'][-1]
        rows.append((name, d['triangles'], f'{to:.2f}', ', '.join(bad), f'{last["t_us"]:.2f}', f'{last["crossing"]:.2f}' if last.get('crossing') else ''))
    out = ['## T405 — STX, closed without a fit', '',
           'No resistivity was fitted, so there is no value beside 130 and 112 uohm m, no residual and no amplitude scan. '
           'The verdicts by `evidence/stx/RULES.md`, made again here from the stored frames:', '',
           *table(('run', 'triangles', 'sound to, us', 'what fails next', 'last frame, us', 'normal field at the wall there, of what is held (bar 0.05)'), rows)]
    stored = load('T405', 'ripple-rates.json')['as run']
    rows = []
    for m, rate in zip(stored['modes'], stored['rate']):
        if m in (20, 40, 80):
            g, at = ripple.growth(m, 100, **ripple.RUN)
            rows.append((m, f'{g.real / 1e6:.1f}', f'{at * 1e3:.0f}', yes(abs(g.real / rate - 1) < 1e-3)))
    out += ['', 'The start by itself, no drive, linearised here (`evidence/stx/ripple.py`):', '',
            *table(('waves around', 'growth, 1e6/s', 'peaks at, mm', 'as stored'), rows)]
    linear = load('T405', 'ripple-follow-40.json')
    p2, p3 = (next(iter(load('T405', n).values())) for n in ('ripple-seed-40.json', 'ripple-seed-40-p3.json'))
    rows = [(f'{a["t_us"]:.3f}', *(f'{r["harmonic"]:.4f}' for r in (a, c, b))) for a, b, c in zip(linear, p2, p3) if a['t_us'] > 0.37]
    out += ['', 'A ripple of 40 waves put into the start, 1e-4 of the density, no drive; E_theta of 40 waves, V m:', '',
            *table(('us', 'the linear problem', 'the core at P3', 'the core at P2'), rows)]
    stored = load('T405', 'ripple-rates.json')
    return out + ['', 'The fastest growth over 10 to 120 waves with one thing changed:', '',
                  *table(('changed', '1e6/s'), [(k, f'{max(v["rate"]) / 1e6:.2f}') for k, v in stored.items()])]


def actions():
    gates = os.path.join(SPEC, 'gates')
    with open(os.path.join(gates, 'G3', 'results', 'T302', 'devices-T4.json')) as fh:
        compared = json.load(fh)
    held = independence.held(load('T302', 'rounding-run-cpu.json'), compared)
    return ['## The open actions of Gate G3', '',
            f"FR-009's bound, ten times the largest of three measures of rounding: {sum(r['within'] for r in held)} of {len(held)} comparisons of a CPU with a T4 inside, "
            f'the nearest at {max(r["of_the_bound"] for r in held):.2f} of it.']


def mutations():
    rows = []
    for name, d in (('mutations.json', load('mutations.json')), ('planted.json, the defects of the G3 review', load('planted.json')['results'])):
        real = {k: r for k, r in d.items() if not k.startswith('control')}
        rows.append((name, len(real), sum(r['exit'] != 0 for r in real.values()), yes(all(r['exit'] == 0 for k, r in d.items() if k.startswith('control')))))
    return ['## Mutations', '', *table(('file', 'planted', 'seen', 'the control unseen'), rows)]


def suites():
    out = ['## The frozen suites', '']
    for name in ('python-244.txt', 'cxx-86.txt', 'core-295.txt'):
        with open(os.path.join(RESULTS, 'suites', name)) as fh:
            out += ['```', *fh.read().rstrip().split('\n'), '```', '']
    changed = subprocess.run(['git', 'diff', '--stat', '5675766', '--', 'src'], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return out + [f'`git diff --stat 5675766 -- src` is empty: {yes(not changed)}.']


def evidence():
    lines = ['# Gate G4 — evidence', '', 'Generated by `python3 -m apollo.verify.gate_g4`; not edited by hand.', '']
    for part in (actions(), derivative_tables(), vortex(), least_squares(), the_column(), stx(), mutations(), suites()):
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
            difference = list(difflib.unified_diff(fh.read().splitlines(), lines, 'committed', 'now', lineterm=''))
        print('\n'.join(difference) or 'the committed evidence is reproduced')
        sys.exit(bool(difference))
    with open(OUT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
