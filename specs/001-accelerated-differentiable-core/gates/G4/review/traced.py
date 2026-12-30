"""Gate G4 review: the milestone's quoted numbers, computed again from its files.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/traced.py [OUT.json]

Reads gates/G4-evidence.md as it is committed, the result files of
gates/G4/results, the two digitizations of Fig. 5 and the history of the
branch. It uses none of the milestone's code: every cell of the evidence's
tables that is taken here is computed from the same files by arithmetic of
this program and held to the cell within the rounding the cell is written
in. Exit status 1 if one of them is not found again.

It also works out what the files say and the evidence does not: how each of
the milestone's mutations was seen (by an assertion, or by an error of
another kind); over how many steps a reverse pass was ever held to a forward
one; the order in which the edge's tests, the rules and the fitted results
were committed, and whether the commit a fitted result names had those tests;
and the hours behind the cost of the graphics cards.
"""
import csv
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
SPEC = 'specs/001-accelerated-differentiable-core'
RESULTS = os.path.join(REPO, SPEC, 'gates', 'G4', 'results')
EVIDENCE = os.path.join(REPO, SPEC, 'gates', 'G4-evidence.md')

ROWS, BAD = [], []


def load(*path):
    with open(os.path.join(RESULTS, *path)) as fh:
        return json.load(fh)


def said(what, quoted, found, tolerance=0.0):
    """One quoted value against what is found; `tolerance` is the rounding of the quote."""
    if isinstance(quoted, (str, bool, tuple, list)) or quoted is None:
        same = quoted == found
    else:
        same = bool(np.isfinite(found) and abs(quoted - found) <= tolerance)
    ROWS.append({'what': what, 'quoted': quoted, 'found': found, 'found_again': bool(same)})
    if not same:
        BAD.append(what)
        print(f'NOT   {what}: quoted {quoted}, found {found}')


def also(what, found):
    ROWS.append({'what': what, 'found': found})
    print(f'      {what}: {found}')


def cell(what, text, found):
    """A cell of a table as it is written: a number is held to half a unit of its last digit."""
    text = text.strip()
    if isinstance(found, str) or found is None:
        return said(what, text, '' if found is None else found)
    m = re.fullmatch(r'(-?\d+)(?:\.(\d+))?(?:e([+-]\d+))?', text)
    if not m:
        return said(what, text, repr(found))
    scale = 10.0 ** (int(m.group(3) or 0) - len(m.group(2) or ''))
    said(what, float(text), float(found), 0.5000001 * scale)


def git(*args, check=True):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=check).stdout


def tables():
    """The tables of the evidence, each as (the heading above it, its header, its rows)."""
    found, heading, block = [], '', []
    with open(EVIDENCE) as fh:
        lines = fh.read().split('\n')
    for line in lines + ['']:
        if line.startswith('|'):
            block.append([c.strip() for c in line.strip().strip('|').split('|')])
            continue
        if block:
            found.append((heading, block[0], block[2:]))
            block = []
        if line.startswith('## '):
            heading = line[3:]
    return found, '\n'.join(lines)


def table(all_, first):
    """The one table whose header begins with these cells."""
    hits = [t for t in all_ if t[1][:len(first)] == list(first)]
    assert len(hits) == 1, (first, len(hits))
    return hits[0][2]


def derivatives(all_):
    rows = table(all_, ('file', 'case', 'steps', 'parameter'))
    longest = {}
    for name, case, steps, parameter, scalings, forward, reverse in rows:
        stored = [r for r in load('T401', name + '.json')['rows'] if r['case'] == case]
        assert len(stored) == 1, (name, case)
        r = stored[0]
        k = r['parameters'].index(parameter)
        what = f'T401 {name} {case} {parameter}'
        cell(what + ': steps', steps, sum(r['steps']))
        cell(what + ': scalings', scalings, r['limited'])
        cell(what + ': forward against differences', forward,
             min(v[k] for v in r['differences_against_forward'].values()))
        if 'reverse' in r:
            cell(what + ': reverse against forward', reverse, abs(r['reverse'][k] / r['forward'][k] - 1))
            longest[bool(r['limited'])] = max(longest.get(bool(r['limited']), 0), sum(r['steps']))
        else:
            cell(what + ': reverse against forward', reverse, None)
    also('T401: the most steps over which a stored reverse pass is held to a forward one, smooth and limited',
         [longest.get(False), longest.get(True)])
    also('T401: the most steps over which a stored forward pass is held to differences',
         max(int(r[2]) for r in rows))
    for name, steps, chunk, named, peak, within in table(all_, ('file', 'steps', 'chunk', 'named')):
        r = load('T401', name + '.json')['rows'][0]
        what = f'T401 {name}'
        cell(what + ': steps', steps, sum(r['steps']))
        cell(what + ': chunk', chunk, r['chunk'])
        cell(what + ': MB named', named, r['named']['device'] / 1e6)
        cell(what + ': MB at the peak', peak, r['device_peak'] / 1e6)
        said(what + ': within', within, 'yes' if r['device_peak'] <= r['named']['device'] else 'NO')
        program = r['named'].get('program', r['named']['device'])
        also(what + ': the peak over what was named, and states on the card beyond the compiled program',
             [r['device_peak'] / r['named']['device'], (r['device_peak'] - program) / r['state_bytes']])
    beside = load('T401', 'memory-L4-recheck.json')['rows'][0]['named']['beside']
    whole = load('T401', 'frame-L4.json')['rows'][0]
    also('T401 frame-L4: what was named for the whole frame with what the later runs add beside the program, MB, '
         'the peak, and the room left', [(whole['named']['device'] + beside) / 1e6, whole['device_peak'] / 1e6,
                                         1 - whole['device_peak'] / (whole['named']['device'] + beside)])
    also('T401: the commits of the four memory records, in the order of the table',
         [load('T401', n + '.json')['provenance']['commit'][:7]
          for n in ('memory-L4', 'memory-L4-recheck', 'memory-L4-48-steps', 'frame-L4')])
    for case, steps, identical, over in table(all_, ('case', 'steps', 'identical')):
        r = [q for q in load('T401', 'loop-once.json')['rows'] if q['case'] == case][0]
        said(f'T401 the loop compiled once, {case}: steps', steps, str(r['steps']))
        said(f'T401 the loop compiled once, {case}: identical', identical, 'yes' if r['over_the_size'] == 0 else 'NO')
        cell(f'T401 the loop compiled once, {case}: over the size', over, r['over_the_size'])


def inverse(all_):
    scale = np.array([1.0, 1.0, 5.0])
    stored = load('T402', 'inverse.json')
    truth = np.array(list(stored['truth'].values()))
    rows = table(all_, ('order', 'triangles', 'largest error over its scale'))
    for (order, triangles, error, apart, converged, scalings), r in zip(rows, stored['rows'], strict=True):
        what = f'T402 {order} {triangles}'
        said(what + ': the row', (order, int(triangles)), (f"P{r['order']}", r['triangles']))
        cell(what + ': largest error', error, max(r['errors']))
        cell(what + ': the error of the first start, from its stored values', error,
             float((np.abs(np.array(r['values']) - truth) / scale).max()))
        cell(what + ': apart', apart, r['apart'])
        said(what + ': all converged', converged, 'yes' if r['converged'] else 'NO')
        cell(what + ': scalings', scalings, r['limited'])
    sets = load('T402', 'inverse-sets.json')['rows']
    rows = table(all_, ('order', 'triangles', 'sets'))
    for i, ((order, triangles, n, rms, observed), r) in enumerate(zip(rows, sets, strict=True)):
        what = f'T402 over sets {order} {triangles}'
        mine = float(np.sqrt(sum(v ** 2 for v in r['rms'].values())))      # the three as they are, not over their scales
        cell(what + ': sets', n, r['sets'])
        cell(what + ': rms error', rms, mine)
        if observed:
            b = sets[i - 1]
            finer = np.log(np.sqrt(r['triangles'] / b['triangles']))
            cell(what + ': observed order', observed,
                 np.log(float(np.sqrt(sum(v ** 2 for v in b['rms'].values()))) / mine) / finer)
            also(what + ': the order of each of x0, y0 and beta by itself',
                 [round(float(np.log(b['rms'][k] / r['rms'][k]) / finer), 2) for k in r['rms']])


def digitized(figure):
    out = []
    for which in ('first', 'second'):
        with open(os.path.join(REPO, SPEC, 'evidence', 'column', 'data', f'{figure}-{which}.csv')) as fh:
            out.append(np.array([[float(v) for v in r] for r in list(csv.reader(fh))[1:]]))
    assert np.array_equal(out[0][:, 0], out[1][:, 0])
    return out[0][:, 0], (out[0][:, 1] + out[1][:, 1]) / 2


def crosses(t, v, level):
    """The first time v is at level, between the two frames that have it on either side."""
    k = int(np.argmax(v >= level))
    return float(t[k] if k == 0 else t[k - 1] + (level - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]))


def column(all_, text):
    with open(os.path.join(HERE, 'results', 'column-again.json')) as fh:
        mine = json.load(fh)
    second = [r for r in table(all_, ('fit', 'resistivity, 1e-5 ohm m')) if r[0].startswith('rise 1 us')][0]
    q = mine['readings']['as ruled: the mesh a part of the uncertainty']
    fit = load('T404', 'fit-1us', 'fit.json')
    t4, data4 = digitized('fig4')
    cell('T404 second round: the value, 1e-5 ohm m (column_again.py)', second[1].split(' +- ')[0], q['value'] * 1e5)
    cell('T404 second round: its uncertainty', second[1].split(' +- ')[1], q['sigma'] * 1e5)
    low, high = (float(v) for v in second[2].split(' to '))
    cell('T404: what rounds to 1.7 allows, from', f'{low:.2f}', mine['allowed'][0] * 1e5)
    cell('T404: and to', f'{high:.2f}', mine['allowed'][1] * 1e5)
    cell('T404 second round: sigmas from 5.2e-5', second[5], q['sigmas_from']['5.2e-5'])
    cell('T404 second round: rms from Fig. 4, G', second[6],
         float(np.sqrt(((np.array(fit['well_G']) - data4) ** 2).mean())))
    said('T404 second round: agrees, and the two meshes within half of the larger', (second[3], second[4]),
         ('yes' if q['inside_what_is_allowed'] else 'NO',
          'yes' if mine['the_two_meshes_apart'] < mine['half_the_larger'] else 'NO'))
    also('T404: under the heading "the mesh moves it by under a sigma" the larger shift is, of the sigma as ruled '
         'and of the sigma without the part of the mesh', [mine['the_larger_shift_over_sigma_as_ruled'],
                                                          mine['the_larger_shift_over_sigma_without_the_mesh']])
    t, data = digitized('fig5')
    for name, scalings, refusals, half, mean, most, over, holds in table(
            all_, ('run', 'scalings', 'refusals', 'half height, us: run, figure')):
        r = load('T404', 'fit-1us', name + '.json')
        well = np.array(r['well_G'])
        d, late, plateau = well - data, t >= 2.1 - 1e-9, t >= 2.5 - 1e-9
        what = f'T404 {name}'
        said(what + ': the value it was run with is the fitted one', True, r['resistivity'] == fit['resistivity'])
        cell(what + ': scalings', scalings, r['limited'])
        cell(what + ': refusals', refusals, r['refusals'])
        a, b = crosses(t, well, well.max() / 2), crosses(t, data, data.max() / 2)
        cell(what + ': half height of the run, us', half.split(', ')[0], a)
        cell(what + ': half height of the figure, us', half.split(', ')[1], b)
        m, n = float(well[plateau].mean()), float(data[plateau].mean())
        cell(what + ': mean of the run from 2.5 us, G', mean.split(', ')[0], m)
        cell(what + ': mean of the figure from 2.5 us, G', mean.split(', ')[1], n)
        cell(what + ': most from 2.1 us, G', most, float(np.abs(d[late]).max()))
        cell(what + ': rms over all, G', over.split(', ')[0], float(np.sqrt((d ** 2).mean())))
        cell(what + ': most over all, G', over.split(', ')[1], float(np.abs(d).max()))
        said(what + ': holds', holds, 'yes' if (r['limited'] == 0 and r['refusals'] == 0 and abs(a - b) <= 0.2
                                               and abs(m / n - 1) <= 0.05 and np.abs(d[late]).max() < 32) else 'NO')
        frames = r['by_frame']
        also(what + ': the greatest speed of the electrons over c0, the least and the greatest density, in any frame',
             [max(frames['greatest_speed_over_c0']), min(frames['least_density']), max(frames['greatest_density'])])
        also(what + ': most over all is at, us, and the half-height bar is used up to', [
            float(t[np.abs(d).argmax()]), abs(a - b) / 0.2])
    for name, last, converged, sound, sigmas, seen in table(all_, ('search', 'last value, 1e-5 ohm m')):
        r = load('T404', 'fit-1us', name + '.json')
        what = f'T404 {name}'
        cell(what + ': last value', last, r['resistivity'] * 1e5)
        said(what + ': converged', converged, 'yes' if r['converged'] else 'NO')
        cell(what + ': sigmas from the fit', sigmas, abs(r['resistivity'] - q['value']) / q['sigma'])
        outside = not mine['allowed'][0] <= r['resistivity'] <= mine['allowed'][1]
        said(what + ': seen', seen, 'yes' if (r['converged'] and outside) else 'NO')


def stx(all_):
    rows = table(all_, ('run', 'triangles', 'sound to, us'))
    for name, triangles, to, fails, last, crossing in rows:
        r = load('T405', name + '.json')
        frames, what = r['frames'], f'T405 {name}'
        least, sound, why = 0.5 * frames[0]['density'][0], frames[-1]['t_us'], []
        for before, f in zip(frames, frames[1:]):
            why = [w for w, holds in (
                ('limiter', f['limited'] == 0), ('refusals', f['refusals'] == 0),
                ("the electrons' speed", f['greatest_electron_speed_over_c0'] <= 0.3),
                ("the electrons' density", f['density'][0] > least and f['density'][1] < 1.5),
                ("Gauss's law", f['gauss_over_ne'] < 0.3)) if not holds]
            if why:
                sound = before['t_us']
                break
        cell(what + ': triangles', triangles, r['triangles'])
        cell(what + ': sound to, us', to, sound)
        said(what + ': what fails next', fails, ', '.join(why))
        cell(what + ': last frame, us', last, frames[-1]['t_us'])
        cell(what + ': normal field at the wall there', crossing, frames[-1].get('crossing'))
        over = [f['t_us'] for f in frames if f.get('crossing') is not None and f['crossing'] > 0.05]
        if over:
            also(what + ': the normal field at the wall is first over the bar of 0.05 at, us', over[0])
        also(what + ': scalings in all', int(sum(f['limited'] for f in frames)))
    rates = load('T405', 'ripple-rates.json')
    for waves, growth, peaks, stored in table(all_, ('waves around', 'growth, 1e6/s')):
        k = rates['as run']['modes'].index(int(waves))
        cell(f'T405 the linear growth at {waves} waves, 1e6/s', growth, rates['as run']['rate'][k] / 1e6)
        cell(f'T405 the linear growth at {waves} waves peaks at, mm', peaks, rates['as run']['peaks_at_mm'][k])
    for changed, growth in table(all_, ('changed', '1e6/s')):
        cell(f'T405 the fastest growth, {changed}', growth, max(rates[changed]['rate']) / 1e6)
    also('T405: of the cases of ripple-rates.json, those with ions heavier than deuterium', [
        k for k in rates if 'ion' in k and 'eV' not in k])
    linear = {round(r['t_us'], 3): r['harmonic'] for r in load('T405', 'ripple-follow-40.json')}
    p2 = {round(r['t_us'], 3): r for r in load('T405', 'ripple-seed-40.json')['seed-40']}
    p3 = {round(r['t_us'], 3): r for r in list(load('T405', 'ripple-seed-40-p3.json').values())[0]}
    for us, a, b, c in table(all_, ('us', 'the linear problem', 'the core at P3')):
        cell(f'T405 the ripple at {us} us: the linear problem', a, linear[float(us)])
        cell(f'T405 the ripple at {us} us: the core at P3', b, p3[float(us)]['harmonic'])
        cell(f'T405 the ripple at {us} us: the core at P2', c, p2[float(us)]['harmonic'])
    also('T405 the seeded runs: scalings in all, P2 and P3',
         [int(sum(r['limited'] for r in p.values())) for p in (p2, p3)])


def mutations(all_, text):
    m = load('mutations.json')
    control = [k for k in m if k.startswith('control')]
    seen = [k for k in m if k not in control and m[k]['exit'] != 0]
    rows = {r[0]: r for r in table(all_, ('file', 'planted', 'seen'))}
    cell('mutations.json: planted', rows['mutations.json'][1], len(m) - len(control))
    cell('mutations.json: seen', rows['mutations.json'][2], len(seen))
    said('mutations.json: the control unseen', rows['mutations.json'][3],
         'yes' if all(m[k]['exit'] == 0 for k in control) else 'NO')
    by_error = {k: m[k]['says'].strip().split('\n')[-1][:160] for k in seen
                if 'AssertionError' not in m[k]['says'] and 'FAILED (failures=' not in m[k]['verdict']}
    also('mutations seen by an error that is not a failed assertion', by_error)
    p = load('planted.json')['results']
    row = rows['planted.json, the defects of the G3 review']
    cell('planted.json: planted', row[1], len(p) - 1)
    cell('planted.json: seen', row[2], sum(v['exit'] != 0 for k, v in p.items() if not k.startswith('control')))
    with open(os.path.join(RESULTS, 'suites', 'python-244.txt')) as fh:
        said('the stored run of the frozen suite: 244 tests, OK, no skip', True,
             (lambda s: 'Ran 244 tests' in s and '\nOK\n' in s + '\n' and 'skipped' not in s)(fh.read()))
    with open(os.path.join(RESULTS, 'suites', 'cxx-86.txt')) as fh:
        counts = [(int(a), int(b)) for a, b in re.findall(r'(\d+) checks, (\d+) failures', fh.read())]
        said('the stored run of the C++ checks: checks, failures', (86, 0),
             (sum(a for a, _ in counts), sum(b for _, b in counts)))
    with open(os.path.join(RESULTS, 'suites', 'core-295.txt')) as fh:
        said('the stored run of the core: 295 ran, 0 skipped', True, '295 ran, 0 skipped' in fh.read())
    said("the evidence's three suites are those of the stored files", True,
         all(s in text for s in ('Ran 244 tests', 'Ran 295 tests', '31 checks, 0 failures')))


def history():
    def first(path):
        return git('log', '--diff-filter=A', '--format=%H', '--', path).split()[-1]

    def before(a, b):
        return subprocess.run(['git', 'merge-base', '--is-ancestor', a, b], cwd=REPO).returncode == 0
    tests, rules = first('apollo/tests/test_edge.py'), first(f'{SPEC}/evidence/column/RULES.md')
    one, two = (first(f'{SPEC}/gates/G4/results/T404/fit/fit.json'),
                first(f'{SPEC}/gates/G4/results/T404/fit-1us/fit.json'))
    said("the edge's tests were committed before the rules of the fit", True, before(tests, rules + '^'))
    said('the rules of the fit were committed before its first result', True, before(rules, one + '^'))
    ruled = [c for c in git('log', '--format=%H', '--', f'{SPEC}/evidence/column/RULES.md').split()
             if before(one, c) and before(c, two + '^')]
    said('the rules were changed between the two rounds, before the second result', True, len(ruled) > 0)
    also('commits to the rules of the fit between its two results', len(ruled))
    for path in ('T404/fit/fit.json', 'T404/fit-1us/fit.json', 'T404/fit-1us/predict.json',
                 'T404/fit-1us/mutation-15-bracketed.json', 'T401/horizon-L4.json', 'T401/frame-L4.json'):
        at = load(*path.split('/'))['provenance']['commit']
        said(f'{path}: the commit it names is on the branch and had the tests of the edge', True,
             before(at, 'HEAD') and before(tests, at))
        said(f'{path}: its commit is before the commit that stored it', True,
             before(at, first(f'{SPEC}/gates/G4/results/{path}')))
    stx_rules, try_ = first(f'{SPEC}/evidence/stx/RULES.md'), first(f'{SPEC}/gates/G4/results/T405/coils-1.json')
    said("STX: the rules were committed before the first try with the coils' edge", True, before(stx_rules, try_ + '^'))
    said('nothing under src/ has changed since Gate G3 was accepted (22525f0)', '',
         git('diff', '--stat', '22525f0', 'HEAD', '--', 'src').strip())
    also('commits since Gate G3 was accepted', int(git('rev-list', '--count', '22525f0..HEAD')))


def cards():
    with open(os.path.join(REPO, SPEC, 'gates', 'G4', 'changes.md')) as fh:
        rows = re.findall(r'\| (T40[^|]*) \| ([\d.]+) (min|h) \| \$([\d.]+) \|', fh.read())
    total = 0.0
    for what, time, unit, cost in rows:
        hours = float(time) / (60 if unit == 'min' else 1)
        said(f'cards, {what.strip()}: {time} {unit} at $0.80 an hour is its cost within the rounding of the time',
             float(cost), 0.8 * hours, 0.8 * (0.5 / 60 if unit == 'min' else 0.05) + 0.005)
        total += float(cost)
    said('cards: the three costs add to', 6.76, round(total, 2))
    c = load('T405', 'cost.json')['windows']['the field\'s rise in the shot, 100 to 140 us']
    said('T405: a fit over 100 to 140 us, hours and dollars on an L4', (7.3, 5.82),
         (round(c['fit_h'], 1), round(c['fit_dollars'], 2)))


def main():
    all_, text = tables()
    derivatives(all_)
    inverse(all_)
    column(all_, text)
    stx(all_)
    mutations(all_, text)
    history()
    cards()
    counted = sum('quoted' in r for r in ROWS)
    print(f'{counted} quoted values, {counted - len(BAD)} found again, {len(BAD)} not')
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as fh:
            json.dump(dict(evidence=git('log', '-1', '--format=%H', '--', f'{SPEC}/gates/G4-evidence.md').strip(),
                           quoted=counted, found_again=counted - len(BAD), not_found_again=BAD, rows=ROWS), fh, indent=1)
    return 1 if BAD else 0


if __name__ == '__main__':
    sys.exit(main())
