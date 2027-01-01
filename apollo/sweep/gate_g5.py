"""Regenerate the evidence for Gate G5.

    python3 -m apollo.sweep.gate_g5 [--check]

Writes specs/001-accelerated-differentiable-core/gates/G5-evidence.md. Computed here,
in a minute or two: the vortex in batches of one to three against each other, a sweep
of the vortex stopped after its first batch against one that was not, and a row with a
field taken out. The rest is read from the files in gates/G5/results: the batch sizes,
the mutations, the measurements of T503 and the dataset of that run, held again to its
plan, and the three suites. `--check` does all of that again, compares it with the
committed file and writes nothing.

It is here and not beside the earlier gates' in apollo/verify because it reads the
prototype, and the core imports no prototype (test_dependencies). PROTOTYPE.
"""
import argparse
import copy
import difflib
import json
import os
import subprocess
import sys
import tempfile

from apollo.config import problem
from apollo.sweep import dataset, sizes, throughput as measured
from apollo.verify.gate_g3 import table
from apollo.verify.oracle import REPO, require_history

SPEC = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core')
RESULTS = os.path.join(SPEC, 'gates', 'G5', 'results')
OUT = os.path.join(SPEC, 'gates', 'G5-evidence.md')


def load(*path):
    with open(os.path.join(RESULTS, *path)) as fh:
        return json.load(fh)


def yes(x):
    return 'yes' if x else 'NO'


def batches_and_resume():
    said = sizes.measure('vortex', sizes=(1, 2, 3))
    same = all(row['same_bits_as'] == [n for n in (1, 2, 3) if n < row['size']] for row in said['sizes'])
    case, names = sizes.CASES['vortex'][0], ['euler.gas_gamma']

    def observe(p):
        return lambda f: {'least_density': float(f.u[..., 0].min())}
    with tempfile.TemporaryDirectory() as work:
        c, folder = case(work)
        mesh = os.path.join(folder, c.mesh)
        assert problem.build(c, folder)
        a, b = os.path.join(work, 'straight'), os.path.join(work, 'stopped')
        for where in (a, b):
            dataset.make_plan(where, c, mesh, names, [[1.4], [0.5], [1.2]], 1, {'least_density': [0.34, None]}, 'g5')
        # one date for both, as two copies of one plan have
        with open(os.path.join(a, dataset.PLAN)) as fh:
            plan = fh.read()
        with open(os.path.join(b, dataset.PLAN), 'w') as fh:
            fh.write(plan)

        class Stop(Exception):
            pass

        def stop(*_):
            raise Stop
        rows = dataset.run(a, observe, 'g5')
        try:
            dataset.run(b, observe, 'g5', stop)
        except Stop:
            pass
        dataset.run(b, observe, 'g5')
        with open(os.path.join(a, dataset.DATASET), 'rb') as x, open(os.path.join(b, dataset.DATASET), 'rb') as y:
            identical = x.read() == y.read()
        row = copy.deepcopy(rows[0])
        del row['provenance']['configuration_hash']
        try:
            dataset.require_row(row, dataset.read_plan(a), 0)
            refused = False
        except dataset.RowRefused:
            refused = True
    return ['## T501 and T502, computed here', '',
            f'The vortex at one member in batches of 1, 2 and 3 gives the same bits in all: {yes(same)}.',
            f'A sweep of the vortex stopped after its first batch and run again has the bytes of one not stopped: {yes(identical)}.',
            f'A row with its configuration hash taken out is refused: {yes(refused)}.', '',
            'What became of its members:', '',
            *table(('gamma', 'status', 'sound to frame', 'why'),
                   [(r['values']['euler.gas_gamma'], r['status'], r['sound_to'],
                     r['failed']['reason'].split(':')[0] if r['failed'] else ' '.join(r['broke'])) for r in rows])]


def batch_sizes():
    said = load('T501', 'sizes.json')
    rows = []
    for r in said['rows']:
        first = r['sizes'][0]
        rows.append((r['case'], ', '.join(str(s['size']) for s in r['sizes']),
                     yes(all(len(s['same_bits_as']) == k for k, s in enumerate(r['sizes']))),
                     f'{max(first["from_alone"]):.1e}', f'{max(max(s["from_a_batch_of_one"]) for s in r["sizes"]):.1e}'))
    return ['## T501 — what the size of a batch does', '',
            f'`gates/G5/results/T501/sizes.json`, commit `{said["provenance"]["commit"][:7]}`, {said["provenance"]["device"]}:', '',
            *table(('case', 'sizes', 'same bits at every size', 'from the member alone', 'from a batch of one'), rows)]


def throughput():
    folder = os.path.join(RESULTS, 'T503')
    rows = []
    for line in measured.show(os.path.join(folder, 'items')).splitlines()[1:]:
        rows.append(tuple(line.split(maxsplit=6)))
    plan_rows = dataset.read(os.path.join(folder, 'sweep'))
    data = []
    for r in sorted(plan_rows, key=lambda r: r['member']):
        data.append((r['member'], f'{r["values"]["edge.B_rmf"] * 1e4:.0f}', f'{r["values"]["friction.resistivity"]:.3g}',
                     r['status'], r['sound_to'], ' '.join(r['broke']), r['steps'], r['limited'], r['refusals'],
                     f'{r["frames"]["well_G"][-1]:.1f}' if r['frames'] else ''))
    return ['## T503 — throughput', '', 'Steps, seconds of a pass, members an hour and memory, from `gates/G5/results/T503/items`:', '',
            *table(('item', 'steps', 'seconds', 'members an hour', 'named MB', 'peak MB', 'device'), rows), '',
            'The dataset of that run, made by `apollo.sweep.column`, each row held again to its plan:', '',
            *table(('member', 'G', 'ohm m', 'status', 'sound to frame', 'broke', 'steps', 'scalings', 'refusals', 'well at the end, G'), data)]


def mutations():
    d = load('mutations.json')
    real = {k: r for k, r in d.items() if not k.startswith('control')}
    return ['## Mutations', '', *table(('file', 'planted', 'seen', 'the control unseen'), [
        ('mutations.json', len(real), sum(r['exit'] != 0 for r in real.values()),
         yes(all(r['exit'] == 0 for k, r in d.items() if k.startswith('control'))))])]


def suites():
    out = ['## The suites', '']
    for name in sorted(os.listdir(os.path.join(RESULTS, 'suites'))):
        with open(os.path.join(RESULTS, 'suites', name)) as fh:
            out += [f'`{name}`:', '', '```', *fh.read().rstrip().split('\n'), '```', '']
    changed = subprocess.run(['git', 'diff', '--stat', '5675766', '--', 'src'], cwd=REPO, capture_output=True, text=True,
                             check=True).stdout
    return out + [f'`git diff --stat 5675766 -- src` is empty: {yes(not changed)}.']


def evidence():
    lines = ['# Gate G5 — evidence', '', 'Generated by `python3 -m apollo.sweep.gate_g5`; not edited by hand.', '']
    for part in (batches_and_resume(), batch_sizes(), throughput(), mutations(), suites()):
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
