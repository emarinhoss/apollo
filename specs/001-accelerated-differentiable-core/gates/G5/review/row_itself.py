"""Gate G5 review: what a row is held to, and what it is not.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/row_itself.py OUT.json

A row is refused unless its provenance is complete and it is the plan's (its
member, batch, mesh, values, hash, rule). Is it held to itself? A row carries its
frames and the rule they were judged by, so what it says of its member (status,
the frame it is sound to, what it broke, its totals and ranges) can be worked out
again from the row alone. Here the sweep of the vortex of
apollo/tests/test_dataset.py is made, and its dataset is then altered a field at
a time in ways that leave the provenance and the plan alone: each altered dataset
is read back with `dataset.read`, which takes it or refuses it.

Two more things about what a sweep does with its observer: one that gives a number
that is not finite, and a rule that bounds a number the observer does not give.
"""
import copy
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.sweep import dataset                                              # noqa: E402
from apollo.tests import test_dataset as d, test_sweep as t                   # noqa: E402


def sweep(rule=d.RULE, observe=d.observe, members=d.MEMBERS):
    c, folder, _ = t.vortex_case()
    work = os.path.join(tempfile.mkdtemp(), 'sweep')
    dataset.make_plan(work, c, os.path.join(folder, c.mesh), list(t.VORTEX), members, 2, rule, 'review')
    return work, (lambda: dataset.run(work, observe, 'review'))


def read_with(work, rows):
    with open(os.path.join(work, dataset.DATASET), 'w') as fh:
        fh.write(''.join(map(dataset._line, rows)))
    try:
        dataset.read(work)
        return 'taken'
    except dataset.SweepError as e:
        return f'refused: {e}'


def main():
    out = sys.argv[1]
    work, run = sweep()
    rows = run()
    by = {r['member']: k for k, r in enumerate(rows)}
    said = dict(the_rows=[{k: r[k] for k in ('member', 'status', 'sound_to', 'unsound_from', 'broke', 'steps')}
                          | {'least_density': r['frames'].get('least_density')} for r in rows])

    def altered(member, change):
        some = copy.deepcopy(rows)
        change(some[by[member]])
        return read_with(work, some)
    # member 3 (gamma 1.2) is unsound from frame 2; member 2 (gamma 0.5) failed at its start; member 0 is sound
    said['altered'] = {
        'the unsound member is called sound': altered(3, lambda r: r.update(status='sound')),
        'the unsound member is called sound, and nothing in the row says otherwise': altered(
            3, lambda r: r.update(status='sound', unsound_from=None, sound_to=2, broke=[])),
        'the unsound member is said to be unsound from frame 1': altered(3, lambda r: r.update(unsound_from=1, sound_to=0)),
        'the member that failed is called sound, its failure taken out': altered(
            2, lambda r: r.update(status='sound', failed=None)),
        'a sound member is called failed': altered(0, lambda r: r.update(status='failed')),
        'a number of a frame is changed (the least density at the end, to 0.9)': altered(
            3, lambda r: r['frames']['least_density'].__setitem__(2, 0.9)),
        'the total of the steps is changed': altered(0, lambda r: r.update(steps=r['steps'] + 100)),
        'the ranges are changed': altered(0, lambda r: r['ranges'].update(least_density=[0.0, 9.0])),
        'a frame is taken out of every list': altered(0, lambda r: r.update(frames={k: v[:-1] for k, v in r['frames'].items()})),
        'the frames are taken out': altered(0, lambda r: r.update(frames={})),
    }
    for k, v in said['altered'].items():
        print(f'{k}: {v}', flush=True)

    # an observer that gives a number that is not finite at the end
    for name, bad in (('nan', math.nan), ('inf', math.inf)):
        def observe(p, bad=bad):
            return lambda f: {'least_density': bad if f.index == 2 else float(np.asarray(f.u)[..., 0].min())}
        work2, run2 = sweep(observe=observe, members=[[1.4], [1.9]])
        try:
            made = run2()
            what = f'rows are written: {[(r["status"], r["broke"]) for r in made]}'
        except Exception as e:                                  # whatever it is, it is the finding
            what = f'{type(e).__name__}: {e}'
        again = None
        try:
            run2()
        except Exception as e:
            again = f'{type(e).__name__}: {e}'
        said[f'an observer that gives {name} at the last frame'] = dict(
            the_sweep=what, started_again=again or 'ends', files=sorted(os.listdir(work2)))
        print(name, said[f'an observer that gives {name} at the last frame'], flush=True)

    # a rule that bounds what the observer does not give
    try:
        work3, run3 = sweep(rule={'greatest_density': [None, 2.0]}, members=[[1.4], [1.9]])
        planned = 'taken'
    except Exception as e:
        planned, run3 = f'{type(e).__name__}: {e}', None
    ran = None
    if run3:
        try:
            run3()
            ran = 'ends'
        except Exception as e:
            ran = f'{type(e).__name__}: {e}'
    said['a rule that bounds a number the observer does not give'] = dict(when_planned=planned, when_run=ran)
    print(said['a rule that bounds a number the observer does not give'], flush=True)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
