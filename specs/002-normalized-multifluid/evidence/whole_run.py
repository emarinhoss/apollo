"""The column's whole run without and with `references`, frame by frame (N07).

    F=/some/folder
    python3 -m apollo.verify.column write $F --gauss 30 --end 15e-6 --frames 30 --order 2 --h 2.5e-3 --cfl 2 rise_time=1e-6
    python3 specs/002-normalized-multifluid/evidence/whole_run.py with-references $F/column.json $F/column-references.json
    python3 -m apollo run $F/column.json --meshes $F --out $F/without --no-vtu --device cpu
    python3 -m apollo run $F/column-references.json --meshes $F --out $F/with --no-vtu --device cpu
    python3 specs/002-normalized-multifluid/evidence/whole_run.py table $F/without $F/with > results/whole-run.txt

The case is that of 001's evidence/column/RULES.md as re-ruled on 2026-12-28: a rise of
1 us and a cfl of 2. The wells and the transverse field are those of `python3 -m
apollo.verify.column against WITHOUT --other WITH`.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 3)))
from apollo.config import schema                    # noqa: E402
from apollo.verify import column, folders           # noqa: E402

FIT = 'gates/G4/results/T404/fit-1us/fit.json'


def with_references(source, out):
    c = folders.read_configuration(source)
    c = c.model_copy(update=dict(references=schema.References(
        n0=column.DENSITY, B0=c.boundaries[0].B_rmf, L=column.RADIUS)))
    with open(out, 'w') as fh:
        json.dump(c.canonical(), fh, indent=1)


def table(without, with_):
    one, two = folders.Folder(without), folders.Folder(with_)
    differ = schema.changed(one.configuration.canonical(), two.configuration.canonical())
    if differ != ['references'] or one.indices != two.indices:
        raise SystemExit(f'the two runs differ in {differ} and have the frames {one.indices} and {two.indices}')
    print('The column at 30 G to 15 us, without and with `references`: specs/002-normalized-multifluid, N07.')
    print('A rise of 1 us, cfl 2, 30 frames: the case as re-ruled on 2026-12-28, of the hash that 001 stored in')
    print(f'{FIT}. The two configurations differ in `references` alone.')
    for name, f in (('without', one), ('with', two)):
        a, last = f.status['actual'], f.indices[-1]
        print(f'{name:8s} {f.status["status"]}, hash {f.configuration.hash()}, {a["steps"]} steps, {a["refusals"]} refused, '
              f'{a["seconds"]:.0f} s on {a["cores"]} cores of {a["device"]}, last frame {last}')
    print(two.configuration.references)
    apart, _ = column.against(without, with_)
    frames = [(one.frame(i).u, two.frame(i).u) for i in one.indices]
    size = np.max([np.abs(a).max(axis=(0, 1)) for a, _ in frames], axis=0)
    print()
    print('                 without             with         wells   transverse    any component, over its largest value')
    print('  t [us]   steps limited     steps limited    apart [G]  field, rms    in the run    in the frame     well [G]')
    most = 0.0
    for k, row in enumerate(apart, 1):
        a, b = one.frame(k), two.frame(k)
        d, here = np.abs(frames[k][0] - frames[k][1]).max(axis=(0, 1)), np.abs(frames[k][0]).max(axis=(0, 1))
        gap = abs(row['well_G'] - row['other_well_G'])
        most = max(most, gap)
        print(f'{row["t_us"]:8.3f} {a.steps:7d} {a.limited:7d}   {b.steps:7d} {b.limited:7d}      {gap:.1e}     '
              f'{row["transverse_field_rms"]:.1e}       {(d / np.where(size > 0, size, 1)).max():.1e}         '
              f'{(d / np.where(here > 0, here, 1)).max():.1e}     {row["well_G"]:8.3f}')
    print(f'\nthe wells are at most {most:.1e} G apart; RULES.md allows a time step 0.2 G')


if __name__ == '__main__':
    {'with-references': with_references, 'table': table}[sys.argv[1]](*sys.argv[2:])
