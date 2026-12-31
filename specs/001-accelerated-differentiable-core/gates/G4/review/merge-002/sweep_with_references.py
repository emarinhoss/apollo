"""Gate G4 review, 2026-12-31, on a trial merge with specification 002 (resolve.py):
the same small sweep of the column planned twice, once with the configuration as
Milestone 5 makes it and once with specification 002's `references` in it.

    PYTHONPATH=. python3 sweep_with_references.py WORK      # in the root of the merged tree

Prints, for each, what the rows say: {name: [row, ...]} as JSON, or the refusal.
"""
import json
import os
import sys
import tempfile

from apollo.config import schema
from apollo.sweep import column as sweep, dataset
from apollo.verify import column

work = sys.argv[1]
GAUSS, ETAS = [30.0], [5.03e-5, 3.0e-5]
values = sweep.members(GAUSS, ETAS)
out = {}
for name in ('si', 'references'):
    c = column.configuration(GAUSS[0], values[0][1], end=0.2e-6, frames=2, order=2, cfl=1.5,
                             rise_time=sweep.column_fit.RISE)
    if name == 'references':
        c = c.model_copy(update=dict(references=schema.References(
            n0=column.DENSITY, B0=GAUSS[0] * column.GAUSS, L=column.RADIUS)))
    folder = os.path.join(work, name)
    with tempfile.TemporaryDirectory() as tmp:
        column.write(tmp, c, 2.5e-3)
        try:
            dataset.make_plan(folder, c, f'{tmp}/{c.mesh}', sweep.NAMES, values, 2, sweep.RULE, sweep.NAME)
        except Exception as e:
            out[name] = f'the plan is refused: {type(e).__name__}: {e}'
            continue
    try:
        rows = dataset.run(folder, sweep.observer, sweep.NAME)
    except Exception as e:
        out[name] = f'the run is refused: {type(e).__name__}: {e}'
        continue
    out[name] = [dict(member=r['member'], status=r['status'], broke=r['broke'], steps=r['steps'],
                      t=r['frames']['t'], well_G=r['frames']['well_G'],
                      greatest_speed_over_c0=r['frames']['greatest_speed_over_c0'],
                      gauss_over_ne=r['frames']['gauss_over_ne'], least_density=r['frames']['least_density'],
                      failed=r['failed'] and r['failed']['reason'][:200]) for r in rows]
print(json.dumps(out, indent=1))
