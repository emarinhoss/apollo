"""Gate G5 review: the sweep of T503's job, made here on the CPU by other routes.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/rows_again.py WORK OUT.json
            [--h 2.5e-3] [--routes 4 1 8 alone] [--members 0 1 ...] [--beside DATASET_FOLDER]

The members are those of evidence/sweep/run_t503.sh: T404's column at 30, 60, 120
and 160 G and at 3e-5 and 5.03e-5 ohm m, P2, 21 frames to 4.2 us. A route is a
size of batch, or `alone`: each member by itself through `driver.run`, with the
configuration that `parameters.written` gives for it. The question is the one a
dataset is for: does what a row says of its member depend on how the member was
run? For each member: status, the frame it is sound to, what it broke, steps, the
limiter's count and the refusals by each route, and the largest difference of the
well between the routes at any frame.

`--h` is the side of the triangles; the job's is 2.5 mm, where a member is 21,777
steps. `--members` runs only those members of the route `alone`, so that several
processes can share it. `--beside` adds a sweep made elsewhere, a job's, as one
more route: its dataset, or the batches it wrote if it was cut, each row held to
its own plan as it is read. WORK keeps what was run, so a second start goes on
where the first stopped. OUT.json compares the members that every route has.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import parameters, problem, schema                       # noqa: E402
from apollo.core import backend, driver                                     # noqa: E402
from apollo.io import provenance                                            # noqa: E402
from apollo.sweep import batch, column as swept, dataset                    # noqa: E402

GAUSS, RESISTIVITY = [30.0, 60.0, 120.0, 160.0], [3e-5, 5.03e-5]
SHAPE = dict(end=4.2e-6, frames=21)
KEPT = ('status', 'sound_to', 'unsound_from', 'broke', 'steps', 'limited', 'refusals')


def _rest(row):
    """A row without what is its route's own: the batch, and the date and commit of its plan."""
    kept = {k: v for k, v in row.items() if k not in ('batch', 'provenance')}
    kept['provenance'] = {k: v for k, v in row['provenance'].items() if k not in ('date', 'commit', 'device', 'driver')}
    return json.dumps(kept, sort_keys=True)


def planned(work, size, h):
    folder = os.path.join(work, f'batches-of-{size}')
    if not os.path.exists(os.path.join(folder, dataset.PLAN)):
        swept.plan(folder, GAUSS, RESISTIVITY, size, h=h, **SHAPE)
    return folder


def alone(folder, plan, member):
    """The row of a member run by itself through driver.run."""
    c = schema.Configuration.model_validate(plan['configuration'])
    q = problem.build(parameters.written(c, plan['names'], plan['members'][member]), folder)
    look, seen, failed = swept.observer(q), [], None
    try:
        for f in q.run():
            seen.append(dict(look(f), t=f.t, steps=f.steps, limited=f.limited, refusals=f.refusals))
    except driver.RunFailure as e:
        refused = re.search(r'refused (\d+) time', str(e))
        failed = batch.Failure(len(seen), float(q.loop.times[len(seen)]), int(refused.group(1)) if refused else 0, str(e))
    number = next(n for n, b in enumerate(plan['batches']) if member in b)
    made = dataset.row(plan, number, member, seen, failed, dict(plan['provenance']))
    here = provenance.gather(plan['configuration'], backend.get('jax').zeros(1))      # where it ran, not where it was planned
    made['provenance'].update({k: here[k] for k in ('commit', 'device', 'driver')})
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--h', type=float, default=2.5e-3)
    ap.add_argument('--routes', nargs='+', default=['4', '1', '8', 'alone'])
    ap.add_argument('--members', type=int, nargs='+')
    ap.add_argument('--beside')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    base = planned(a.work, 4, a.h)                     # the plan as the job makes it: the others are held to its members
    plan = dataset.read_plan(base)
    count = len(plan['members'])
    routes, seconds, beside = {}, {}, None
    for route in a.routes:
        if route == 'alone':
            took = []
            for m in (a.members if a.members is not None else range(count)):
                path = os.path.join(a.work, f'alone-{m}.json')
                if not os.path.exists(path):
                    began = time.perf_counter()
                    made = alone(base, plan, m)
                    took.append(time.perf_counter() - began)
                    with open(path + '.part', 'w') as fh:
                        json.dump(made, fh)
                    os.replace(path + '.part', path)
                    print(f'alone: member {m} in {took[-1]:.0f} s', flush=True)
            routes['alone'] = {}
            for m in range(count):
                if os.path.exists(os.path.join(a.work, f'alone-{m}.json')):
                    with open(os.path.join(a.work, f'alone-{m}.json')) as fh:
                        routes['alone'][m] = json.load(fh)
            seconds['alone'] = took
        else:
            folder, took = planned(a.work, int(route), a.h), []
            if os.path.exists(os.path.join(folder, dataset.DATASET)):
                rows = dataset.read(folder)            # made before, perhaps at another commit: read, and held to its own plan
            else:
                rows = swept.run(folder, lambda n, of, s: (took.append(s), print(
                    f'batches of {route}: {n + 1} of {of} in {s:.0f} s', flush=True)))
            routes[f'batches of {route}'], seconds[f'batches of {route}'] = {r['member']: r for r in rows}, took
    if a.beside:
        theirs = dataset.read_plan(a.beside)
        if theirs['members'] != plan['members'] or any(theirs['configuration'][k] != plan['configuration'][k] for k in ('start', 'end', 'frames')):
            sys.exit(f'{a.beside} is a sweep of other members or of other frames than {base}')
        if os.path.exists(os.path.join(a.beside, dataset.DATASET)):
            theirs_rows = dataset.read(a.beside)
        else:                                          # a sweep that was cut: the batches it wrote, each row held to its plan
            theirs_rows = []
            for number in range(len(theirs['batches'])):
                path = os.path.join(a.beside, f'batch_{number:04d}.jsonl')
                if os.path.exists(path):
                    with open(path) as fh:
                        for line in fh:
                            theirs_rows.append(json.loads(line))
                            dataset.require_row(theirs_rows[-1], theirs, number)
        routes['the dataset beside'] = {r['member']: r for r in theirs_rows}
        beside = dict(the_mesh_has_the_same_sha256=theirs['mesh_sha256'] == plan['mesh_sha256'],
                      the_configuration_is_the_same=theirs['configuration'] == plan['configuration'])
    first = next(iter(routes))
    compared = sorted(set.intersection(*(set(rows) for rows in routes.values())))
    if not compared:
        print(f'no member is there by every route yet ({ {k: sorted(v) for k, v in routes.items()} }): nothing is compared')
        return
    said = []
    for m in compared:
        by = {route: rows[m] for route, rows in routes.items()}
        wells = {route: np.array(r['frames'].get('well_G', [])) for route, r in by.items()}
        base_well = wells[first]
        said.append(dict(
            member=m, gauss=plan['members'][m][0] * 1e4, resistivity=plan['members'][m][1],
            **{k: {route: r[k] for route, r in by.items()} for k in KEPT},
            the_same_by_every_route={k: len({json.dumps(r[k]) for r in by.values()}) == 1 for k in KEPT},
            well_at_the_end_G={route: (float(w[-1]) if len(w) else None) for route, w in wells.items()},
            **{f'largest_difference_of_the_well_from_{first.replace(" ", "_")}_G': {
                route: (float(np.abs(w - base_well).max()) if len(w) == len(base_well) and len(w) else None)
                for route, w in wells.items() if route != first}},
            limited_by_frame={route: r['frames'].get('limited') for route, r in by.items()},
            refusals_by_frame={route: r['frames'].get('refusals') for route, r in by.items()},
            # the batch is the route's own, and so are the date, the commit and the device of its plan
            the_same_row_but_for_what_is_the_routes_own={
                route: _rest(r) == _rest(by[first]) for route, r in by.items() if route != first}))
    with open(a.out, 'w') as fh:
        json.dump(dict(what='T503\'s sweep made by several routes', shape=dict(SHAPE, h=a.h),
                       provenance_of_the_plan_made_here=plan['provenance'], mesh_sha256=plan['mesh_sha256'],
                       provenance_of_each_route={route: next(iter(rows.values()))['provenance'] for route, rows in routes.items()},
                       the_dataset_beside=beside, members_each_route_has={k: sorted(v) for k, v in routes.items()},
                       seconds_beside_other_work=seconds, members=said), fh, indent=1)
    for s in said:
        print(json.dumps({k: s[k] for k in ('member', 'gauss', 'resistivity', 'status', 'sound_to', 'steps', 'limited',
                                             'the_same_by_every_route', 'the_same_row_but_for_what_is_the_routes_own')}))


if __name__ == '__main__':
    main()
