"""A dataset: one row for each member of a sweep, resumed by batch. PROTOTYPE.

    make_plan(folder, configuration, mesh_file, names, members, size, rule, observer)
    run(folder, observe)                    # again after a stop: the same command
    rows = read(folder)

The plan is made once and holds everything the rows depend on: the configuration,
the members, the batches, the SHA-256 of the mesh, the rule by which a frame is
called sound, the commit, the device, the versions and the date. `run` writes the
rows of a batch together, when the batch ends, so a stopped sweep has whole
batches or none. A batch that is not written is run as it was planned, never made
again from the members that are left: a member's last digits depend on the batch
it ran in (gates/G3.md, 3.5).

A row's provenance is complete or the row is refused, when it is written and when
it is read (Constitution, V); its mesh's SHA-256 and its batch are part of that.
Its date is that of the plan, so that a sweep that was stopped and one that was
not give the same bytes. When a batch ran is in log.jsonl, which is no part of
the dataset.

A member that is refused or not sound is a row that says so and from which frame.
`observe(problem)` gives `look(frame)`, a dict of numbers; the rule bounds some of
them, and `limited` and `refusals` of the frame, as {name: [least, most]}, either
of which may be null.
"""

import dataclasses
import datetime
import json
import math
import os
import shutil

import numpy as np

from apollo.config import parameters, problem, schema
from apollo.core import backend
from apollo.io import frames, provenance
from apollo.sweep import batch

PLAN, DATASET, LOG = 'plan.json', 'dataset.jsonl', 'log.jsonl'
ROW = ('member', 'batch', 'values', 'provenance', 'mesh_sha256', 'rule', 'status', 'sound_to', 'unsound_from',
       'broke', 'failed', 'steps', 'limited', 'refusals', 'ranges', 'frames')
STATUS = ('sound', 'unsound', 'failed')
# what of a row's provenance has to be what the plan's is
PINNED = ('commit', 'device', 'driver', 'precision', 'versions', 'date')


class SweepError(ValueError):
    """A sweep that cannot be planned, run or read."""


class RowRefused(SweepError):
    """A row that is not complete."""


def _write(path, text):
    frames.atomically(path, lambda fh: fh.write(text.encode()))


def _line(row):
    return json.dumps(row, sort_keys=True, allow_nan=False) + '\n'


def _provenance(configuration):
    return provenance.gather(configuration, backend.get('jax').zeros(1))


def _batch_file(folder, number):
    return os.path.join(folder, f'batch_{number:04d}.jsonl')


def _rule(rule):
    for name, bounds in rule.items():
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                and all(b is None or (isinstance(b, (int, float)) and math.isfinite(b)) for b in bounds)):
            raise SweepError(f'the rule for {name!r} has to be [least, most], got {bounds!r}')
    return {k: list(v) for k, v in rule.items()}


def make_plan(folder, configuration, mesh_file, names, members, size, rule, observer):
    """Write folder/plan.json and the mesh beside it. Refused if a plan is there."""
    if os.path.exists(os.path.join(folder, PLAN)):
        raise SweepError(f'{folder} has a plan already; a sweep is planned once')
    members = [[float(v) for v in m] for m in members]
    if not members or any(len(m) != len(names) for m in members) or not np.isfinite(members).all():
        raise SweepError(f'members has to be rows of {len(names)} finite numbers, one for each of {list(names)}')
    if size < 1:
        raise SweepError(f'a batch holds at least one member, got {size}')
    os.makedirs(folder, exist_ok=True)
    mesh = os.path.join(folder, configuration.mesh)
    if os.path.abspath(mesh_file) != os.path.abspath(mesh):
        shutil.copy(mesh_file, mesh)
    p = problem.build(configuration, folder)
    parameters.of(p, list(names))                               # refuses a name that is no parameter
    for m in members:                                           # and a value the core refuses, now
        parameters.written(configuration, names, m)
    block = _provenance(configuration.canonical())
    plan = dict(version=1, prototype=True, observer=observer, configuration=configuration.canonical(),
                mesh_sha256=provenance.sha256(mesh), names=list(names), members=members,
                batches=[list(range(k, min(k + size, len(members)))) for k in range(0, len(members), size)],
                rule=_rule(rule), provenance=block)
    _write(os.path.join(folder, PLAN), json.dumps(plan, indent=1, allow_nan=False) + '\n')
    return plan


def read_plan(folder):
    path = os.path.join(folder, PLAN)
    if not os.path.isfile(path):
        raise SweepError(f'{folder} holds no {PLAN}')
    with open(path) as fh:
        plan = json.load(fh)
    every = sorted(k for b in plan['batches'] for k in b)
    if every != list(range(len(plan['members']))):
        raise SweepError(f'{path}: the batches do not hold every member once')
    return plan


def _configuration(plan, member):
    return parameters.written(schema.Configuration.model_validate(plan['configuration']),
                              plan['names'], plan['members'][member])


def require_row(row, plan, number):
    """Refuse a row that is not the whole record of its member in batch `number`."""
    missing = [k for k in ROW if k not in row]
    if missing:
        raise RowRefused(f'the row has no {", ".join(missing)}')
    try:
        provenance.require_complete(row['provenance'])
    except provenance.IncompleteProvenance as e:
        raise RowRefused(f'member {row["member"]}: {e}') from None

    def refuse(why):
        raise RowRefused(f'member {row["member"]}: {why}')

    member = row['member']
    if not (isinstance(member, int) and 0 <= member < len(plan['members'])):
        refuse(f'there is no member {member!r} in the plan')
    if row['batch'] != dict(number=number, members=plan['batches'][number]) or member not in plan['batches'][number]:
        refuse(f'it says batch {row["batch"]}, which is not batch {number} of the plan')
    if row['mesh_sha256'] != plan['mesh_sha256']:
        refuse('its mesh is not the plan\'s (mesh_sha256)')
    if row['values'] != dict(zip(plan['names'], plan['members'][member])):
        refuse('its values are not the member\'s')
    if row['provenance']['configuration_hash'] != _configuration(plan, member).hash():
        refuse('its configuration hash is not that of its values')
    for key in PINNED:
        if row['provenance'][key] != plan['provenance'][key]:
            refuse(f'its {key} is not the plan\'s')
    if row['rule'] != plan['rule']:
        refuse('it was judged by another rule')
    if row['status'] not in STATUS:
        refuse(f'it has the status {row["status"]!r}')


def _broken(rule, seen):
    """The names of the rule's bounds that a frame's numbers do not keep."""
    bad = []
    for name, (least, most) in rule.items():
        if name not in seen:
            raise SweepError(f'the rule bounds {name!r}, and a frame has only {sorted(seen)}')
        v = seen[name]
        if not (math.isfinite(v) and (least is None or v >= least) and (most is None or v <= most)):
            bad.append(name)
    return bad


def row(plan, number, member, seen, failed, block):
    """The row of a member: `seen` is what `look` said of each frame it made, with
    the frame's t, steps, limited and refusals; `failed` its Failure or None."""
    unsound_from, broke = None, []
    for index, frame in enumerate(seen):
        bad = _broken(plan['rule'], frame) if index else []       # the start is the initial condition
        if bad:
            unsound_from, broke = index, bad
            break
    status = 'failed' if failed else 'unsound' if broke else 'sound'
    last = len(seen) - 1 if unsound_from is None else unsound_from - 1
    by_frame = {k: [f[k] for f in seen] for k in (seen[0] if seen else {})}
    ranges = {k: [min(v), max(v)] for k, v in by_frame.items() if k not in ('t', 'steps')}
    return dict(
        member=member, batch=dict(number=number, members=plan['batches'][number]),
        values=dict(zip(plan['names'], plan['members'][member])),
        provenance=dict(block, configuration_hash=_configuration(plan, member).hash(),
                        date=plan['provenance']['date']),
        mesh_sha256=plan['mesh_sha256'], rule=plan['rule'], status=status,
        sound_to=last if last >= 0 else None, unsound_from=unsound_from, broke=broke,
        failed=None if failed is None else dict(frame=failed.index, t=failed.t, refusals=failed.refusals,
                                                 reason=failed.reason),
        steps=sum(f['steps'] for f in seen), limited=sum(f['limited'] for f in seen),
        refusals=sum(f['refusals'] for f in seen) + (failed.refusals if failed else 0),
        ranges=ranges, frames=by_frame)


def run_batch(plan, number, p, make, look):
    """The rows of batch `number`."""
    members = plan['batches'][number]
    seen, failed = [[] for _ in members], [None] * len(members)
    for frame in batch.run(p.disc, make, np.array([plan['members'][m] for m in members]), p.loop):
        for k, f in enumerate(frame):
            if isinstance(f, batch.Failure):
                failed[k] = f
            elif f is not None:
                seen[k].append(dict(look(f), t=f.t, steps=f.steps, limited=f.limited, refusals=f.refusals))
    block = _provenance(plan['configuration'])
    return [row(plan, number, m, seen[k], failed[k], block) for k, m in enumerate(members)]


def _write_batch(folder, plan, number, rows):
    for r in rows:
        require_row(r, plan, number)
    if sorted(r['member'] for r in rows) != sorted(plan['batches'][number]):
        raise RowRefused(f'batch {number} has to give a row for each of {plan["batches"][number]}, '
                         f'got {[r["member"] for r in rows]}')
    _write(_batch_file(folder, number), ''.join(map(_line, rows)))


def _read_batch(folder, plan, number):
    with open(_batch_file(folder, number)) as fh:
        rows = [json.loads(line) for line in fh]
    for r in rows:
        require_row(r, plan, number)
    if sorted(r['member'] for r in rows) != sorted(plan['batches'][number]):
        raise RowRefused(f'batch {number} holds members {[r["member"] for r in rows]}')
    return rows


def run(folder, observe, observer, report=lambda *a: None):
    """Run the batches of the plan that are not written, and then write the
    dataset. Returns the rows."""
    plan = read_plan(folder)
    if plan['observer'] != observer:
        raise SweepError(f'this plan was made for {plan["observer"]!r}, not {observer!r}')
    mesh = os.path.join(folder, plan['configuration']['mesh'])
    if provenance.sha256(mesh) != plan['mesh_sha256']:
        raise SweepError(f'{mesh} is not the mesh the sweep was planned with')
    here = _provenance(plan['configuration'])
    for key in PINNED:
        if key != 'date' and here[key] != plan['provenance'][key]:
            raise SweepError(f'the sweep was planned with {key} {plan["provenance"][key]!r} and this is '
                             f'{here[key]!r}: rows of one dataset are made one way')
    todo = [(n, b) for n, b in enumerate(plan['batches']) if not os.path.exists(_batch_file(folder, n))]
    for number in range(len(plan['batches'])):                  # what is there is held before more is made
        if os.path.exists(_batch_file(folder, number)):
            _read_batch(folder, plan, number)
    if todo:
        p = problem.build(schema.Configuration.model_validate(plan['configuration']), folder)
        _, make = parameters.of(p, plan['names'])
        look = observe(p)
    for number, members in todo:
        began = datetime.datetime.now(datetime.timezone.utc)
        _write_batch(folder, plan, number, run_batch(plan, number, p, make, look))
        ended = datetime.datetime.now(datetime.timezone.utc)
        with open(os.path.join(folder, LOG), 'a') as fh:
            fh.write(json.dumps(dict(batch=number, began=began.isoformat(timespec='seconds'),
                                     ended=ended.isoformat(timespec='seconds'))) + '\n')
        report(number, len(plan['batches']), (ended - began).total_seconds())
    rows = [r for n in range(len(plan['batches'])) for r in _read_batch(folder, plan, n)]
    _write(os.path.join(folder, DATASET), ''.join(map(_line, rows)))
    return rows


def read(folder):
    """The rows of a finished sweep, each held to the plan."""
    plan = read_plan(folder)
    path = os.path.join(folder, DATASET)
    if not os.path.isfile(path):
        raise SweepError(f'{folder} has no {DATASET}: the sweep is not finished')
    with open(path) as fh:
        rows = [json.loads(line) for line in fh]
    for r in rows:
        batch_ = r.get('batch')
        number = batch_.get('number') if isinstance(batch_, dict) else None
        if not (isinstance(number, int) and 0 <= number < len(plan['batches'])):
            raise RowRefused(f'member {r.get("member")}: the row does not say which batch it ran in')
        require_row(r, plan, number)
    if sorted(r['member'] for r in rows) != list(range(len(plan['members']))):
        raise RowRefused(f'{path} holds the members {sorted(r["member"] for r in rows)}, not each of '
                         f'{len(plan["members"])} once')
    return rows
