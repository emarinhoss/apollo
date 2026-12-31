"""Gate G5 review: what a member that is refused costs the batch it is in.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/work.py OUT.json

Nothing is timed, so the answer is the same on every machine. The mapped loop of
apollo/sweep/batch.py is one `while` over all its members: while any member still
has steps to take, the step is evaluated for every member, and the members that
are done keep what they had. So one call of it costs (the most steps of any
member) x (the size of the batch) evaluations of a step, and when one member is
refused the loop is called again for that member, at the cost of the whole batch.

Counted here, for batches of apollo/tests/test_sweep.py and some made of its
members: the steps evaluated by the batch; the steps its members take when each is
run alone, its refused attempts among them; and the first over the second, which
is how much faster than one member a batch-step has to be, per member, for the
batch to be worth making. A sweep's members would have to be told apart
beforehand to do better: by their number of steps, and by whether they are refused.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.core import driver                                               # noqa: E402
from apollo.sweep import batch                                               # noqa: E402
from apollo.tests import test_sweep as t                                     # noqa: E402

CALLS = []                              # one entry for each call of the mapped loop: (most steps, size)
PLANNED = []                            # the steps of every attempt a run alone plans


def counted(run):
    mapped = batch._mapped

    def recording(*a):
        inner = mapped(*a)

        def call(disc, values, u, t0, dt, last, steps):
            CALLS.append((int(np.max(np.asarray(steps))), len(steps)))
            return inner(disc, values, u, t0, dt, last, steps)
        return call
    planned = driver.planned

    def noting(loop, t0, t1, target):
        out = planned(loop, t0, t1, target)
        PLANNED.append(out[0])
        return out
    batch._mapped, driver.planned = recording, noting
    try:
        return run()
    finally:
        batch._mapped, driver.planned = mapped, planned


def measure(label, case, names, members, **loop):
    del CALLS[:], PLANNED[:]
    out = counted(lambda: t.together(case, names, members, **loop))
    calls = list(CALLS)
    kept = sum(f.steps for frame in out for f in frame if isinstance(f, driver.Frame))
    alone = []
    for values in members:
        del PLANNED[:]
        frames, why = counted(lambda: t.alone(case, names, values, **loop))
        alone.append(dict(member=list(values), steps_kept=sum(f.steps for f in frames), steps_tried=sum(PLANNED),
                          refusals=sum(f.refusals for f in frames), gave_up=why is not None))
    evaluated = sum(most * size for most, size in calls)
    tried = sum(a['steps_tried'] for a in alone)
    said = dict(batch=label, size=len(members), calls_of_the_mapped_loop=len(calls),
                frames=len(out) - 1, steps_evaluated_by_the_batch=evaluated, steps_kept_by_the_batch=kept,
                steps_tried_by_the_members_alone=tried, alone=alone,
                evaluated_over_tried_alone=evaluated / tried if tried else None)
    print(json.dumps({k: v for k, v in said.items() if k != 'alone'}), flush=True)
    return said


def main():
    out = sys.argv[1]
    c, v = t.column_case(), t.vortex_case()
    rows = [
        measure('the vortex, three gammas (4, 5 and 6 steps a frame)', v, t.VORTEX, t.GAMMAS),
        measure('the column: four calm members', c, t.COLUMN, (t.CALM,) * 4),
        measure('the column: three calm and one that is refused', c, t.COLUMN, (t.CALM, t.CALM, t.CALM, t.REFUSED)),
        measure('the column: three calm and one that gives up', c, t.COLUMN, (t.CALM, t.CALM, t.CALM, t.FAILS)),
        measure('the column: calm, limited, refused, fails (the test\'s)', c, t.COLUMN, (t.CALM, t.LIMITED, t.REFUSED, t.FAILS)),
        measure('the column: fifteen calm and one that is refused', c, t.COLUMN, (t.CALM,) * 15 + (t.REFUSED,)),
    ]
    with open(out, 'w') as fh:
        json.dump(dict(what='steps evaluated by a batch against the steps its members try alone', rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
