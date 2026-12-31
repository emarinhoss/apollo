"""Gate G5 review: how far inside its bound was each member of T501's test?

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/margins.py OUT.json

The test holds a batched member to ten times the largest of three measures of
what rounding does to that member alone. A bound that is far above what a batch
does would let a small defect through; one that is close says the test is sharp.
For every member of the four batches of apollo/tests/test_sweep.py and every
frame: the difference of the batched member from the member alone, the three
measures of rounding, the bound, and the first over the second.

A difference of exactly 0 against a bound of exactly 0 is a member that the batch
gives bit for bit: the test's `<=` passes it, and it would fail at one unit in the
last place.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.core import driver                                               # noqa: E402
from apollo.tests import test_sweep as t                                     # noqa: E402
from apollo.verify import independence                                       # noqa: E402


def batches():
    case = t.vortex_case()
    bounds = [t.alone(case, t.VORTEX, v)[0][0].bound for v in t.GAMMAS]
    return {
        'the vortex, three gammas': (case, t.VORTEX, t.GAMMAS, {}),
        'the column: calm, limited, refused, fails': (t.column_case(), t.COLUMN, (t.CALM, t.LIMITED, t.REFUSED, t.FAILS), {}),
        'the column: calm, and one that fails in the second frame': (t.column_case(), t.COLUMN, (t.CALM, t.LATE),
                                                                    dict(max_refusals=2)),
        'the vortex at a fixed step': (case, t.VORTEX, t.GAMMAS, dict(fixed_dt=float(np.sort(bounds)[1]) * 0.97))}


def main():
    out, said = sys.argv[1], []
    for label, (case, names, members, loop) in batches().items():
        together = t.together(case, names, members, **loop)
        system = case[2].system
        for k, values in enumerate(members):
            mine, failed = t.alone(case, names, values, **loop)
            others = [t.alone(case, names, values, t.rounded(s), **loop)[0] for s in t.SEEDS]
            for i, f in enumerate(mine):
                g = together[i][k]
                if not isinstance(g, driver.Frame):
                    continue
                rounding = [independence.difference(system, o[i].u, f.u)[1] for o in others]
                off, bound = independence.difference(system, g.u, f.u)[1], independence.bound(rounding)
                said.append(dict(batch=label, member=list(values), frame=i, from_alone=off, rounding=rounding, bound=bound,
                                 of_the_bound=(off / bound if bound else None),
                                 the_same_bits=bool(np.array_equal(np.asarray(g.u), np.asarray(f.u))),
                                 bound_of_the_frame_in_the_batch_over_alone=float(g.bound / f.bound) if f.bound else None))
                print(json.dumps(said[-1]), flush=True)
    with open(out, 'w') as fh:
        json.dump(dict(what='T501\'s test: a batched member against the member alone, and its bound', rows=said), fh, indent=1)


if __name__ == '__main__':
    main()
