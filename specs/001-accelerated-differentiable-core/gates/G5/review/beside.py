"""Gate G5 review: does a member depend on its place in a batch, or on what it runs beside?

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/beside.py OUT.json

The milestone measured the size of a batch with its member first and calm members
beside it (apollo/sweep/sizes.py). Here one member of T404's column (P2, triangles
of 6 mm, two frames of 5 ns, as apollo/tests/test_sweep.py has it) is run in
batches of four: in each place, and beside members that are calm, that the limiter
acts in, that are refused and tried again, and that give up. For each batch: the
member's own counts, and whether every frame has the bits of the first batch.
The same for a member the limiter acts in, and for the vortex beside members with
other numbers of steps. Nothing here is asserted; the result file is the finding.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import parameters                                        # noqa: E402
from apollo.core import driver                                              # noqa: E402
from apollo.sweep import batch                                              # noqa: E402
from apollo.tests import test_sweep as t                                    # noqa: E402

CALMER = [(20e-4, 5e-5, 1e-8), (40e-4, 4e-5, 1e-8), (50e-4, 6e-5, 1e-8)]


def frames(case, names, members, k):
    p = case[2]
    _, make = parameters.of(p, list(names))
    out = list(batch.run(p.disc, make, np.array(members, dtype=np.float64), p.loop))
    mine = [f[k] for f in out]
    return mine, [[type(g).__name__ if not isinstance(g, driver.Frame) else (g.steps, g.refusals, g.limited)
                   for g in f] for f in out]


def compare(case, names, member, batches):
    """`batches`: {label: (members, where the member is)}. The first is what the others are held against."""
    said, first = [], None
    for label, (members, k) in batches.items():
        mine, everyone = frames(case, names, members, k)
        u = [np.asarray(f.u) for f in mine]
        if first is None:
            first = u
        said.append(dict(
            batch=label, place=k, counts_of_the_member=[(f.steps, f.refusals, f.limited) for f in mine],
            counts_of_every_member_by_frame=everyone,
            same_bits_as_the_first_batch=all(np.array_equal(a, b) for a, b in zip(u, first)),
            largest_difference_from_the_first_batch=max(float(np.abs(a - b).max()) for a, b in zip(u, first))))
        print(json.dumps(said[-1]), flush=True)
    return dict(member=list(member), batches=said)


def main():
    out = sys.argv[1]
    col, vor = t.column_case(), t.vortex_case()
    results = {}
    for name, member in (('calm', t.CALM), ('limited', t.LIMITED)):
        others = [m for m in CALMER]
        batches = {'first, beside three calm members': ([member] + others, 0)}
        for k in (1, 2, 3):
            members = list(others)
            members.insert(k, member)
            batches[f'in place {k}, beside the same three'] = (members, k)
        batches['first, beside one the limiter acts in, one refused three times and one that gives up'] = (
            [member, t.LIMITED if member is not t.LIMITED else t.CALM, t.REFUSED, t.FAILS], 0)
        batches['last, beside the same three'] = (
            [t.LIMITED if member is not t.LIMITED else t.CALM, t.REFUSED, t.FAILS, member], 3)
        results[f'column, {name}'] = compare(col, t.COLUMN, member, batches)
    g = (1.4,)
    results['vortex'] = compare(vor, t.VORTEX, g, {
        'first, beside three of its own gamma': ([g, g, g, g], 0),
        'first, beside gammas with more and with fewer steps': ([g, (1.9,), (1.2,), (1.6,)], 0),
        'last, beside the same three': ([(1.9,), (1.2,), (1.6,), g], 3),
        'second, beside one whose start is not admissible': ([(0.5,), g, (1.2,), (1.9,)], 1)})
    with open(out, 'w') as fh:
        json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
