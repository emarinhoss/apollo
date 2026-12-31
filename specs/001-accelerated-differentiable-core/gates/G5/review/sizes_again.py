"""Gate G5 review: the size of a batch, measured again by another program.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/sizes_again.py OUT.json

gates/G5/results/T501/sizes.json says a member has the same bits in batches of 1,
2, 3, 4, 8 and 16. Two defects the review planted in the program that made it
(apollo/sweep/sizes.py: every batch said to have the bits of those before it
whether compared or not; a batch compared with itself) are seen by no test, so
the file is held here to a second measurement that shares none of that code: the
members and the fill of sizes.py, the frames compared with numpy, and each number
of the stored file beside what is found.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)

from apollo.tests import test_sweep as t                                     # noqa: E402
from apollo.verify import independence                                       # noqa: E402

SIZES = (1, 2, 3, 4, 8, 16)
STORED = os.path.join(HERE, '..', 'results', 'T501', 'sizes.json')
# as apollo/sweep/sizes.py has them: the member measured, and what fills the batch
TWO = ('edge.B_rmf', 'friction.resistivity')
CASES = {'vortex': (t.vortex_case, t.VORTEX, (1.4,), lambda k: (1.2 + 0.05 * k,)),
         'column': (t.column_case, TWO, (30e-4, 5e-5), lambda k: ((10 + 5 * k) * 1e-4, 5e-5)),
         'column-limited': (t.column_case, TWO, (700e-4, 5e-5), lambda k: ((10 + 5 * k) * 1e-4, 5e-5))}


def beside():
    spec = importlib.util.spec_from_file_location('beside', os.path.join(HERE, 'beside.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    out, frames = sys.argv[1], beside().frames
    with open(STORED) as fh:
        stored = {r['case']: r for r in json.load(fh)['rows']}
    said = []
    for name, (case, names, member, other) in CASES.items():
        single, _ = t.alone(case(), names, member)
        first, rows = None, []
        for n in SIZES:
            mine, _ = frames(case(), names, [member] + [other(k) for k in range(n - 1)], 0)
            u = [np.asarray(f.u) for f in mine]
            first = first or u
            theirs = next(s for s in stored[name]['sizes'] if s['size'] == n)
            from_alone = [independence.difference(case()[2].system, a, f.u)[1] for a, f in zip(u, single)]
            rows.append(dict(size=n, steps=[f.steps for f in mine], limited=[f.limited for f in mine],
                             the_bits_of_the_batch_of_one=all(np.array_equal(a, b) for a, b in zip(u, first)),
                             from_alone=from_alone, the_stored_file_says_from_alone=theirs['from_alone'],
                             the_stored_file_says_the_same_bits_as=theirs['same_bits_as'],
                             the_stored_file_has_these_very_numbers=theirs['from_alone'] == from_alone,
                             # the counts and the claim to the letter; the differences to a factor of two,
                             # which is what another machine of the same kind might move a rounding by
                             the_stored_file_agrees=bool(
                                 theirs['steps'] == [f.steps for f in mine] and theirs['limited'] == [f.limited for f in mine]
                                 and theirs['same_bits_as'] == [m for m in SIZES if m < n]
                                 and all((a == b == 0) or (a > 0 and b > 0 and 0.5 <= a / b <= 2)
                                         for a, b in zip(theirs['from_alone'], from_alone)))))
        said.append(dict(case=name, member=list(member), sizes=rows,
                         the_same_bits_at_every_size=all(r['the_bits_of_the_batch_of_one'] for r in rows),
                         largest_from_alone=max(max(r['from_alone']) for r in rows),
                         the_stored_file_agrees_at_every_size=all(r['the_stored_file_agrees'] for r in rows)))
        print(json.dumps({k: v for k, v in said[-1].items() if k != 'sizes'}), flush=True)
    with open(out, 'w') as fh:
        json.dump(dict(what='a member in batches of six sizes, measured without apollo/sweep/sizes.py', cases=said), fh, indent=1)


if __name__ == '__main__':
    main()
