"""Gate G5 review: which members have counts that rounding alone changes?

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/counts.py OUT.json

notes/T501.md says that the column at 1,000 G and at 600 G, run alone beside itself
with its start changed by 2e-16, does not keep its counts, and names no command.
This is one: T404's column as apollo/tests/test_sweep.py has it (P2, triangles of
6 mm, a rise of 10 ns), two frames of 10 ns, at drives from 30 to 1,000 G, each run
alone through `driver.run` as it is and from three starts that differ from it by a
factor 1 +- 2e-16 at every value (the seeds of the test). For each drive: the
steps, the refusals and the limiter's count of every frame by each of the four,
whether the four agree, and the first frame that the sweep's rule would call
unsound (a refusal or a scaling) by each: that frame is what a row says, the
counts are what it carries.
"""
import functools
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import problem                                            # noqa: E402
from apollo.tests import test_sweep as t                                     # noqa: E402
from apollo.verify import column                                             # noqa: E402

GAUSS = (30, 150, 300, 450, 600, 700, 1000)
FRAME = 1e-8


@functools.cache
def case():
    work = tempfile.mkdtemp()
    c = column.configuration(30, 5e-5, end=2 * FRAME, frames=2, order=2, cfl=1.5, rise_time=1e-8)
    column.write(work, c, 6e-3)
    return c, work, problem.build(c, work)


def counts(frames, why):
    return dict(by_frame=[(f.steps, f.refusals, f.limited) for f in frames], gave_up=why and why.split(': ')[0],
                unsound_from=next((f.index for f in frames if f.index and (f.refusals or f.limited)), None))


def main():
    out, rows = sys.argv[1], []
    for g in GAUSS:
        values = (g * 1e-4, 5e-5, 1e-8)
        runs = {'as it is': counts(*t.alone(case(), t.COLUMN, values))}
        for seed in t.SEEDS:
            runs[f'signs of seed {seed}'] = counts(*t.alone(case(), t.COLUMN, values, t.rounded(seed)))
        first = runs['as it is']
        rows.append(dict(gauss=g, runs=runs,
                         the_counts_are_the_same=all(r['by_frame'] == first['by_frame'] and r['gave_up'] == first['gave_up']
                                                     for r in runs.values()),
                         the_first_unsound_frame_is_the_same=len({r['unsound_from'] for r in runs.values()}) == 1))
        print(json.dumps(rows[-1]), flush=True)
        with open(out, 'w') as fh:
            json.dump(dict(what='counts of a member alone, as it is and from three starts 2e-16 away', frame_seconds=FRAME,
                           seeds=list(t.SEEDS), rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
