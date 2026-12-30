"""What `problem.build` makes of the shipped configurations, as hashes of its arrays.

    python3 specs/002-normalized-multifluid/evidence/bits.py [--root CHECKOUT]

For the column of apollo/verify/column.py and every configuration kept beside a shipped
deck: the initial state, the mesh, the output times, the operator, one right-hand side on
a random state and its fastest wave, all in NumPy. Run on two checkouts on one machine, the
same lines mean the same bits. results/bits.txt is the output at the merge `de94751`,
before N01, and again after N03: one file, because the two were identical.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.abspath(__file__)
ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--root', default=os.path.abspath(os.path.join(HERE, *['..'] * 4)))
ROOT = os.path.abspath(ap.parse_args().root)
sys.path.insert(0, ROOT)

from apollo.config import problem, schema          # noqa: E402
from apollo.verify import column, decks            # noqa: E402

if not problem.__file__.startswith(ROOT + os.sep):
    raise SystemExit(f'{problem.__file__} is not of {ROOT}')


def bits(*arrays):
    s = hashlib.sha256()
    for a in arrays:
        s.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return s.hexdigest()[:16]


def flat(v):
    return [w for x in v for w in flat(x)] if isinstance(v, tuple) else [v]


def line(name, c, folder):
    p = problem.build(c, folder, 'numpy')
    u, t = decks.random_state(np.random.default_rng(1), p.u0), c.start + 0.37 * (c.end - c.start)
    operator = flat(tuple(getattr(p.disc, f) for f in p.disc.__dataclass_fields__))
    return ' '.join((name, c.hash()[:12], bits(p.u0), bits(*p.mesh), bits(*p.loop.times),
                     bits(*[a for a in operator if not isinstance(a, str)]),
                     bits(p.disc.rhs(u, t, p.system)), bits(p.disc.fastest_wave(u, t, p.system))))


print('configuration, its hash, initial state, mesh, times, operator, right-hand side, fastest wave')
with tempfile.TemporaryDirectory() as work:
    c = column.configuration(30.0, end=15e-6, frames=60, order=2, cfl=1.5)
    column.write(work, c, 2.5e-3)
    print(line('column', c, work))
count = 1
for pin in decks.shipped():
    path = decks.beside(pin)
    if os.path.exists(path):
        with open(path) as fh:
            c = schema.Configuration.model_validate(json.load(fh))
        print(line(os.path.relpath(path, os.path.join(ROOT, 'examples', 'unstructuredDG')), c, os.path.dirname(path)))
        count += 1
print(f'{count} configurations')
