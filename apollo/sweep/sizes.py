"""Does the size of a batch matter to a member? (T501; gates/G3.md 3.5 left it open.) PROTOTYPE.

    python3 -m apollo.sweep.sizes [CASE ...] [--out FILE]

One member is run first in batches of each of SIZES, the other places filled with
other members, and alone by driver.run. For every frame: whether it is bit for bit
what the batch of each size before gave, and the largest difference of a component
over its size (verify/independence.py) from the member alone and from the batch of
one. Positions within a batch were measured by T302.
"""

import argparse
import json
import os
import tempfile

import numpy as np

from apollo.config import parameters, problem, schema
from apollo.core import backend, driver
from apollo.io import provenance
from apollo.sweep import batch
from apollo.verify import column, folders, independence

SIZES = (1, 2, 3, 4, 8, 16)


def _vortex(work):
    path = os.path.join(independence.EXAMPLES, 'euler', 'isentropicVortex', 'isentropicVortex.json')
    c = folders.read_configuration(path).canonical()
    c.update(end=0.1, frames=2)
    return schema.Configuration.model_validate(c), os.path.dirname(path)


def _column(h, end=1e-8):
    def make(work):
        c = column.configuration(30, 5e-5, end=end, frames=2, order=2, cfl=1.5, rise_time=1e-8)
        column.write(work, c, h)
        return c, work
    return make


# name: (the case, the names, the member measured, the others it is filled up with)
CASES = {
    'vortex': (_vortex, ('euler.gas_gamma',), (1.4,), lambda k: (1.2 + 0.05 * k,)),
    'column': (_column(6e-3), ('edge.B_rmf', 'friction.resistivity'), (30e-4, 5e-5),
               lambda k: ((10 + 5 * k) * 1e-4, 5e-5)),
    'column-limited': (_column(6e-3), ('edge.B_rmf', 'friction.resistivity'), (700e-4, 5e-5),
                       lambda k: ((10 + 5 * k) * 1e-4, 5e-5)),
    'column-fine': (_column(2.5e-3), ('edge.B_rmf', 'friction.resistivity'), (30e-4, 5e-5),
                    lambda k: ((10 + 5 * k) * 1e-4, 5e-5))}


def measure(name, sizes=SIZES):
    case, names, member, other = CASES[name]
    with tempfile.TemporaryDirectory() as work:
        c, folder = case(work)
        p = problem.build(c, folder)
        _, make = parameters.of(p, list(names))
        q = problem.build(parameters.written(c, names, member), folder)
        single = list(q.run())
        seen, rows = {}, []
        for n in sizes:
            members = np.array([member] + [other(k) for k in range(n - 1)], dtype=np.float64)
            frames = [f[0] for f in batch.run(p.disc, make, members, p.loop)]
            u = [np.asarray(f.u) for f in frames]
            rows.append(dict(
                size=n, steps=[f.steps for f in frames], limited=[f.limited for f in frames],
                same_bits_as=[m for m, v in seen.items() if all(np.array_equal(a, b) for a, b in zip(u, v))],
                from_alone=[independence.difference(q.system, a, f.u)[1] for a, f in zip(u, single)],
                from_a_batch_of_one=[independence.difference(q.system, a, b)[1]
                                     for a, b in zip(u, seen.get(1, u))]))
            seen[n] = u
    return dict(case=name, member=dict(zip(names, member)), on=str(backend.get('jax').zeros(1).device.device_kind),
                steps_alone=[f.steps for f in single], limited_alone=[f.limited for f in single], sizes=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cases', nargs='*', default=list(CASES))
    ap.add_argument('--out')
    a = ap.parse_args()
    import jax
    rows = []
    for name in a.cases:
        rows.append(measure(name))
        print(json.dumps(rows[-1]), flush=True)
        if a.out:
            with open(a.out, 'w') as fh:
                json.dump(dict(provenance=provenance.gather({'what': 'batch sizes', 'sizes': list(SIZES)},
                                                            backend.get('jax').zeros(1)), jax=jax.__version__,
                               rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
