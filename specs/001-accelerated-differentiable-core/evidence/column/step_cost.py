"""What a step of the column costs on a device, alone and with one derivative (T404).

    python3 .../evidence/column/step_cost.py OUT.json [--device gpu] [--steps 2000]

The 30 G case at P2 and at P3 on the mesh of RULES.md, from its start: seconds a step
of the run and of a forward pass for the resistivity, the least of three, everything
compiled before; what compiling takes; and the card's own peak. The case's 77,760
steps at these figures are what the fit is priced with.
"""
import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.config import estimate                                      # noqa: E402
from apollo.core import backend                                         # noqa: E402
from apollo.io import provenance                                        # noqa: E402
from apollo.verify import column, column_fit                            # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--steps', type=int, default=2000)
    a = ap.parse_args()
    import jax
    rows = []
    with jax.default_device(backend.device(a.device)), tempfile.TemporaryDirectory() as work:
        for order in (2, 3):
            p = column_fit.problem(30.0, work, order=order)
            e = estimate.estimate(p)
            p = dataclasses.replace(p, loop=dataclasses.replace(p.loop, times=(0.0, a.steps * e.dt * (1 - 1e-9))))
            m, at = column_fit.model(p), np.array([column.RESISTIVITY])
            m.hold(at)
            kinds = {'run': lambda: m.predict(at), 'forward, one parameter': lambda: m(at)}
            row = dict(order=order, triangles=int(p.disc.x.shape[0]), steps=sum(m.record.steps), steps_of_the_case=e.steps,
                       estimated_seconds_per_step=e.seconds_per_step, compile_seconds=e.first_loop_seconds)
            for name, f in kinds.items():
                began = time.perf_counter()
                f()
                first, each = time.perf_counter() - began, []
                for _ in range(3):
                    began = time.perf_counter()
                    f()
                    each.append(time.perf_counter() - began)
                row[name] = dict(first=first, seconds=each, seconds_per_step=min(each) / row['steps'])
            row['forward_over_run'] = min(row['forward, one parameter']['seconds']) / min(row['run']['seconds'])
            row['device_peak'] = estimate.peak_memory(jax.numpy.zeros(1))
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(a.out, 'w') as fh:
                json.dump(dict(provenance=provenance.gather(p.configuration.canonical(), jax.numpy.zeros(1)), rows=rows),
                          fh, indent=1)


if __name__ == '__main__':
    main()
