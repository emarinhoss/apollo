"""The largest cfl at which the first tenth of an RMF period has the same answer.

    python3 .../evidence/formation/largest_cfl.py --window WINDOW.json --out FILE [--device gpu]

T305 (c). The formation deck is run to 0.1 of a period at multiples of its own
cfl, 1/3, and each end is compared with the end at the deck's cfl. "The same
answer" is the tolerance of the comparison with the C++ solver, component by
component, at the window's first frame, 0.083 of a period: it is read from the
committed window and not chosen here. The solver's error grows with the time,
so at 0.1 of a period that tolerance is the stricter one. The search goes up
until a run is refused or differs by more, and the largest cfl before that is
the answer. --steps K stops every run after K steps' time, to try the program.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.abspath(os.path.join(HERE, *['..'] * 4)), HERE]
import case                                                      # noqa: E402
from apollo.config import problem, schema                       # noqa: E402
from apollo.core import backend, driver                          # noqa: E402
from apollo.io import provenance                                  # noqa: E402
from apollo.tools import runs                                    # noqa: E402
from apollo.verify import independence                           # noqa: E402

MULTIPLES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--window', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--steps', type=int)
    a = ap.parse_args()
    import jax
    with open(a.window) as fh:
        w = json.load(fh)
    allowed = np.array(w['frames'][0]['tolerance'])
    with jax.default_device(backend.device(a.device)):
        c, meshes = case.configuration('formation-tenth')
        c = schema.Configuration.model_validate(c)
        p = problem.build(c, meshes)
        if runs._names(c, p.system) != w['components']:
            raise SystemExit('the window is for other components')
        times = p.loop.times if a.steps is None else (0.0, a.steps * 3.2e-11)
        rows, reference, largest = [], None, None
        for k in MULTIPLES:
            loop = dataclasses.replace(p.loop, cfl=c.cfl * k, times=times, max_refusals=0)
            start = time.perf_counter()
            row = dict(multiple=k, cfl=loop.cfl)
            try:
                end = list(driver.run(p.disc, p.system, p.u0, loop))[-1]
            except driver.RunFailure as e:
                rows.append(dict(row, refused=str(e), same=False))
            else:
                u = np.asarray(end.u)
                reference = u if reference is None else reference
                over = np.abs(u - reference).max(axis=(0, 1)) / independence.sizes(p.system, reference)
                share = np.where(over == 0, 0, over / np.where(allowed > 0, allowed, 1e-300))
                worst = int(share.argmax())
                rows.append(dict(row, steps=end.steps, dt=end.dt, limited=end.limited,
                                 seconds=time.perf_counter() - start, difference=over.tolist(),
                                 worst=w['components'][worst], worst_share=float(share[worst]),
                                 same=bool((share <= 1).all())))
                block = provenance.gather(c.canonical(), end.u)
            print({n: v for n, v in rows[-1].items() if n != 'difference'}, flush=True)
            if rows[-1]['same']:
                largest = loop.cfl
            with open(a.out, 'w') as fh:
                json.dump(dict(largest=largest, components=w['components'], provenance=block,
                               time=times[-1], rows=rows), fh, indent=1)
            if not rows[-1]['same']:
                break
    return 0


if __name__ == '__main__':
    sys.exit(main())
