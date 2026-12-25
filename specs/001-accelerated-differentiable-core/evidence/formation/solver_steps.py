"""The formation deck on the core, stepped exactly as the C++ solver steps it.

    python3 .../evidence/formation/solver_steps.py --out FOLDER --frames N [--device gpu] [--steps K]

The core's `rks2` is the solver's integrator, and at the deck's cfl the solver's
step is the core's bound while light is the fastest wave (T108). With that step,
fixed, and no limiter, both codes do the same arithmetic in another order. What
is left between their frames is round-off and what the run makes of it: the
operator over a whole trajectory, with no difference of time integration in it.
Written: frame_NNNN.npz with the state, and steps.json. --steps K does K steps
in all, to try the program.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.abspath(os.path.join(HERE, *['..'] * 4)), HERE]
import case                                                      # noqa: E402
from apollo.config import problem, schema                       # noqa: E402
from apollo.core import backend, driver, timestep                # noqa: E402
from apollo.io import frames, provenance                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, required=True)
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--steps', type=int)
    a = ap.parse_args()
    import jax
    os.makedirs(a.out, exist_ok=True)
    with jax.default_device(backend.device(a.device)):
        c, meshes = case.configuration('formation')
        c = schema.Configuration.model_validate(dict(c, integrator='rks2', positivity='none'))
        p = problem.build(c, meshes)
        dt = float(timestep.bound(p.disc, backend.get('jax').asarray(p.u0), 0.0, p.system, c.cfl))
        times = p.loop.times[:a.frames + 1] if a.steps is None else (0.0, a.steps * dt)
        loop = driver.TimeLoop(times=times, integrator='rks2', cfl=c.cfl, safety=c.safety, fixed_dt=dt,
                               positivity='none')
        rows, start = [], time.perf_counter()
        for f in driver.run(p.disc, p.system, p.u0, loop):
            block = provenance.gather(c.canonical(), f.u)
            frames.write(os.path.join(a.out, f'frame_{f.index:04d}.npz'), f, c.canonical(), block)
            rows.append(dict(frame=f.index, time=f.t, steps=f.steps, dt=f.dt, last_dt=f.last_dt,
                             finite=bool(np.isfinite(np.asarray(f.u)).all())))
            with open(os.path.join(a.out, 'steps.json'), 'w') as fh:
                json.dump(dict(provenance=block, frames=rows, seconds=time.perf_counter() - start), fh, indent=1)
            print(rows[-1], flush=True)


if __name__ == '__main__':
    main()
