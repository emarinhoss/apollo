"""The formation deck on the core, stepped exactly as the C++ solver steps it.

    python3 .../evidence/formation/solver_steps.py --out FOLDER --frames N [--device gpu] [--steps K]

The core's `rks2` is the solver's integrator, and at the deck's cfl the solver's
step is the core's bound while light is the fastest wave (T108). With that step,
fixed, and no limiter, both codes do the same arithmetic in another order. What
is left between their frames is round-off and what the run makes of it: the
operator over a whole trajectory, with no difference of time integration in it.
Written: frame_NNNN.npz with the state, and steps.json. --steps K does K steps
in all, to try the program.

    python3 .../evidence/formation/solver_steps.py --out FOLDER --against WINDOW RUN --to FILE

compares the frames that are in FOLDER with the solver's, by the committed window.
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


class Steps:
    """A folder of this program, as `formation.compare` reads a run."""

    def __init__(self, folder, mesh_sha256):
        self.folder, self.status = folder, {'mesh_sha256': mesh_sha256}
        self.configuration = schema.Configuration.model_validate(self._read(1).configuration)

    def _read(self, n):
        return frames.read(os.path.join(self.folder, f'frame_{n:04d}.npz'))

    def frame(self, n):
        stored = self._read(n)
        if stored.provenance['configuration_hash'] != self.configuration.hash() or stored.frame.index != n:
            raise ValueError(f'frame {n} of {self.folder} is of another run')
        return stored.frame


def against(folder, window, run, to):
    from apollo.verify import formation
    with open(window) as fh:
        w = json.load(fh)
    # the mesh is the deck's own, which `main` took from the same checkout
    rows = formation.compare(w, formation.SolverRun(run), Steps(folder, provenance.sha256(os.path.join(
        case.EXAMPLES, os.path.dirname(case.FORMATION), 'disc.msh'))))
    for r in rows:
        print(r['frame'], f"{r['worst_share']:.2e} of the tolerance in {r['worst']}, largest difference "
              f"over the size {max(r['difference']):.1e}")
    with open(to, 'w') as fh:
        json.dump(rows, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int)
    ap.add_argument('--against', nargs=2, metavar=('WINDOW', 'RUN'))
    ap.add_argument('--to')
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--steps', type=int)
    a = ap.parse_args()
    if a.against:
        return against(a.out, *a.against, a.to)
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
