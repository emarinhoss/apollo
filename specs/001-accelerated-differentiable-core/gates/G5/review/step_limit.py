"""Gate G5 review: the drive the sweep allows beside the drive its step can hold.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/step_limit.py OUT.json

`apollo.sweep.column` refuses a drive above 1,000 G, because the step is bounded by
the speed of light alone and not by the electrons' cyclotron frequency. That
figure is from the Gate G4 review (gates/G4/review/step_and_sources.py), which
computed it for one step: that of T404's fit, P2 on triangles of 2.5 mm at a cfl
of 2. A plan of the sweep chooses its own mesh, order and cfl. Nothing is run
here: for each of three plans the step the driver would take in the first frame
is worked out from the bound at the start, and with it the plasma frequency
times the step, the drive at which the plasma and the cyclotron frequency
together reach the integrator's limit on the imaginary axis, and whether the
sweep takes drives beyond it.
"""
import importlib.util
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import problem, schema                                     # noqa: E402
from apollo.core import driver, integrate, timestep                           # noqa: E402
from apollo.sweep import column as swept, dataset                             # noqa: E402
from apollo.verify import column                                              # noqa: E402

PLANS = {'the sweep as its command plans it: P2, 2.5 mm, cfl 1.5': dict(order=2, h=2.5e-3, cfl=1.5),
         'the mesh and cfl of T404\'s fit: P2, 2.5 mm, cfl 2': dict(order=2, h=2.5e-3, cfl=2.0),
         'the mesh of the tests: P2, 6 mm, cfl 1.5': dict(order=2, h=6e-3, cfl=1.5)}
DRIVES = (160.0, 400.0, 700.0, 1000.0)


def g4():
    spec = importlib.util.spec_from_file_location(
        'step_and_sources', os.path.join(HERE, '..', '..', 'G4', 'review', 'step_and_sources.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    out = sys.argv[1]
    most = g4().limit(integrate.STEPS[integrate.DEFAULT])
    said = dict(integrator=integrate.DEFAULT, stable_on_the_imaginary_axis_to=most, plans={})
    for label, shape in PLANS.items():
        with tempfile.TemporaryDirectory() as work:
            plan = swept.plan(os.path.join(work, 's'), [30.0], [5.03e-5], 1, end=4.2e-6, frames=21, **shape)
            p = problem.build(schema.Configuration.model_validate(plan['configuration']), os.path.join(work, 's'))
        cfl = timestep.default_cfl(p.disc.order) if p.loop.cfl is None else p.loop.cfl
        allowed = driver.allowed_step(p.disc, p.system, p.loop, cfl, p.u0, 0.0)
        frame = float(p.loop.times[1] - p.loop.times[0])
        dt = frame / driver.steps_for(frame, p.loop.safety * allowed)
        c0 = p.configuration.equations[2].c0
        eps0 = 1 / (column.MU0 * c0 ** 2)
        plasma = math.sqrt(column.DENSITY * column.E ** 2 / (eps0 * column.ME))
        at_limit = math.sqrt((most / dt) ** 2 - plasma ** 2) * column.ME / column.E / column.GAUSS

        def taken(g):
            try:
                swept.members([g], [5.03e-5])
                return True
            except dataset.SweepError:
                return False
        said['plans'][label] = dict(
            triangles=int(len(p.mesh.area)), step_s=dt, steps_to_4_2_us=int(round(4.2e-6 / dt)),
            plasma_frequency_times_step=plasma * dt, drive_at_the_limit_G=at_limit,
            drives={f'{g:g} G': dict(both_times_step=float(np.hypot(column.E * g * column.GAUSS / column.ME, plasma)) * dt,
                                     of_the_limit=float(np.hypot(column.E * g * column.GAUSS / column.ME, plasma)) * dt / most,
                                     taken_by_the_sweep=taken(g)) for g in DRIVES})
        print(label, json.dumps(said['plans'][label]), flush=True)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
