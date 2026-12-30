"""Gate G4 review: the step of the fitted column beside what its source terms ask of it.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/step_and_sources.py [--out FILE]

Nothing is run. The driver's bound on a step (apollo/core/timestep.py) is from the fastest
wave alone. The sources of the two-fluid column have rates of their own: the electrons'
plasma frequency, their cyclotron frequency, and the friction. This program computes

- for each integrator of apollo/core/integrate.py, the largest w dt at which one step of
  y' = i w y does not grow: where an oscillation that nothing damps stops being stable;
- for the column as T404 fitted it (the constants of apollo/verify/column.py, the steps
  stored in gates/G4/results/T404/fit-1us/fit.json): each rate times the step, at the field
  of the fit, at the deepest well of the 160 G prediction, and at each cfl the milestone tried;
- by how much the density, or the field, of a member of a sweep could be raised at that step
  before the plasma frequency, or the two together, pass the integrator's limit.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
FIT = os.path.join(SPEC, 'gates', 'G4', 'results', 'T404', 'fit-1us')
sys.path.insert(0, os.path.normpath(os.path.join(SPEC, '..', '..')))

from apollo.core import integrate                                    # noqa: E402
from apollo.verify import column                                     # noqa: E402

C0, GAUSS = 3e6, 1e-4               # the reduced speed of light of column.configuration; tesla in a gauss


def limit(step, most=12.0, points=1200001):
    """The largest w with |R(i w)| <= 1 below `most`, R one step of y' = i w y of size 1."""
    w = np.linspace(0.0, most, points)
    grows = np.abs(step(lambda y, t: 1j * w * y, np.ones_like(w, dtype=complex), 0.0, 1.0)) > 1 + 1e-12
    grows[w < 1e-3] = False
    first = np.nonzero(grows)[0]
    return float(w[first[0] - 1]) if len(first) else None


def read(name):
    with open(os.path.join(FIT, name + '.json')) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out')
    a = ap.parse_args()
    fit, chosen, predicted = read('fit'), read('chosen'), read('predict')
    dt = fit['t_us'][-1] * 1e-6 / fit['steps']
    eps0 = 1 / (column.MU0 * C0 ** 2)
    plasma = float(np.sqrt(column.DENSITY * column.E ** 2 / (eps0 * column.ME)))
    friction = fit['resistivity'] * column.DENSITY * column.E ** 2 / column.ME

    def cyclotron(gauss):
        return column.E * gauss * GAUSS / column.ME

    limits = {name: limit(step) for name, step in integrate.STEPS.items()}
    most = limits[integrate.DEFAULT]
    deepest = float(np.abs(predicted['well_G']).max())
    fields = {'the drive of the fit, 30 G': 30.0, 'the drive of the prediction, 160 G': 160.0,
              'the deepest well of the prediction': deepest}
    said = dict(
        integrator=integrate.DEFAULT, stable_on_the_imaginary_axis_to=limits,
        cfl=chosen['cfl'], step_s=dt, steps=fit['steps'], end_us=fit['t_us'][-1],
        plasma_frequency_rad_s=plasma, plasma_frequency_times_step=plasma * dt,
        friction_rate_1_s=friction, friction_rate_times_step=friction * dt,
        at_the_field={name: dict(gauss=g, cyclotron_times_step=cyclotron(g) * dt,
                                 both_times_step=float(np.hypot(cyclotron(g), plasma)) * dt,
                                 of_the_limit=float(np.hypot(cyclotron(g), plasma)) * dt / most)
                      for name, g in fields.items()},
        plasma_frequency_times_step_at_each_cfl_tried={
            n[len('cfl-'):-len('.json')]: dict(times_step=plasma * dt * read(n[:-5])['cfl'] / chosen['cfl'],
                                              refusals=read(n[:-5])['refusals'])
            for n in sorted(os.listdir(FIT)) if n.startswith('cfl-')},
        # at this step: the density at which the plasma frequency alone is at the limit, and the
        # field at which the two together are, at the column's density
        density_could_rise_by=(most / (plasma * dt)) ** 2,
        field_at_the_limit_G=float(np.sqrt((most / dt) ** 2 - plasma ** 2) * column.ME / column.E / GAUSS))
    print(json.dumps(said, indent=1))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
