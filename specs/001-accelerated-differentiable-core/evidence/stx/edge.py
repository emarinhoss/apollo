"""The estimates PROPOSAL.md rests on. Arithmetic, no run of the core.

    python3 .../evidence/stx/edge.py [--out FILE]

A column of uniform resistivity and radius R in a field turning at omega: its profile F(r)
has, for a skin much thinner than R, z = R F'(R)/F(R) = R sqrt(-i omega mu0/eta).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost  # noqa: E402
import setup  # noqa: E402
from setup import E, GAUSS, ME, MU0  # noqa: E402

OMEGA = 2 * np.pi * setup.FREQUENCY
WALL_FIELD, LATER_PEAK, SEEN = 50.0, 4e18, 0.12     # G, p. 88; 1/m3, p. 92; of the peak, RULES.md


def pressure(gauss):
    return (gauss * GAUSS) ** 2 / (2 * MU0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    a = ap.parse_args()
    out = dict(coils=[], thin_plasma=[], cost={})
    for eta in (60e-6, 112e-6, 130e-6):
        z = setup.RADIUS * np.sqrt(-1j * OMEGA * MU0 / eta)
        # outside the plasma A = A_coils + c/r: B_theta = 2 B z/(1+z), B_normal = 2 B/(1+z)
        out['coils'].append(dict(resistivity=eta, tangential_G=float(abs(2 * setup.VACUUM_RMF * z / (1 + z))),
                                 normal_G=float(abs(2 * setup.VACUUM_RMF / (1 + z))),
                                 tangential_if_the_normal_is_held_G=float(abs(setup.VACUUM_RMF * z))))
    peak = setup.peak_density()
    for name, n in (('0.05 of the start', 0.05 * peak), ('0.3 of the start', 0.3 * peak), ('0.12 of the later peak', SEEN * LATER_PEAK)):
        depth = np.sqrt(ME / (MU0 * n * E ** 2))
        speed = E * WALL_FIELD * GAUSS * depth / ME     # screening by inertia alone: resistivity only thickens the sheet
        out['thin_plasma'].append(dict(density=n, where=name, electron_skin_mm=1e3 * depth, speed_m_s=speed, over_1e7=speed / 1e7, over_2e7=speed / 2e7,
                                       omega_over_collisions=OMEGA * ME / (n * E ** 2 * setup.RESISTIVITY),
                                       plasma_over_field_pressure=n * (setup.TEMPERATURE + setup.ION_TEMPERATURE) * E / pressure(WALL_FIELD)))
    for k, v in cost.costs()['windows'].items():        # twice the speed of light, twice the steps
        out['cost'][k] = dict(fit_h=2 * v['fit_h'], dollars=2 * v['fit_dollars'], with_mesh_h=2 * v['fit_and_its_mesh_h'], with_mesh_dollars=2 * v['fit_and_its_mesh_dollars'])
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
