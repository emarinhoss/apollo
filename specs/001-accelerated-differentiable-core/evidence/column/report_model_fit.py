"""The report's own model fitted to the same data by the same rules as the core (T404).

    python3 .../evidence/column/report_model_fit.py OUT.json [--start 5.25e-5]

`verify/hall_column.py` has what LA-8516-MS computes: ions that do not move, no inertia
of the electrons, no speed of light. The data, the sigma of a point and the rise of
0.1 us are those of RULES.md. One linear step from --start with a difference for the
slope: how far it moves says whether the start was near enough.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.verify import column_fit, hall_column                       # noqa: E402

FIT = os.path.join(REPO, 'specs/001-accelerated-differentiable-core/gates/G4/results/T404/fit/fit.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--start', type=float, default=5.25e-5)
    a = ap.parse_args()
    with open(FIT) as fh:
        f = json.load(fh)
    data, sigma = np.array(f['data_G']), np.array(f['sigma_G'])

    def well(eta):
        return hall_column.solve(30.0, 15e-6, eta, samples=30, rise_time=1e-7)[1][1:]
    at = well(a.start)
    slope = (well(1.01 * a.start) - at) / (0.01 * a.start)
    moved = column_fit.moved(slope, sigma, data - at)
    left = data - at - slope * moved
    said = dict(start=a.start, resistivity=a.start + moved, core=f['resistivity'], chi2_at_the_start=float((((data - at) / sigma) ** 2).sum()),
                chi2=float(((left / sigma) ** 2).sum()), rms_G=float(np.sqrt((left ** 2).mean())), core_chi2=f['chi2'], well_G=at.tolist())
    print(json.dumps(said))
    with open(a.out, 'w') as fh:
        json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
