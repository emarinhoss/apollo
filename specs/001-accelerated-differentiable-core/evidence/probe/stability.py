#!/usr/bin/env python3
"""What each explicit integrator does to an undamped oscillation.

    python3 stability.py [--out stability.json]

A two-fluid plasma carries an oscillation at the electron plasma frequency that
nothing in the ideal equations damps. An explicit Runge-Kutta scheme multiplies
its amplitude by |R(i w dt)| every step, where R is the scheme's stability
function. This script evaluates R by applying the SAME stepper functions the
probe integrates with to u' = lambda u, so the numbers describe the code and
not a formula copied beside it.

Reported for each scheme: the largest y with |R(iy)| <= 1 (how far up the
imaginary axis it is stable), the growth per step at the formation deck's
w_pe dt, the reach along the negative real axis (what bounds dt for the
dissipative part of the operator), and the same per right-hand-side evaluation,
which is the fair comparison because the schemes cost different amounts.
"""

import argparse
import json
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dg_maxwell as dg                           # noqa: E402

SCHEMES = {'rks2 (5 stages, order 2; the C++ default)': (dg.step_rks2, 5),
           'ssprk33 (3 stages, order 3)': (dg.step_ssprk33, 3),
           'ssprk104 (10 stages, order 4)': (dg.step_ssprk104, 10)}

# known-issues section 20: w_pe = 5.642e9 rad/s, dt = 3.57232e-11 s on the shipped mesh
FORMATION_Y = 5.642e9 * 3.57232e-11


def amplification(step, z):
    """R(z): one step of u' = z u from u = 1, with dt = 1."""
    return step(lambda u: z * u, np.ones_like(z), 1.0)


def last_stable(step, direction, upper):
    """Largest s such that |R(direction * t)| <= 1 for all 0 < t <= s.

    A scheme whose |R| exceeds 1 from the origin (growth ~ t^4 for the C++
    default) would otherwise be credited with the short interval on which that
    growth is still below round-off. It is tested first where the growth, if
    there is any, is a million times larger than round-off."""
    if np.abs(amplification(step, direction * np.array([0.05])))[0] > 1.0 + 1e-10:
        return 0.0
    t = np.linspace(0.0, upper, 2_000_001)[1:]
    bad = np.abs(amplification(step, direction * t)) > 1.0 + 1e-13
    return 0.0 if bad[0] else float(t[np.argmax(bad) - 1]) if bad.any() else float(upper)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    a = ap.parse_args()
    rows = []
    for name, (step, stages) in SCHEMES.items():
        imag = last_stable(step, 1j, 20.0)
        real = last_stable(step, -1.0, 60.0)
        # growth of an oscillation resolved as on the formation mesh, taking the
        # step that costs the same per unit of simulated time as rks2 at dt
        y_same_cost = FORMATION_Y * stages / 5.0
        g = float(np.abs(amplification(step, np.array([1j * FORMATION_Y])))[0] - 1.0)
        g_cost = float(np.abs(amplification(step, np.array([1j * y_same_cost])))[0] - 1.0)
        rows.append(dict(scheme=name, stages=stages,
                         imaginary_axis_limit=imag, imaginary_limit_per_stage=imag / stages,
                         real_axis_limit=real, real_limit_per_stage=real / stages,
                         growth_per_step_at_formation_dt=g,
                         growth_per_step_at_equal_cost=g_cost, y_at_equal_cost=y_same_cost))
    print(f'formation deck: w_pe dt = {FORMATION_Y:.4f}\n')
    print(f'{"scheme":44s} {"imag. limit":>11s} {"per stage":>9s} {"real limit":>10s} '
          f'{"per stage":>9s} {"growth/step":>12s} {"at equal cost":>14s}')
    for r in rows:
        print(f'{r["scheme"]:44s} {r["imaginary_axis_limit"]:11.4f} '
              f'{r["imaginary_limit_per_stage"]:9.4f} {r["real_axis_limit"]:10.4f} '
              f'{r["real_limit_per_stage"]:9.4f} {r["growth_per_step_at_formation_dt"]:+12.3e} '
              f'{r["growth_per_step_at_equal_cost"]:+14.3e}')
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(dict(formation_w_pe_dt=FORMATION_Y, schemes=rows), fh, indent=1)
            fh.write('\n')


if __name__ == '__main__':
    main()
