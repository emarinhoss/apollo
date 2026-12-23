#!/usr/bin/env python3
"""The RMF penetration parameter (nu_ei/omega_ce)(R/delta), from published numbers.

K. F. McKenna, "The RMF Concept", Los Alamos report LA-8516-MS (1980), reproduces
two computed penetration histories of Hugrass, Jones and Phillips for a plasma
column with R = 2.5 cm, T_e = 7 eV, n = 1e14 cm^-3 and omega = 5e6 s^-1, and
states the parameter for each: 1.7 at B_omega = 30 G (partial penetration, its
Fig. 4) and 0.3 at 160 G (complete penetration, its Fig. 5). Its Eq. (13) gives
the same parameter as

    1.2e-16 sqrt(omega ln(Lambda)) n R / (B_omega T_e^(3/4))      [cm, G, eV, s]

and its Eq. (12) the condition for complete penetration: parameter < 1.

K. E. Miller's thesis on the Star Thrust Experiment (University of Washington,
2001) states the same form - "penetration tends to occur for gamma > lambda",
gamma = omega_ce/nu_ei, lambda = r_p/delta - and reports the resistivities it
inferred for that experiment: 130 micro-ohm-metres while the flux built up
(an upper bound), 20 while it decayed, 112 in the two-dimensional simulation
that was matched to the build-up, and 1.6 classically.

This script does arithmetic on those numbers and on the shipped formation deck.
It runs no simulation. It exists so that every number quoted in research.md
section 9 has a command behind it:

  * the resistivity the stated 1.7 implies, and what Eq. (13) gives for the
    same case - two routes to one number, as a check that the report was read
    correctly;
  * the parameter at 160 G with that resistivity, against the stated 0.3;
  * the largest well the column can carry, mu0 n e omega R^2 / 2, against the
    dashed line the two figures draw;
  * the same parameter for examples/.../03-formation/formation.pin, read from
    the deck's own preamble;
  * the same parameter for the Star Thrust Experiment at each of the thesis's
    resistivities. This one is an order of magnitude and no more: it puts the
    experiment's PEAK density in a formula for a column of UNIFORM density.

    python3 penetration_parameter.py [--out results.json]
"""

import argparse
import json
import math
import os
import re
import sys

E = 1.602176634e-19
ME = 9.1093837015e-31
MU0 = 4.0e-7 * math.pi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
DECK = os.path.join(REPO, 'examples', 'unstructuredDG', 'multifluid', 'rmf_frc',
                    'phase3', '03-formation', 'formation.pin')


def parameter(n, b_omega, radius, omega, eta):
    """SI in; returns dict with the parameter and the two ratios it is built from."""
    nu_ei = n * E * E * eta / ME
    w_ce = E * b_omega / ME
    delta = math.sqrt(2.0 * eta / (MU0 * omega))
    gamma = w_ce / nu_ei
    lam = radius / delta
    return dict(nu_ei=nu_ei, omega_ce=w_ce, skin_depth_m=delta,
                gamma=gamma, lam=lam, parameter=lam / gamma)


def eta_for(target, n, b_omega, radius, omega):
    """The resistivity at which the parameter equals `target` (closed form)."""
    # parameter = (n e R / B) sqrt(mu0 omega eta / 2)
    root = target * b_omega / (n * E * radius)
    return 2.0 * root * root / (MU0 * omega)


def eq13(n_cm3, b_gauss, r_cm, omega, te_ev, coulomb_log):
    return (1.2e-16 * math.sqrt(omega * coulomb_log) * n_cm3 * r_cm
            / (b_gauss * te_ev ** 0.75))


def deck_value(text, name):
    """A numeric assignment in the deck's Python preamble. Refuses if absent."""
    m = re.search(r'^%s\s*=\s*([0-9.eE+-]+)' % re.escape(name), text, flags=re.M)
    if not m:
        raise SystemExit('penetration_parameter.py: no "%s = <number>" in %s' % (name, DECK))
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', help='also write the numbers as JSON')
    a = ap.parse_args()

    # --- the published case ------------------------------------------------
    n, radius, omega = 1.0e20, 0.025, 5.0e6
    eta = eta_for(1.7, n, 30.0e-4, radius, omega)
    partial = parameter(n, 30.0e-4, radius, omega, eta)
    complete = parameter(n, 160.0e-4, radius, omega, eta)
    by_eq13 = {str(L): dict(at_30G=eq13(1e14, 30.0, 2.5, omega, 7.0, L),
                            at_160G=eq13(1e14, 160.0, 2.5, omega, 7.0, L))
               for L in (8, 10, 12)}
    well_max = MU0 * n * E * omega * radius ** 2 / 2.0

    print('Published case (LA-8516-MS Figs. 4 and 5): R = 2.5 cm, n = 1e20 m^-3, '
          'omega = 5e6 s^-1, T_e = 7 eV')
    print('  resistivity implied by the stated 1.7 at 30 G : %.3e Ohm m' % eta)
    print('  parameter at 160 G with that resistivity      : %.3f   (stated: 0.3)'
          % complete['parameter'])
    for L, v in by_eq13.items():
        print('  Eq. (13) with ln(Lambda) = %-2s                  : %.2f at 30 G, %.2f at 160 G'
              % (L, v['at_30G'], v['at_160G']))
    print('  gamma/lambda                                  : %.2f (partial), %.2f (complete)'
          % (1 / partial['parameter'], 1 / complete['parameter']))
    print('  largest possible well, mu0 n e omega R^2 / 2  : %.0f G   (the figures draw it just '
          'above their 300 G tick)' % (well_max * 1e4))

    # --- the shipped deck --------------------------------------------------
    text = open(DECK).read()
    d = dict(b_omega=deck_value(text, 'Bomega'), freq_hz=deck_value(text, 'omega'),
             eta=deck_value(text, 'ETA'), radius=deck_value(text, 'RAD_PLASMA'),
             n=deck_value(text, 'n_dens'), bias=deck_value(text, 'Baxial'))
    w = 2.0 * math.pi * d['freq_hz']        # the deck's `omega` is a frequency in Hz
    deck = parameter(d['n'], d['b_omega'], d['radius'], w, d['eta'])
    deck_well = MU0 * d['n'] * E * w * d['radius'] ** 2 / 2.0
    print('\nShipped formation deck: B_omega = %.0f G, f = %.3g Hz (omega = %.3e s^-1), '
          'eta = %.1e Ohm m,\n  R = %.3f m, n = %.1e m^-3'
          % (d['b_omega'] * 1e4, d['freq_hz'], w, d['eta'], d['radius'], d['n']))
    print('  gamma = %.1f, lambda = %.1f, gamma/lambda = %.2f'
          % (deck['gamma'], deck['lam'], deck['gamma'] / deck['lam']))
    print('  parameter (nu_ei/omega_ce)(R/delta)           : %.2f   (< 1: complete '
          'penetration expected)' % deck['parameter'])
    print('  resistive skin depth                          : %.2f mm' % (deck['skin_depth_m'] * 1e3))
    print('  largest possible well                         : %.0f G against a bias of %.0f G'
          % (deck_well * 1e4, d['bias'] * 1e4))

    # --- the Star Thrust Experiment, to an order of magnitude ----------------
    # Abstract of the thesis: 25 G at 350 kHz, 0.2 m radius, peak density
    # 5e18 m^-3. Resistivities: its section "Plasma Resistivity" and its
    # account of the simulation matched to the flux build-up.
    stx_in = dict(n_peak=5.0e18, b_omega=25.0e-4, radius=0.2, freq_hz=350.0e3)
    stx_w = 2.0 * math.pi * stx_in['freq_hz']
    stx = {}
    print('\nStar Thrust Experiment (Miller 2001), order of magnitude only - peak density in a '
          '\nuniform-column formula: B_omega = 25 G, 350 kHz, R = 0.2 m, n = 5e18 m^-3')
    for label, micro in (('flux build-up, energy balance (upper bound)', 130.0),
                         ('flux build-up, 2-D simulation matched to it', 112.0),
                         ('flux decay', 20.0), ('classical', 1.6)):
        r = parameter(stx_in['n_peak'], stx_in['b_omega'], stx_in['radius'], stx_w, micro * 1e-6)
        stx[label] = dict(eta=micro * 1e-6, **r)
        print('  %5.1f micro-ohm-m  %-45s: parameter %.2f, skin depth %.1f mm'
              % (micro, label, r['parameter'], r['skin_depth_m'] * 1e3))
    print('  RMF periods in the 200 microseconds of flux build-up: %.0f'
          % (200.0e-6 * stx_in['freq_hz']))

    if a.out:
        out = dict(source='LA-8516-MS (1980), Eqs. (12)-(13), Figs. 4-5; formation.pin; '
                          'Miller, PhD thesis, University of Washington (2001)',
                   published=dict(n=n, radius=radius, omega=omega, te_ev=7.0,
                                  eta_implied=eta, partial=partial, complete=complete,
                                  eq13=by_eq13, well_max_gauss=well_max * 1e4),
                   deck=dict(inputs=d, omega=w, well_max_gauss=deck_well * 1e4, **deck),
                   stx=dict(inputs=stx_in, omega=stx_w, cases=stx,
                            note='order of magnitude: peak density in a uniform-column formula'))
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)
        print('\nwrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
