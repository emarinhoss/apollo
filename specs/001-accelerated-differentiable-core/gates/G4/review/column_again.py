"""Gate G4 review: the score of the fitted column (T404), by arithmetic of the reviewer's own.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/column_again.py [--out FILE]

Nothing is run. It reads the stored files of the second round (gates/G4/results/T404/fit-1us),
the two digitizations of Fig. 4 and the value the report's 1.7 stands for, and computes from
them, without apollo.verify.column_fit:

- the data and their sigma by the rule of evidence/column/RULES.md, against what the fit stored;
- chi2, and how far a further linear step would move the value, in its own sigmas: whether the
  stored value is at the least of the sum of squares;
- the three parts of the uncertainty and the shifts of the two finer meshes;
- what the stored derivative is off the stored difference by, point by point;
- what the fitted value would move by, to first order, had the field risen over 1.5 us and not
  1 us (the stored run vary-rise_time-1.5e-06): the rise is not fitted and the report does not give it;
- what each run of the first round with one thing changed (the speed of light, the electrons' mass,
  the temperature, the ions' mass, the rise, P3) moves that round's value by, to first order;
- two readings of the value: as RULES.md has it (the mesh's shift a part of the uncertainty,
  the value not corrected), and with the mean shift of the two meshes applied as a correction.
"""
import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
FIT = os.path.join(SPEC, 'gates', 'G4', 'results', 'T404', 'fit-1us')
DATA = os.path.join(SPEC, 'evidence', 'column', 'data')
STANDS_FOR = os.path.join(SPEC, 'evidence', 'calibration', 'results', 'penetration.json')


def read(name, folder=FIT):
    with open(os.path.join(folder, name + '.json')) as fh:
        return json.load(fh)


def digitized(which):
    with open(os.path.join(DATA, f'fig4-{which}.csv')) as fh:
        rows = np.array([[float(v) for v in r] for r in list(csv.reader(fh))[1:]])
    return rows[:, 0], rows[:, 1]


def first_round(data, sigma):
    """The runs of the first round with one thing changed: what each moves that round's value by."""
    folder = os.path.join(os.path.dirname(FIT), 'fit')
    f = read('fit', folder)
    well, slope = np.array(f['well_G']), np.array(f['slope_G_per_ohm_m'])
    weight = (slope ** 2 / sigma ** 2).sum()
    out = {}
    for name in sorted(n[:-5] for n in os.listdir(folder) if n.startswith('vary-') or n == 'refine.json'):
        v = read(name, folder)
        shift = float(-(slope * (np.array(v['well_G']) - well) / sigma ** 2).sum() / weight)
        out[name] = dict(changed=v['changed'], limited=v['limited'], shift=shift, over_the_value=shift / f['resistivity'])
    return dict(value=f['resistivity'], rise_us=0.1, runs=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    a = ap.parse_args()
    f = read('fit')
    (t, first), (t2, second) = digitized('first'), digitized('second')
    assert np.array_equal(t, t2)
    data = (first + second) / 2
    sigma = np.hypot(2.0, 0.1 * np.gradient(data, t))
    well, slope, near = (np.array(f[k]) for k in ('well_G', 'slope_G_per_ohm_m', 'difference_G_per_ohm_m'))
    value = f['resistivity']
    weight = (slope ** 2 / sigma ** 2).sum()
    r = well - data
    chi2, freedom = float((r ** 2 / sigma ** 2).sum()), len(r) - 1
    statistical = float(weight ** -0.5)
    step = float(-(slope * r / sigma ** 2).sum() / weight)

    def shift(change):
        """Of the fitted value when the well changes by `change`, to first order."""
        return float(-(slope * change / sigma ** 2).sum() / weight)
    meshes = {name: shift(np.array(read(name)['well_G']) - well) for name in ('refine-P3', 'refine-finer')}
    digitization = abs(shift(-(first - data)) - shift(-(second - data))) / 2
    slower = read('vary-rise_time-1.5e-06')
    rise = shift(np.array(slower['well_G']) - well)
    widened = statistical * max(1.0, (chi2 / freedom) ** 0.5)
    mesh = max(map(abs, meshes.values()))
    as_ruled = float(np.sqrt(widened ** 2 + digitization ** 2 + mesh ** 2))
    without_mesh = float(np.sqrt(widened ** 2 + digitization ** 2))
    corrected = value + float(np.mean(list(meshes.values())))
    apart = abs(meshes['refine-P3'] - meshes['refine-finer'])
    with open(STANDS_FOR) as fh:
        stands = json.load(fh)
    said = dict(
        first_round_one_thing_changed=first_round(data, sigma),
        the_rise_is_not_fitted=dict(
            fitted_with_a_rise_of_us=1.0, the_other_run_has_us=slower['changed']['rise_time'] * 1e6,
            its_limited=slower['limited'],
            its_well_differs_by_at_most_G=float(np.abs(np.array(slower['well_G']) - well).max()),
            shift_of_the_fitted_value=rise, in_sigmas_as_ruled=rise / as_ruled, over_the_value=rise / value),
        the_stored_data_are_the_mean_of_the_two_digitizations_G=float(np.abs(np.array(f['data_G']) - data).max()),
        the_stored_sigma_is_the_rule_G=float(np.abs(np.array(f['sigma_G']) - sigma).max()),
        points=len(r), chi2=chi2, chi2_stored=f['chi2'], freedom=freedom,
        a_further_linear_step_in_statistical_sigmas=step / statistical,
        resistivity=value, statistical=statistical, statistical_stored=f['sigma'],
        parts=dict(of_the_residuals=widened, of_the_digitization=digitization, of_the_mesh=mesh),
        shift_of_each_mesh=meshes, the_two_meshes_apart=apart, half_the_larger=mesh / 2,
        sigma_as_ruled=as_ruled,
        the_larger_shift_over_sigma_as_ruled=mesh / as_ruled,
        the_larger_shift_over_sigma_without_the_mesh=mesh / without_mesh,
        derivative_off_the_difference=dict(
            largest_over_largest_slope=float(np.abs(near - slope).max() / np.abs(slope).max()),
            largest_of_a_point_over_its_own_slope=float(np.abs(near / slope - 1).max()),
            relative_step_of_the_difference=f['nearby'], sides=1),
        readings={
            'as ruled: the mesh a part of the uncertainty': dict(
                value=value, sigma=as_ruled,
                sigmas_from={'5.2e-5': (5.2e-5 - value) / as_ruled,
                             'what 1.7 stands for': (stands_value(stands) - value) / as_ruled}),
            'the mean shift of the two meshes applied': dict(
                value=corrected, sigma=without_mesh,
                sigmas_from={'5.2e-5': (5.2e-5 - corrected) / without_mesh,
                             'what 1.7 stands for': (stands_value(stands) - corrected) / without_mesh})},
        what_1_7_stands_for=stands_value(stands),
        allowed=[stands_value(stands) * (1.65 / 1.7) ** 2, stands_value(stands) * (1.75 / 1.7) ** 2],
        runs_behind_the_fit=[dict(what=q['what'], resistivity=q['resistivity'], scalings=int(sum(q['limited'])),
                                  density=[min(q['least_density']), max(q['greatest_density'])],
                                  gauss_over_ne=max(q['gauss_over_ne']),
                                  speed_over_c0=max(q['greatest_speed_over_c0'])) for q in f['runs']],
        steps=f['steps'], refusals=f['refusals'], provenance_of_the_fit=f['provenance'])
    for name in ('as ruled: the mesh a part of the uncertainty', 'the mean shift of the two meshes applied'):
        q = said['readings'][name]
        q['inside_what_is_allowed'] = bool(said['allowed'][0] <= q['value'] <= said['allowed'][1])
        q['off_what_1_7_stands_for'] = q['value'] / said['what_1_7_stands_for'] - 1
    print(json.dumps({k: v for k, v in said.items() if k not in ('runs_behind_the_fit', 'provenance_of_the_fit')},
                     indent=1))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(said, fh, indent=1)


def stands_value(stands):
    """The resistivity that the report's penetration parameter of 1.7 implies, as stored."""
    return stands['published']['eta_implied']


if __name__ == '__main__':
    main()
