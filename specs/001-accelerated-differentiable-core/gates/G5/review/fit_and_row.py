"""Gate G5 review: a row of the sweep against the run Milestone 4 stored for the same column.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/fit_and_row.py SWEEP_FOLDER OUT.json

The sweep is of T404's column, so a row at the drive and the resistivity of a run
that gates/G4/results/T404/fit-1us/ holds has to give that run's well. Two are
held there with the whole history: the fit at 30 G (fit.json, with the slope of
the well in the resistivity that forward mode gave) and the prediction at 160 G
(predict.json). They were made on another card, at another commit, by a run alone
and with cfl 2; a row is made in a batch, with cfl 1.5. For each row of the folder
whose drive is one of those two and whose resistivity is within 1 % of the stored
run's, at each time both have: the two wells, their difference, what the stored
slope times the difference in resistivity accounts for (30 G only), and the rest.

It reads a dataset, or the batches of a sweep that was cut. Nothing is run.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
T404 = os.path.join(HERE, '..', '..', 'G4', 'results', 'T404', 'fit-1us')


def rows_of(folder):
    path = os.path.join(folder, 'dataset.jsonl')
    names = [path] if os.path.exists(path) else sorted(
        os.path.join(folder, f) for f in os.listdir(folder) if f.startswith('batch_') and f.endswith('.jsonl'))
    out = []
    for name in names:
        with open(name) as fh:
            out += [json.loads(line) for line in fh]
    return out


def main():
    folder, out = sys.argv[1:3]
    stored = {}
    for name in ('fit.json', 'predict.json'):
        with open(os.path.join(T404, name)) as fh:
            stored[name] = json.load(fh)
    said = []
    for row in rows_of(folder):
        gauss, eta = row['values']['edge.B_rmf'] * 1e4, row['values']['friction.resistivity']
        for name, s in stored.items():
            if abs(gauss - s['gauss']) > 1e-9 or abs(eta / s['resistivity'] - 1) > 0.01:
                continue
            theirs = {round(t, 6): k for k, t in enumerate(s['t_us'])}
            slope = s.get('slope_G_per_ohm_m')
            times = []
            for t, well in zip(row['frames']['t'], row['frames']['well_G']):
                k = theirs.get(round(t * 1e6, 6))
                if k is None:
                    continue
                by_slope = None if slope is None else slope[k] * (eta - s['resistivity'])
                times.append(dict(t_us=round(t * 1e6, 6), the_row_G=well, the_stored_run_G=s['well_G'][k],
                                  difference_G=well - s['well_G'][k], the_slope_accounts_for_G=by_slope,
                                  the_rest_G=None if by_slope is None else well - s['well_G'][k] - by_slope))
            rest = [abs(x['the_rest_G'] if x['the_rest_G'] is not None else x['difference_G']) for x in times]
            said.append(dict(
                member=row['member'], gauss=gauss, resistivity_of_the_row=eta, status=row['status'], sound_to=row['sound_to'],
                the_row=dict(device=row['provenance']['device'], commit=row['provenance']['commit'][:7], steps=row['steps'],
                             batch=row['batch']['members']),
                the_stored_run=dict(file=f'gates/G4/results/T404/fit-1us/{name}', resistivity=s['resistivity'],
                                    device=s['provenance']['device'], commit=s['provenance']['commit'][:7],
                                    cfl=s.get('cfl', 2.0), steps=s['steps']),
                times_both_have=len(times), largest_difference_G=max(abs(x['difference_G']) for x in times),
                largest_of_what_is_left_G=max(rest), largest_well_G=max(abs(x['the_row_G']) for x in times), times=times))
            print(json.dumps({k: v for k, v in said[-1].items() if k != 'times'}))
    with open(out, 'w') as fh:
        json.dump(dict(what='rows of the sweep against the runs T404 stored for the same drive and resistivity',
                       rows=said), fh, indent=1)
    if not said:
        print('no row of this folder is at the drive and resistivity of a stored run')


if __name__ == '__main__':
    main()
