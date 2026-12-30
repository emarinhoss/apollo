"""What a fit to STX would cost, in the units T404 measured on the L4.

    python3 .../evidence/stx/cost.py [--out FILE]

Every number comes from a committed file of T404 or from the opening's run; what is assumed
is said where it is used. A fit is `evaluations` runs that carry one derivative.
"""
import argparse
import datetime
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
T404 = os.path.join(HERE, '..', '..', 'gates', 'G4', 'results', 'T404')
PRICE = 0.80                    # dollars an hour, a Hugging Face L4 (CLAUDE.md, 2026-12-25)
STEPS_PER_US, TRIANGLES = 4320, 2516    # the opening's run: cells of 10 mm, P2, cfl 1.5, c0 1e7
PERIOD = 1 / 0.35                       # us
WINDOWS = {'one period': PERIOD, 'the thin wall, sound to': 0.75, 'the 0.3 wall, sound to': 1.75,
           "the field's rise in the shot, 100 to 140 us": 40.0, 'the build-up, 100 to 300 us': 200.0}


def read(*name):
    with open(os.path.join(T404, *name)) as fh:
        return json.load(fh)


def measured():
    """Seconds a step on 629 triangles; on four times as many, from the dates of two
    consecutive results of one job, so with what lies between them; a derivative over a run;
    a P3 run over a P2 run of the same case; the evaluations of the fit."""
    small = next(r for r in read('step-cost-L4.json')['rows'] if r['order'] == 2)
    third = next(r for r in read('step-cost-L4.json')['rows'] if r['order'] == 3)
    finer, before = read('fit-1us', 'refine-finer.json'), read('fit-1us', 'vary-rise_time-1.5e-06.json')
    a, b = (datetime.datetime.fromisoformat(d['provenance']['date']) for d in (before, finer))
    return dict(seconds_a_step_629=small['run']['seconds_per_step'],
                seconds_a_step_four_times_as_many=(b - a).total_seconds() / finer['steps'],
                derivative_over_run=small['forward_over_run'],
                P3_over_P2=third['run']['seconds_per_step'] * third['steps_of_the_case']
                / (small['run']['seconds_per_step'] * small['steps_of_the_case']),
                evaluations=read('fit-1us', 'fit.json')['evaluations'])


def costs():
    m, out = measured(), {}
    for name, us in WINDOWS.items():
        run = us * STEPS_PER_US * m['seconds_a_step_four_times_as_many'] / 3600
        fit = run * m['derivative_over_run'] * m['evaluations']
        # half the side: twice the steps on four times the triangles, each step four times the
        # price or a little less: on the L4 above it was 3.5 times from 629 to 2516
        with_mesh = fit + run * m['P3_over_P2'] + 8 * run
        out[name] = dict(us=us, steps=round(us * STEPS_PER_US), run_h=run, derivative_h=run * m['derivative_over_run'], fit_h=fit,
                         fit_dollars=fit * PRICE, fit_and_its_mesh_h=with_mesh, fit_and_its_mesh_dollars=with_mesh * PRICE,
                         fit_on_half_the_side_h=8 * fit, fit_on_half_the_side_dollars=8 * fit * PRICE)
    return dict(measured=m, triangles=TRIANGLES, dollars_an_hour=PRICE, windows=out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    a = ap.parse_args()
    c = costs()
    print({k: round(v, 5) for k, v in c['measured'].items()})
    for k, v in c['windows'].items():
        print(f"{k:45s} run {v['run_h']:7.3f} h  derivative {v['derivative_h']:7.3f}  fit {v['fit_h']:7.2f} h ${v['fit_dollars']:.2f}"
              f"  with P3 and half the side {v['fit_and_its_mesh_h']:7.2f} h ${v['fit_and_its_mesh_dollars']:.2f}"
              f"  fitted on half the side {v['fit_on_half_the_side_h']:.1f} h ${v['fit_on_half_the_side_dollars']:.0f}")
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(c, fh, indent=1)
