"""Gate G4 review: the fit's uncertainty over more noise than the suite's test has (T403).

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/coverage.py OUT.json [--fits 200] [--first 1000]

The suite's test (apollo/tests/test_fit.py, Uncertainty) fits one gas to 20 sets
of noisy data and holds 60 one-sigma intervals to 41 give or take 7, and the sum
of d C^-1 d to 60 give or take 22. That sees a covariance that is half or twice
what it should be, and little that is finer.

This is the same gas, truth, sigma, start and call of the fit, with --fits other
seeds from --first on. Each fit is kept in OUT.json.rows as it ends, and a start
after a stop takes up from there. It reports, for the three parameters the data
constrain:

- how many of the one-sigma intervals cover the truth, with what 0.683 would give
  and its standard deviation;
- the mean over the fits of d C^-1 d, which is 3 if the covariance is right, with
  the standard deviation of that mean: so by what factor the covariance could be
  off and still pass here;
- the mean and the rms of (value - truth)/sigma, parameter by parameter;
- the mean of chi2 over its degrees of freedom;
- whether every fit converged, and whether the fourth parameter, which the data
  do not constrain, was ever given a value.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)

from apollo.fit import least_squares                                   # noqa: E402
from apollo.io import provenance                                       # noqa: E402
from apollo.tests import test_fit                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--fits', type=int, default=200)
    ap.add_argument('--first', type=int, default=1000)
    a = ap.parse_args()
    truth, sigma = test_fit.TRUTH, test_fit.SIGMA
    model = test_fit.gas()
    clean = np.asarray(model(truth).predicted)
    start = truth * [1.2, 0.9, 1.1, 1.0]
    resolution = model.one_step_more(truth)
    began, rows, kept = time.time(), [], a.out + '.rows'
    if os.path.exists(kept):                        # an earlier start of this program, stopped
        with open(kept) as fh:
            rows = [json.loads(line) for line in fh]
    done = {r['seed'] for r in rows}
    rows = [r for r in rows if a.first <= r['seed'] < a.first + a.fits]
    for seed in range(a.first, a.first + a.fits):
        if seed in done:
            continue
        data = clean + sigma * np.random.default_rng(seed).standard_normal(clean.shape)
        f = least_squares.fit(model, start, data, sigma, names=test_fit.NAMES, scale=test_fit.SCALE,
                              resolution=resolution)
        d = (f.values - truth)[:3]
        rows.append(dict(seed=seed, converged=bool(f.converged), identified=list(f.identified),
                         off_in_sigmas=(d / f.sigma[:3]).tolist(),
                         together=float(d @ np.linalg.solve(f.covariance[:3, :3], d)),
                         chi2_over_freedom=f.chi2 / f.freedom, evaluations=f.evaluations, limited=f.limited))
        with open(kept, 'a') as fh:
            fh.write(json.dumps(rows[-1]) + '\n')
        if len(rows) % 20 == 0:
            print(len(rows), 'fits,', round(time.time() - began), 's', flush=True)
    rows.sort(key=lambda r: r['seed'])
    off = np.array([r['off_in_sigmas'] for r in rows])
    together = np.array([r['together'] for r in rows])
    n = off.size
    covered = int((np.abs(off) < 1).sum())
    mean = float(together.mean())
    said = dict(
        fits=len(rows), seeds=[a.first, a.first + a.fits - 1], data_in_a_fit=int(clean.size), sigma=sigma,
        all_converged=all(r['converged'] for r in rows),
        the_fourth_ever_identified=any(r['identified'][3] for r in rows),
        the_three_always_identified=all(all(r['identified'][:3]) for r in rows),
        intervals=n, covered=covered, share_covered=covered / n, expected_share=0.6827,
        standard_deviation_of_the_share=float(np.sqrt(0.6827 * 0.3173 / n)),
        share_off_in_its_standard_deviations=float((covered / n - 0.6827) / np.sqrt(0.6827 * 0.3173 / n)),
        mean_of_d_C_inverse_d=mean, expected=3.0, standard_deviation_of_that_mean=float(np.sqrt(6 / len(rows))),
        the_covariance_over_what_it_should_be=3.0 / mean,
        and_one_standard_deviation_of_that=float(np.sqrt(6 / len(rows)) / 3),
        by_parameter={name: dict(mean=float(off[:, k].mean()), rms=float(np.sqrt((off[:, k] ** 2).mean())),
                                 standard_deviation_of_the_mean=float(1 / np.sqrt(len(rows))))
                      for k, name in enumerate(test_fit.NAMES[:3])},
        mean_chi2_over_freedom=float(np.mean([r['chi2_over_freedom'] for r in rows])),
        scalings=int(sum(r['limited'] for r in rows)), runs_whose_steps_were_held=model.runs, passes=model.passes,
        seconds=time.time() - began, rows=rows)
    block = {k: v for k, v in provenance.gather({'what': 'coverage'}, model.jnp.zeros(1)).items()
             if k != 'configuration_hash'}
    with open(a.out, 'w') as fh:
        json.dump(dict(provenance=block, **said), fh, indent=1)
    os.remove(kept)
    print(json.dumps({k: v for k, v in said.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
