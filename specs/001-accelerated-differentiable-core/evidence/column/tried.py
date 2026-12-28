"""The runs a search of `column_fit secant` made, each with its well and its sum of squares.

    python3 specs/001-accelerated-differentiable-core/evidence/column/tried.py WORK OUT.json

WORK is the search's --work folder. Between which of its values the least sum of squares
lies is said by the three runs about the lowest, if the sum has one minimum only; `lowest`
is that of the parabola through them in the logarithm of the resistivity: an estimate that
says where to look, not a fitted value.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
from apollo.verify import column, column_fit  # noqa: E402


def main():
    work, out = sys.argv[1:]
    t, first, second = column_fit.digitized('fig4')
    data = (first + second) / 2
    s, runs = column_fit.sigma(t, data), []
    for ran in glob.glob(os.path.join(work, '*', 'run')):
        said, f = column.rows(ran)
        if f.status['status'] != 'finished':
            raise SystemExit(f'{ran} is {f.status["status"]}')
        well = np.array([q['well_G'] for q in said[1:]])
        runs.append(dict(resistivity=float(os.path.basename(os.path.dirname(ran))),
                         chi2=float((((well - data) / s) ** 2).sum()), rms_G=float(np.sqrt(((well - data) ** 2).mean())),
                         limited=sum(q['limited'] for q in said), refusals=sum(q['refusals'] for q in said), well_G=well.tolist()))
    runs.sort(key=lambda r: r['resistivity'])
    chi2 = [r['chi2'] for r in runs]
    k = int(np.argmin(chi2))
    if not 0 < k < len(runs) - 1:
        raise SystemExit('the lowest sum of squares is at an end of what was tried: nothing is bracketed')
    three = runs[k - 1:k + 2]
    a, b, _ = np.polyfit(np.log([r['resistivity'] for r in three]), [r['chi2'] for r in three], 2)
    falls_then_rises = bool(np.all(np.diff(chi2[:k + 1]) < 0) and np.all(np.diff(chi2[k:]) > 0))
    said = dict(between=[three[0]['resistivity'], three[2]['resistivity']], falls_then_rises=falls_then_rises,
                lowest=float(np.exp(-b / 2 / a)), t_us=t.tolist(), data_G=data.tolist(), runs=runs)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    for r in runs:
        print(f'{r["resistivity"]:.3e} ohm m  chi2 {r["chi2"]:9.0f}  rms {r["rms_G"]:5.1f} G  limiter {r["limited"]}, '
              f'refusals {r["refusals"]}')
    print('between', said['between'], 'falls then rises', falls_then_rises, 'parabola', said['lowest'])


if __name__ == '__main__':
    main()
