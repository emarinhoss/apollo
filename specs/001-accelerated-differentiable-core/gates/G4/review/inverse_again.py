"""Gate G4 review: the vortex found from samples of its formula (T402), from other starts.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/inverse_again.py OUT.json [--starts 8] [--levels 2]

The milestone's five starts are written into apollo/verify/inverse.py. These are
others, drawn here: where the vortex began within 0.6 of the truth in each
direction, its strength between half and one and a half of the truth. On the
meshes of the first --levels levels at P2, with the milestone's own model, data
and call of the fit. It reports, by mesh, the largest error over its scale, how
far the starts end apart, whether every fit says it converged, the limiter's
count, and the order between two meshes. For a fit that counted the limiter it
makes one pass at the fit's start and one at its end, to say where on its way
that was.

And three starts that are far off: the vortex 2 away, and a strength of a tenth
and of four times the truth. A fit may fail from there; what is looked at is
whether one that says it converged has come to the answer of the others, and
if it has not, what in its result says so: the rms of its residuals beside
that of the others and of the data.

Each fit is kept in OUT.json.part as it ends, and a start after a stop takes up
from there.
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

from apollo.core import driver                                         # noqa: E402
from apollo.io import provenance                                       # noqa: E402
from apollo.verify import inverse                                      # noqa: E402

FAR = np.array([[7.0, 0.2, 5.0], [5.0, 0.2, 0.5], [5.0, 0.2, 20.0]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--starts', type=int, default=8)
    ap.add_argument('--levels', type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(4020)
    starts = inverse.TRUTH + rng.uniform(-1, 1, (a.starts, 3)) * [0.6, 0.6, 2.5]
    seen, rows, began, part = inverse.data(), [], time.time(), a.out + '.part'
    kept = {}
    if os.path.exists(part):                        # an earlier start of this program, stopped
        with open(part) as fh:
            kept = json.load(fh)

    def fit(m, key, start, far=False):
        """One fit, kept as it ends: what the tables below are made of."""
        if key not in kept:
            began_ = time.time()
            try:
                f = inverse.recover(m, start, seen)
                kept[key] = dict(values=np.asarray(f.values).tolist(), at=np.asarray(f.at).tolist(),
                                 converged=bool(f.converged), reason=f.reason, limited=int(f.limited),
                                 limited_at_the_end=int(f.limited_at_the_end),
                                 error=None if far and not f.converged else inverse.error(f),
                                 rms_of_the_residuals=float(np.sqrt(np.mean(np.asarray(f.residuals) ** 2))),
                                 sigma=np.asarray(f.sigma).tolist(),
                                 evaluations=f.evaluations, seconds=time.time() - began_)
            except (driver.RunFailure, ValueError, FloatingPointError) as why:
                if not far:
                    raise
                kept[key] = dict(refused=f'{type(why).__name__}: {why}'[:300])
            with open(part, 'w') as fh:
                json.dump(kept, fh)
        return kept[key]

    for level in range(a.levels):
        m = inverse.model(level, 2)
        found = [fit(m, f'{level}/{i}', s) for i, s in enumerate(starts)]
        ends = np.array([f['values'] for f in found])
        acted = []                                  # where on its way a fit met the limiter
        for s, f in zip(starts, found):
            if f['limited']:
                if m.record is None:                # the fits held the steps of the first start
                    m.hold(starts[0])
                acted.append(dict(start=s.tolist(), in_the_fit=f['limited'],
                                  in_a_pass_at_its_start=int(m(s).limited),
                                  in_a_pass_at_its_end=int(m(np.array(f['values'])).limited)))
        rows.append(dict(order=2, triangles=int(m.disc.x.shape[0]), steps=list(m.record.steps), starts=starts.tolist(),
                         converged=[f['converged'] for f in found], limited=int(sum(f['limited'] for f in found)),
                         limited_by_fit=[f['limited'] for f in found], where_the_limiter_acted=acted,
                         errors=[f['error'] for f in found],
                         apart=float((np.ptp(ends, axis=0) / inverse.SCALE).max()),
                         evaluations=[f['evaluations'] for f in found], values=ends[0].tolist(),
                         rms_of_the_residuals=[f['rms_of_the_residuals'] for f in found],
                         seconds_of_the_fits=[f['seconds'] for f in found]))
        if level:
            b, c = rows[-2:]
            c['observed_order'] = float(np.log(max(b['errors']) / max(c['errors']))
                                        / np.log(np.sqrt(c['triangles'] / b['triangles'])))
        else:
            far = []
            for k, s in enumerate(FAR):
                f = fit(m, f'far/{k}', s, far=True)
                if 'refused' in f:
                    far.append(dict(start=s.tolist(), refused=f['refused']))
                else:
                    far.append(dict(start=s.tolist(), converged=f['converged'], reason=f['reason'], ended_at=f['at'],
                                    evaluations=f['evaluations'], rms_of_the_residuals=f['rms_of_the_residuals'],
                                    sigma=f['sigma'], rms_of_the_data=float(np.sqrt(np.mean(seen ** 2))),
                                    from_the_others=float((np.abs(np.array(f['at']) - ends[0]) / inverse.SCALE).max())))
            rows[-1]['far_starts'] = far
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'starts'}), flush=True)
    block = {k: v for k, v in provenance.gather({'what': 'inverse again'}, m.jnp.zeros(1)).items()
             if k != 'configuration_hash'}
    with open(a.out, 'w') as fh:
        json.dump(dict(provenance=block, truth=inverse.TRUTH.tolist(), scale=inverse.SCALE.tolist(),
                       seconds_of_this_start=time.time() - began, rows=rows), fh, indent=1)
    os.remove(part)


if __name__ == '__main__':
    main()
