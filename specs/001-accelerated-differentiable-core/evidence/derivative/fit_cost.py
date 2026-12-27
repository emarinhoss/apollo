"""What a fit costs, named before it and scored afterwards (T403).

    python3 .../evidence/derivative/fit_cost.py OUT.json [CASE] [EVALUATIONS]

The formation deck over the case's few steps (apollo/verify/independence.py), its
resistivity and its antenna's field fitted to the axial momentum of its electrons at
40 points, made by a run with the deck's own values and given noise of 1 %. The cost
is `apollo estimate`'s seconds times runs.cost, with the number of evaluations
guessed beforehand.
"""
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.config import estimate, parameters, problem                 # noqa: E402
from apollo.core import backend                                         # noqa: E402
from apollo.fit import least_squares, runs, sample                      # noqa: E402
from apollo.io import provenance                                        # noqa: E402
from apollo.verify import independence                                  # noqa: E402

NAMES = ('Resistivity.resistivity', 'rmfAntenna.B_rmf')


def main():
    out, case, guessed = (sys.argv[1:] + ['formation', '4'][len(sys.argv) - 2:])[:3]
    guessed = int(guessed)
    c, meshes = independence.configuration(case)
    p = problem.build(c, meshes)
    jnp = backend.get('jax')
    e = estimate.estimate(p)
    truth, make = parameters.of(p, NAMES)
    truth = np.asarray(truth)
    rng = np.random.default_rng(0)
    r, a = 0.04 * np.sqrt(rng.uniform(0, 1, 40)), rng.uniform(0, 2 * np.pi, 40)
    k, basis = sample.at_points(p.mesh, 1, r * np.cos(a), r * np.sin(a))
    basis = jnp.asarray(basis)

    def observe(i, u):
        return (basis * u[k][..., 3]).sum(axis=1) if i else jnp.zeros(0)
    clean = runs.Model(p.disc, make, p.loop, observe).predict(truth)
    sigma = 0.01 * np.abs(clean).max()
    data = clean + sigma * rng.standard_normal(clean.shape)
    named = runs.cost(e.seconds, len(NAMES), guessed)
    began = time.perf_counter()
    model = runs.Model(p.disc, make, p.loop, observe)
    start = truth * [1.5, 0.8]
    found = least_squares.fit(model, start, data, sigma, names=NAMES, resolution=model.one_step_more(start))
    taken = time.perf_counter() - began
    said = dict(case=case, steps=list(model.record.steps), run_seconds=e.seconds, guessed_evaluations=guessed,
                evaluations=found.evaluations, named_seconds=named, taken_seconds=taken, taken_over_named=taken / named,
                named_for_the_evaluations_it_took=runs.cost(e.seconds, len(NAMES), found.evaluations),
                truth=truth.tolist(), values=found.values.tolist(), sigma=found.sigma.tolist(),
                converged=found.converged, limited=found.limited, chi2=found.chi2, freedom=found.freedom)
    print(json.dumps(said))
    with open(out, 'w') as fh:
        json.dump(dict(provenance=provenance.gather(c.canonical(), jnp.zeros(1)), **said), fh, indent=1)


if __name__ == '__main__':
    main()
