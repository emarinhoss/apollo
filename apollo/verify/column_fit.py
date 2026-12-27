"""The resistivity of the published column, from the depth of its well (T404).

    python3 -m apollo.verify.column_fit fit OUT [--device gpu] [--cfl C]
    python3 -m apollo.verify.column_fit vary OUT NAME=VALUE ... | predict OUT | refine OUT | cfl OUT
    python3 -m apollo.verify.column_fit cost [--seconds-per-step S]
    python3 -m apollo.verify.column_fit score OUT       # the value, its uncertainty, what each variation moves

As evidence/column/RULES.md says, which was written before any of it was run. OUT is
a folder: each command writes one JSON file there with its provenance and does not
repeat what an earlier one has left, so that a job that was stopped goes on.
`predict`, `vary` and `refine` take the fitted value from `fit.json`.

`fit` finds the resistivity from the mean of the two digitizations of Fig. 4, and
from each by one linear step. `--gauss 160` drives the column at the other figure's field while it is
fitted to Fig. 4: the mutation, which has to miss.

A run that the scheme refuses is a result: its file has the reason under `failed`, and
no well. `--rehearse` cuts every run to a thousandth of its length, to try the commands.
"""

import argparse
import csv
import json
import os
import tempfile

import numpy as np

from apollo.config import parameters, problem as problems
from apollo.core import backend, driver
from apollo.fit import least_squares, runs
from apollo.io import provenance
from apollo.verify import column
from apollo.verify.oracle import REPO

DATA = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'column', 'data')
NAME = 'friction.resistivity'
CASES = {30.0: ('fig4', 15e-6, 30), 160.0: ('fig5', 4.2e-6, 42)}       # gauss: (figure, end, frames)
NEARBY = 1e-3                                                         # of the value: see fit()
START = 7e-5                                                          # not the answer: a third above it


def digitized(figure):
    """(t in us, the first digitization, the second)."""
    columns = []
    for which in ('first', 'second'):
        with open(os.path.join(DATA, f'{figure}-{which}.csv')) as fh:
            columns.append(np.array([[float(v) for v in r] for r in list(csv.reader(fh))[1:]]))
    a, b = columns
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError(f'the two digitizations of {figure} are not at the same times')
    return a[:, 0], a[:, 1], b[:, 1]


def sigma(t, well):
    """2 G for the zero and the line's width, 0.1 us for the zero of time."""
    return np.hypot(2.0, 0.1 * np.gradient(well, t))


def problem(gauss, folder, *, figure=None, cfl=1.5, order=2, h=2.5e-3, **more):
    """The column driven at `gauss`, with its frames at the times of a figure."""
    _, end, frames = CASES[figure or gauss]
    c = column.configuration(gauss, end=end, frames=frames, order=order, cfl=cfl, **more)
    column.write(folder, c, h)
    return problems.build(c, folder)


def watch(p):
    """(index, u, limited) -> what says at a frame whether the run is sound: the limiter's
    count, what Gauss's law is off by, and the electrons' least and greatest density."""
    c = p.configuration
    friction = next(s for s in c.sources if s.kind == 'constantResistivity')
    eps0 = 1 / (column.MU0 * c.equations[2].c0 ** 2)

    def at(index, u, limited):
        n = np.asarray(u)[..., 0] / friction.me / column.DENSITY
        return dict(limited=int(limited), least_density=float(n.min()), greatest_density=float(n.max()),
                    gauss_over_ne=column.gauss(p.disc, u, eps0, masses=(friction.me, friction.mi)))
    return at


def by_frame(answers):
    """{what: [its value at each frame]}."""
    return {k: [float(f'{a[k]:.6g}') if isinstance(a[k], float) else a[k] for a in answers] for k in answers[0]}


def model(p):
    """(the resistivity) -> the well at every frame after the first, in gauss."""
    jnp = backend.get('jax')
    depth = column.well(p.disc, p.mesh, p.configuration.boundaries[0].B_axial)
    _, make = parameters.of(p, [NAME])
    return runs.Model(p.disc, make, p.loop,
                      lambda i, u: depth(u)[None] if i else jnp.zeros(0), watch=watch(p))


class Folder:
    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def path(self, name):
        return os.path.join(self.folder, name + '.json')

    def has(self, name):
        return os.path.exists(self.path(name))

    def read(self, name):
        with open(self.path(name)) as fh:
            return json.load(fh)

    def write(self, name, p, **said):
        u = backend.get('jax').zeros(1)
        block = provenance.gather(p.configuration.canonical(), u)
        with open(self.path(name), 'w') as fh:
            json.dump(dict(provenance=block, **said), fh, indent=1)
        print(name, json.dumps({k: v for k, v in said.items() if not isinstance(v, list) or len(v) < 4}), flush=True)


def moved(slope, sigma_, change):
    """How far the fitted value moves when the data change by `change`, to first order."""
    return float((slope * change / sigma_ ** 2).sum() / (slope ** 2 / sigma_ ** 2).sum())


def fit(out, gauss, cfl, evaluations=8):
    if out.has('fit'):
        return
    t, first, second = digitized('fig4')
    data = (first + second) / 2
    s = sigma(t, data)
    with tempfile.TemporaryDirectory() as work:
        p = problem(gauss, work, figure=30.0, cfl=cfl)
        m = model(p)
        found = least_squares.fit(m, [START], data, s, names=['resistivity'], scale=[column.RESISTIVITY],
                                  resolution=m.one_step_more([START]), evaluations=evaluations)
        slope = found.slope[:, 0]
        # the derivative against a difference, over every step of the run and with the same ones
        near = found.at * (1 + NEARBY)
        difference = (m.predict(near, what='the run nearby') - (data + found.residuals)) / (near - found.at)
    out.write('fit', p, gauss=gauss, resistivity=float(found.values[0]), sigma=float(found.sigma[0]),
              at=float(found.at[0]), of_the_first_digitization=float(found.at[0]) + moved(slope, s, first - data),
              of_the_second=float(found.at[0]) + moved(slope, s, second - data), chi2=found.chi2,
              freedom=found.freedom, converged=found.converged, reason=found.reason, evaluations=found.evaluations,
              limited=found.limited, limited_at_the_end=found.limited_at_the_end,
              path=[float(v[0]) for v in found.path], steps=int(sum(m.record.steps)), t_us=t.tolist(),
              data_G=data.tolist(), sigma_G=s.tolist(), well_G=(data + found.residuals).tolist(),
              slope_G_per_ohm_m=slope.tolist(), difference_G_per_ohm_m=difference.tolist(), nearby=NEARBY,
              slope_off_the_difference=float(np.abs(difference - slope).max() / np.abs(slope).max()),
              runs=[dict(what=w, resistivity=v[0], **by_frame(a)) for w, v, a in m.watched])


def one_run(out, name, gauss, cfl, resistivity=None, **more):
    """A run at the fitted value, or at the one given, and its well."""
    if out.has(name):
        return
    eta = resistivity
    if eta is None:
        found = out.read('fit')
        if not (found['converged'] and np.isfinite(found['resistivity'])):
            raise ValueError(f'{name} is for the fitted value, and the fit has none: {found["reason"]}')
        eta = found['resistivity']
    with tempfile.TemporaryDirectory() as work:
        p = problem(gauss, work, cfl=cfl, resistivity=eta, **more)
        depth, well, limited, refusals, steps = column.well(p.disc, p.mesh, p.configuration.boundaries[0].B_axial), \
            [], 0, 0, 0
        look, seen = watch(p), []
        failed = None
        try:
            for f in p.run():
                well.append(float(depth(f.u)))
                seen.append(look(f.index, f.u, f.limited))
                limited, refusals, steps = limited + f.limited, refusals + f.refusals, steps + f.steps
        except driver.RunFailure as e:
            failed = str(e)
    out.write(name, p, gauss=gauss, resistivity=eta, changed={k: v for k, v in more.items()}, cfl=cfl, steps=steps,
              limited=limited, refusals=refusals, failed=failed, t_us=[v * 1e6 for v in p.loop.times[1:]], well_G=well[1:],
              by_frame=by_frame(seen) if seen else {})


TRIED = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def choose(out):
    """The largest cfl that RULES.md allows, from the runs at every one of TRIED: at every
    frame within 0.2 G of the well at half of it, nothing refused, nothing limited."""
    at = {c: out.read(f'cfl-{c:g}') for c in TRIED}
    apart = {c: float(np.abs(np.subtract(at[c]['well_G'], at[c / 2]['well_G'])).max())
             for c in TRIED if c / 2 in at and not (at[c].get('failed') or at[c / 2].get('failed'))}
    good = [c for c, d in apart.items() if d <= 0.2 and not (at[c]['limited'] or at[c]['refusals'])]
    if not good:
        raise ValueError(f'no cfl of {TRIED} is within the rule: {apart}')
    return max(good), apart


VARIED = [('ion_mass', column.MP), ('ion_mass', 100 * column.MP), ('electron_mass', column.ME / 2), ('c0', 6e6),
          ('temperature', 14.0), ('rise_time', 1e-6)]


def cost(per_step, cfl=1.5, steps=77760, evaluations=3, pass_=runs.PASS, p3=2.2):
    """[(what, runs of the 30 G case, seconds)] of everything RULES.md asks for."""
    rule = sum(1.5 / c * 4 / 15 for c in (0.5, 0.75, 1.0, 2.0, 3.0))
    rows = [('the rule for the cfl: runs to 4 us at 0.5, 0.75, 1, 2 and 3', rule),
            ('the fit', 3 + pass_ * evaluations),
            ('its derivative against a difference: one run nearby', 1.0),
            ('the fitted run at P3', p3),
            ('six variations, one of them at twice the speed of light', 7.0),
            ('the prediction at 160 G', 4.2 / 15),
            ('the mutation, a fit at 160 G, with its run nearby', 4 + pass_ * evaluations)]
    return [(what, n, n * steps * per_step * 1.5 / cfl) for what, n in rows]


def score(out):
    """The fitted value with its uncertainty by RULES.md, one sigma, and by how much each
    variation moves the well (rms and largest, in gauss) and, through the Jacobian, the value."""
    f = out.read('fit')
    slope, s, well = (np.array(f[k]) for k in ('slope_G_per_ohm_m', 'sigma_G', 'well_G'))
    moves = {}
    for name in sorted(n[:-5] for n in os.listdir(out.folder) if n.startswith(('refine', 'vary'))):
        r = out.read(name)
        if r['failed'] or len(r['well_G']) != len(well):
            moves[name] = dict(failed=r['failed'], limited=r['limited'])
            continue
        d = np.array(r['well_G']) - well
        moves[name] = dict(value=-moved(slope, s, d), rms_G=float(np.sqrt((d ** 2).mean())), most_G=float(np.abs(d).max()),
                           limited=r['limited'], refusals=r['refusals'])
    parts = dict(of_the_residuals=f['sigma'] * max(1.0, np.sqrt(f['chi2'] / f['freedom'])),
                 of_the_digitization=abs(f['of_the_first_digitization'] - f['of_the_second']) / 2,
                 of_the_mesh=abs(moves['refine']['value']))
    sigma = float(np.sqrt(sum(v ** 2 for v in parts.values())))
    return dict(resistivity=f['resistivity'], sigma=sigma, parts=parts, published=column.RESISTIVITY,
                sigmas_from_the_published=(column.RESISTIVITY - f['resistivity']) / sigma,
                residual_rms_G=float(np.sqrt(((well - f['data_G']) ** 2).mean())), moves=moves)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('cfl', 'fit', 'vary', 'predict', 'refine', 'cost', 'score'))
    ap.add_argument('out', nargs='?')
    ap.add_argument('--gauss', type=float, default=30.0)
    ap.add_argument('--cfl', type=float, help='without it the one that `cfl` chose')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rehearse', action='store_true')
    ap.add_argument('--seconds-per-step', type=float, default=0.0876)
    ap.add_argument('--pass-over-run', type=float, default=runs.PASS, help='a forward pass over a run')
    ap.add_argument('--p3-over-run', type=float, default=2.2, help='the run at P3 over that at P2')
    a = ap.parse_args()
    if a.what == 'cost':
        rows = cost(a.seconds_per_step, a.cfl or 1.5, pass_=a.pass_over_run, p3=a.p3_over_run)
        for what, n, s in rows + [('all of it', sum(r[1] for r in rows), sum(r[2] for r in rows))]:
            print(f'{n:6.1f} runs  {s / 3600:6.1f} h  {what}')
        return
    if a.what == 'score':
        print(json.dumps(score(Folder(a.out)), indent=1))
        return
    import jax
    out = Folder(a.out)
    short = 1e-3 if a.rehearse else 1.0
    for g, (figure, end, n) in list(CASES.items()):
        CASES[g] = figure, end * short, n
    if a.what != 'cfl' and a.cfl is None:
        a.cfl = out.read('chosen')['cfl']
    # a thousandth of a run says nothing of the resistivity, so a rehearsal goes on with this one
    eta = column.RESISTIVITY if a.rehearse else None
    with jax.default_device(backend.device(a.device)):
        if a.what == 'fit':
            fit(out, a.gauss, a.cfl)
        elif a.what == 'vary':
            for name, v in VARIED:
                one_run(out, f'vary-{name}-{v:.4g}', 30.0, a.cfl, resistivity=eta, **{name: v})
        elif a.what == 'predict':
            one_run(out, 'predict', 160.0, a.cfl, resistivity=eta)
        elif a.what == 'refine':
            one_run(out, 'refine', 30.0, a.cfl, resistivity=eta, order=3)
        else:
            CASES[30.0] = 'fig4', 4e-6 * short, 8
            for c in TRIED:
                one_run(out, f'cfl-{c:g}', 30.0, c, resistivity=column.RESISTIVITY)
            chosen, apart = choose(out)
            with open(out.path('chosen'), 'w') as fh:
                json.dump(dict(cfl=chosen, from_half_of_it_G=apart), fh, indent=1)
            print('chosen', chosen, apart)


if __name__ == '__main__':
    main()
