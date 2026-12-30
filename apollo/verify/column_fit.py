"""The resistivity of the published column, from the depth of its well (T404).

    python3 -m apollo.verify.column_fit fit OUT [--device gpu] [--cfl C]
    python3 -m apollo.verify.column_fit vary OUT NAME=VALUE ... | predict OUT | refine OUT | cfl OUT
    python3 -m apollo.verify.column_fit cost [--seconds-per-step S]
    python3 -m apollo.verify.column_fit secant OUT --gauss 15 --work FOLDER       # the mutation, by whole runs
    python3 -m apollo.verify.column_fit bracket OUT --gauss 15 --work FOLDER      # the same from the runs of `secant`
    python3 -m apollo.verify.column_fit score OUT       # the value, its uncertainty, what each variation moves

As evidence/column/RULES.md says, which was written before any of it was run. OUT is
a folder: each command writes one JSON file there with its provenance and does not
repeat what an earlier one has left, so that a job that was stopped goes on.
`predict`, `vary` and `refine` take the fitted value from `fit.json`.

`fit` finds the resistivity from the mean of the two digitizations of Fig. 4, and
from each by one linear step. `--gauss 15` drives the column at half the field while it is
fitted to Fig. 4: the mutation, which has to miss.

A run that the scheme refuses is a result: its file has the reason under `failed`, and
no well. `--rehearse` cuts every run to a thousandth of its length, to try the commands.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from apollo.config import parameters, problem as problems, schema
from apollo.core import backend, driver
from apollo.fit import least_squares, runs
from apollo.io import provenance
from apollo.verify import column
from apollo.verify.oracle import REPO

DATA = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'column', 'data')
NAME = 'friction.resistivity'
CASES = {30.0: ('fig4', 15e-6, 30), 160.0: ('fig5', 4.2e-6, 42)}       # gauss: (figure, end, frames)
RISE = 1e-6                                                           # s: RULES.md, as re-ruled
ALLOWED = 5.160474955343064e-05                                       # what the report's 1.7 stands for, and
ALLOWED = ALLOWED * (1.65 / 1.7) ** 2, ALLOWED * (1.75 / 1.7) ** 2    # the interval its two figures leave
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


def problem(gauss, folder, *, figure=None, cfl=1.5, order=2, h=2.5e-3, rise_time=RISE, references=False, **more):
    """The column driven at `gauss`, with its frames at the times of a figure. With
    `references` it is computed in units of its density, its radius and its rotating field."""
    _, end, frames = CASES[figure or gauss]
    c = column.configuration(gauss, end=end, frames=frames, order=order, cfl=cfl,
                             rise_time=rise_time, **more)
    if references:
        c = c.model_copy(update=dict(references=schema.References(
            n0=column.DENSITY, B0=gauss * column.GAUSS, L=column.RADIUS)))
    column.write(folder, c, h)
    return problems.build(c, folder)


def in_si(p):
    """The problem that states in SI are read with; `p` itself where it is in SI."""
    return p if p.units is None else problems.build(problems.in_si(p.configuration), p.folder)


def watch(p):
    """(index, u, limited) -> what says at a frame whether the run is sound: the limiter's
    count, what Gauss's law is off by, the electrons' least and greatest density and their
    greatest speed over the speed of light. `u` and `p` in SI."""
    c = p.configuration
    friction = next(s for s in c.sources if s.kind == 'constantResistivity')
    eps0 = 1 / (column.MU0 * c.equations[2].c0 ** 2)

    def at(index, u, limited):
        u = np.asarray(u)
        n, speed = u[..., 0] / friction.me / column.DENSITY, np.sqrt((u[..., 1:4] ** 2).sum(-1)) / u[..., 0]
        return dict(limited=int(limited), least_density=float(n.min()), greatest_density=float(n.max()),
                    greatest_speed_over_c0=float(speed.max() / c.equations[2].c0),
                    gauss_over_ne=column.gauss(p.disc, u, eps0, masses=(friction.me, friction.mi)))
    return at


def by_frame(answers):
    """{what: [its value at each frame]}."""
    return {k: [float(f'{a[k]:.6g}') if isinstance(a[k], float) else a[k] for a in answers] for k in answers[0]}


def model(p):
    """(the resistivity, in SI) -> the well at every frame after the first, in gauss."""
    jnp, q = backend.get('jax'), in_si(p)
    depth, look = column.well(q.disc, q.mesh, q.configuration.boundaries[0].B_axial), watch(q)
    if p.units is not None:         # what is run and differentiated is in the units of p, and what is read is not
        one, well, seen = p.units.state, depth, look

        def depth(u):
            return well(u * one)

        def look(index, u, limited):
            return seen(index, np.asarray(u) * one, limited)
    _, make = parameters.of(p, [NAME])
    return runs.Model(p.disc, make, p.loop,
                      lambda i, u: depth(u)[None] if i else jnp.zeros(0), watch=look)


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


def fit(out, gauss, cfl, evaluations=8, references=False):
    name = 'fit' if gauss == 30.0 else f'mutation-{gauss:g}'
    if out.has(name):
        return
    t, first, second = digitized('fig4')
    data = (first + second) / 2
    s = sigma(t, data)
    with tempfile.TemporaryDirectory() as work:
        p = problem(gauss, work, figure=30.0, cfl=cfl, references=references)
        m = model(p)
        try:
            found = least_squares.fit(m, [START], data, s, names=['resistivity'], scale=[column.RESISTIVITY],
                                      resolution=m.one_step_more([START]), evaluations=evaluations)
        except driver.RunFailure as e:
            out.write(name, p, gauss=gauss, failed=str(e), converged=False, reason=f'a run broke up: {e}', resistivity=None,
                      path=[], runs=[dict(what=w, resistivity=v[0], **by_frame(a)) for w, v, a in m.watched])
            return
        slope = found.slope[:, 0]
        # the derivative against a difference, over every step of the run and with the same ones
        near = found.at * (1 + NEARBY)
        difference = (m.predict(near, what='the run nearby') - (data + found.residuals)) / (near - found.at)
    out.write(name, p, gauss=gauss, resistivity=float(found.values[0]), sigma=float(found.sigma[0]),
              at=float(found.at[0]), of_the_first_digitization=float(found.at[0]) + moved(slope, s, first - data),
              of_the_second=float(found.at[0]) + moved(slope, s, second - data), chi2=found.chi2,
              freedom=found.freedom, converged=found.converged, reason=found.reason, evaluations=found.evaluations,
              refusals=m.refusals, limited=found.limited, limited_at_the_end=found.limited_at_the_end,
              path=[float(v[0]) for v in found.path], steps=int(sum(m.record.steps)), t_us=t.tolist(),
              data_G=data.tolist(), sigma_G=s.tolist(), well_G=(data + found.residuals).tolist(),
              slope_G_per_ohm_m=slope.tolist(), difference_G_per_ohm_m=difference.tolist(), nearby=NEARBY,
              slope_off_the_difference=float(np.abs(difference - slope).max() / np.abs(slope).max()),
              runs=[dict(what=w, resistivity=v[0], **by_frame(a)) for w, v, a in m.watched])


def whole_runs(gauss, cfl, folder):
    """(make, ask, kept). `make` brings a run to its end in a folder of its own under `folder`,
    where `apollo resume` carries it over a stop; `ask` takes its well; `kept` says of every
    run asked for what it was like."""
    kept = {}

    def make(eta):
        where = os.path.join(folder, f'{eta:.6e}')
        ran = os.path.join(where, 'run')
        if os.path.exists(os.path.join(ran, 'run.json')):
            with open(os.path.join(ran, 'run.json')) as fh:
                if json.load(fh)['status'] == 'finished':
                    return ran
            how = ['resume', ran]
        else:
            _, end, frames = CASES[30.0]
            c = column.configuration(gauss, eta, end=end, frames=frames, order=2, cfl=cfl, rise_time=RISE)
            how = ['run', column.write(where, c, 2.5e-3), '--meshes', where, '--out', ran, '--no-vtu']
        subprocess.run([sys.executable, '-m', 'apollo', *how], cwd=REPO, stdout=subprocess.DEVNULL)
        return ran

    def ask(eta, ran):
        said, f = column.rows(ran)
        if f.status['status'] != 'finished':
            raise driver.RunFailure(f'the run at {eta:g} is {f.status["status"]}')
        kept[eta] = dict(what='a run', resistivity=eta, limited=[q['limited'] for q in said], refusals=sum(q['refusals'] for q in said),
                         least_density=[q['density'][0] for q in said], greatest_density=[q['density'][1] for q in said],
                         gauss_over_ne=[q['gauss_over_ne'] for q in said],
                         greatest_speed_over_c0=[q['greatest_electron_speed_over_c0'] for q in said])
        return np.array([q['well_G'] for q in said[1:]])

    return make, ask, kept


def secant(out, gauss, cfl, folder, start=(1.2e-5, 0.9e-5), most=8):
    """The mutation's fit by runs alone, which `apollo resume` carries over a stop: secant
    steps on the sum of squares, each run in a folder of its own under `folder`."""
    from concurrent.futures import ThreadPoolExecutor
    name = f'mutation-{gauss:g}'
    if out.has(name):
        return
    t, first, second = digitized('fig4')
    data = (first + second) / 2
    s, (make, ask, kept) = sigma(t, data), whole_runs(gauss, cfl, folder)

    with ThreadPoolExecutor(2) as two:                              # each needs half of four cores
        a, b = start
        A, B = (ask(e, ran) for e, ran in zip(start, list(two.map(make, start))))
    path, converged = [a, b], False
    while True:
        slope = (B - A) / (b - a)
        width = float(1 / np.sqrt((slope ** 2 / s ** 2).sum()))
        step = moved(slope, s, data - B)
        print(json.dumps(dict(at=b, chi2=float((((B - data) / s) ** 2).sum()), step=step, sigma=width)), flush=True)
        converged = abs(step) < width
        if converged or len(path) >= most:
            break
        a, A, b = b, B, max(b + step, b / 2)
        B = ask(b, make(b))
        path.append(b)
    out.write(name, problem(gauss, os.path.join(folder, 'as-run'), figure=30.0, cfl=cfl, resistivity=b), gauss=gauss,
              how='secant steps on whole runs', resistivity=b, sigma=width, converged=converged, path=path,
              reason='the last step is less than a sigma' if converged else f'stopped after {len(path)} runs',
              chi2=float((((B - data) / s) ** 2).sum()), refusals=sum(k['refusals'] for k in kept.values()),
              t_us=t.tolist(), well_G=B.tolist(), runs=list(kept.values()))


def bracket(out, gauss, cfl, folder, most=6, apart=1.1, near=1.25):
    """The least sum of squares between runs that a search which did not converge has made:
    RULES.md, "The search at 15 G is made again by bracketing"."""
    from concurrent.futures import ThreadPoolExecutor
    name = f'mutation-{gauss:g}-bracketed'
    if out.has(name):
        return
    t, first, second = digitized('fig4')
    data = (first + second) / 2
    s, (make, ask, kept) = sigma(t, data), whole_runs(gauss, cfl, folder)
    wells = {e: ask(e, make(e)) for e in out.read(f'mutation-{gauss:g}')['path']}
    given = len(wells)

    def chi2(e):
        return float((((wells[e] - data) / s) ** 2).sum())

    def least(among):
        """Where the parabola of chi2 in the logarithm of the resistivity has its least."""
        a, b, _ = np.polyfit(np.log(np.array(among) / among[0]), [chi2(e) for e in among], 2)
        if not a > 0:
            raise ValueError(f'the sum of squares has no least among {among}')
        return float(among[0] * np.exp(-b / 2 / a))

    def about():
        """The lowest run, with those beside it."""
        tried = sorted(wells)
        k = min(range(len(tried)), key=lambda i: chi2(tried[i]))
        if not 0 < k < len(tried) - 1:
            raise ValueError(f'the lowest sum of squares is at an end of what was tried, {tried[k]:g}')
        return tried[k - 1:k + 2]

    def add(*etas):
        etas = [e for e in (float(f'{e:.6e}') for e in etas) if e not in wells]
        with ThreadPoolExecutor(2) as two:                              # each needs half of four cores
            for e, ran in zip(etas, list(two.map(make, etas))):
                wells[e] = ask(e, ran)
                print(json.dumps(dict(at=e, chi2=chi2(e))), flush=True)
    m = least(about())
    add(m / apart, m * apart)
    path, converged = [m], False
    while True:
        low = about()[1]
        close = sorted(e for e in wells if low / near <= e <= low * near)
        sides = close[0] < low < close[-1]
        at = least(close if sides else about())
        slope = (wells[close[-1]] - wells[close[0]]) / (close[-1] - close[0]) if sides else None
        width = float(1 / np.sqrt((slope ** 2 / s ** 2).sum())) if sides else None
        print(json.dumps(dict(least=at, before=path[-1], sigma=width, among=close)), flush=True)
        converged = bool(len(path) > 1 and sides and abs(at - path[-1]) < width)
        if converged or len(wells) - given >= most:
            break
        path.append(float(f'{at:.6e}'))
        add(at)
    low = about()[1]
    out.write(name, problem(gauss, os.path.join(folder, 'as-run'), figure=30.0, cfl=cfl, resistivity=low), gauss=gauss,
              how='bracketing on whole runs', resistivity=at, sigma=width, converged=converged, path=path,
              reason='the least moved by less than a sigma' if converged else f'stopped after {len(wells) - given} runs',
              chi2=chi2(low), lowest_run=low, among=close, refusals=sum(k['refusals'] for k in kept.values()),
              t_us=t.tolist(), well_G=wells[low].tolist(), runs=[dict(kept[e], chi2=chi2(e)) for e in sorted(kept)])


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
        q = in_si(p)
        depth, well, limited, refusals, steps = column.well(q.disc, q.mesh, q.configuration.boundaries[0].B_axial), \
            [], 0, 0, 0
        look, seen = watch(q), []
        failed = None
        try:
            for f in p.run():
                well.append(float(depth(f.u)))
                seen.append(look(f.index, f.u, f.limited))
                limited, refusals, steps = limited + f.limited, refusals + f.refusals, steps + f.steps
        except driver.RunFailure as e:
            failed = str(e)
    out.write(name, p, gauss=gauss, resistivity=eta, changed={k: v for k, v in more.items()}, cfl=cfl, steps=steps,
              limited=limited, refusals=refusals, failed=failed, t_us=[v * 1e6 for v in (p.outside or p.loop).times[1:]], well_G=well[1:],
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
          ('temperature', 14.0), ('rise_time', 1.5e-6)]


def cost(per_step, cfl=1.5, steps=77760, evaluations=5, pass_=runs.PASS, p3=2.2, finer=8.0):
    """[(what, runs of the 30 G case, seconds)] of everything the second round asks for."""
    rule = sum(cfl / c * 4 / 15 for c in TRIED)
    rows = [('the rule for the cfl: runs to 4 us at each of six', rule),
            ('the fit, its derivative against a run nearby included', 4 + pass_ * evaluations),
            ('the fitted run at P3', p3),
            ('the fitted run on triangles of half the side', finer),
            ('the rise at 1.5 us', 1.0),
            ('the prediction at 160 G, at P2 and at P3', (1 + p3) * 4.2 / 15),
            ('the mutation, a fit at 15 G, all eight evaluations', 4 + pass_ * 8)]
    return [(what, n, n * steps * per_step * 1.5 / cfl) for what, n in rows]


def crossing(t, well, level):
    """When a curve first reaches `level`, between two of its points."""
    k = int(np.argmax(np.asarray(well) >= level))
    if not well[k] >= level:
        return float('nan')
    if k == 0:
        return float(t[0])
    return float(np.interp(level, well[k - 1:k + 1], t[k - 1:k + 1]))


def predicted(r):
    """A run at 160 G against Fig. 5, and what RULES.md, as re-ruled, holds it to."""
    t, first, second = digitized('fig5')
    data, well = (first + second) / 2, np.array(r['well_G'])
    if r['failed'] or len(well) != len(data):
        return dict(failed=r['failed'], frames=len(well), limited=r['limited'], refusals=r['refusals'], holds=False)
    d, s, late, plateau = well - data, sigma(t, data), t >= 2.1 - 1e-9, t >= 2.5 - 1e-9
    said = dict(limited=r['limited'], refusals=r['refusals'], chi2=float(((d / s) ** 2).sum()), points=len(t),
                rms_G=float(np.sqrt((d ** 2).mean())), most_G=float(np.abs(d).max()), most_at_us=float(t[np.abs(d).argmax()]),
                half_height_us=[crossing(t, v, v.max() / 2) for v in (well, data)], greatest_G=[float(well.max()), float(data.max())],
                late_rms_G=float(np.sqrt((d[late] ** 2).mean())), late_most_G=float(np.abs(d[late]).max()),
                plateau_G=[float(well[plateau].mean()), float(data[plateau].mean())])
    (a, b), (m, n) = said['half_height_us'], said['plateau_G']
    said['holds'] = bool(r['limited'] == 0 and r['refusals'] == 0 and abs(a - b) <= 0.2 and abs(m / n - 1) <= 0.05
                         and said['late_most_G'] < 32)
    return said


def mutated(m, value, sigma_):
    """Whether the fit with a wrong amplitude is seen to fail, by RULES.md as re-ruled."""
    if m.get('failed'):
        return dict(gauss=m['gauss'], failed=m['failed'], sound=False, seen=False)
    sound = m['refusals'] == 0 and not any(sum(r['limited']) for r in m['runs'])
    last = m['resistivity'] if m['converged'] and np.isfinite(m['resistivity']) else m['path'][-1]
    off = abs(last - value) / sigma_
    counts = m['converged'] or 'how' not in m     # RULES.md: a search by whole runs must converge
    return dict(gauss=m['gauss'], converged=m['converged'], reason=m['reason'], last=last, sound=sound, chi2=m['chi2'],
                sigmas_from_the_fit=off, seen=bool(sound and counts and off > 5 and not ALLOWED[0] <= last <= ALLOWED[1]))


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
                           chi2=float((((well + d - f['data_G']) / s) ** 2).sum()),
                           rms_from_the_figure_G=float(np.sqrt(((well + d - f['data_G']) ** 2).mean())), limited=r['limited'], refusals=r['refusals'])
    meshes = [m['value'] for n, m in moves.items() if n.startswith('refine') and 'value' in m]
    parts = dict(of_the_residuals=f['sigma'] * max(1.0, np.sqrt(f['chi2'] / f['freedom'])),
                 of_the_digitization=abs(f['of_the_first_digitization'] - f['of_the_second']) / 2,
                 of_the_mesh=max(map(abs, meshes)))
    sigma = float(np.sqrt(sum(v ** 2 for v in parts.values())))
    value, more = f['resistivity'], {}
    for name in sorted(n[:-5] for n in os.listdir(out.folder) if n.startswith(('predict', 'mutation'))):
        r = out.read(name)
        more[name] = mutated(r, value, sigma) if name.startswith('mutation') else predicted(r)
    return dict(resistivity=value, sigma=sigma, parts=parts, allowed=ALLOWED, agrees=ALLOWED[0] <= value <= ALLOWED[1],
                mesh_converged=len(meshes) > 1 and max(meshes) - min(meshes) < parts['of_the_mesh'] / 2,
                sigmas_from={'5.2e-5': (5.2e-5 - value) / sigma, '5.1605e-5': (5.1605e-5 - value) / sigma}, **more,
                residual_rms_G=float(np.sqrt(((well - f['data_G']) ** 2).mean())), moves=moves)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('cfl', 'fit', 'vary', 'predict', 'refine', 'cost', 'score', 'secant', 'bracket'))
    ap.add_argument('out', nargs='?')
    ap.add_argument('--gauss', type=float, default=30.0)
    ap.add_argument('--cfl', type=float, help='without it the one that `cfl` chose')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rehearse', action='store_true')
    ap.add_argument('--references', action='store_true',
                    help='of `fit`: compute in the units of the column (specs/002-normalized-multifluid, N07)')
    ap.add_argument('--work', help='of `secant` and `bracket`, where their runs are kept')
    ap.add_argument('--only', help='of the variations, those of this name; of the meshes, P3 or finer')
    ap.add_argument('--seconds-per-step', type=float, default=0.0876)
    ap.add_argument('--pass-over-run', type=float, default=runs.PASS, help='a forward pass over a run')
    ap.add_argument('--p3-over-run', type=float, default=2.2, help='the run at P3 over that at P2')
    a = ap.parse_args()
    if a.references and a.what != 'fit':
        ap.error('--references is for `fit` alone')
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
            fit(out, a.gauss, a.cfl, references=a.references)
        elif a.what == 'secant':
            secant(out, a.gauss, a.cfl, a.work)
        elif a.what == 'bracket':
            bracket(out, a.gauss, a.cfl, a.work)
        elif a.what == 'vary':
            for name, v in (q for q in VARIED if a.only in (None, q[0])):
                one_run(out, f'vary-{name}-{v:.4g}', 30.0, a.cfl, resistivity=eta, **{name: v})
        elif a.what == 'predict':
            one_run(out, 'predict', 160.0, a.cfl, resistivity=eta)
            one_run(out, 'predict-P3', 160.0, a.cfl, resistivity=eta, order=3)
        elif a.what == 'refine':
            for which, how in (('P3', dict(order=3)), ('finer', dict(h=1.25e-3))):
                if a.only in (None, which):
                    one_run(out, f'refine-{which}', 30.0, a.cfl, resistivity=eta, **how)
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
