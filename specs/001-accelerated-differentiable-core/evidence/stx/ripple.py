"""Is the start of the STX runs stable by itself? No drive, nothing fitted.

    python3 .../evidence/stx/ripple.py rates [--out FILE]          # the equations, linearised
    python3 .../evidence/stx/ripple.py seed FOLDER M [--order 3]          # the core, no drive, a ripple of 1e-4 put in
    python3 .../evidence/stx/ripple.py runs FOLDER/run ... [--out FILE]   # what runs did

`rates` linearises the two fluids and Maxwell's equations in the r-theta plane about the start
of setup.py, for perturbations exp(i m theta + g t), by finite differences on staggered points
in r and a dense eigenvalue solver. It shares nothing with the core but the equations and the
start. The pressures are isothermal where the core has gamma 1.01. The walls are closed and
hold no electric field along them; the axial field there is free."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import setup  # noqa: E402

E, MU0, MI, R = setup.E, setup.MU0, 2 * setup.MP, setup.RADIUS
RING = (0.165, 0.180)           # m, where the runs' ripple is read
MODES = (10, 20, 30, 40, 60, 80, 120)
RUN = dict(edge=0.16565, axial=82.265e-4, c0=2e7, eta=130e-6)      # the first try


def start(r, edge, axial, te, ti):
    """(density, B_z, the electrons' turning) of setup.py's start; its E_r drops out."""
    n0, cut = axial ** 2 / (2 * MU0) / (te + ti), np.exp(-(R / setup.WIDTH) ** setup.SHAPE)
    s = (np.exp(-(r / setup.WIDTH) ** setup.SHAPE) - cut) / (1 - cut)
    n = n0 * (edge + (1 - edge) * s)
    over = -4 * n0 * (1 - edge) * (s + cut / (1 - cut)) * r ** 2 / setup.WIDTH ** 4         # (dn/dr)/r
    bz = np.sqrt(axial ** 2 - 2 * MU0 * (te + ti) * (n - edge * n0))
    return n, bz, -(te + ti) * over / bz / (n * E)


def growth(m, cells, edge, axial, c0, eta, te=55 * E, ti=3 * E, me=setup.ME, inside=0.06):
    """(g of the perturbation that grows fastest, where its E_theta peaks in m)."""
    h = (R - inside) / cells
    rf = inside + h * np.arange(cells + 1)                  # faces: v_r, E_theta
    rc = rf[:-1] + h / 2                                    # centres: n, v_theta, E_r, B_z
    (n, b, w), (nf, bf, wf) = start(rc, edge, axial, te, ti), start(rf, edge, axial, te, ti)
    at, size = {}, 0
    for name in ('ne', 'ni', 'vte', 'vti', 'er', 'bz', 'vre', 'vri', 'et'):
        k = cells + (name in ('vre', 'vri', 'et'))
        at[name], size = slice(size, size + k), size + k
    M = np.zeros((size, size), complex)

    def add(equation, variable, matrix):
        M[at[equation], at[variable]] += matrix

    diag = lambda v: np.diag(np.asarray(v, complex))        # noqa: E731
    j = np.arange(cells)
    to_centres, div = np.zeros((cells, cells + 1)), np.zeros((cells, cells + 1))
    to_centres[j, j] = to_centres[j, j + 1] = 0.5
    div[j, j], div[j, j + 1] = -rf[:-1] / h / rc, rf[1:] / h / rc
    to_faces, slope = np.zeros((cells + 1, cells)), np.zeros((cells + 1, cells))
    j = j[1:]
    to_faces[j, j - 1] = to_faces[j, j] = 0.5
    slope[j, j - 1], slope[j, j] = -1 / h, 1 / h
    free = np.ones(cells + 1)                               # nothing crosses the walls, and E_theta is 0 there
    free[0] = free[-1] = 0
    im, eps = 1j * m, 1 / (MU0 * c0 ** 2)
    for s, o, q, mass, t, W, Wf in (('e', 'i', -E, me, te, w, wf), ('i', 'e', E, MI, ti, 0 * w, 0 * wf)):
        rub, rubf, a = eta * n * E ** 2 / mass, eta * nf * E ** 2 / mass, q / mass
        add('n' + s, 'vr' + s, -div @ diag(nf * free))
        add('n' + s, 'vt' + s, diag(-im * n / rc))
        add('n' + s, 'n' + s, diag(-im * W))
        add('vr' + s, 'vr' + s, diag(free * (-im * Wf - rubf)))
        add('vr' + s, 'vr' + o, diag(free * rubf))
        add('vr' + s, 'vt' + s, diag(free * (2 * Wf + a * bf)) @ to_faces)
        add('vr' + s, 'er', diag(free * a) @ to_faces)
        add('vr' + s, 'bz', diag(free * a * Wf * rf) @ to_faces)
        add('vr' + s, 'n' + s, -t / mass * diag(free) @ slope @ diag(1 / n))
        spin = (rf[1:] ** 2 * Wf[1:] - rf[:-1] ** 2 * Wf[:-1]) / h / rc
        add('vt' + s, 'vr' + s, diag(-spin - a * b) @ to_centres)
        add('vt' + s, 'vt' + s, diag(-im * W - rub))
        add('vt' + s, 'vt' + o, diag(rub))
        add('vt' + s, 'et', a * to_centres)
        add('vt' + s, 'n' + s, diag(-im * t / mass / rc / n))
        add('vt' + s, 'n' + o, diag(eta * E ** 2 / mass * rc * (w if s == 'i' else -w)))     # friction goes as the other's density
        add('er', 'vr' + s, diag(-q * n / eps) @ to_centres @ diag(free))
        add('et', 'vt' + s, diag(-q * nf / eps * free) @ to_faces)
        add('et', 'n' + s, diag(-q * Wf * rf / eps * free) @ to_faces)
    add('er', 'bz', diag(c0 ** 2 * im / rc))
    add('et', 'bz', -c0 ** 2 * diag(free) @ slope)
    add('bz', 'et', -div)
    add('bz', 'er', diag(im / rc))
    g, v = np.linalg.eig(M)
    k = g.real.argmax()
    return g[k], rf[np.abs(v[at['et'], k]).argmax()]


def rates():
    cases = {'as run': {}, 'c0 5e7': dict(c0=5e7), 'c0 1e7': dict(c0=1e7), 'resistivity 60': dict(eta=60e-6),
             'resistivity 1000': dict(eta=1e-3), 'resistivity 3000': dict(eta=3e-3), 'ions 10 eV': dict(ti=10 * E), 'ions 55 eV': dict(ti=55 * E),
             'wall 0.3 of the peak': dict(edge=.3), 'wall 0.6 of the peak': dict(edge=.6),
             'electrons 100 times heavier': dict(me=100 * setup.ME),
             'the opening, wall 0.3': dict(edge=.3, axial=79.5e-4, c0=1e7), 'the opening, wall 0.05': dict(edge=.05, axial=79.5e-4, c0=1e7)}
    print('growth, 1e6/s, by number of waves around (' + ', '.join(f'{2e3 * np.pi * .172 / m:.0f}' for m in MODES) + ' mm long)')
    print(' ' * 28, ' '.join(f'{m:6d}' for m in MODES))
    out = {}
    for name, k in cases.items():
        got = [growth(m, 100, **{**RUN, **k}) for m in MODES]
        out[name] = dict(modes=MODES, rate=[float(g.real) for g, _ in got], frequency=[float(g.imag) for g, _ in got], peaks_at_mm=[float(1e3 * at) for _, at in got])
        print(f'{name:28s}', ' '.join(f'{g.real / 1e6:6.2f}' for g, _ in got), flush=True)
    out['as run, twice the points'] = dict(modes=MODES, rate=[float(growth(m, 200, **RUN)[0].real) for m in MODES])
    print(f"{'as run, twice the points':28s}", ' '.join(f'{x / 1e6:6.2f}' for x in out['as run, twice the points']['rate']))
    return out


def seed(folder, m, order):
    c = setup.with_coils(end=.75e-6, frames=10, order=order).canonical()
    b, i = c['boundaries'][0], c['initial']
    b.update(vacuum=[0.0] * len(b['times']), axial=[b['axial'][0]] * len(b['times']))
    i['statements'].append(f'ripple = 1 + 1e-4*exp(-((sqrt(r2)-0.18)/0.02)^2)*cos({m}*atan(y/(x+1e-12)))')
    for k in (0, 1, 2, 4, 5, 9):
        i['expressions'][k] = f"({i['expressions'][k]})*ripple"
    print(setup.write(folder, setup.schema.Configuration.model_validate(c), 10e-3))


def runs(folders, m=None):
    """The part of E_theta that varies fast around RING, rms, by frame; with `m`, that harmonic alone."""
    out = {}
    for d in folders:
        f = setup.folders.Folder(d)
        p = setup.problems.build(f.configuration, d)
        x, y = np.asarray(p.disc.x), np.asarray(p.disc.y)
        r = np.maximum(np.hypot(x, y), 1e-9)
        k = (r > RING[0]) & (r < RING[1])
        th, said = np.arctan2(y, x)[k], []
        few = np.stack([np.ones_like(th), r[k]] + [g(j * th) for j in (1, 2, 3) for g in (np.cos, np.sin)], 1)
        for i in f.indices:
            frame = f.frame(i)
            u = np.asarray(frame.u)
            v = ((u[..., 11] * x - u[..., 10] * y) / r)[k]
            v = v - few @ np.linalg.lstsq(few, v, rcond=None)[0]
            row = dict(t_us=frame.t * 1e6, rms=float(v.std()), limited=frame.limited)
            if m:
                w = np.stack([g(m * th) * h for g in (np.cos, np.sin) for h in (np.ones_like(th), r[k] - np.mean(RING))], 1)
                fit = np.linalg.lstsq(w, v, rcond=None)[0]
                row['harmonic'] = float(np.hypot(fit[0], fit[2]))
            key = 'harmonic' if m else 'rms'
            if said and said[-1][key] > 1e-9:
                row['rate'] = float(np.log(row[key] / said[-1][key]) / (row['t_us'] - said[-1]['t_us']) * 1e6)
            said.append(row)
            print(f"{d}  {row['t_us']:.3f} us  {row[key]:9.3g} V/m" + (f"  {row['rate'] / 1e6:5.2f}e6/s" if 'rate' in row else '') + f"  limited {row['limited']}")
        out[os.path.basename(os.path.dirname(os.path.abspath(d)))] = said
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('rates', 'seed', 'runs'))
    ap.add_argument('folders', nargs='*')
    ap.add_argument('--mode', type=int)
    ap.add_argument('--order', type=int, default=2)
    ap.add_argument('--out')
    q = ap.parse_args()
    if q.what == 'seed':
        return seed(q.folders[0], int(q.folders[1]), q.order)
    said = rates() if q.what == 'rates' else runs(q.folders, q.mode)
    if q.out:
        with open(q.out, 'w') as fh:
            json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
