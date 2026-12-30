"""The column of LA-8516-MS and its edge: closed forms, and the case itself (T404).

    python3 -m apollo.verify.column write FOLDER --gauss 30 --end 15e-6 --frames 60 --order 2 --h 2.5e-3 --cfl 1.5
    python3 -m apollo run FOLDER/column.json --meshes FOLDER --out FOLDER/run --no-vtu
    python3 -m apollo.verify.column table FOLDER/run [--out FILE]
    python3 -m apollo.verify.column against FOLDER/run --other FOLDER/run [--out FILE]
    python3 -m apollo.verify.column signal FOLDER/run [--out FILE]      # of a run at --gauss 0.03

`write` makes the configuration and its mesh; any number that `configuration` takes
can be given as NAME=VALUE at the end. `table` says, for every frame of a run, the
depth of the well, how often the limiter acted, the electrons' greatest speed over
the speed of light, their least and greatest density over the column's, the cleaning
potential over the electric field, what Gauss's law is off by, and where the axial
current and the in-plane electric field peak. `signal` holds a run whose field is too
weak for the Hall term to the closed form of the linear problem. `against` says how far
two runs are apart at the frames they share: two cleaning speeds, or two steps.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy import special

from apollo.config import problem as problems, schema
from apollo.core.physics import twofluid
from apollo.fit import sample
from apollo.io import frames
from apollo.verify import folders
from apollo.verify.oracle import REPO


def _field(F, dF, bc, x, y, t):
    """(E_z, B_x, B_y) of A = Im[B F(r) exp(i(theta - a))], whose E is that of a steady
    rotation; dF is F's derivative."""
    w = 2 * np.pi * bc.frequency
    r, theta = np.maximum(np.hypot(x, y), 1e-12), np.arctan2(y, x)
    turn = np.exp(1j * (theta - w * t - bc.phase))
    f, d = F(r), dF(r)
    b_r, b_theta = 1j * f / r * turn, -d * turn                 # (1/r) dA/dtheta, -dA/dr
    cos, sin = np.cos(theta), np.sin(theta)
    return tuple(bc.B_rmf * np.imag(v) for v in (
        1j * w * f * turn, b_r * cos - b_theta * sin, b_r * sin + b_theta * cos))


def _bessel(kappa, radius, coils=False):
    """(F, F') for F = radius I1(kappa r) / I1(kappa radius): the applied field at the edge.
    With `coils`, as twofluid.CoilEdge holds it: F'(radius) = 2, twice theirs along the edge."""
    scale = 2 / (kappa * special.ivp(1, kappa * radius)) if coils else radius / special.iv(1, kappa * radius)
    return (lambda r: scale * special.iv(1, kappa * r),
            lambda r: scale * kappa * special.ivp(1, kappa * r))


def under_coils(c, gauss):
    """Configuration `c` with the edge of distant coils, their field `gauss` from the start."""
    b = c.boundaries[0]
    held = schema.BOUNDARIES['twoFluidCoilEdgeBC'].model(
        kind='twoFluidCoilEdgeBC', name=b.name, frequency=b.frequency, phase=b.phase, times=[c.start, c.end],
        vacuum=[gauss * GAUSS] * 2, axial=[b.B_axial] * 2)
    return c.model_copy(update=dict(boundaries=[held]))


def vacuum(bc, c0, radius):
    """(x, y, t) -> (E_z, B_x, B_y) with nothing in the column, once the rise is over: the
    uniform field, but for the displacement current."""
    F, dF = _bessel(1j * 2 * np.pi * bc.frequency / c0, radius)
    return lambda x, y, t: _field(F, dF, bc, x, y, t)


def kappa(omega, eta, inertia, c0, mu0):
    """The inverse depth of a field that turns at omega in a conductor of E = eta J +
    inertia dJ/dt: sqrt(-i omega mu0/(eta - i omega inertia) - (omega/c0)^2)."""
    return np.sqrt(-1j * omega * mu0 / (eta - 1j * omega * inertia) - (omega / c0) ** 2 + 0j)


def cleaning(u, field=0):
    """The largest cleaning potential psi over the largest electric field."""
    return float(np.abs(u[..., field + 7]).max() / np.abs(u[..., field:field + 3]).max())


# LA-8516-MS, page 13: the parameters its two computations share
RADIUS, DENSITY, TEMPERATURE, OMEGA = 0.025, 1e20, 7.0, 5e6          # m, 1/m3, eV, 1/s
RESISTIVITY = 5.2e-5        # ohm m, what the penetration factor it states implies (research.md, 9)
GAUSS = 1e-4
E, ME, MP, MU0 = 1.602176634e-19, 9.1093837015e-31, 1.67262192369e-27, 4e-7 * np.pi


def configuration(gauss, resistivity=RESISTIVITY, *, end, frames, start=0.0, order=1, cfl=1 / 3, c0=3e6,
                  electron_mass=ME, ion_mass=1e6 * MP, temperature=TEMPERATURE, gas_gamma=1.01,
                  axial=160 * GAUSS, rise_time=1e-7, cleaning=1.0, electric_cleaning=0.0, mesh='column.msh', name='column',
                  frequency=OMEGA / (2 * np.pi)):
    """The report's column as a configuration: uniform, at rest, driven at its edge.

    The report has ions that do not move, a temperature that does not change, no
    inertia of the electrons and no displacement current. Here the ions are a
    million protons heavy: the magnetic pressure moves ions of a thousand by
    millimetres in 5 us, the density with them, and the well falls behind by 6 %
    (notes/T404.md); both gases have a gamma of 1.01, so that what the
    friction heats is a reservoir of heat; and the rest are the electrons' own mass
    and the reduced speed of light. The axial field that the column starts in drops
    out of the report's equations. It is half the deepest well, which keeps the
    magnetic pressure least.

    `cleaning` is that of div B. There is none of div E: with it phi grows until it
    is as large as E and the density breaks up within 0.2 us, whatever the edge does
    with phi (notes/T404.md). What Gauss's law is off by is measured instead (`gauss`)."""
    eps0, pressure = 1 / (MU0 * c0 ** 2), DENSITY * temperature * E
    fluids = (('Elc', -E, electron_mass, 0), ('Ion', E, ion_mass, 5))
    sources = []
    for s, q, m, k in fluids:
        sources += [
            dict(kind='lorentzForces', name='lorentz' + s, mass=m, charge=q,
                 InpRange=[*range(k, k + 4), *range(10, 16)], OutRange=[*range(k + 1, k + 5)]),
            dict(kind='currents', name='current' + s, mass=m, charge=q, epsilon0=eps0,
                 InpRange=[k + 1, k + 2, k + 3], OutRange=[10, 11, 12]),
            dict(kind='charges', name='charge' + s, mass=m, charge=q, epsilon0=eps0, chi=electric_cleaning,
                 InpRange=[k], OutRange=[16])]
    sources.append(dict(kind='constantResistivity', name='friction', mi=ion_mass, me=electron_mass, charge=E,
                        gas_gamma=gas_gamma, boltz=1.380649e-23, resistivity=resistivity,
                        InpRange=[*range(10)], OutRange=[1, 2, 3, 4, 6, 7, 8, 9]))
    return schema.Configuration.model_validate(dict(
        name=name, mesh=mesh, order=order, start=start, end=end, frames=frames, dt=1e-10, cfl=cfl,
        equations=[dict(kind='eulerEqn', name='electrons', gas_gamma=gas_gamma),
                   dict(kind='eulerEqn', name='ions', gas_gamma=gas_gamma),
                   dict(kind='phMaxwellEqn', name='maxwell', c0=c0, chi=electric_cleaning, gamma=cleaning)],
        boundaries=[dict(kind='twoFluidDrivenEdgeBC', name='edge', frequency=frequency, B_rmf=gauss * GAUSS,
                         phase=0.0, rise_time=rise_time, B_axial=axial, density=DENSITY * electron_mass,
                         pressure=pressure, gas_gamma=gas_gamma)],
        sources=sources,
        initial=dict(constants=dict(rhoe=DENSITY * electron_mass, rhoi=DENSITY * ion_mass,
                                    energy=pressure / (gas_gamma - 1), Bz=axial),
                     expressions=['rhoe', '0', '0', '0', 'energy', 'rhoi', '0', '0', '0', 'energy',
                                  '0', '0', '0', '0', '0', 'Bz', '0', '0'])))


def write(folder, c, h):
    """The configuration and a mesh of it, of triangles of side `h`, in `folder`."""
    os.makedirs(folder, exist_ok=True)
    subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'mkdiscmesh.py'), '-o',
                    os.path.join(folder, c.mesh), '--outer', repr(RADIUS), '--h-inner', repr(h)], check=True,
                   stdout=subprocess.DEVNULL)
    path = os.path.join(folder, c.name + '.json')
    with open(path, 'w') as fh:
        json.dump(c.canonical(), fh, indent=1)
    return path


def small_signal(p):
    """The steady rotation at an amplitude too small for anything but Ohm's law with the
    inertia of both fluids: t -> the state at the nodes. In it E_z, B_x, B_y and the
    axial momenta turn with the field; the rest is what it was at the start."""
    c = p.configuration
    bc, friction = c.boundaries[0], next(s for s in c.sources if s.kind == 'constantResistivity')
    me, mi, c0 = friction.me, friction.mi, c.equations[2].c0
    w = 2 * np.pi * bc.frequency
    inertia = me * mi / (me + mi) / (DENSITY * E ** 2)
    coils = bc.kind == 'twoFluidCoilEdgeBC'
    amplitude = bc.vacuum[0] if coils else bc.B_rmf
    F, dF = _bessel(kappa(w, friction.resistivity, inertia, c0, MU0), RADIUS, coils)
    x, y = np.asarray(p.disc.x), np.asarray(p.disc.y)
    sigma = 1 / (friction.resistivity - 1j * w * inertia)
    turning = twofluid.DrivenEdge(bc.frequency, amplitude, bc.phase, 1.0, 0.0)

    def state(t):
        u = np.array(p.u0)
        u[..., 12], u[..., 13], u[..., 14] = _field(F, dF, turning, x, y, t)
        r, theta = np.maximum(np.hypot(x, y), 1e-12), np.arctan2(y, x)
        j = amplitude * np.imag(sigma * 1j * w * F(r) * np.exp(1j * (theta - w * t - bc.phase)))
        carried = j / E * me * mi / (me + mi)                  # the two momenta are opposite
        u[..., 3], u[..., 8] = -carried, carried
        return u
    return state


def rising(p, t, cells=400, steps=4000):
    """(x, y) -> (B_x, B_y) at time t in the column of `small_signal`, at rest and without a
    transverse field at the start, whose CoilEdge follows its table. Not the core's method: the
    flux function A = Im[a(r) exp(i theta)] on a line of finite volumes, by the trapezoidal rule,

        (1 - inertia/mu0 D) da/dt = eta/mu0 D a,   D = (1/r) d/dr r d/dr - 1/r^2,

    with a'(R) = 2 B(t) exp(-i omega t). There is no displacement current in it."""
    c = p.configuration
    bc, friction = c.boundaries[0], next(s for s in c.sources if s.kind == 'constantResistivity')
    inertia = friction.me * friction.mi / (friction.me + friction.mi) / (DENSITY * E ** 2)
    h = RADIUS / cells
    r, faces = (np.arange(cells) + 0.5) * h, np.arange(cells + 1) * h
    D = np.zeros((cells, cells), dtype=complex)
    k = np.arange(cells)
    D[k[:-1], k[1:]] = faces[1:-1] / (r[:-1] * h * h)
    D[k[1:], k[:-1]] = faces[1:-1] / (r[1:] * h * h)
    D[k, k] = -D.sum(axis=1) - 1 / r ** 2
    edge = np.zeros(cells)
    edge[-1] = RADIUS / (r[-1] * h)                              # what a'(R) adds to D a
    w = 2 * np.pi * bc.frequency

    def slope(s):
        return 2 * np.interp(s, bc.times, bc.vacuum) * np.exp(-1j * (w * s + bc.phase))
    dt = (t - c.start) / steps
    left = np.eye(cells) - inertia / MU0 * D
    forward = np.linalg.solve(left - dt / 2 * friction.resistivity / MU0 * D, np.column_stack(
        [left + dt / 2 * friction.resistivity / MU0 * D, edge]))
    a = np.zeros(cells, dtype=complex)
    for n in range(steps):
        s0, s1 = slope(c.start + n * dt), slope(c.start + (n + 1) * dt)
        push = inertia / MU0 * (s1 - s0) + dt / 2 * friction.resistivity / MU0 * (s0 + s1)
        a = forward[:, :-1] @ a + forward[:, -1] * push
    da = np.gradient(a, h)

    def field(x, y):
        q, theta = np.maximum(np.hypot(x, y), 1e-12), np.arctan2(y, x)
        turn = np.exp(1j * theta)
        b_r = np.imag(1j * np.interp(q, r, a / r) * turn)
        b_theta = -np.imag(np.interp(q, r, da) * turn)
        return b_r * np.cos(theta) - b_theta * np.sin(theta), b_r * np.sin(theta) + b_theta * np.cos(theta)
    return field


def off_the_closed_form(p, u, t, margin):
    """{name: rms difference from `small_signal` over its rms} of the transverse field and
    the electrons' axial momentum, over the nodes further than `margin` from the edge.
    Nearer than that the edge is a polygon: its corners carry a disturbance of their own."""
    inside = np.hypot(np.asarray(p.disc.x), np.asarray(p.disc.y)) < RADIUS - margin
    u, v = np.asarray(u)[inside], small_signal(p)(t)[inside]

    def off(*k):
        k = list(k)
        return float(np.sqrt(((u[:, k] - v[:, k]) ** 2).sum() / (v[:, k] ** 2).sum()))
    return {'transverse field': off(13, 14), 'axial momentum of the electrons': off(3)}


def well(disc, mesh, axial, bz=15, radius=RADIUS / 100):
    """u -> how far the axial field on the axis is below the applied one, in gauss. `u` and
    `axial` in SI, and `disc` and `mesh` with them (problem.in_si)."""
    a = 2 * np.pi * np.arange(6) / 6 + 0.1
    k, w = sample.at_points(mesh, disc.order, radius * np.cos(a), radius * np.sin(a))
    return lambda u: (axial - (w * u[k][..., bz]).sum(axis=1).mean()) / GAUSS


def gauss(disc, u, eps0, charge=E, masses=(ME, 1e6 * MP), field=10):
    """The largest |div E - rho/eps0| at a cubature point over what the electrons alone
    would make, n e/eps0. div E is that of the polynomials inside the elements. All in SI, `disc` too."""
    u = np.asarray(u)
    dr, ds, V, J = (np.asarray(a) for a in (disc.Dr, disc.Ds, disc.V, disc.J))
    rx, ry, sx, sy = (np.asarray(a) / J for a in disc.metric)
    ex, ey = u[..., field:field + 1], u[..., field + 1:field + 2]
    div = (rx * (dr @ ex) + sx * (ds @ ex) + ry * (dr @ ey) + sy * (ds @ ey))[..., 0]
    q = V @ u
    rho = charge * (q[..., 5] / masses[1] - q[..., 0] / masses[0])
    return float(np.abs(div - rho / eps0).max() / (DENSITY * charge / eps0))


def rows(folder):
    """One dict for every frame of a run folder, and the provenance of its last."""
    f = folders.Folder(folder)
    p = problems.build(problems.in_si(f.configuration), folder)
    c, r = f.configuration, np.hypot(np.asarray(p.disc.x), np.asarray(p.disc.y))
    friction = next(s for s in c.sources if s.kind == 'constantResistivity')
    c0, masses = c.equations[2].c0, (friction.me, friction.mi)
    depth = well(p.disc, p.mesh, c.boundaries[0].B_axial)
    out = []
    for i in f.indices:
        frame = f.frame(i)
        u = np.asarray(frame.u)
        speed = np.sqrt((u[..., 1:4] ** 2).sum(-1)) / u[..., 0]
        inside = np.sqrt((u[..., 10:12] ** 2).sum(-1))
        n = u[..., 0] / masses[0] / DENSITY
        out.append(dict(
            frame=i, t_us=frame.t * 1e6, steps=frame.steps, dt=frame.dt, refusals=frame.refusals,
            limited=frame.limited, well_G=float(depth(u)), greatest_electron_speed_over_c0=float(speed.max() / c0),
            fastest_at_mm=float(r.flat[speed.argmax()] * 1e3), density=[float(n.min()), float(n.max())],
            cleaning_over_E=cleaning(u, 10) if inside.max() > 0 else 0.0,
            gauss_over_ne=gauss(p.disc, u, 1 / (MU0 * c0 ** 2), masses=masses),
            axial_momentum_peaks_at_mm=float(r.flat[np.abs(u[..., 3]).argmax()] * 1e3),
            in_plane_E_peaks_at_mm=float(r.flat[inside.argmax()] * 1e3)))
    return out, f


def against(folder, other):
    """One dict for every time that two runs of the column share: the two wells, and the
    rms difference of the transverse field over its rms in the first."""
    one, two = folders.Folder(folder), folders.Folder(other)
    p = problems.build(problems.in_si(one.configuration), folder)
    if not np.array_equal(p.disc.x, problems.build(problems.in_si(two.configuration), other).disc.x):
        raise ValueError(f'{folder} and {other} are not on the same nodes')
    depth, out = well(p.disc, p.mesh, one.configuration.boundaries[0].B_axial), []
    theirs = {round(two.frame(i).t * 1e12): i for i in two.indices}
    changed = schema.changed(one.configuration.canonical(), two.configuration.canonical())
    for i in one.indices[1:]:
        a = one.frame(i)
        if round(a.t * 1e12) in theirs:
            u, v = np.asarray(a.u), np.asarray(two.frame(theirs[round(a.t * 1e12)]).u)
            d = np.sqrt(((u - v)[..., 13:15] ** 2).mean() / (u[..., 13:15] ** 2).mean())
            out.append(dict(t_us=a.t * 1e6, well_G=float(depth(u)), other_well_G=float(depth(v)),
                            transverse_field_rms=float(d), differ_in=changed))
    return out, one


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('write', 'table', 'signal', 'against'))
    ap.add_argument('folder')
    ap.add_argument('more', nargs='*', help='NAME=VALUE for configuration()')
    ap.add_argument('--gauss', type=float, default=30.0)
    ap.add_argument('--end', type=float, default=15e-6)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--order', type=int, default=2)
    ap.add_argument('--h', type=float, default=2.5e-3)
    ap.add_argument('--cfl', type=float, default=1.5)
    ap.add_argument('--other')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.what == 'write':
        more = {k: float(v) for k, _, v in (m.partition('=') for m in a.more)}
        print(write(a.folder, configuration(a.gauss, end=a.end, frames=a.frames, order=a.order, cfl=a.cfl, **more), a.h))
        return
    if a.what == 'against':
        said, f = against(a.folder, a.other)
        for r in said:
            print(json.dumps(r))
    elif a.what == 'signal':
        f = folders.Folder(a.folder)
        p = problems.build(problems.in_si(f.configuration), a.folder)
        side = float(p.mesh.length.max())
        said = [dict(t_us=(q := f.frame(i)).t * 1e6, limited=q.limited, **off_the_closed_form(p, q.u, q.t, 1.5 * side))
                for i in f.indices[1:]]
        for r in said:
            print(json.dumps(r))
    else:
        said, f = rows(a.folder)
    for r in said if a.what == 'table' else ():
        print(f"{r['t_us']:7.3f} us {r['steps']:6d} steps  well {r['well_G']:7.2f} G  limited {r['limited']}  v/c0 "
              f"{r['greatest_electron_speed_over_c0']:.3f}  n {r['density'][0]:.3f} to {r['density'][1]:.3f}  psi/E "
              f"{r['cleaning_over_E']:.3f}  Gauss {r['gauss_over_ne']:.2f}")
    if a.out:
        stored = frames.read(os.path.join(a.folder, f'frame_{f.indices[-1]:04d}.npz'))
        with open(a.out, 'w') as fh:
            json.dump(dict(provenance=stored.provenance, status=f.status['status'], order=f.configuration.order,
                           cfl=f.configuration.cfl, triangles=int(stored.frame.u.shape[0]), frames=said), fh, indent=1)


if __name__ == '__main__':
    main()
