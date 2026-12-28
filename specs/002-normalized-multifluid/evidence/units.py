"""The two-fluid model in the units of Shumlak's note, measured on the core as it is.

    python3 specs/002-normalized-multifluid/evidence/units.py numbers
    python3 specs/002-normalized-multifluid/evidence/units.py decks [--only TEXT]
    python3 specs/002-normalized-multifluid/evidence/units.py limiter
    python3 specs/002-normalized-multifluid/evidence/units.py run [--end SECONDS]

U. Shumlak, "Extensible Normalization for Multi-Species Plasma Models", technical
note, 8 July 2016. Its reference values are n0, B0 and L, with the proton's mass and
the elementary charge: v0 = V_A = B0/sqrt(mu0 m_p n0), tau = L/V_A, E0 = v0 B0,
p0 = B0^2/mu0, delta_p = c/omega_p.

`numbers`: the note's dimensionless numbers for the column of apollo/verify/column.py
and for the formation deck. `decks`: for the column and for every shipped two-fluid
deck the core accepts, one right-hand side on a random state three ways - the
configuration as it is (SI), the same configuration with every number in the note's
units and the core's own parts (mass density), and the note's equations (13), (25),
(26), (23), (9) written here as parts whose state is the number density. `limiter`:
whether the positivity limiter does the same in all three. `run`: the column for a
while in SI and in the note's variables, and how far apart they end.

Nothing here is the implementation: the parts below exist to be measured against.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from apollo.config import deck, problem as problems, schema          # noqa: E402
from apollo.core import dg, driver, limiter, mesh as meshes          # noqa: E402
from apollo.core.backend import root                                 # noqa: E402
from apollo.core.parts import System, part                           # noqa: E402
from apollo.core.physics import phmaxwell, twofluid                  # noqa: E402
from apollo.core.physics.euler import mirror_momentum                # noqa: E402
from apollo.verify import column, decks as shipped, parity           # noqa: E402

E, MP, MU0, C = 1.602176634e-19, 1.67262192369e-27, 4e-7 * np.pi, 299792458.0


class Reference:
    """n0 [1/m3], B0 [T], L [m] and what follows from them."""

    def __init__(self, n0, B0, L):
        self.n0, self.B0, self.L = n0, B0, L
        self.v0 = B0 / np.sqrt(MU0 * MP * n0)
        self.tau = L / self.v0
        self.p0 = B0 ** 2 / MU0
        self.delta = np.sqrt(MP / (MU0 * E ** 2 * n0))        # c/omega_p, whatever c is
        self.k = L / self.delta                               # = omega_c tau

    def omega_p_tau(self, c):
        return self.k * c / self.v0

    def units(self, masses=(MP, MP)):
        """What one of each of the 18 components is in SI. With the masses of the species
        the fluids' first four are those of n and n v, else of the mass density."""
        r = self
        fluid = [x for m in masses for x in [m * r.n0] + [m * r.n0 * r.v0] * 3 + [r.p0]]
        return np.array(fluid + [r.v0 * r.B0] * 3 + [r.B0] * 3 + [r.B0, r.v0 * r.B0])


# what every number of a configuration is divided by: {kind: {key: unit}}
def _scales(r):
    time_, mass, charge = r.tau, MP, E / r.k
    eps = 1 / (MU0 * r.v0 ** 2)
    rmf = dict(frequency=1 / time_, B_rmf=r.B0, phase=1, rise_time=time_)
    return {
        'eulerEqn': dict(gas_gamma=1, minPressure=r.p0, minDensity=MP * r.n0),
        'phMaxwellEqn': dict(c0=r.v0, chi=1, gamma=1),
        'twoFluidConductingWallBC': {},
        'twoFluidDrivenEdgeBC': dict(rmf, B_axial=r.B0, density=MP * r.n0, pressure=r.p0, gas_gamma=1),
        'lorentzForces': dict(mass=mass, charge=charge),
        'currents': dict(mass=mass, charge=charge, epsilon0=eps),
        'charges': dict(mass=mass, charge=charge, epsilon0=eps, chi=1, gamma=1),
        'constantResistivity': dict(mi=mass, me=mass, charge=charge, gas_gamma=1, boltz=None,
                                    resistivity=MU0 * r.v0 * r.L, elcMinPressure=r.p0, ionMinPressure=r.p0,
                                    elcMinDensity=MP * r.n0, ionMinDensity=MP * r.n0),
        'maxwellRMFAntenna': dict(rmf, radius=r.L, width=r.L, conductor_radius=r.L, epsilon0=eps, mu0=MU0,
                                  c0=r.v0)}


def normalized(c, r):
    """Configuration `c` with every number in the units of `r`; the initial condition is
    left as it is, since its expressions are in the deck's own coordinates."""
    d, table = copy.deepcopy(c.canonical()), _scales(r)
    for key in ('start', 'end', 'dt'):
        d[key] /= r.tau
    for block in d['equations'] + d['boundaries'] + d['sources']:
        units = table[block['kind']]                   # KeyError: a kind this has no units for
        for key, value in block.items():
            if key in ('kind', 'name', 'InpRange', 'OutRange', 'Numerical_Flux'):
                continue
            if units[key] is None:                     # read by nothing in the core
                block[key] = 1.0
            else:
                block[key] = value / units[key]
    return schema.Configuration.model_validate(d)


# The note's equations, with n and n v as the state of a fluid -------------------------------

@part()
class Fluid:
    """(13), (25), (26) without their right sides, and (21): n, n v, eps."""
    gas_gamma: float
    A: float

    neq = 5
    components = ('n', 'n_u', 'n_v', 'n_w', 'E')

    def pressure(self, q):
        return (self.gas_gamma - 1) * (q[..., 4] - 0.5 * self.A * (
            q[..., 1] ** 2 + q[..., 2] ** 2 + q[..., 3] ** 2) / q[..., 0])

    def flux(self, q, xp):
        p = self.pressure(q)
        out = []
        for d in (1, 2):
            v = q[..., d] / q[..., 0]
            f = [q[..., d], q[..., 1] * v, q[..., 2] * v, q[..., 3] * v, (q[..., 4] + p) * v]
            f[d] = f[d] + p / self.A
            out.append(xp.stack(f, axis=-1))
        return tuple(out)

    def max_speed(self, q, xp):
        n = q[..., 0]
        speed = root(q[..., 1] ** 2 + q[..., 2] ** 2 + q[..., 3] ** 2, xp) / n
        speed = speed + xp.sqrt(self.gas_gamma * self.pressure(q) / (self.A * n))
        return xp.where(n > 0, speed, xp.nan)


@part(static=('fluid', 'field'))
class Lorentz:
    """The right sides of (25) and (26); k = L/delta_p."""
    k: float
    Z: float
    A: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        n, mx, my, mz = (q[..., self.fluid + i] for i in range(4))
        ex, ey, ez, bx, by, bz = (q[..., self.field + i] for i in range(6))
        r, s = self.k * self.Z / self.A, self.fluid
        return twofluid._place(q, {s + 1: r * (n * ex + my * bz - mz * by),
                                   s + 2: r * (n * ey + mz * bx - mx * bz),
                                   s + 3: r * (n * ez + mx * by - my * bx),
                                   s + 4: self.k * self.Z * (mx * ex + my * ey + mz * ez)}, xp)


@part(static=('fluid', 'field'))
class Current:
    """(23) with (69): dE/dt = ... - (k/eps) Z n v, eps = (V_A/c)^2."""
    k: float
    Z: float
    eps: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        r = -self.k * self.Z / self.eps
        return twofluid._place(q, {self.field + i: r * q[..., self.fluid + 1 + i] for i in range(3)}, xp)


@part(static=('fluid', 'field'))
class Charge:
    """(24) with (70), as the source of the potential that cleans div E."""
    k: float
    Z: float
    eps: float
    chi: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        return twofluid._place(q, {self.field + 6: self.chi * self.k * self.Z / self.eps * q[..., self.fluid]}, xp)


@part(static=('electrons', 'ions'))
class Friction:
    """Not in the note, which has no collisions: the core's resistivity, with
    eta in units of mu0 V_A L, so that it is one over a Lundquist number."""
    k: float
    Ae: float
    Ai: float
    gas_gamma: float
    eta: float
    electrons: int = 0
    ions: int = 5

    def source(self, q, x, y, t, xp):
        e, i = self.electrons, self.ions
        ue, ui = ([q[..., s + d] / q[..., s] for d in (1, 2, 3)] for s in (e, i))
        ne, ni = q[..., e], q[..., i]
        c = self.eta * (ne * self.k) ** 2
        friction = [-c * (a - b) for a, b in zip(ue, ui)]
        work = sum(r * b for r, b in zip(friction, ui))
        pe = (self.gas_gamma - 1) * (q[..., e + 4] - 0.5 * self.Ae * ne * sum(a * a for a in ue))
        pi = (self.gas_gamma - 1) * (q[..., i + 4] - 0.5 * self.Ai * ni * sum(a * a for a in ui))
        heat = 3 / self.Ai * c * (pe / ne - pi / ni)
        values = {e + 4: work - heat, i + 4: heat - work}
        for d, r in enumerate(friction):
            values[e + 1 + d], values[i + 1 + d] = r / self.Ae, -r / self.Ai
        return twofluid._place(q, values, xp)


@part()
class Edge:
    """twofluid.DrivenEdge for this state: `inner` does the fields; the electrons outside
    have the number density `density`."""
    inner: twofluid.DrivenEdge
    Ae: float

    def ghost(self, q, nx, ny, x, y, t, xp):
        b = self.inner
        fields = twofluid.DrivenEdge(b.frequency, b.B_rmf, b.phase, b.rise_time, b.B_axial,
                                     electrons=None, ions=None, field=0).ghost(q[..., 10:], nx, ny, x, y, t, xp)
        v = [q[..., i] / q[..., 0] for i in (1, 2, 3)]
        n = b.density / self.Ae
        energy = b.pressure / (b.gas_gamma - 1) + 0.5 * self.Ae * n * sum(a * a for a in v)
        zero = xp.zeros_like(q[..., 0])
        electrons = xp.stack([zero + n, *(n * a for a in v), zero + energy], axis=-1)
        return xp.concatenate([electrons, mirror_momentum(q[..., 5:10], nx, ny, xp), fields], axis=-1)


def note_system(c, tags):
    """The `System` of a configuration that `normalized` made, in the note's variables."""
    k = next(abs(s.charge) / 1 for s in c.sources if s.kind == 'lorentzForces')      # |Z| = 1 in every deck
    masses = {s.InpRange[0]: s.mass for s in c.sources if s.kind == 'lorentzForces'}
    eqs, first = [], 0
    for b in c.equations:
        if b.kind == 'eulerEqn':
            eqs.append(Fluid(b.gas_gamma, masses.get(first, 1.0)))
        else:
            eqs.append(phmaxwell.PHMaxwell(b.c0, b.chi or 0.0, b.gamma or 0.0))
        first += eqs[-1].neq
    sources = []
    for s in c.sources:
        Z = getattr(s, 'charge', 0) / k
        if s.kind == 'lorentzForces':
            sources.append(Lorentz(k, Z, s.mass, s.InpRange[0], s.InpRange[4]))
        elif s.kind == 'currents':
            sources.append(Current(k, Z, s.epsilon0, s.InpRange[0] - 1, s.OutRange[0]))
        elif s.kind == 'charges':
            sources.append(Charge(k, Z, s.epsilon0, s.chi, s.InpRange[0], s.OutRange[0] - 6))
        elif s.kind == 'constantResistivity':
            sources.append(Friction(k, s.me, s.mi, s.gas_gamma, s.resistivity))
        else:
            sources.append(problems._source(s, {10: 'phMaxwellEqn'}))
    made = problems.system(c, tags)
    bcs = {t: Edge(b, masses[0]) if isinstance(b, twofluid.DrivenEdge) else b for t, b in made.boundaries.items()}
    return System(equations=tuple(eqs), boundaries=bcs, sources=tuple(sources)), [masses.get(0, 1.0), masses.get(5, 1.0)]


# Cases ------------------------------------------------------------------------------------

def _disc(raw, c, L, xp_name):
    m = meshes.build(raw._replace(vx=raw.vx / L, vy=raw.vy / L))
    tags = set(np.unique(m.tag).tolist()) - {meshes.INTERIOR}
    return m, tags, dg.cubature(m, c.order, problems.system(c, tags).boundaries, xp_name)


class Three:
    """One configuration as it is, in the note's units, and in the note's variables."""

    def __init__(self, c, folder, r, xp_name='numpy'):
        raw = meshes.read_gmsh22(os.path.join(folder, c.mesh))
        self.r, self.c = r, c
        self.si = problems.build(c, folder, xp_name)
        self.cn = normalized(c, r)
        _, tags, self.disc = _disc(raw, self.cn, r.L, xp_name)
        self.mass = problems.system(self.cn, tags)
        self.note, A = note_system(self.cn, tags)
        self.unit_mass, self.unit_note = r.units(), r.units([a * MP for a in A])
        self.A = A


def column_case(xp_name='numpy', gauss=30.0, work=None, **more):
    work = work or os.path.join(os.environ.get('TMPDIR', '/tmp'), 'apollo-units-column')
    c = column.configuration(gauss, end=15e-6, frames=60, order=2, cfl=1.5, **more)
    column.write(work, c, 2.5e-3)
    return Three(c, work, Reference(column.DENSITY, gauss * column.GAUSS, column.RADIUS), xp_name)


def deck_cases(only=''):
    for pin in shipped.shipped():
        name = os.path.relpath(pin, parity.EXAMPLES)
        if only not in name:
            continue
        c = deck.convert(pin).configuration
        try:
            problems.check(c)
        except problems.Unsupported:
            continue
        if [e.kind for e in c.equations] != ['eulerEqn', 'eulerEqn', 'phMaxwellEqn']:
            continue
        if not any(s.kind == 'lorentzForces' for s in c.sources):
            print(f'{name}: no fluid is coupled to the fields, so nothing says what its masses are; not compared')
            continue
        yield name, pin, c


def reference_of(c, folder):
    """What a deck does not say and a run in these units has to be told. Here: n0 is the
    largest electron density of the initial state, B0 the field its antenna is asked for,
    L the radius of its mesh."""
    p = problems.build(c, folder, 'numpy')
    me = next(s.mass for s in c.sources if s.kind == 'lorentzForces' and s.InpRange[0] == 0)
    B = next(s.B_rmf for s in c.sources if s.kind == 'maxwellRMFAntenna')
    return Reference(p.u0[..., 0].max() / me, B, float(np.hypot(p.mesh.x, p.mesh.y).max()))


def _worst(a, b):
    """Largest difference over the largest value, component by component; the largest of those."""
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    size = np.abs(b).max(0)
    return float((np.abs(a - b).max(0) / np.where(size > 0, size, 1)).max()), int((size > 0).sum())


def compare(three, seed=1, t_fraction=0.37):
    """One right-hand side on one random state, three ways, in the note's units."""
    r, c = three.r, three.c
    t = c.start + t_fraction * (c.end - c.start)
    u = parity.two_fluid_state(np.random.default_rng(seed), three.si.u0)
    f = np.asarray(three.si.disc.rhs(u, t, three.si.system)) * r.tau
    fm = np.asarray(three.disc.rhs(u / three.unit_mass, t / r.tau, three.mass))
    fn = np.asarray(three.disc.rhs(u / three.unit_note, t / r.tau, three.note))
    wave = [float(three.si.disc.fastest_wave(u, t, three.si.system)) / r.v0,
            float(three.disc.fastest_wave(u / three.unit_mass, t / r.tau, three.mass)),
            float(three.disc.fastest_wave(u / three.unit_note, t / r.tau, three.note))]
    return (_worst(fm, f / three.unit_mass), _worst(fn, f / three.unit_note),
            max(abs(w / wave[0] - 1) for w in wave[1:]), u)


def _numbers(name, r, c0, me):
    print(f'{name}: n0 = {r.n0:g} /m3, B0 = {r.B0:g} T, L = {r.L:g} m')
    print(f'    V_A = {r.v0:.4g} m/s   tau = {r.tau:.4g} s   delta_p = {r.delta:.4g} m   '
          f'L/delta_p = {r.k:.4g}   A_e = {me / MP:.4g}   p0 = {r.p0:.4g} Pa')
    for label, c in (('the speed of light', C), (f'c0 = {c0:g} m/s', c0)):
        print(f'    {label}: V_A/c = {r.v0 / c:.4g}   omega_p tau = {r.omega_p_tau(c):.4g}   '
              f'(V_A/c)^2 = {(r.v0 / c) ** 2:.4g}')


def numbers(a):
    _numbers('column, B0 the rotating field of 30 G', Reference(1e20, 30e-4, column.RADIUS), 3e6, column.ME)
    _numbers('column, B0 the axial field of 160 G', Reference(1e20, 160e-4, column.RADIUS), 3e6, column.ME)
    _numbers('formation deck, B0 the rotating field of 50 G, L the column of 30 mm',
             Reference(1e20, 50e-4, 0.030), 3e6, 1.67e-27 / 1836)
    _numbers('formation deck, B0 the bias of 60 G', Reference(1e20, 60e-4, 0.030), 3e6, 1.67e-27 / 1836)
    three = column_case()
    eta = next(s.resistivity for s in three.cn.sources if s.kind == 'constantResistivity')
    edge = three.cn.boundaries[0]
    print(f'column at 30 G in these units: c0 = {three.cn.equations[2].c0:.5g}, resistivity = {eta:.5g} '
          f'(Lundquist number {1 / eta:.4g}), frequency = {edge.frequency:.5g}, B_axial = {edge.B_axial:.5g}, '
          f'rise_time = {edge.rise_time:.5g}, pressure = {edge.pressure:.5g}, end = {three.cn.end:.5g}')
    for label, unit in (('SI', 1.0), ('note units, mass density', three.unit_mass),
                        ('note units, number density', three.unit_note)):
        print(f'    initial state, {label}:', np.array2string(
            np.abs(three.si.u0 / unit).reshape(-1, 18).max(0)[[0, 4, 5, 9, 15]], precision=4),
            '(electron density, energy; ion density, energy; B_z)')


def decks(a):
    print('one right-hand side on a random state: largest difference from the SI one over the largest value')
    print(f'{"":58s} {"same parts,":>12s} {"note\'s":>10s} {"fastest":>9s}')
    print(f'{"":58s} {"note units":>12s} {"equations":>10s} {"wave":>9s}  L/delta_p  V_A/c0    Z_i     A_i')
    worst = [0.0, 0.0, 0.0]
    cases = [('the column of apollo/verify/column.py, 30 G, P2', column_case())] if not a.only else []
    cases = iter(cases)
    for name, three in cases:
        m, n, w, _ = compare(three)
        _line(name, three, m, n, w, worst)
    count = 1 - bool(a.only)
    for name, pin, c in deck_cases(a.only):
        folder = os.path.dirname(pin)
        three = Three(c, folder, reference_of(c, folder))
        m, n, w, _ = compare(three)
        _line(name.replace('multifluid/rmf_frc/', ''), three, m, n, w, worst)
        count += 1
    print(f'{count} cases; the worst: {worst[0]:.1e}, {worst[1]:.1e}, {worst[2]:.1e}')


def _line(name, three, m, n, w, worst):
    if m[1] != 18 or n[1] != 18:
        raise SystemExit(f'{name}: a component of the right-hand side is zero everywhere, so it was not compared')
    c0 = three.cn.equations[2].c0
    zi = next(s.charge for s in three.cn.sources if s.kind == 'lorentzForces' and s.InpRange[0] == 5) / three.r.k
    print(f'{name:58s} {m[0]:12.1e} {n[0]:10.1e} {w:9.1e}  {three.r.k:9.4f}  {1 / c0:.2e}  {zi:.4f}  {three.A[1]:.5g}',
          flush=True)
    for i, v in enumerate((m[0], n[0], w)):
        worst[i] = max(worst[i], v)


def limiter_(a):
    """A state the limiter acts on: the random one, with the density of both fluids at one
    node of every seventh element at 1e-5 of what it was, and the energy at another at a third."""
    three = column_case()
    _, _, _, u = compare(three)
    u = u.copy()
    u[::7, 1, 0] *= 1e-5
    u[::7, 1, 5] *= 1e-5
    u[3::7, 2, 4] *= 0.34
    u[3::7, 2, 9] *= 0.34
    out = []
    for label, disc, system, unit in (('SI', three.si.disc, three.si.system, 1.0),
                                      ('note units, mass density', three.disc, three.mass, three.unit_mass),
                                      ('note units, number density', three.disc, three.note, three.unit_note)):
        v, count = limiter.limit(disc, system, u / unit)
        out.append(np.asarray(v) * unit)
        changed = int((np.asarray(v) != u / unit).any(axis=(1, 2)).sum())
        print(f'{label:28s}: the limiter acted {int(count)} times, on {changed} of {u.shape[0]} elements; '
              f'largest difference from the SI result over the largest value {_worst(out[-1], out[0])[0]:.1e}')
    print(f'limiter.FRACTION = {limiter.FRACTION:g}, of the element\'s own mean: a ratio, the same in any units')


def run(a):
    """The column in SI and in the note's variables, each with its own steps."""
    three = column_case('jax')
    r = three.r
    results = []
    for label, disc, system, u0, unit, scale in (
            ('SI', three.si.disc, three.si.system, three.si.u0, 1.0, 1.0),
            ('note units, number density', three.disc, three.note, three.si.u0 / three.unit_note,
             three.unit_note, r.tau)):
        times = tuple(np.linspace(0, a.end / scale, a.frames + 1))
        loop = driver.TimeLoop(times=times, integrator=three.c.integrator, cfl=three.c.cfl,
                               safety=three.c.safety, positivity=three.c.positivity)
        began = time.time()
        frames = list(driver.run(disc, system, u0, loop))
        results.append([(f.t * scale, f.steps, f.dt * scale, np.asarray(f.u) * unit, f.limited) for f in frames])
        print(f'{label}: {sum(f.steps for f in frames)} steps, {time.time() - began:.0f} s', flush=True)
    print('frame  time [s]     steps (SI, note)   dt [s] (SI, note)            limited   '
          'largest difference over largest value;  the largest difference of B_z [G]')
    for (t, n, dt, u, lim), (t2, n2, dt2, u2, lim2) in zip(*results):
        print(f'{t:12.5e} {t2:12.5e}  {n:6d} {n2:6d}   {dt:.6e} {dt2:.6e}  {int(lim)} {int(lim2)}   '
              f'{_worst(u2, u)[0]:.1e}   {np.abs(u2 - u)[..., 15].max() / column.GAUSS:.1e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='what', required=True)
    sub.add_parser('numbers')
    sub.add_parser('decks').add_argument('--only', default='')
    sub.add_parser('limiter')
    p = sub.add_parser('run')
    p.add_argument('--end', type=float, default=1e-6)
    p.add_argument('--frames', type=int, default=4)
    a = ap.parse_args()
    {'numbers': numbers, 'decks': decks, 'limiter': limiter_, 'run': run}[a.what](a)


if __name__ == '__main__':
    main()
