"""The units of U. Shumlak's normalization, and a configuration put into them.

    python3 -m apollo.config.units FILE      # the dimensionless numbers of a configuration
    python3 -m apollo.config.units FILE --write-normalized OUT      # the same case, written in these units

"Extensible Normalization for Multi-Species Plasma Models", technical note, 8 July 2016:
from n0, B0, L, the proton's mass and the elementary charge follow

    v0 = V_A = B0/sqrt(mu0 m_p n0),  tau = L/V_A,  p0 = B0^2/mu0,  delta_p = c/omega_p,

and E in V_A B0. The core's state keeps its mass densities, in m_p n0. In these units its
equations are the note's when mu0 is 1, epsilon0 is (V_A/c0)^2 and a species has the mass
A = m/m_p and the charge Z L/delta_p (specs/002-normalized-multifluid/analysis.md, 4).

`table` says what every number of every block that a two-fluid system can hold is divided
by. What it has no entry for is refused by name (`problem.Unsupported`).
"""

import argparse
import json
import math
import re

import numpy as np

from apollo.config import expressions, problem, schema

MU0, LIGHT = 4e-7 * math.pi, 299792458.0
TWO_FLUIDS = ('eulerEqn', 'eulerEqn', 'phMaxwellEqn')
_PARTS = ('equations', 'boundaries', 'sources', 'limiters', 'integrals')
_LABELS = ('kind', 'name', 'InpRange', 'OutRange')


class Units:
    """What follows from the `references` of a configuration, each in SI."""

    def __init__(self, references):
        r = references
        self.n0, self.B0, self.L, self.mass, self.charge = r.n0, r.B0, r.L, r.proton_mass, r.elementary_charge
        self.density = self.mass * self.n0
        self.v0 = self.B0 / math.sqrt(MU0 * self.density)
        self.tau = self.L / self.v0
        self.p0 = self.B0 ** 2 / MU0
        self.delta_p = math.sqrt(self.mass / (MU0 * self.charge ** 2 * self.n0))
        self.k = self.L / self.delta_p                  # = omega_c tau = omega_p L/c

    @property
    def state(self):
        """What one of each of the 18 components is."""
        fluid = [self.density, *[self.density * self.v0] * 3, self.p0]
        E = self.v0 * self.B0
        return np.array(fluid * 2 + [E] * 3 + [self.B0] * 3 + [self.B0, E])


def table(u):
    """{kind: {key: what it is divided by}} in the units `u`; None for a ratio, an angle
    or a word, which stay as they are."""
    mass, charge, eps0 = u.mass, u.charge / u.k, 1 / (MU0 * u.v0 ** 2)
    joule = u.p0 / u.n0
    turning = dict(frequency=1 / u.tau, phase=None)
    rmf = dict(turning, B_rmf=u.B0, rise_time=u.tau)
    species = dict(mass=mass, charge=charge)
    return {
        'eulerEqn': dict(gas_gamma=None, minPressure=u.p0, minDensity=u.density, Numerical_Flux=None,
                         entropyFix=None),
        'phMaxwellEqn': dict(c0=u.v0, chi=None, gamma=None),
        'twoFluidConductingWallBC': {},
        'twoFluidDrivenEdgeBC': dict(rmf, B_axial=u.B0, density=u.density, pressure=u.p0, gas_gamma=None),
        'twoFluidCoilEdgeBC': dict(turning, times=u.tau, vacuum=u.B0, axial=u.B0),
        'lorentzForces': species,
        'currents': dict(species, epsilon0=eps0),
        'charges': dict(species, epsilon0=eps0, chi=None),
        # boltz, which nothing in the core reads, stays per kelvin
        'constantResistivity': dict(mi=mass, me=mass, charge=charge, gas_gamma=None, boltz=joule,
                                    resistivity=MU0 * u.v0 * u.L, elcMinPressure=u.p0, ionMinPressure=u.p0,
                                    elcMinDensity=u.density, ionMinDensity=u.density),
        # its density is a number of particles, its temperatures are energies
        'pairSupply': dict(density=u.n0, time=u.tau, me=mass, mi=mass, electron_temperature=joule,
                           ion_temperature=joule, gas_gamma=None),
        'maxwellRMFAntenna': dict(rmf, radius=u.L, width=u.L, conductor_radius=u.L, epsilon0=eps0, mu0=MU0)}


def _each(value, change):
    return [change(v) for v in value] if isinstance(value, list) else change(value)


def _converted(c, change):
    """The canonical dict of `c`, which has references, with every number that has a unit
    put through change(number, unit)."""
    kinds = tuple(b.kind for b in c.equations)
    if kinds != TWO_FLUIDS:
        raise problem.Unsupported(c.name, 'references with the equations', ' + '.join(kinds),
                                  (' + '.join(TWO_FLUIDS),))
    u, d = Units(c.references), c.canonical()
    units = table(u)
    for key in ('start', 'end', 'dt'):
        d[key] = change(d[key], u.tau)
    for block in (b for part in _PARTS for b in d[part]):
        if block['kind'] not in units:
            raise problem.Unsupported(block['name'], 'references with the Kind', block['kind'], units)
        of = units[block['kind']]
        for key in block.keys() - set(_LABELS):
            if key not in of:
                raise problem.Unsupported(block['name'], 'references with the key', key, of)
            if of[key] is not None:
                block[key] = _each(block[key], lambda v: change(v, of[key]))
    return d


def normalized(c):
    """Configuration `c`, in SI with `references`, with the numbers of its blocks and its
    times in their units.

    Its initial condition is still the one in SI: expressions in x and y cannot be divided
    like numbers. `problem.build` evaluates it and divides the result by `Units.state`, so
    this is not a configuration to write to a file: `written_normalized` makes one."""
    if c.units == 'normalized':
        raise ValueError(f'{c.name} is in normalized units already')
    if c.references is None:
        raise ValueError(f'{c.name} has no references, and without n0, B0 and L there are no units to put it in')
    return schema.Configuration.model_validate(dict(_converted(c, lambda v, unit: v / unit), units='normalized'))


def written_normalized(c):
    """`normalized(c)` with its initial condition in the units too: the same case as a
    configuration that says 'normalized'. Only for one that starts uniform."""
    n = normalized(c)
    read = sorted(expressions.read(c.initial) & {'x', 'y'})
    if read:
        raise ValueError(f'the initial condition of {c.name} reads {" and ".join(read)}: only a uniform one, of '
                         'constants alone, can be written in normalized units')
    start = expressions.evaluate(c.initial, np.zeros(1), np.zeros(1))[0] / Units(c.references).state
    return n.model_copy(update=dict(initial=schema.Initial(expressions=[repr(float(v) + 0.0) for v in start])))


def in_si(c):
    """Configuration `c` in SI and without its references, whichever units it is written in.
    An initial condition written in x/L is put into words that say so."""
    if c.units != 'normalized':
        return c.model_copy(update=dict(references=None))
    u, d = Units(c.references), _converted(c, lambda v, unit: v * unit)
    del d['units'], d['references']

    def in_metres(text):
        return re.sub(r'(?<![\w.])([xy])\b', lambda m: f'({m[1]}/{u.L!r})', text)
    given = [s.partition('=') for s in d['initial']['statements']]
    d['initial'].update(statements=[f'{name}={in_metres(right)}' for name, _, right in given], expressions=[
        f'({in_metres(e)})*{float(one)!r}' for e, one in zip(d['initial']['expressions'], u.state)])
    return schema.Configuration.model_validate(d)


def numbers(c):
    """The dimensionless numbers of a configuration with `references`. `A` and `Z` are
    {equation set: value} of the fluids that a Lorentz force acts on: nothing else says
    what the particles of a fluid are. `lundquist` is None without a resistivity."""
    n = c if c.units == 'normalized' else normalized(c)
    k, c0 = Units(n.references).k, n.equations[2].c0
    forces = {n.equations[s.InpRange[0] // 5].name: s for s in n.sources if s.kind == 'lorentzForces'}
    eta = [s.resistivity for s in n.sources if s.kind == 'constantResistivity']
    return {'L/delta_p': k, 'V_A/c0': 1 / c0, 'omega_p tau': k * c0, 'A': {f: s.mass for f, s in forces.items()},
            'Z': {f: s.charge / k for f, s in forces.items()},
            'lundquist': (1 / sum(eta) if sum(eta) else math.inf) if eta else None}


def lines(c):
    """`numbers` and the units themselves, to read."""
    u, n = Units(c.references), numbers(c)
    said = [f'{c.name}: n0 = {u.n0:g} /m3, B0 = {u.B0:g} T, L = {u.L:g} m, m_p = {u.mass:.12g} kg, e = {u.charge:.10g} C',
            f'    V_A = {u.v0:.4g} m/s   tau = {u.tau:.4g} s   delta_p = {u.delta_p:.4g} m   '
            f'L/delta_p = {n["L/delta_p"]:.4g}   p0 = {u.p0:.4g} Pa']
    for label, ratio in (('the speed of light', u.v0 / LIGHT), (f'c0 = {u.v0 / n["V_A/c0"]:g} m/s', n['V_A/c0'])):
        said.append(f'    {label}: V_A/c = {ratio:.4g}   omega_p tau = {u.k / ratio:.4g}   (V_A/c)^2 = {ratio ** 2:.4g}')
    for name in (b.name for b in c.equations[:2]):
        said.append(f'    {name}: A = {n["A"][name]:.4g}   Z = {n["Z"][name]:.4g}' if name in n['A'] else
                    f'    {name}: no field acts on it, so nothing says what its A and Z are')
    said.append('    no resistivity' if n['lundquist'] is None else f'    Lundquist number = {n["lundquist"]:.4g}')
    return said


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('file', help='a configuration (.json) with references')
    ap.add_argument('--write-normalized', metavar='OUT', help='a new file for the same case in normalized units')
    a = ap.parse_args(argv)
    with open(a.file, encoding='utf-8') as fh:
        c = schema.Configuration.model_validate(json.load(fh))
    if c.references is None:
        ap.error(f'{a.file} has no references: it is in SI, and says no n0, B0 and L to make numbers with')
    if a.write_normalized:
        try:
            text = json.dumps(written_normalized(c).canonical(), indent=1) + '\n'
            with open(a.write_normalized, 'x', encoding='utf-8') as fh:
                fh.write(text)
        except (ValueError, OSError) as e:          # what cannot be written so, or a file that is there already
            ap.error(str(e))
    print('\n'.join(lines(c)))


if __name__ == '__main__':
    main()
