"""A configuration made into something that can run.

    problem = build(configuration, folder)      # folder: where its mesh lies
    for frame in problem.run(): ...

What the core has no part for is refused with the list of what it has
(`Unsupported`). What it does otherwise than the C++ solver while solving the
same equations is in `Problem.differences`.
"""

import dataclasses
import os
from typing import Any, Tuple

import numpy as np

from apollo.config import expressions, schema
from apollo.core import dg, driver, mesh as meshes
from apollo.core.parts import System
from apollo.core.physics import advection, euler, phmaxwell, twofluid


class Unsupported(ValueError):
    """The configuration is valid, but the core cannot run it. `key` and `value`
    are what stands in the way and `supported` what could stand there."""

    def __init__(self, block, key, value, supported):
        self.block, self.key, self.value, self.supported = block, key, value, tuple(supported)
        super().__init__(f"<{block}>: {key} '{value}' is not supported by this core. "
                         f"Supported: {', '.join(map(str, supported))}")


@dataclasses.dataclass(frozen=True)
class Problem:
    configuration: schema.Configuration
    mesh: Any
    disc: Any
    system: System
    u0: Any                          # [K, Np, Neq], NumPy
    loop: driver.TimeLoop
    differences: Tuple[str, ...]     # from the C++ solver's treatment of the same deck

    def run(self, u0=None, first=0):
        return driver.run(self.disc, self.system, self.u0 if u0 is None else u0, self.loop, first)


FLUXES = (None, 'LF')
_EULER, _MAXWELL = 'eulerEqn', 'phMaxwellEqn'

EQUATIONS = {
    'advectionEqn': lambda b: advection.Advection(b.ux or 0.0, b.uy or 0.0),
    'eulerEqn': lambda b: euler.Euler(b.gas_gamma),
    'phMaxwellEqn': lambda b: phmaxwell.PHMaxwell(b.c0, b.chi or 0.0, b.gamma or 0.0)}

# Kind: (the equations it is for, how it is made)
BOUNDARIES = {
    'gridFixedBC': (('advectionEqn',), lambda b: advection.FixedValue(b.value)),
    'isentropicVortexBC': ((_EULER,), lambda b: euler.IsentropicVortex(
        b.u0, b.v0, b.x0, b.y0, b.gas_gamma, b.beta)),
    'eulerWallBC': ((_EULER,), lambda b: euler.SlipWall()),
    'phmConductingWallBC': ((_MAXWELL,), lambda b: phmaxwell.ConductingWall()),
    'twoFluidConductingWallBC': ((_EULER, _EULER, _MAXWELL),
                                 lambda b: twofluid.ConductingWall())}


def _fluid_and_field(b):
    f, e = b.InpRange[0], b.InpRange[4] if len(b.InpRange) == 10 else -1
    return (f, e), [*range(f, f + 4), *range(e, e + 6)], [*range(f + 1, f + 5)]


def _pair(b):
    return (0, 5), list(range(10)), [1, 2, 3, 4, 6, 7, 8, 9]


# Kind: (block -> ((offsets of the sets it needs), InpRange, OutRange as the
# part lays them out), which sets those are, how it is made)
SOURCES = {
    'lorentzForces': (_fluid_and_field, (_EULER, _MAXWELL),
                      lambda b, f, e: twofluid.LorentzForce(b.charge, b.mass, f, e)),
    'currents': (lambda b: ((b.InpRange[0] - 1, b.OutRange[0]),
                            [b.InpRange[0] + i for i in range(3)],
                            [b.OutRange[0] + i for i in range(3)]), (_EULER, _MAXWELL),
                 lambda b, f, e: twofluid.Current(b.charge, b.mass, b.epsilon0, f, e)),
    'charges': (lambda b: ((b.InpRange[0], b.OutRange[0] - 6), b.InpRange[:1], b.OutRange[:1]),
                (_EULER, _MAXWELL),
                lambda b, f, e: twofluid.Charge(b.charge, b.mass, b.epsilon0, b.chi, f, e)),
    'constantResistivity': (_pair, (_EULER, _EULER), lambda b, e, i: twofluid.Resistivity(
        b.charge, b.me, b.mi, b.gas_gamma, b.resistivity, e, i)),
    'maxwellRMFAntenna': (lambda b: ((b.OutRange[0] - 2,), None, b.OutRange[:1]), (_MAXWELL,),
                          lambda b, e: twofluid.RMFAntenna(
                              b.frequency, b.B_rmf, b.phase, b.rise_time, b.radius, b.width,
                              np.inf if b.conductor_radius is None else b.conductor_radius,
                              b.epsilon0, b.mu0, e))}


def _pick(table, block):
    if block.kind not in table:
        raise Unsupported(block.name, 'Kind', block.kind, table)
    return table[block.kind]


def _equations(c):
    """[(equation set, its Kind, its first component)]"""
    made, first = [], 0
    for b in c.equations:
        make = _pick(EQUATIONS, b)
        flux = getattr(b, 'Numerical_Flux', None)
        if flux not in FLUXES:
            raise Unsupported(b.name, 'Numerical_Flux', flux, ('LF',))
        made.append((make(b), b.kind, first))
        first += made[-1][0].neq
    if first != len(c.initial.expressions):
        raise ValueError(f'the equations have {first} components, the initial condition '
                         f'{len(c.initial.expressions)}')
    return made


def _boundary(b, kinds):
    needs, make = _pick(BOUNDARIES, b)
    if kinds != needs:
        raise ValueError(f"<{b.name}>: a '{b.kind}' is for {' + '.join(needs)}, "
                         f"not for {' + '.join(kinds)}")
    return make(b)


def _source(b, sets):
    layout, needs, make = _pick(SOURCES, b)
    try:
        offsets, inp, out = layout(b)
    except IndexError:
        offsets, inp, out = (), [], []
    if b.OutRange != out or (inp is not None and b.InpRange != inp) or [
            sets.get(o) for o in offsets] != list(needs):
        raise ValueError(f"<{b.name}>: its InpRange and OutRange are not the components of "
                         f"{' and '.join(needs)} that a '{b.kind}' reads and writes")
    return make(b, *offsets)


def system(c, tags, first_everywhere=False):
    """The `System` of configuration `c` on a mesh with these boundary tags.

    One condition is for every edge, tagged or not. Of several, the k-th is for
    tag k. `first_everywhere` is what the C++ solver does with PETSc 3.19: the
    first condition on every edge (notes/T102.md)."""
    made = _equations(c)
    kinds = tuple(k for _, k, _ in made)
    conditions = [_boundary(b, kinds) for b in c.boundaries]
    tags = sorted(int(t) for t in tags)
    if not conditions and tags:
        raise ValueError('there is no boundary condition, but the mesh has a boundary')
    alone = first_everywhere or len(conditions) == 1
    wrong = [t for t in tags if not alone and not 1 <= t <= len(conditions)]
    if wrong:
        named = ['edges without a tag' if t == meshes.UNTAGGED else f'tag {t}' for t in wrong]
        raise ValueError(f'the mesh has {", ".join(named)}, and the {len(conditions)} boundary '
                         f'conditions are for tags 1 to {len(conditions)}')
    sets = {first: k for _, k, first in made}
    return System(equations=tuple(e for e, _, _ in made),
                  boundaries={t: conditions[0 if alone else t - 1] for t in tags},
                  sources=tuple(_source(b, sets) for b in c.sources))


def check(c):
    """Refuse a configuration the core has no parts for, without its mesh."""
    system(c, range(1, len(c.boundaries) + 1))
    for part in ('limiters', 'integrals'):
        for b in getattr(c, part):
            raise Unsupported(b.name, 'Kind', b.kind, (f'no {part}',))


def _differences(c):
    said = []
    floors = [f'{b.name}.{k}' for b in c.equations + c.sources for k in
              ('minPressure', 'minDensity', 'elcMinPressure', 'ionMinPressure', 'elcMinDensity',
               'ionMinDensity') if getattr(b, k, None)]
    if floors:
        said.append(f'the floors {", ".join(floors)} are not applied: where the C++ solver would '
                    'raise a density or pressure to its floor, this core goes on without, and '
                    'refuses the step once either is negative')
    if len({b.name for b in c.boundaries}) > 1:
        said.append('each boundary tag gets its own condition; the C++ solver, with PETSc 3.19, '
                    'puts the first on every edge')
    if any(b.kind == 'advectionEqn' and b.ux and b.uy for b in c.equations):
        said.append('advection dissipates with the speed |(ux, uy)|; the C++ solver takes '
                    'max(|ux|, |uy|)')
    if c.integrator != 'rks2':
        said.append(f'time steps are {c.integrator}; the C++ solver takes rks2')
    said.append(f'the step comes from cfl and the fastest wave, not from Dt = {c.dt:g}')
    return tuple(said)


def build(c, folder, xp_name='jax'):
    """The `Problem` of configuration `c`, whose mesh lies in `folder`."""
    check(c)
    path = os.path.join(folder, c.mesh)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'the mesh {c.mesh} of this configuration is not in {folder}')
    m = meshes.load(path)
    s = system(c, set(np.unique(m.tag).tolist()) - {meshes.INTERIOR})
    disc = dg.cubature(m, c.order, s.boundaries, xp_name)
    u0 = expressions.evaluate(c.initial, np.asarray(disc.x), np.asarray(disc.y), c.start)
    times = tuple(c.start + (c.end - c.start) * i / c.frames for i in range(c.frames)) + (c.end,)
    loop = driver.TimeLoop(times=times, integrator=c.integrator, cfl=c.cfl, safety=c.safety)
    return Problem(c, m, disc, s, u0, loop, _differences(c))
