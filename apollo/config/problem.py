"""A configuration made into something that can run.

    problem = build(configuration, folder)      # folder: where its mesh lies
    for frame in problem.run(): ...

What the core has no part for is refused with the list of what it has
(`Unsupported`). What it does otherwise than the C++ solver while solving the
same equations is in `Problem.differences`.

With `references` in the configuration the `Problem` is in the units they make: its mesh,
its operator, its state and the times of its loop. `Problem.units` says what they are. The
frames that `run` yields are in SI all the same, and who reads frames builds the problem
they belong to with `in_si`.
"""

import dataclasses
import os
from typing import Any, Tuple

import numpy as np

from apollo.config import expressions, schema, units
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
    units: Any = None                # units.Units of the mesh, disc, system, u0 and loop, or None: SI
    outside: Any = None              # driver.Outside that makes its frames SI, or None: they are
    mesh_in_si: Any = None           # the mesh as its file has it
    folder: Any = None               # where that file lies

    def run(self, u0=None, first=0):
        """The frames, in SI, from `u0`, which is in the units of the problem."""
        u0 = self.u0 if u0 is None else u0
        return driver.run(self.disc, self.system, u0 * self.outside.state if self.outside else u0, self.loop, first,
                          self.outside)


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
                                 lambda b: twofluid.ConductingWall()),
    'twoFluidDrivenEdgeBC': ((_EULER, _EULER, _MAXWELL), lambda b: _driven_edge(b)),
    'twoFluidCoilEdgeBC': ((_EULER, _EULER, _MAXWELL), lambda b: _coil_edge(b))}


def _driven_edge(b):
    if min(b.rise_time, b.density, b.pressure, b.gas_gamma - 1) <= 0:
        raise ValueError(f'<{b.name}>: rise_time, density and pressure have to be positive and gas_gamma above 1')
    return twofluid.DrivenEdge(b.frequency, b.B_rmf, b.phase, b.rise_time, b.B_axial, b.density, b.pressure,
                               b.gas_gamma)


def _coil_edge(b):
    t = np.array(b.times)
    if len(t) < 2 or not len(t) == len(b.vacuum) == len(b.axial) or not (np.diff(t) > 0).all():
        raise ValueError(f'<{b.name}>: times has to rise, with a value of vacuum and of axial for each of two or more')
    return twofluid.CoilEdge(b.frequency, b.phase, t, np.array(b.vacuum), np.array(b.axial))


def _supply(b, e, i):
    if min(b.density, b.time, b.me, b.mi, b.electron_temperature, b.ion_temperature, b.gas_gamma - 1) <= 0:
        raise ValueError(f'<{b.name}>: every number has to be positive and gas_gamma above 1')
    return twofluid.PairSupply(b.density, b.time, b.me, b.mi, b.electron_temperature, b.ion_temperature, b.gas_gamma, e, i)


def _fluid_and_field(b):
    f, e = b.InpRange[0], b.InpRange[4] if len(b.InpRange) == 10 else -1
    return (f, e), [*range(f, f + 4), *range(e, e + 6)], [*range(f + 1, f + 5)]


def _pair(b):
    return (0, 5), list(range(10)), [1, 2, 3, 4, 6, 7, 8, 9]


def _antenna(b, e):
    """As in aprmfantennasrc.h: a conductor radius of 0 or less is free space,
    and a winding on the axis or beyond its conductor is refused."""
    inner, outer = b.radius - b.width / 2, b.radius + b.width / 2
    conductor = b.conductor_radius if (b.conductor_radius or 0) > 0 else np.inf
    if min(b.radius, b.width, b.rise_time, inner) <= 0:
        raise ValueError(f'<{b.name}>: radius, width and rise_time have to be positive and '
                         'width/2 less than radius')
    if conductor <= outer:
        raise ValueError(f'<{b.name}>: conductor_radius {conductor:g} is inside the winding, '
                         f'which reaches to {outer:g}')
    return twofluid.RMFAntenna(b.frequency, b.B_rmf, b.phase, b.rise_time, b.radius, b.width,
                               conductor, b.epsilon0, b.mu0, e)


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
    'pairSupply': (lambda b: ((0, 5), [5], [0, 4, 5, 9]), (_EULER, _EULER), _supply),
    'maxwellRMFAntenna': (lambda b: ((b.OutRange[0] - 2,), None, b.OutRange[:1]), (_MAXWELL,),
                          _antenna)}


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


def names(c, system):
    """Of every component, as set.quantity."""
    return [f'{b.name}.{q}' for b, (e, _) in zip(c.equations, system.slices())
            for q in e.components]


def check(c):
    """Refuse a configuration the core has no parts for, without its mesh."""
    system(c, range(1, len(c.boundaries) + 1))
    for part in ('limiters', 'integrals'):
        for b in getattr(c, part):
            raise Unsupported(b.name, 'Kind', b.kind, (f'no {part}',))
    if c.references:            # a block without units is refused
        units.in_si(c) if c.units == 'normalized' else units.normalized(c)


def in_si(c):
    """Configuration `c` in SI and without its references: what a reader of frames builds
    from, since frames are in SI whatever the core computed in."""
    return units.in_si(c)


def _times(c):
    times = tuple(c.start + (c.end - c.start) * i / c.frames for i in range(c.frames)) + (c.end,)
    if not all(a < b for a, b in zip(times, times[1:])):
        raise ValueError(f'{c.frames} output times between {c.start!r} and {c.end!r} coincide')
    return times


def _differences(c):
    said = []
    floors = [f'{b.name}.{k}' for b in c.equations + c.sources for k in
              ('minPressure', 'minDensity', 'elcMinPressure', 'ionMinPressure', 'elcMinDensity',
               'ionMinDensity') if getattr(b, k, None)]
    if floors:
        said.append(f'the floors {", ".join(floors)} are not applied: where the C++ solver would '
                    'raise a density or pressure to its floor, this core '
                    + ('scales the element toward its own mean, counts that, and '
                       if c.positivity != 'none' else 'goes on without, and ')
                    + 'refuses the step once either is negative (docs/known-issues.md, section 26)')
    if len({b.name for b in c.boundaries}) > 1:
        said.append('each boundary tag gets its own condition; the C++ solver, with PETSc 3.19, '
                    'puts the first on every edge (docs/known-issues.md, section 24)')
    if any(b.kind == 'advectionEqn' and b.ux and b.uy for b in c.equations):
        said.append('advection dissipates with the speed |(ux, uy)|; the C++ solver takes '
                    'max(|ux|, |uy|) (docs/known-issues.md, section 27)')
    if any(b.kind == 'eulerWallBC' for b in c.boundaries):
        said.append('a slip wall keeps the z momentum; the C++ solver has 0 behind the wall '
                    '(docs/known-issues.md, section 25)')
    formulas = sorted({'asinh', 'acosh', 'atanh'} & expressions.functions(c.initial))
    if formulas:
        said.append(f'{", ".join(formulas)} in the initial condition: accurate here; the C++ '
                    'solver has formulas that lose digits at small arguments '
                    '(docs/known-issues.md, section 29)')
    if c.integrator != 'rks2':
        said.append(f'time steps are {c.integrator}; the C++ solver takes rks2 '
                    '(docs/known-issues.md, section 20)')
    said.append(f'the step comes from cfl and the fastest wave of all equations, not from Dt = '
                f'{c.dt:g} nor, as in the C++ solver, from the equation listed last '
                '(docs/known-issues.md, section 16)')
    return tuple(said)


def build(c, folder, xp_name='jax'):
    """The `Problem` of configuration `c`, whose mesh lies in `folder`."""
    check(c)
    path = os.path.join(folder, c.mesh)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'the mesh {c.mesh} of this configuration is not in {folder}')
    file = m = meshes.load(path)
    n, u, outside = c, units.Units(c.references) if c.references else None, None
    written = c.units == 'normalized'
    if u:
        m = meshes.load(path, u.L)
        n = c if written else units.normalized(c)
        outside = driver.Outside(u.state, u.tau, tuple(t * u.tau for t in _times(c)) if written else _times(c))
    # at the nodes as the initial condition is written, not (x/L)*L: it may jump at one; at t = 0, as the C++
    u0 = expressions.evaluate(c.initial, *dg.nodes(m if written else file, c.order))
    if u and not written:
        u0 = u0 / u.state
    s = system(n, set(np.unique(m.tag).tolist()) - {meshes.INTERIOR})
    disc = dg.cubature(m, c.order, s.boundaries, xp_name)
    loop = driver.TimeLoop(times=_times(n), integrator=c.integrator, cfl=c.cfl, safety=c.safety,
                           positivity=c.positivity)
    return Problem(c, m, disc, s, u0, loop, _differences(c), u, outside, file, folder)
