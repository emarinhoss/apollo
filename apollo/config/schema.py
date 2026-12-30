"""The configuration of a run: one pydantic model per kind of block.

The keys, and which of them may be left out, are those the C++ solver reads
(`get` and `has` in src/hyperapps, src/solvers, src/subsolvers). A real accepts
an integer and an integer accepts 6.0 (docs/known-issues.md, section 12); NaN,
infinity, text and booleans are refused for both.
"""

import re
from typing import Annotated, Any, Dict, List, Literal, NamedTuple, Optional, Tuple, Union

from pydantic import (AfterValidator, BaseModel, BeforeValidator, ConfigDict, Discriminator,
                      Field, create_model, model_validator)

from apollo.io import provenance


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f'expected a number, got {v!r}')
    return v


def _whole(v):
    if _number(v) != int(v):
        raise ValueError(f'expected a whole number, got {v!r}')
    return int(v)


def _finite_whole(v):
    try:
        return _whole(v)
    except (OverflowError, ValueError) as e:
        raise ValueError(str(e)) from None


# 0.0 for -0.0, which is equal to it and would change the hash
Real = Annotated[float, BeforeValidator(_number), Field(allow_inf_nan=False),
                 AfterValidator(lambda v: v + 0.0)]
Int = Annotated[int, BeforeValidator(_finite_whole)]
Text = Annotated[str, Field(strict=True, min_length=1)]
Texts = List[Text]
Ints = List[Int]
Reals = List[Real]


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class Kind(NamedTuple):
    model: Any
    unread: Tuple[str, ...]     # keys of shipped decks that nothing in src/ reads
    missed: Tuple[str, ...]     # optional here, but the C++ solver stops without them


def _split(names):
    return names.split()


def _kind(kind, reals='', optional='', ints='', ranges='', unread='', missed='', **more):
    """`ranges` are the lists of components a block reads and writes."""
    fields = {'kind': (Literal[kind], ...), 'name': (Text, ...)}
    fields.update({k: (Real, ...) for k in _split(reals)})
    fields.update({k: (Optional[Real], None) for k in _split(optional) + _split(missed)})
    fields.update({k: (Int, ...) for k in _split(ints)})
    fields.update({k: (Ints, ...) for k in _split(ranges)})
    fields.update(more)
    return Kind(create_model(kind, __base__=Model, **fields), tuple(_split(unread)),
                tuple(_split(missed)))


def _union(table):
    models = tuple(k.model for k in table.values())
    return models[0] if len(models) == 1 else Annotated[Union[models], Discriminator('kind')]


_FLOORS = 'elcMinPressure ionMinPressure'
_RMF = 'frequency B_rmf phase rise_time'
_IO = 'InpRange OutRange'
_EULER = dict(reals='gas_gamma', optional='minPressure minDensity',
              Numerical_Flux=(Optional[Text], None), entropyFix=(Optional[Text], None))
_INFLOW = 'Mach_number Flow_angle Pressure gas_gamma density'

EQUATIONS = {
    'advectionEqn': _kind('advectionEqn', optional='ux uy uz'),
    'eulerEqn': _kind('eulerEqn', **_EULER),
    'eulerEntropyEqn': _kind('eulerEntropyEqn', **_EULER),
    'phMaxwellEqn': _kind('phMaxwellEqn', 'c0', optional='chi gamma')}

BOUNDARIES = {
    'gridFixedBC': _kind('gridFixedBC', 'value'),
    'isentropicVortexBC': _kind('isentropicVortexBC', 'u0 v0 x0 y0 gas_gamma beta'),
    'eulerDirichletBC': _kind('eulerDirichletBC',
                              'density xvelocity yvelocity zvelocity pressure gas_gamma'),
    'eulerInflowBC': _kind('eulerInflowBC', _INFLOW),
    'eulerInflowEntropyBC': _kind('eulerInflowEntropyBC', _INFLOW),
    'eulerWallBC': _kind('eulerWallBC'),
    'eulerZeroGradientBC': _kind('eulerZeroGradientBC'),
    'phmConductingWallBC': _kind('phmConductingWallBC',
                                 unread='relative_permittivity relative_permeability'),
    'maxwellTransverseMagneticBC': _kind('maxwellTransverseMagneticBC'),
    'maxwellRMFAntennaBC': _kind('maxwellRMFAntennaBC', _RMF +
                                 ' relative_permittivity relative_permeability'),
    'maxwellRMFHarmonicsBC': _kind('maxwellRMFHarmonicsBC', 'frequency B_rmf phase coilRadius',
                                   ints='numberOfHarmonics', unread='rise_time'),
    'twoFluidConductingWallBC': _kind('twoFluidConductingWallBC'),
    'twoFluidDielectricBC': _kind('twoFluidDielectricBC',
                                  'relative_permittivity relative_permeability'),
    'twoFluidAntennaBC': _kind('twoFluidAntennaBC', _RMF + ' relative_permittivity '
                               'relative_permeability plasma_radius flux_conserver_radius',
                               missed='B_axial'),
    'twoFluidSimplifiedRMFBC': _kind('twoFluidSimplifiedRMFBC', _RMF +
                                     ' B_axial plasma_radius flux_conserver_radius',
                                     optional='c0', unread='numberOfHarmonics coilRadius'),
    # of this core alone: no deck of the C++ solver has it (physics/twofluid.py, DrivenEdge)
    'twoFluidDrivenEdgeBC': _kind('twoFluidDrivenEdgeBC', _RMF + ' B_axial density pressure gas_gamma'),
    # and this one (CoilEdge): `vacuum` and `axial`, in tesla, at `times`
    'twoFluidCoilEdgeBC': _kind('twoFluidCoilEdgeBC', 'frequency phase', times=(Reals, ...), vacuum=(Reals, ...),
                                axial=(Reals, ...)),
    'threeFluidConstantBC': _kind('threeFluidConstantBC', 'gas_gamma ' + ' '.join(
        f'{s}_{q}' for s in ('electron', 'ion', 'neutral')
        for q in ('pressure', 'numDens', 'mass')))}

SOURCES = {
    'lorentzForces': _kind('lorentzForces', 'mass charge', ranges=_IO),
    'currents': _kind('currents', 'mass charge epsilon0', ranges=_IO),
    'charges': _kind('charges', 'mass charge epsilon0 chi', ranges=_IO, unread='gamma'),
    'constantResistivity': _kind('constantResistivity', 'mi me charge gas_gamma boltz resistivity',
                                 optional=_FLOORS + ' elcMinDensity ionMinDensity', ranges=_IO),
    'anisotropicResistivity': _kind('anisotropicResistivity', 'mi me charge gas_gamma boltz',
                                    optional=_FLOORS, ranges=_IO, unread='epsilon0'),
    'MomentumXfer2D': _kind('MomentumXfer2D', 'mi me charge epsilon0 gas_gamma boltz',
                            optional=_FLOORS, ranges=_IO),
    'maxwellRMFAntenna': _kind('maxwellRMFAntenna', _RMF + ' radius width epsilon0 mu0',
                               optional='conductor_radius', ranges='OutRange'),
    'maxwellRMFSrc': _kind('maxwellRMFSrc', _RMF + ' radius', ranges='OutRange'),
    'pulseTrain': _kind('pulseTrain', 'Period PulseLength Xcenter Ycenter', ranges='OutRange'),
    'tranverseMagneticSrc': _kind('tranverseMagneticSrc', ranges='OutRange'),
    # of this core alone (physics/twofluid.py, PairSupply); the temperatures are in joules
    'pairSupply': _kind('pairSupply', 'density time me mi electron_temperature ion_temperature gas_gamma', ranges=_IO),
    'CRmodel': _kind('CRmodel', 'charge ion_mass neutral_mass electron_mass gas_gamma',
                     ranges=_IO, CR_location=(Text, ...),
                     optional='temp_min temp_max dens_min dens_max multxdt temp_rad wave_min '
                              'wave_max wave_resol rel_tol abs_tol',
                     unread='atom_sym rad_bool ird_bool fxdNe_bool intNe_bool intTh_bool '
                            'intTe_bool print_spectra',
                     **{k: (Optional[Int], None) for k in ('Natoms', 'temp_bins', 'dens_bins')})}

Equation = _union(EQUATIONS)

LIMITERS = {
    'eulerLimiterHW': _kind('eulerLimiterHW', 'gas_gamma min_pressure min_density',
                            boundaryConditions=(Texts, ...)),
    # its equations are blocks of its own, not those of the scheme
    'tuAliabadiLimiter': _kind('tuAliabadiLimiter', Equations=(List[Equation], ...),
                               boundaryConditions=(Texts, ...))}

INTEGRALS = {'MagneticFlux': _kind('MagneticFlux', ranges=_IO, unread='plasma_radius')}


Boundary, Source, Limiter, Integral = (
    _union(t) for t in (BOUNDARIES, SOURCES, LIMITERS, INTEGRALS))


class Initial(Model):
    """`expressions`, one per component, after `statements` have been carried out
    in order with `constants`, x and y defined. The expressions are muParser's."""
    constants: Dict[str, Real] = {}
    statements: Texts = []
    expressions: Texts = Field(min_length=1)


Positive = Annotated[Real, Field(gt=0)]


class References(Model):
    """The reference values of U. Shumlak's normalization ("Extensible Normalization for
    Multi-Species Plasma Models", 2016): a number density [1/m3], a magnetic field [T], a
    length [m], and the two constants [kg, C] that make the rest of its units with them."""
    n0: Positive
    B0: Positive
    L: Positive
    proton_mass: Positive = 1.67262192369e-27
    elementary_charge: Positive = 1.602176634e-19


class Configuration(Model):
    """One run. Lists are in the deck's order, and the k-th boundary condition
    is for boundary tag k.

    Without `references` everything is in SI. With them the core computes in the units
    they make, and `units` says what the numbers here are in: SI, also when it is left
    out, or those units ('normalized', the initial condition's x and y being over L)."""
    version: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    name: Text
    mesh: Text
    order: Annotated[Int, Field(ge=1)]
    start: Real
    end: Real
    frames: Annotated[Int, Field(ge=1)]     # output frames after the first
    dt: Annotated[Real, Field(gt=0)]        # the C++ solver's first try
    cfl: Annotated[Real, Field(gt=0)]
    integrator: Literal['ssprk104', 'ssprk33', 'rks2'] = 'ssprk104'
    safety: Annotated[Real, Field(gt=0, le=1)] = 0.9    # of the step the bound allows
    positivity: Literal['zhang-shu', 'none'] = 'zhang-shu'      # core/limiter.py
    equations: List[Equation] = Field(min_length=1)
    boundaries: List[Boundary]
    sources: List[Source] = []
    limiters: List[Limiter] = []
    integrals: List[Integral] = []
    # None and not 'SI', so that a configuration without them hashes as it did before they were
    units: Optional[Literal['SI', 'normalized']] = None
    references: Optional[References] = None
    initial: Initial

    @model_validator(mode='after')
    def _consistent(self):
        if self.units == 'normalized' and self.references is None:
            raise ValueError("units is 'normalized', but there are no references: without n0, B0 and L "
                             'its frames could not be written in SI')
        if self.mesh in ('.', '..') or '/' in self.mesh or '\\' in self.mesh:
            raise ValueError(f'mesh has to be a file name without a folder, not {self.mesh!r}')
        if re.fullmatch(r'(configuration|estimate|run)\.json|frame_\d+\.(npz|vtu)', self.mesh):
            raise ValueError(f'mesh {self.mesh!r} has the name of a file that a run writes')
        names = [e.name for e in self.equations]
        shared = {e.name for e in self.equations if names.count(e.name) > 1}
        if shared:
            raise ValueError(f'two equation sets have the name {sorted(shared)[0]!r}: give each '
                             'its own')
        if not self.end > self.start:
            raise ValueError(f'the run ends at {self.end}, not after its start at {self.start}')
        return self

    def canonical(self):
        """The plain dict that is hashed, written into every output and read back.
        Keys that were left out stay out."""
        return self.model_dump(mode='json', exclude_none=True)

    def hash(self):
        return provenance.configuration_hash(self.canonical())


def changed(a, b, at=''):
    """The places at which two plain values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [w for k in sorted(a.keys() | b.keys())
                for w in changed(a.get(k), b.get(k), f'{at}.{k}' if at else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [w for k, (x, y) in enumerate(zip(a, b)) for w in changed(x, y, f'{at}[{k}]')]
    return [] if a == b else [at]
