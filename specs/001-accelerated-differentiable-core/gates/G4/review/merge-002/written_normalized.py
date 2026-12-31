"""Gate G4 review, 2026-12-31, on a trial merge with specification 002 (resolve.py):
Milestone 5's `parameters.written`, which makes the configuration of one member of a
sweep, on a configuration that has `references`: written in SI, and written in
normalized units. Does the member's configuration hold the member's value?

    PYTHONPATH=. python3 written_normalized.py WORK         # in the root of the merged tree
"""
import sys

from apollo.config import parameters, problem, schema, units
from apollo.verify import column

work = sys.argv[1]
NAME = 'friction.resistivity'


def resistivity(configuration):
    return next(s for s in configuration.sources if s.kind == 'constantResistivity').resistivity


def computed_with(p):
    return float(next(s for s in p.system.sources if hasattr(s, 'resistivity')).resistivity)


c = column.configuration(30.0, 5.03e-5, end=0.2e-6, frames=2, order=2, cfl=1.5, rise_time=1e-6)
c = c.model_copy(update=dict(references=schema.References(n0=column.DENSITY, B0=30.0 * column.GAUSS, L=column.RADIUS)))
column.write(work, c, 2.5e-3)
for label, conf in (('written in SI, with references', c), ('written in normalized units', units.written_normalized(c))):
    p = problem.build(conf, work)
    value, _ = parameters.of(p, [NAME])
    again = parameters.written(conf, [NAME], [float(value[0])])
    print(f'{label}:')
    print(f'   the configuration holds {resistivity(conf)!r}; parameters.of gives {float(value[0])!r}')
    print(f'   parameters.written with that value holds {resistivity(again)!r}; '
          f'the same hash as before: {again.hash() == conf.hash()}')
    print(f'   the resistivity the core computes with: before {computed_with(p)!r}, '
          f'after {computed_with(problem.build(again, work))!r}')
