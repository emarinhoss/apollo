"""Gate G5 review: a row's configuration is the run's own. Is it, when two blocks have one name?

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/one_name.py OUT.json

A member runs as `parameters.of`'s make(values) builds it, and its row has the
hash of the configuration `parameters.written` gives for the same values, so that
the run can be made again from the row. The two are separate pieces of code that
find a block by its name, and the schema takes a configuration in which two
blocks have one name. Here T404's column is given its friction twice, under the
one name `friction`, and the resistivity is set to another value by both routes:
what each block's resistivity is in the system that runs, and in the
configuration that is written. Nothing is run.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import parameters, problem, schema                         # noqa: E402
from apollo.verify import column                                              # noqa: E402

NAME, SET = 'friction.resistivity', 1e-4


def main():
    out = sys.argv[1]
    c = column.configuration(30, 5e-5, end=1e-8, frames=2, order=2, cfl=1.5, rise_time=1e-8)
    found = c.canonical()
    k = next(i for i, s in enumerate(found['sources']) if s['name'] == 'friction')
    found['sources'].append(dict(found['sources'][k]))
    said = {}
    try:
        twice = schema.Configuration.model_validate(found)
        said['the_schema'] = 'takes two sources of the name friction'
    except Exception as e:                                       # a refusal here is the good answer
        said['the_schema'] = f'refuses: {e}'
        twice = None
    if twice is not None:
        with tempfile.TemporaryDirectory() as work:
            column.write(work, twice, 6e-3)
            p = problem.build(twice, work)
            try:
                _, make = parameters.of(p, [NAME])
                system, _ = make([SET])
                at = [i for i, s in enumerate(twice.sources) if s.name == 'friction']
                said['in_the_system_that_runs'] = [float(system.sources[i].resistivity) for i in at]
            except parameters.NotAParameter as e:
                said['in_the_system_that_runs'] = f'refused: {e}'
            try:
                w = parameters.written(twice, [NAME], [SET])
                said['in_the_configuration_that_is_written'] = [s.resistivity for s in w.sources if s.name == 'friction']
            except parameters.NotAParameter as e:
                said['in_the_configuration_that_is_written'] = f'refused: {e}'
        said['the_two_are_the_same'] = said['in_the_system_that_runs'] == said['in_the_configuration_that_is_written']
    print(json.dumps(said, indent=1))
    with open(out, 'w') as fh:
        json.dump(dict(what='one name for two blocks: the run and the written configuration', name=NAME, set_to=SET,
                       was=5e-5, **said), fh, indent=1)


if __name__ == '__main__':
    main()
