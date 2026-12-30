"""The numbers of a configuration that a derivative can be taken with respect to.

    values, make = of(problem, ['Resistivity.resistivity', 'maxwell.c0'])
    grad.Run(problem.disc, make, record).forward(values)

A name is a block of the configuration and one of its keys. What a name moves is
that number alone: the electrons' `gas_gamma` in their equation is not the one in
the resistivity. Refused, by name and with the reason: a constant of the initial
condition, which reaches the state only through the deck's expressions, and NumPy
evaluates those (`initial.p0`); what sets the steps, which a derivative holds
(`cfl`); and a key the core does not read as a number.

Values are in SI, those that `of` gives and those that `make` takes, and so what a
derivative is taken with respect to. For a problem with references `make` divides each
by its unit. The state, and with it u0, is in the problem's units (`Problem.units`).
"""

import dataclasses

import jax.numpy as jnp
import numpy as np

from apollo.config import units as units_

# where a part calls a key of its block otherwise
_CALLED = {'constantResistivity': {'me': 'electron_mass', 'mi': 'ion_mass'}}
_STEPS = ('cfl', 'safety', 'dt', 'integrator', 'order', 'start', 'end', 'frames')


class NotAParameter(ValueError):
    """There is no derivative with respect to this name; the message says why."""


def _parts(problem):
    """{block name: (the block as the parts were made from it, a function that puts another
    part in its place, the part)}"""
    c, s = problem.configuration, problem.system
    if problem.units is not None and c.units != 'normalized':
        c = units_.normalized(c)
    found = {}

    def in_list(field, k):
        def put(system, part):
            old = getattr(system, field)
            return dataclasses.replace(system, **{field: old[:k] + (part,) + old[k + 1:]})
        return put

    def at_edges(tags):
        return lambda system, part: dataclasses.replace(
            system, boundaries={**system.boundaries, **dict.fromkeys(tags, part)})
    for field, blocks in (('equations', c.equations), ('sources', c.sources)):
        for k, (block, part) in enumerate(zip(blocks, getattr(s, field))):
            found[block.name] = block, in_list(field, k), part
    for k, block in enumerate(c.boundaries):
        tags = [t for t in s.boundaries if len(c.boundaries) == 1 or t == k + 1]
        if tags:
            found[block.name] = block, at_edges(tags), s.boundaries[tags[0]]
    return found


def _numbers(block, part):
    """{key: (field of the part, its value)} of the block's numbers that the part has as they are."""
    fields = {f.name for f in dataclasses.fields(part)}
    out = {}
    for key, v in block:
        field = _CALLED.get(block.kind, {}).get(key, key)
        if isinstance(v, float) and field in fields and getattr(part, field) == v:
            out[key] = field, v
    return out


def _unit(problem, block, key):
    """What one of this number of the problem's is in SI."""
    return 1.0 if problem.units is None else units_.table(problem.units)[block.kind][key] or 1.0


def names(problem):
    """(those `of` accepts, those of the initial condition)."""
    return ([f'{n}.{k}' for n, (block, _, part) in _parts(problem).items() for k in _numbers(block, part)],
            [f'initial.{k}' for k in problem.configuration.initial.constants])


def of(problem, wanted):
    """(the present values as a vector, make(values) -> (system, u0))."""
    given = {b.name: b for part in ('equations', 'boundaries', 'sources')
             for b in getattr(units_.in_si(problem.configuration), part)}
    parts, chosen = _parts(problem), []
    for name in wanted:
        block, _, key = name.rpartition('.')
        if block == 'initial' and key in problem.configuration.initial.constants:
            raise NotAParameter(f"'{name}' reaches the state only through the deck's expressions, which "
                                'NumPy evaluates: there is no derivative with respect to it')
        if name in _STEPS:
            raise NotAParameter(f"'{name}' sets the steps or the grid, and a derivative is of the run with its "
                                'steps held')
        if block not in parts or key not in _numbers(parts[block][0], parts[block][2]):
            raise NotAParameter(f"'{name}' is not a number the core reads from this configuration. There are: "
                                + ', '.join(names(problem)[0]))
        b = parts[block][0]
        if b.kind == 'phMaxwellEqn' and key in ('chi', 'gamma') and getattr(b, key) == max(
                1.0, (b.gamma if key == 'chi' else b.chi) or 0.0):
            raise NotAParameter(f"'{name}' = {getattr(b, key):g} is where max(chi, gamma, 1), the speed of the "
                                'cleaning waves, has a corner: there is no derivative there')
        field, _ = _numbers(b, parts[block][2])[key]
        chosen.append((block, field, getattr(given[block], key), _unit(problem, b, key)))
    if len(set(chosen)) < len(chosen) or not chosen:
        raise NotAParameter('name at least one parameter, and each once')

    def make(values):
        system, new = problem.system, {n: p for n, (_, _, p) in parts.items()}
        for v, (block, field, _, unit) in zip(values, chosen):
            new[block] = dataclasses.replace(new[block], **{field: v if unit == 1.0 else v / unit})
            system = parts[block][1](system, new[block])
        return system, jnp.asarray(problem.u0)
    return jnp.asarray(np.array([v for _, _, v, _ in chosen], dtype=np.float64)), make
