"""How the replaceable parts of a simulation are declared (Constitution, IX).

A part is a frozen dataclass whose fields are either numbers and arrays, which
JAX traces, differentiates and batches, or static structure (component offsets,
tags, names), which it treats as part of the program. `@part` declares one:

    @part(static=('first',))
    class SomeSource:
        strength: float
        first: int

The contracts. `q` is [..., Neq]; `xp` is numpy or jax.numpy; all are pure.

    equation set   neq, components; flux(q, xp) -> (F, G)
                   max_speed(q, xp) -> [...] or a scalar; each sees only its
                   own components
    source         source(q, x, y, t, xp) -> dq/dt, over the whole state
    boundary       ghost(q, nx, ny, x, y, t, xp) -> state outside, whole state
    discretization rhs(u, t, system) -> du/dt, u being [K, Np, Neq]
                   fastest_wave(u, t, system) -> speed; size, a length: the
                   timestep bound is made of these
    integrator     step(f, u, t, dt) -> u, for du/dt = f(u, t)
"""

import dataclasses

import jax


def part(static=()):
    """Class decorator: a frozen dataclass that is also a JAX pytree."""
    def wrap(cls):
        cls = dataclasses.dataclass(frozen=True)(cls)
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = set(static) - set(names)
        if unknown:
            raise TypeError(f'{cls.__name__} has no field {sorted(unknown)}')
        jax.tree_util.register_dataclass(
            cls, data_fields=[n for n in names if n not in static], meta_fields=list(static))
        return cls
    return wrap


@part()
class System:
    """A physical model: equation sets side by side, sources, and the boundary
    condition of each mesh tag. Two fluids and Maxwell is three equation sets."""
    equations: tuple
    boundaries: dict       # mesh tag -> boundary condition
    sources: tuple = ()

    @property
    def neq(self):
        return sum(e.neq for e in self.equations)

    def slices(self):
        """(equation set, its components) for each set, in order."""
        first = 0
        for e in self.equations:
            yield e, slice(first, first + e.neq)
            first += e.neq
