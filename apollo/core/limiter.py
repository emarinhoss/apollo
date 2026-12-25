"""Positive density and pressure, by scaling each element toward its own mean.

    u, count = limit(disc, system, u)

The construction of Zhang and Shu for discontinuous Galerkin schemes on
triangles (J. Comput. Phys. 229, 8918 (2010); Zhang, Xia and Shu, J. Sci.
Comput. 50, 29 (2012)), with the pressure step in the linear form that the
concavity of the pressure allows (Wang et al., J. Comput. Phys. 231, 653
(2012)). For every fluid, where some point of an element has less than
FRACTION of the density of the element's mean, the density is scaled toward the
mean until it has that; then, where some point has less than FRACTION of the
pressure of the mean state, the whole fluid state is scaled. The points are the
nodes and, above P1, where the extremes need not be at nodes, every point at
which the operator evaluates a flux.

What it keeps: the mean of every element, so mass, momentum and energy; the
order of accuracy, since a smooth positive state is not touched once the
elements resolve it; and every bit of an element it does not act on.

What it does not do. It acts on nothing whose MEAN has no positive density and
pressure: there is no state to scale toward, the wave speed of such an element
is NaN, and the driver refuses the step. That the means stay positive follows,
for the fluxes alone and at P1, from the Lax-Friedrichs flux and the step of
timestep.py (the arithmetic is in notes/T303.md); no such argument covers a
source, and at P2 and P3 it asks for points that are not looked at here. And it
is no floor: no value is replaced by one from outside the element.

It acts inside the right-hand side, on the state of every stage, and once more
at the end of every step (driver.py). A mean does not change by it, so the means
advance exactly as if each stage had been limited where it is made.
"""

import numpy as np

from apollo.core import backend

DEFAULT = 'zhang-shu'
NAMES = (DEFAULT, 'none')

# Of the mean's own density and pressure. Not a floor in the units of a deck: a
# plasma edge spans decades. The sound speed at a limited point is at most
# FRACTION**-0.5 times what the mean pressure would give at that density.
FRACTION = 1e-3


def fluids(system):
    """[(equation set, its components)] of the sets that have a pressure."""
    return [(e, s) for e, s in system.slices() if hasattr(e, 'pressure')]


def acts(system, name):
    """Whether `name` does anything for this system."""
    return name != 'none' and bool(fluids(system))


def limit(disc, system, u):
    """(u with every fluid positive at every point, how many times an element was
    scaled: one for each fluid of each element)."""
    xp = backend.get(disc.xp_name)
    weight = (disc.cub_w * disc.V).sum(axis=0) / disc.cub_w.sum()       # [Np]: the mean's
    factors, count = [], 0
    ones = xp.ones(u.shape[:1] + (1,))
    at = 0
    for e, s in fluids(system):
        q = u[..., s]                                                   # [K, Np, 5]
        mean = xp.einsum('j,kjc->kc', weight, q)[:, None]               # [K, 1, 5]
        rho, p = mean[..., 0], e.pressure(mean)                         # [K, 1]
        sound = (rho > 0) & (p > 0)
        points = q if disc.order == 1 else xp.concatenate(
            [q, xp.matmul(disc.V, q), xp.matmul(disc.interp, q)], axis=1)
        least = points[..., 0].min(axis=1, keepdims=True)
        first = _factor(least, rho, sound, xp)                          # the density alone
        points = xp.concatenate(
            [rho[..., None] + first[..., None] * (points[..., :1] - rho[..., None]),
             points[..., 1:]], axis=-1)
        least = e.pressure(points).min(axis=1, keepdims=True)
        second = _factor(least, p, sound, xp)                           # then the whole state
        factors += [ones] * (s.start - at) + [first * second] + [second] * (s.stop - s.start - 1)
        at = s.stop
        count = count + ((first < 1) | (second < 1)).sum()
    factors += [ones] * (u.shape[-1] - at)
    factor = xp.stack(factors, axis=-1)                                 # [K, 1, Neq]
    mean = xp.einsum('j,kjc->kc', weight, u)[:, None]
    return xp.where(factor < 1, mean + factor * (u - mean), u), count


def _factor(least, mean, sound, xp):
    """1 where `least` is at least FRACTION of `mean`, or where the mean is not
    admissible; else what scales it up to that."""
    low = sound & (least < FRACTION * mean)
    gap = xp.where(low, mean - least, 1.0)
    # a little beyond, so that its own round-off does not make it act again
    return xp.where(low, (1 - 1.01 * FRACTION) * xp.where(low, mean, 0.0) / gap, 1.0)


def inadmissible(disc, system, u):
    """The lowest density or pressure that is not positive and where it is, else the
    first value that is not finite; None for a state that is admissible at every
    point this module looks at. For messages: NumPy, on the state as it is."""
    u, V, I = (np.asarray(a) for a in (u, disc.V, disc.interp))
    kinds = ['node'] * u.shape[1] + ['cubature point'] * len(V) + ['edge point'] * len(I)

    def at_points(v):
        return np.concatenate([v, V @ v, I @ v], axis=1)
    x, y = (at_points(np.asarray(v)[..., None])[..., 0] for v in (disc.x, disc.y))

    def place(k, n):
        return f'element {k}, at the {kinds[n]} ({x[k, n]:.6g}, {y[k, n]:.6g})'
    with np.errstate(all='ignore'):
        q = at_points(u)
        for j, (e, s) in enumerate(fluids(system), 1):
            for name, v in (('density', q[..., s.start]), ('pressure', e.pressure(q[..., s]))):
                if (v <= 0).any():
                    k, n = np.unravel_index(np.nanargmin(v), v.shape)
                    return (f'the {name} of fluid {j} is {v[k, n]:.3g} in {place(k, n)}; '
                            f'{int((v <= 0).any(axis=1).sum())} element(s) are below 0')
    bad = ~np.isfinite(q)
    if bad.any():
        k, n, c = np.argwhere(bad)[0]
        return (f'component {c} is {q[k, n, c]} in {place(k, n)}; '
                f'{int(bad.any(axis=(1, 2)).sum())} element(s) are not finite')
    return None
