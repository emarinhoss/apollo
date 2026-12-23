"""Exact solutions that a run can be compared with at any time.

A problem has a `system` for its mesh tags and `state(x, y, t, xp)`. They stand
on closed forms alone, so they judge the core without the C++ solver.
"""

from math import hypot, pi
from typing import Callable, NamedTuple

from apollo.core.parts import System
from apollo.core.physics import euler, phmaxwell


class Problem(NamedTuple):
    system: System
    state: Callable          # (x, y, t, xp) -> [..., Neq]


def vortex(tags, x0=9.0, y0=0.0, u0=1.0, v0=0.0, gas_gamma=1.4, beta=5.0):
    """The isentropic vortex of the shipped deck, imposed on every boundary. On
    that deck's domain, x from 0 to 10, it starts one unit from the outflow edge:
    in the deck's own position, x0 = 5, nothing reaches the boundary before t = 3
    and an error there would not show."""
    v = euler.IsentropicVortex(u0, v0, x0, y0, gas_gamma, beta)
    return Problem(System(equations=(euler.Euler(gas_gamma),), boundaries={t: v for t in tags}),
                   v.state)


def cavity(tags, x0, y0, side, mx=2, my=1, c0=1.0):
    """Standing waves of a perfectly conducting square with its corner at
    (x0, y0): a TM mode (Ez, Bx, By) and a TE mode (Bz, Ex, Ey) of the same
    wavenumbers, so that all six field components take part. phi = psi = 0."""
    kx, ky = mx * pi / side, my * pi / side
    w = c0 * hypot(kx, ky)

    def state(x, y, t, xp):
        sx, cx = xp.sin(kx * (x - x0)), xp.cos(kx * (x - x0))
        sy, cy = xp.sin(ky * (y - y0)), xp.cos(ky * (y - y0))
        c, s = xp.cos(w * t), xp.sin(w * t)
        zero = xp.zeros_like(sx)
        return xp.stack([
            -c0 ** 2 * ky / w * cx * sy * s, c0 ** 2 * kx / w * sx * cy * s, c0 * sx * sy * c,
            -c0 * ky / w * sx * cy * s, c0 * kx / w * cx * sy * s, cx * cy * c,
            zero, zero], axis=-1)
    wall = phmaxwell.ConductingWall()
    return Problem(System(equations=(phmaxwell.PHMaxwell(c0, 1.0, 1.0),),
                          boundaries={t: wall for t in tags}), state)
