"""Compressible Euler, five components: rho, rho u, rho v, rho w, E.

As in src/hyperapps/euler/wxeulereqn.cc, wxisentropicvortexbc.cc and
wxeulerwallbc.cc, except that nothing is clamped: the C++ replaces a density or
pressure below `minDensity`/`minPressure` silently, here a state that is not
admissible gives NaN and the driver reports it.
"""

from math import pi

from apollo.core.backend import root
from apollo.core.parts import part


@part()
class Euler:
    gas_gamma: float

    neq = 5
    components = ('rho', 'rho_u', 'rho_v', 'rho_w', 'E')

    def pressure(self, q):
        return (self.gas_gamma - 1) * (q[..., 4] - 0.5 * (q[..., 1] ** 2 + q[..., 2] ** 2
                                                          + q[..., 3] ** 2) / q[..., 0])

    def flux(self, q, xp):
        p = self.pressure(q)
        h = q[..., 4] + p
        out = []
        for d in (1, 2):
            v = q[..., d] / q[..., 0]
            f = [q[..., d], q[..., 1] * v, q[..., 2] * v, q[..., 3] * v, h * v]
            f[d] = f[d] + p
            out.append(xp.stack(f, axis=-1))
        return tuple(out)

    def max_speed(self, q, xp):
        rho = q[..., 0]
        speed = root(q[..., 1] ** 2 + q[..., 2] ** 2 + q[..., 3] ** 2, xp) / rho
        speed = speed + xp.sqrt(self.gas_gamma * self.pressure(q) / rho)
        # with density and pressure both negative the square root is real
        return xp.where(rho > 0, speed, xp.nan)


def mirror_momentum(q, nx, ny, xp):
    """The fluid state behind an impermeable wall: normal momentum reversed."""
    mn = q[..., 1] * nx + q[..., 2] * ny
    return xp.stack([q[..., 0], q[..., 1] - 2 * mn * nx, q[..., 2] - 2 * mn * ny,
                     q[..., 3], q[..., 4]], axis=-1)


@part()
class SlipWall:
    def ghost(self, q, nx, ny, x, y, t, xp):
        return mirror_momentum(q, nx, ny, xp)


@part()
class IsentropicVortex:
    """The exact travelling vortex, imposed outside the domain."""
    u0: float
    v0: float
    x0: float
    y0: float
    gas_gamma: float
    beta: float

    def state(self, x, y, t, xp):
        g = self.gas_gamma
        dx, dy = x - self.u0 * t - self.x0, y - self.v0 * t - self.y0
        swirl = self.beta * xp.exp(1 - dx * dx - dy * dy) / (2 * pi)
        u, v = self.u0 - swirl * dy, self.v0 + swirl * dx
        rho = (1 - (g - 1) * swirl * swirl / (4 * g)) ** (1 / (g - 1))
        e = rho ** g / (g - 1) + 0.5 * rho * (u * u + v * v)
        return xp.stack([rho, rho * u, rho * v, xp.zeros_like(rho), e], axis=-1)

    def ghost(self, q, nx, ny, x, y, t, xp):
        return self.state(x, y, t, xp)
