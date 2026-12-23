"""Linear advection of one scalar: the smallest equation set.

`max_speed` is the speed |(ux, uy)|. The C++ (wxadvectioneqn.cc) dissipates
with max(|ux|, |uy|), which is below the wave speed for an oblique velocity.
"""

from apollo.core.parts import part


@part()
class Advection:
    ux: float
    uy: float

    neq = 1
    components = ('q',)

    def flux(self, q, xp):
        return self.ux * q, self.uy * q

    def max_speed(self, q, xp):
        return xp.hypot(xp.asarray(self.ux), xp.asarray(self.uy))


@part()
class FixedValue:
    value: float

    def ghost(self, q, nx, ny, x, y, t, xp):
        return xp.full_like(q, self.value)
