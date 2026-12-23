"""Two fluids coupled to Maxwell: the sources and the wall.

The state is a list of equation sets side by side, by convention electrons
(0-4), ions (5-9) and fields (10-17). A source is told where its fluid and the
fields begin, so any number of species in any order is a composition of these
parts. As in src/hyperapps/multifluid/wxlorentzforcesrc.h, wxcurrentsrc.h,
wxchargesrc.h, apconstantresistivity.h, wxtwofluidconductingwallbc.h and
src/hyperapps/maxwell/aprmfantennasrc.h, without their density and pressure
floors (see euler.py).
"""

from math import pi

from apollo.core.backend import root
from apollo.core.parts import part
from apollo.core.physics.euler import mirror_momentum
from apollo.core.physics.phmaxwell import mirror_fields


def _place(q, values, xp):
    """A source over the whole state: `values` {component: value}, else zero."""
    zero = xp.zeros_like(q[..., 0])
    return xp.stack([zero + values.get(c, 0.0) for c in range(q.shape[-1])], axis=-1)


@part(static=('fluid', 'field'))
class LorentzForce:
    """q/m (rho E + m x B) on the momentum, q/m m.E on the energy."""
    charge: float
    mass: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        rho, mx, my, mz = (q[..., self.fluid + i] for i in range(4))
        ex, ey, ez, bx, by, bz = (q[..., self.field + i] for i in range(6))
        r, s = self.charge / self.mass, self.fluid
        return _place(q, {s + 1: r * (rho * ex + my * bz - mz * by),
                          s + 2: r * (rho * ey + mz * bx - mx * bz),
                          s + 3: r * (rho * ez + mx * by - my * bx),
                          s + 4: r * (mx * ex + my * ey + mz * ez)}, xp)


@part(static=('fluid', 'field'))
class Current:
    """-J/eps0 in the equation for E."""
    charge: float
    mass: float
    epsilon0: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        r = -self.charge / (self.mass * self.epsilon0)
        return _place(q, {self.field + i: r * q[..., self.fluid + 1 + i] for i in range(3)}, xp)


@part(static=('fluid', 'field'))
class Charge:
    """chi rho_c/eps0 in the equation for phi, which cleans div E."""
    charge: float
    mass: float
    epsilon0: float
    chi: float
    fluid: int = 0
    field: int = 10

    def source(self, q, x, y, t, xp):
        r = self.charge * self.chi / (self.mass * self.epsilon0)
        return _place(q, {self.field + 6: r * q[..., self.fluid]}, xp)


@part(static=('electrons', 'ions'))
class Resistivity:
    """Friction R = -eta (n_e e)^2 (u_e - u_i) and the exchange of heat Q.

    Both energy sources contain R.u_i: the frictional heat goes to the
    electrons, and total momentum and energy are conserved."""
    charge: float
    electron_mass: float
    ion_mass: float
    gas_gamma: float
    resistivity: float
    electrons: int = 0
    ions: int = 5

    def source(self, q, x, y, t, xp):
        e, i = self.electrons, self.ions
        ue, ui = ([q[..., s + d] / q[..., s] for d in (1, 2, 3)] for s in (e, i))
        ne, ni = q[..., e] / self.electron_mass, q[..., i] / self.ion_mass
        k = self.resistivity * (ne * self.charge) ** 2
        friction = [-k * (a - b) for a, b in zip(ue, ui)]
        work = sum(r * b for r, b in zip(friction, ui))
        heat = 3 / self.ion_mass * k * (self._pressure(q, e, ue) / ne - self._pressure(q, i, ui) / ni)
        values = {e + 4: work - heat, i + 4: heat - work}
        for d, r in enumerate(friction):
            values[e + 1 + d], values[i + 1 + d] = r, -r
        return _place(q, values, xp)

    def _pressure(self, q, s, u):
        return (self.gas_gamma - 1) * (q[..., s + 4] - 0.5 * q[..., s] * sum(a * a for a in u))


@part(static=('field',))
class RMFAntenna:
    """A rotating axial current sheet at `radius`, which makes the uniform
    transverse field `B_rmf` inside itself in vacuum, within a perfect conductor
    at `conductor_radius` (infinite for free space).

        J_z = K (1 - exp(-t/rise_time)) f(r) cos(theta - omega t - phase)

    f is a raised cosine of full extent `width` with unit integral."""
    frequency: float
    B_rmf: float
    phase: float
    rise_time: float
    radius: float
    width: float
    conductor_radius: float
    epsilon0: float
    mu0: float
    field: int = 10

    def amplitude(self):
        """K [A/m]. A shell at s makes mu0 k (1 - s^2/b^2)/2, the second term
        being the wall's image current; the mean of s^2 over f is closed form."""
        mean_s2 = self.radius ** 2 + self.width ** 2 * (1 / 12 - 1 / (2 * pi ** 2))
        return 2 * self.B_rmf / (self.mu0 * (1 - mean_s2 * (1 / self.conductor_radius) ** 2))

    def source(self, q, x, y, t, xp):
        r = root(x * x + y * y, xp)
        z = (r - self.radius) / self.width
        inside = xp.abs(z) <= 0.5
        profile = xp.where(inside, (1 + xp.cos(2 * pi * z)) / self.width, 0.0)
        angle = 2 * pi * self.frequency * t + self.phase
        # cos(theta - angle), without the angle theta
        turned = (x * xp.cos(angle) + y * xp.sin(angle)) / xp.where(inside, r, 1.0)
        rise = -xp.expm1(-t / self.rise_time)
        return _place(q, {self.field + 2: -self.amplitude() / self.epsilon0
                          * rise * profile * turned}, xp)


@part(static=('fluids', 'field'))
class ConductingWall:
    """Impermeable to every fluid and perfectly conducting."""
    fluids: tuple = (0, 5)
    field: int = 10

    def ghost(self, q, nx, ny, x, y, t, xp):
        blocks = [(s, mirror_momentum(q[..., s:s + 5], nx, ny, xp)) for s in self.fluids]
        blocks.append((self.field, mirror_fields(q[..., self.field:self.field + 8], nx, ny, xp)))
        return xp.concatenate([b for _, b in sorted(blocks, key=lambda p: p[0])], axis=-1)
