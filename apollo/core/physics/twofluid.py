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


@part(static=('electrons', 'ions', 'field'))
class DrivenEdge:
    """The edge of a long column in a rotating transverse field and an axial one.

    Of the fields it imposes what an edge can: the axial electric field of the
    applied flux function and the normal field that goes with it,

        A = f(t) B_rmf (y cos a - x sin a),  a = 2 pi frequency t + phase
        E_z = -dA/dt,  B_n = grad A x n,

    and the axial field, B_axial. The first two are halves of one potential, so
    that the change of B_n is the curl of E_z and nothing is fed to psi. What the
    plasma answers with is left as it is inside: the tangential transverse field,
    the azimuthal and the normal electric field, and psi; phi is 0. The C++
    solver's twoFluidSimplifiedRMFBC writes the whole applied field into the ghost
    state instead (docs/known-issues.md, section 13).

    f rises from 0 to 1 over `rise_time`, twice differentiable, so that the start
    does not ring the column as a cavity.

    The ions cannot cross it. The electrons can: outside they have the density
    `density` and the pressure `pressure`, and the velocity they have inside. The
    radial electric field that holds them against v x B then ends at the edge. At
    a wall it would have to end inside, in a layer a Debye length thick, since a
    column that has lost no charge has no mean field at its edge. Without
    `electrons` and `ions` (None) it is the edge of an empty column."""
    frequency: float
    B_rmf: float
    phase: float
    rise_time: float
    B_axial: float
    density: float = 0.0            # of the mass of the electrons outside
    pressure: float = 0.0
    gas_gamma: float = 5 / 3
    electrons: int = 0
    ions: int = 5
    field: int = 10

    def applied(self, x, y, t, xp):
        """(E_z, B_x, B_y) of the applied field."""
        s = xp.clip(t / self.rise_time, 0.0, 1.0)
        f = s ** 3 * (10 - 15 * s + 6 * s ** 2)
        df = 30 * (s * (1 - s)) ** 2 / self.rise_time
        w = 2 * pi * self.frequency
        a = w * t + self.phase
        c, d = xp.cos(a), xp.sin(a)
        dbx, dby = self.B_rmf * (df * c - w * f * d), self.B_rmf * (df * d + w * f * c)
        return dby * x - dbx * y, self.B_rmf * f * c, self.B_rmf * f * d

    def _reservoir(self, q, xp):
        v = [q[..., i] / q[..., 0] for i in (1, 2, 3)]
        zero = xp.zeros_like(q[..., 0])
        energy = self.pressure / (self.gas_gamma - 1) + 0.5 * self.density * sum(a * a for a in v)
        return xp.stack([zero + self.density, *(self.density * a for a in v), zero + energy], axis=-1)

    def ghost(self, q, nx, ny, x, y, t, xp):
        ex, ey, ez, bx, by, bz, phi, psi = (q[..., self.field + i] for i in range(8))
        az, ax, ay = self.applied(x, y, t, xp)
        jump = 2 * ((ax - bx) * nx + (ay - by) * ny)
        blocks = [(self.field, xp.stack(
            [ex, ey, 2 * az - ez, bx + jump * nx, by + jump * ny, 2 * self.B_axial - bz, -phi, psi], axis=-1))]
        if self.electrons is not None:
            blocks.append((self.electrons, self._reservoir(q[..., self.electrons:self.electrons + 5], xp)))
        if self.ions is not None:
            blocks.append((self.ions, mirror_momentum(q[..., self.ions:self.ions + 5], nx, ny, xp)))
        return xp.concatenate([b for _, b in sorted(blocks, key=lambda p: p[0])], axis=-1)


@part(static=('fluids', 'field'))
class CoilEdge:
    """The wall of a long column whose rotating field comes from coils far outside.

    Outside a column of radius R the flux function of such a field is A = B r + c/r, so
    that at the wall B_theta is twice the coils' own less the part that crosses the wall.
    A plasma that keeps the field out leaves that part small, and this edge holds

        B_theta = 2 B(t) sin(a - theta),  a = 2 pi frequency t + phase,

    B(t) being the field of the coils with no plasma. It is an approximation, and only
    while the normal field at the wall is small beside 2 B, which a run has to look at. With nothing in the column it would make twice the coils' field.

    It holds the axial field at `axial` too. Both are straight lines between the values at
    `times`, and constant outside them. The normal field, the axial and the normal electric
    field are left as they are inside; so is the azimuthal one, which the axial field
    answers. psi and phi are 0: with the normal field free, psi has to be what is held.

    No fluid crosses it. DrivenEdge holds the electrons at a density instead, and a column
    that the field pushes off the wall charges up through it (notes/T405.md)."""
    frequency: float
    phase: float
    times: object
    vacuum: object
    axial: object
    fluids: tuple = (0, 5)
    field: int = 10

    def azimuthal(self, x, y, t, xp):
        """What it holds B_theta at, at the angle of (x, y)."""
        a = 2 * pi * self.frequency * t + self.phase
        return 2 * xp.interp(t, self.times, self.vacuum) * (xp.sin(a) * x - xp.cos(a) * y) / root(x * x + y * y, xp)

    def ghost(self, q, nx, ny, x, y, t, xp):
        """The mesh's wall is a polygon. What is held on it is B_theta of the circle, so along
        an edge B_theta cos d + B_r sin d, d being the angle from the radius to its normal and
        B_r that inside. Held at the edge's own angle instead, the field jumps at every corner
        and those jumps, times c0, are more than the electric field there is."""
        ex, ey, ez, bx, by, bz, phi, psi = (q[..., self.field + i] for i in range(8))
        r = root(x * x + y * y, xp)
        cos, sin = (x * nx + y * ny) / r, (y * nx - x * ny) / r
        along = self.azimuthal(x, y, t, xp) * cos + (bx * x + by * y) / r * sin
        jump = 2 * (along - (by * nx - bx * ny))
        blocks = [(s, mirror_momentum(q[..., s:s + 5], nx, ny, xp)) for s in self.fluids]
        blocks.append((self.field, xp.stack(
            [ex, ey, ez, bx - jump * ny, by + jump * nx, 2 * xp.interp(t, self.times, self.axial) - bz, -phi, -psi], axis=-1)))
        return xp.concatenate([b for _, b in sorted(blocks, key=lambda p: p[0])], axis=-1)


@part(static=('electrons', 'ions'))
class PairSupply:
    """Electrons and ions at one place and one rate where the ions run thin,

        S = max(density - n_i, 0)/time,

    at rest and at temperatures of their own (in joules). It adds no charge and no
    current. It is not physics that is solved for: it stands for ionization and for the
    plasma that flows around the ends of a real column, neither of which an r-theta model has."""
    density: float          # 1/m^3
    time: float
    electron_mass: float
    ion_mass: float
    electron_temperature: float
    ion_temperature: float
    gas_gamma: float
    electrons: int = 0
    ions: int = 5

    def source(self, q, x, y, t, xp):
        rate = xp.maximum(self.density - q[..., self.ions] / self.ion_mass, 0.0) / self.time
        heat = rate / (self.gas_gamma - 1)
        return _place(q, {self.electrons: rate * self.electron_mass, self.electrons + 4: heat * self.electron_temperature,
                          self.ions: rate * self.ion_mass, self.ions + 4: heat * self.ion_temperature}, xp)
