"""Perfectly hyperbolic Maxwell: Ex Ey Ez Bx By Bz phi psi.

phi and psi carry divergence errors of E and B away at chi*c0 and gamma*c0.
As in src/hyperapps/maxwell/wxphmaxwelleqn.cc and wxphmaxwellconductingwallbc.cc.
"""

from apollo.core.parts import part


@part()
class PHMaxwell:
    c0: float
    chi: float
    gamma: float

    neq = 8
    components = ('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz', 'phi', 'psi')

    def flux(self, q, xp):
        ex, ey, ez, bx, by, bz, phi, psi = (q[..., i] for i in range(8))
        c2 = self.c0 * self.c0
        zero = xp.zeros_like(ex)
        f = [self.chi * c2 * phi, c2 * bz, -c2 * by,
             self.gamma * psi, -ez, ey, self.chi * ex, self.gamma * c2 * bx]
        g = [-c2 * bz, self.chi * c2 * phi, c2 * bx,
             ez, self.gamma * psi, -ex, self.chi * ey, self.gamma * c2 * by]
        return (xp.stack([zero + a for a in f], axis=-1),
                xp.stack([zero + a for a in g], axis=-1))

    def max_speed(self, q, xp):
        return self.c0 * xp.maximum(xp.maximum(self.chi, self.gamma), 1.0)


def mirror_fields(q, nx, ny, xp):
    """The field state behind a perfect conductor: tangential E, normal B and
    phi change sign; normal E, tangential B and psi do not."""
    ex, ey, ez, bx, by, bz, phi, psi = (q[..., i] for i in range(8))
    en, et = ex * nx + ey * ny, ex * ny - ey * nx
    bn, bt = bx * nx + by * ny, bx * ny - by * nx
    return xp.stack([en * nx - et * ny, en * ny + et * nx, -ez,
                     -bn * nx + bt * ny, -bn * ny - bt * nx, bz, -phi, psi], axis=-1)


@part()
class ConductingWall:
    def ghost(self, q, nx, ny, x, y, t, xp):
        return mirror_fields(q, nx, ny, xp)
