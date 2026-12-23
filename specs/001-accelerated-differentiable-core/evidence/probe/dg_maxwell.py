"""P1 nodal DG for the perfectly-hyperbolic Maxwell system, written once for
NumPy and JAX.

This is the same spatial scheme the C++ solver applies to the Maxwell pulse
deck - weak form, Lax-Friedrichs flux, mirror ghost state at a conducting
wall - so its output can be compared with the solver's to round-off. The
correspondence was read out of src/hyperapps/maxwell/wxphmaxwelleqn.cc
(flux(), DGnumericalFlux()) and wxphmaxwellconductingwallbc.cc, and it is
CHECKED by parity.py, not assumed.

The C++ integrates with a 12-point cubature and 4 Gauss points per edge. For
this system the flux is linear in the state and the elements are straight-sided
P1, so both of those integrals are exact and so are the closed forms used
here; the two agree in exact arithmetic and differ only in rounding.

Components: Ex Ey Ez Bx By Bz phi psi.

Every function takes `xp`, the array namespace (numpy or jax.numpy), and the
mesh arrays from mesh.p1_dg() converted to that namespace.
"""

NEQ = 8


def normal_flux(q, nx, ny, p, xp):
    """n . F(q) for the PHM system. Linear in (nx, ny), so it also gives
    grad(phi) . F when handed a basis gradient instead of a unit normal."""
    ex, ey, ez, bx, by, bz, phi, psi = (q[..., i] for i in range(NEQ))
    c2 = p['c0'] * p['c0']
    chi, gam = p['chi'], p['gamma']
    return xp.stack([
        chi * c2 * phi * nx - c2 * bz * ny,
        c2 * bz * nx + chi * c2 * phi * ny,
        -c2 * by * nx + c2 * bx * ny,
        gam * psi * nx + ez * ny,
        -ez * nx + gam * psi * ny,
        ey * nx - ex * ny,
        chi * (ex * nx + ey * ny),
        gam * c2 * (bx * nx + by * ny)], axis=-1)


def wall_ghost(q, nx, ny, xp):
    """Ghost state at a perfectly conducting wall: tangential E, normal B and
    phi change sign; normal E, tangential B and psi do not."""
    ex, ey, ez, bx, by, bz, phi, psi = (q[..., i] for i in range(NEQ))
    en = ex * nx + ey * ny
    et = ex * ny - ey * nx
    bn = -bx * nx - by * ny
    bt = -bx * ny + by * nx
    return xp.stack([en * nx - et * ny, en * ny + et * nx, -ez,
                     bn * nx - bt * ny, bn * ny + bt * nx, bz, -phi, psi], axis=-1)


def max_speed(p, xp):
    c0 = p['c0']
    return xp.maximum(xp.maximum(p['chi'] * c0, p['gamma'] * c0), c0)


def rhs(u, m, p, xp):
    """du/dt for u of shape [K, 3, 8]."""
    k = u.shape[0]
    area = m['area'][:, None, None]

    # volume term: integral of grad(phi_i) . F over the element. F is linear
    # and u is linear, so the integral is area * grad(phi_i) . F(mean of u).
    ubar = xp.mean(u, axis=1, keepdims=True)
    vol = area * normal_flux(ubar, m['gx'], m['gy'], p, xp)

    # traces at the two ends of each edge: interior side, and exterior side
    # gathered from the neighbour (or mirrored at a wall)
    uf = u.reshape(k * 3, NEQ)
    um_a = u                                   # node e is the first end of edge e
    um_b = xp.roll(u, -1, axis=1)              # node e+1 is the second
    nx, ny = m['nx'], m['ny']
    bnd = m['bnd'][..., None]
    up_a = xp.where(bnd, wall_ghost(um_a, nx, ny, xp), uf[m['nbr_a']])
    up_b = xp.where(bnd, wall_ghost(um_b, nx, ny, xp), uf[m['nbr_b']])

    lam = max_speed(p, xp)
    fa = 0.5 * (normal_flux(um_a, nx, ny, p, xp) + normal_flux(up_a, nx, ny, p, xp)
                + lam * (um_a - up_a))
    fb = 0.5 * (normal_flux(um_b, nx, ny, p, xp) + normal_flux(up_b, nx, ny, p, xp)
                + lam * (um_b - up_b))

    # edge integrals of phi_i * f*: the flux is linear along the edge, so the
    # 1D mass matrix L/6 * [[2, 1], [1, 2]] is exact. Node i is the first end
    # of edge i and the second end of edge i-1.
    length = m['L'][..., None]
    first = length * (fa / 3.0 + fb / 6.0)
    second = length * (fa / 6.0 + fb / 3.0)
    surf = first + xp.roll(second, 1, axis=1)

    # inverse mass matrix of a P1 triangle: (3 / area) * (4 I - ones)
    r = vol - surf
    return (3.0 / area) * (4.0 * r - xp.sum(r, axis=1, keepdims=True))


def initial_pulse(m, xc, yc, width, xp):
    """The pulse deck's initial condition: Bz = exp(-r^2 / width^2)."""
    r2 = (m['x'] - xc) ** 2 + (m['y'] - yc) ** 2
    bz = xp.exp(-r2 / (width * width))
    z = xp.zeros_like(bz)
    return xp.stack([z, z, z, z, z, bz, z, z], axis=-1)


# --- time integrators -------------------------------------------------------
# Written as plain functions of f so the same code is the NumPy reference and
# the body of a jitted lax.scan.

def step_rks2(f, u, dt, stages=5):
    """Low-storage SSP RK, second order, `stages` stages. With five stages this
    is what the C++ solver gets from PETSc's TSSSP default ("rks2")."""
    w = u
    for _ in range(stages - 1):
        w = w + (dt / (stages - 1.0)) * f(w)
    return ((stages - 1.0) / stages) * w + (dt / stages) * f(w) + (1.0 / stages) * u


def step_ssprk104(f, u, dt):
    """Ketcheson's low-storage SSPRK(10,4): ten stages, fourth order."""
    q1 = u
    q2 = u
    for _ in range(5):
        q1 = q1 + (dt / 6.0) * f(q1)
    q2 = q2 / 25.0 + (9.0 / 25.0) * q1
    q1 = 15.0 * q2 - 5.0 * q1
    for _ in range(4):
        q1 = q1 + (dt / 6.0) * f(q1)
    return q2 + 0.6 * q1 + (dt / 10.0) * f(q1)


def step_ssprk33(f, u, dt):
    """Shu-Osher SSPRK(3,3): three stages, third order."""
    u1 = u + dt * f(u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
    return u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2))


# The two the benchmark times. step_ssprk33 is here for stability.py.
STEPPERS = {'rks2': (step_rks2, 5), 'ssprk104': (step_ssprk104, 10)}
