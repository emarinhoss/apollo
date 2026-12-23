"""Explicit time steps, u(t) -> u(t + dt), for du/dt = f(u, t).

Every step is strong-stability-preserving and written in low-storage form. The
stage times are those of the abscissae, so time-dependent sources and boundary
states keep the order.

    ssprk104   10 stages, order 4, stable to 4.92 on the imaginary axis; default
    ssprk33     3 stages, order 3, stable to 1.73
    rks2        5 stages, order 2, what the C++ solver runs. It amplifies EVERY
                undamped oscillation (docs/known-issues.md, section 20) and is
                kept only to compare whole runs with that solver.
"""

DEFAULT = 'ssprk104'


def ssprk104(f, u, t, dt):
    a = u
    for i in range(5):
        a = a + dt / 6 * f(a, t + i * dt / 6)
    b = u / 25 + 9 / 25 * a
    a = 15 * b - 5 * a
    for i in range(2, 6):
        a = a + dt / 6 * f(a, t + i * dt / 6)
    return b + 0.6 * a + dt / 10 * f(a, t + dt)


def ssprk33(f, u, t, dt):
    a = u + dt * f(u, t)
    a = 0.75 * u + 0.25 * (a + dt * f(a, t + dt))
    return u / 3 + 2 / 3 * (a + dt * f(a, t + dt / 2))


def rks2(f, u, t, dt):
    a = u
    for i in range(4):
        a = a + dt / 4 * f(a, t + i * dt / 4)
    return 0.8 * a + dt / 5 * f(a, t + dt) + u / 5


STEPS = {'ssprk104': ssprk104, 'ssprk33': ssprk33, 'rks2': rks2}


def get(name):
    if name not in STEPS:
        raise ValueError(f'unknown integrator {name!r}: use one of {sorted(STEPS)}')
    return STEPS[name]
