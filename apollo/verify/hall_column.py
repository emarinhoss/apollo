"""The model of LA-8516-MS itself, solved by other means than the core (T404).

    python3 -m apollo.verify.hall_column --gauss 30 --end 15e-6 [--resistivity 5.2e-5] [--rings 48] [--out FILE]

A column of uniform density whose ions do not move and whose electrons have neither
inertia nor pressure that matters: E = eta J + J x B/(n e), with no displacement
current. In the plane two functions are left, the flux function A of the transverse
field and the axial field b beyond the applied one,

    dA/dt = (eta/mu0) lap A - {b, A}/(mu0 n e)
    db/dt = (eta/mu0) lap b + {lap A, A}/(mu0 n e),     {f, g} = f_x g_y - f_y g_x.

At the edge b is 0 and A is that of the applied field, B R sin(theta - omega t), which
is what the report's own field lines show (evidence/column/edge_condition.py).

Fourier series in the angle and differences of second order in the radius, on rings
half a spacing off the axis; RK4 in time. Near the axis only as many harmonics are
kept as a ring has room for. It shares no line with the core.
"""

import argparse
import json

import numpy as np

from apollo.core import backend
from apollo.verify.column import DENSITY, E, GAUSS, MU0, OMEGA, RADIUS, RESISTIVITY


def solve(gauss, end, resistivity=RESISTIVITY, *, samples=60, rings=48, harmonics=16, rise_time=0.0, safety=0.5):
    """(times, the well's depth on the axis in gauss at them)."""
    import jax
    jnp = backend.get('jax')
    dr = RADIUS / rings
    r = (np.arange(rings) + 0.5) * dr
    m = np.arange(harmonics + 1)
    points = 3 * harmonics + (3 * harmonics) % 2                     # room for products of two
    keep = jnp.asarray(m[None, :] <= np.maximum(1, np.minimum(harmonics, 2.0 * r[:, None] / dr)))
    inner, outer = (r - dr / 2) / r / dr ** 2, (r + dr / 2) / r / dr ** 2
    parity = (-1.0) ** m
    hall, diffusivity = 1 / (MU0 * DENSITY * E), resistivity / MU0

    def ghosts(f, edge):
        """f with a ring below the axis, which is itself seen from the other side, and one
        beyond the edge, such that the mean of the two there is `edge`."""
        return jnp.concatenate([(parity * f[0])[None], f, (2 * edge - f[-1])[None]])

    def laplacian(f, edge):
        g = ghosts(f, edge)
        return (outer[:, None] * (g[2:] - f) - inner[:, None] * (f - g[:-2])) - (m / r[:, None]) ** 2 * f

    def slopes(f, edge):
        """(df/dr, (1/r) df/dtheta) at the points of each ring."""
        g = ghosts(f, edge)
        return (jnp.fft.irfft((g[2:] - g[:-2]) / (2 * dr), points, axis=1) * points,
                jnp.fft.irfft(1j * m * f / r[:, None], points, axis=1) * points)

    def bracket(a, b):
        return jnp.fft.rfft(a[0] * b[1] - a[1] * b[0], axis=1)[:, :harmonics + 1] / points * keep
    omega = OMEGA
    unit = jnp.zeros(harmonics + 1, complex).at[1].set(1.0)

    def edge_of(t):
        rise = 1.0
        if rise_time:
            s = jnp.clip(t / rise_time, 0, 1)
            rise = s ** 3 * (10 - 15 * s + 6 * s ** 2)
        # B R sin(theta - omega t) = Re[c exp(i theta)], and a series has c/2 for it
        return rise * gauss * GAUSS * RADIUS * -0.5j * jnp.exp(-1j * omega * t) * unit

    def rate(state, t):
        A, b = state
        edge = edge_of(t)
        lap = laplacian(A, edge)
        # beyond the edge the current goes on as it does inside it
        dA = slopes(A, edge)
        dA_dt = diffusivity * lap - hall * bracket(slopes(b, 0 * edge), dA)
        db_dt = diffusivity * laplacian(b, 0 * edge) + hall * bracket(slopes(lap, 1.5 * lap[-1] - 0.5 * lap[-2]), dA)
        return dA_dt * keep, db_dt * keep

    # whistlers at the shortest wave that is kept, in the strongest field there will be, and diffusion
    k2 = 2 * (np.pi / dr) ** 2 / 2
    strongest = 10 * gauss * GAUSS if gauss < 100 else 3 * gauss * GAUSS
    dt = safety * 2.5 / (k2 * max(hall * strongest, diffusivity))
    each = int(np.ceil(end / samples / dt))
    dt = end / samples / each

    def step(state, t):
        def add(x, k, h):
            return tuple(a + h * c for a, c in zip(x, k))
        k1 = rate(state, t)
        k2_ = rate(add(state, k1, dt / 2), t + dt / 2)
        k3 = rate(add(state, k2_, dt / 2), t + dt / 2)
        k4 = rate(add(state, k3, dt), t + dt)
        return tuple(a + dt / 6 * (p + 2 * q + 2 * s + u) for a, p, q, s, u in zip(state, k1, k2_, k3, k4))

    @jax.jit
    def frame(state, n):
        return jax.lax.fori_loop(0, each, lambda i, s: step(s, (n * each + i) * dt), state)
    state = (jnp.zeros((rings, harmonics + 1), complex),) * 2
    depth = [0.0]
    for n in range(samples):
        state = frame(state, n)
        # the mean harmonic is even in r: from its first two rings to the axis
        b = np.asarray(state[1][:2, 0].real)
        depth.append(float(-(9 * b[0] - b[1]) / 8 / GAUSS))
        if not np.isfinite(depth[-1]):
            raise FloatingPointError(f'not finite at {(n + 1) * end / samples:g} s with steps of {dt:g}')
    return np.linspace(0, end, samples + 1), np.array(depth)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--gauss', type=float, default=30.0)
    ap.add_argument('--end', type=float, default=15e-6)
    ap.add_argument('--resistivity', type=float, default=RESISTIVITY)
    ap.add_argument('--samples', type=int, default=60)
    ap.add_argument('--rings', type=int, default=48)
    ap.add_argument('--harmonics', type=int, default=16)
    ap.add_argument('--rise-time', type=float, default=0.0)
    ap.add_argument('--safety', type=float, default=0.5)
    ap.add_argument('--out')
    a = ap.parse_args()
    t, depth = solve(a.gauss, a.end, a.resistivity, samples=a.samples, rings=a.rings, harmonics=a.harmonics,
                     rise_time=a.rise_time, safety=a.safety)
    print(' '.join(f'{x * 1e6:.2f}:{d:.1f}' for x, d in zip(t, depth)))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(dict(vars(a), t_us=(t * 1e6).tolist(), well_G=depth.tolist()), fh, indent=1)


if __name__ == '__main__':
    main()
