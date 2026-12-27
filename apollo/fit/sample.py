"""The state of a run at points of its domain."""

import numpy as np

from apollo.core import element


def at_points(mesh, order, x, y):
    """(elements [n], weights [n, Np]): the state at the n points is
    (weights[:, :, None] * u[elements]).sum(axis=1). A point outside the mesh is refused."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    x0, y0 = mesh.x[:, :1], mesh.y[:, :1]
    ax, bx = (mesh.x[:, i:i + 1] - x0 for i in (1, 2))
    ay, by = (mesh.y[:, i:i + 1] - y0 for i in (1, 2))
    J = ax * by - bx * ay
    a, b = ((x - x0) * by - (y - y0) * bx) / J, ((y - y0) * ax - (x - x0) * ay) / J     # [K, n]
    inside = np.minimum(np.minimum(a, b), 1 - a - b)
    k, n = inside.argmax(axis=0), np.arange(len(x))
    if (inside[k, n] < -1e-9).any():
        far = int(np.argmin(inside[k, n]))
        raise ValueError(f'the point ({x[far]:g}, {y[far]:g}) is in no triangle of the mesh')
    e = element.reference(order)
    basis = element.vandermonde(order, 2 * a[k, n] - 1, 2 * b[k, n] - 1)
    return k, basis @ np.linalg.inv(element.vandermonde(order, e.r, e.s))
