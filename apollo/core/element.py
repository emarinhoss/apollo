"""The reference triangle at P1, P2 and P3, as the frozen C++ solver builds it.

Vertices (-1,-1), (1,-1), (-1,1), area 2. Node sets, basis and quadratures are
those of `src/lib/wxpnodaldgfunctions.h`, `wxNodalDGMatrices.h` and
`wxcubature2d.cc`: the orthonormal Dubiner basis behind a nodal one, a cubature
of order 3(P+1) inside and 2(P+1) Gauss-Legendre points on each edge. NumPy
only, evaluated once.

The edges run (z,-1), (-z,z), (-1,-z) for z from -1 to 1: counter-clockwise, in
the numbering of `mesh.py`. The point g of one side of a shared edge is the
point Ng-1-g of the other.
"""

from math import gamma, sqrt
from typing import NamedTuple

import numpy as np

from apollo.core import element_tables


class Element(NamedTuple):
    order: int
    r: np.ndarray          # [Np] node coordinates
    s: np.ndarray
    cub_r: np.ndarray      # [Nc] cubature points and weights
    cub_s: np.ndarray
    cub_w: np.ndarray
    edge_z: np.ndarray     # [Ng] Gauss-Legendre points and weights on [-1, 1]
    edge_w: np.ndarray
    V: np.ndarray          # [Nc, Np]   nodal values -> values at cubature points
    Dr: np.ndarray         # [Nc, Np]   nodal values -> d/dr at cubature points
    Ds: np.ndarray         # [Nc, Np]
    interp: np.ndarray     # [3 Ng, Np] nodal values -> values at edge points
    inv_mass: np.ndarray   # [Np, Np]   inverse mass matrix of the reference triangle


def reference(order):
    """The element of polynomial order 1, 2 or 3."""
    if order not in element_tables.NODES:
        raise ValueError(f'polynomial order {order!r} is not supported: use 1, 2 or 3')
    r, s = np.array(element_tables.NODES[order], dtype=np.float64).T
    cr, cs, cw = np.array(element_tables.CUBATURE[3 * (order + 1)], dtype=np.float64).T
    z, w = np.polynomial.legendre.leggauss(2 * (order + 1))
    one = np.ones_like(z)
    er = np.concatenate([z, -z, -one])
    es = np.concatenate([-one, z, -z])

    vand = vandermonde(order, r, s)
    inverse = np.linalg.inv(vand)
    dr, ds = grad_vandermonde(order, cr, cs)
    return Element(order=order, r=r, s=s, cub_r=cr, cub_s=cs, cub_w=cw, edge_z=z, edge_w=w,
                   V=vandermonde(order, cr, cs) @ inverse, Dr=dr @ inverse, Ds=ds @ inverse,
                   interp=vandermonde(order, er, es) @ inverse, inv_mass=vand @ vand.T)


def jacobi(x, alpha, beta, n):
    """Jacobi polynomial P_n^(alpha,beta), orthonormal on [-1, 1]."""
    ab = alpha + beta
    g0 = 2.0 ** (ab + 1) / (ab + 1) * gamma(alpha + 1) * gamma(beta + 1) / gamma(ab + 1)
    previous = np.full_like(x, 1.0 / sqrt(g0))
    if n == 0:
        return previous
    g1 = (alpha + 1) * (beta + 1) / (ab + 3) * g0
    p = ((ab + 2) * x / 2 + (alpha - beta) / 2) / sqrt(g1)
    a_old = 2.0 / (2 + ab) * sqrt((alpha + 1) * (beta + 1) / (ab + 3))
    for i in range(1, n):
        h = 2 * i + ab
        a = 2.0 / (h + 2) * sqrt((i + 1) * (i + 1 + ab) * (i + 1 + alpha) * (i + 1 + beta)
                                 / (h + 1) / (h + 3))
        b = -(alpha ** 2 - beta ** 2) / h / (h + 2)
        previous, p = p, (-a_old * previous + (x - b) * p) / a
        a_old = a
    return p


def grad_jacobi(x, alpha, beta, n):
    if n == 0:
        return np.zeros_like(x)
    return sqrt(n * (n + alpha + beta + 1)) * jacobi(x, alpha + 1, beta + 1, n - 1)


def _modes(order):
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]


def _collapsed(r, s):
    """(r, s) -> (a, b), with a = -1 at the top vertex, where it is undefined."""
    top = s == 1.0
    return np.where(top, -1.0, 2.0 * (1.0 + r) / np.where(top, 1.0, 1.0 - s) - 1.0), s


def vandermonde(order, r, s):
    """[points, modes]: the orthonormal basis at the given points."""
    a, b = _collapsed(r, s)
    return np.stack([sqrt(2.0) * jacobi(a, 0, 0, i) * jacobi(b, 2 * i + 1, 0, j) * (1 - b) ** i
                     for i, j in _modes(order)], axis=1)


def grad_vandermonde(order, r, s):
    """The r and s derivatives of the basis, each [points, modes]."""
    a, b = _collapsed(r, s)
    half = 0.5 * (1 - b)
    dr, ds = [], []
    for i, j in _modes(order):
        fa, dfa = jacobi(a, 0, 0, i), grad_jacobi(a, 0, 0, i)
        gb, dgb = jacobi(b, 2 * i + 1, 0, j), grad_jacobi(b, 2 * i + 1, 0, j)
        lower = half ** (i - 1) if i else np.ones_like(b)
        scale = 2.0 ** (i + 0.5)
        dr.append(scale * dfa * gb * lower)
        ds.append(scale * (dfa * gb * 0.5 * (1 + a) * lower
                           + fa * (dgb * half ** i - 0.5 * i * gb * lower)))
    return np.stack(dr, axis=1), np.stack(ds, axis=1)
