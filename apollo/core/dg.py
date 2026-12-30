"""The nodal DG right-hand side, quadrature for quadrature the C++ solver's.

`Cubature` is the discretization of `src/subsolvers/wxnodaldg2dmethod.cc`
(`step`): weak form, fluxes and sources at the cubature points, a local
Lax-Friedrichs flux at the edge Gauss points in which **each equation set
dissipates with its own fastest wave**, and the inverse mass matrix.

On JAX the operator of a system of several equation sets works on arrays held
with the component first (component_first.py), which a GPU needs. It is the same
lines on another kind of array; on NumPy they are the reference for it.

Every exchange between elements is a gather. The forward operator contains no
scatter, so its result does not depend on the order in which a device adds.
"""

import numpy as np

from apollo.core import backend, element
from apollo.core.mesh import INTERIOR, UNTAGGED
from apollo.core.parts import part


@part(static=('xp_name', 'tags', 'order'))
class Cubature:
    # the element
    V: np.ndarray            # [Nc, Np]
    Dr: np.ndarray           # [Nc, Np]
    Ds: np.ndarray           # [Nc, Np]
    interp: np.ndarray       # [3 Ng, Np]
    inv_mass: np.ndarray     # [Np, Np]
    cub_w: np.ndarray        # [Nc, 1]
    # geometry; J is constant in a straight-sided triangle
    x: np.ndarray            # [K, Np] nodes
    y: np.ndarray
    cub_x: np.ndarray        # [K, Nc]
    cub_y: np.ndarray
    J: np.ndarray            # [K, 1, 1]
    metric: tuple            # J * (rx, ry, sx, sy), each [K, 1, 1]
    edge_nx: np.ndarray      # [K, 3 Ng, 1]
    edge_ny: np.ndarray
    edge_w: np.ndarray       # [K, 3 Ng, 1] Gauss weight times half edge length
    # traces: `outside` indexes the flat interior traces followed by the ghosts
    outside: np.ndarray      # [K, 3 Ng]
    boundary: tuple          # per tag: (trace index, nx, ny, x, y), each [n]
    size: float              # smallest inscribed radius times the node spacing
    # static
    tags: tuple              # the tags of `boundary`, in its order
    order: int
    xp_name: str

    def rhs(self, u, t, system):
        """du/dt at nodal state u [K, Np, Neq] and time t."""
        xp = backend.get(self.xp_name)
        backend.require_float64(u, 'state')
        if u.shape != self.x.shape + (system.neq,):
            raise ValueError(f'state has shape {u.shape}, expected {self.x.shape + (system.neq,)}')
        if xp is np or len(system.equations) == 1:
            return self._rhs(u, t, system, xp, xp)
        from apollo.core import component_first as held
        return held.give(self._rhs(held.take(u), t, system, held.Namespace(),
                                   held.Namespace(apart=True)))

    def _rhs(self, u, t, system, xp, for_sources):
        """The operator, on arrays of the kind that `xp` is the namespace of."""
        # volume: fluxes against basis gradients, sources against the basis
        q = xp.matmul(self.V, u)
        f, g = self._flux(q, system, xp)
        jrx, jry, jsx, jsy = self.metric
        r = (xp.matmul(self.Dr.T, self.cub_w * (jrx * f + jry * g))
             + xp.matmul(self.Ds.T, self.cub_w * (jsx * f + jsy * g)))
        if system.sources:
            total = sum(s.source(q, self.cub_x, self.cub_y, t, for_sources)
                        for s in system.sources)
            r = r + xp.matmul(self.V.T, self.cub_w * self.J * total)

        # surface
        inner = xp.matmul(self.interp, u)
        outer = self._outer_traces(inner, t, system, xp)
        flux = self._numerical_flux(inner, outer, system, xp)
        r = r - xp.matmul(self.interp.T, self.edge_w * flux)
        return xp.matmul(self.inv_mass, r) / self.J

    def fastest_wave(self, u, t, system):
        """The largest wave speed of any equation set at any point where a flux
        is evaluated, states outside the boundary included."""
        xp = backend.get(self.xp_name)
        inner = xp.matmul(self.interp, u)
        points = [xp.matmul(self.V, u), inner, self._outer_traces(inner, t, system, xp)]
        return xp.max(xp.stack([xp.max(e.max_speed(q[..., s], xp))
                                for q in points for e, s in system.slices()]))

    def _outer_traces(self, inner, t, system, xp):
        flat = inner.reshape(-1, inner.shape[-1])
        ghosts = [system.boundaries[tag].ghost(flat[at], nx, ny, x, y, t, xp)
                  for tag, (at, nx, ny, x, y) in zip(self.tags, self.boundary)]
        return xp.concatenate([flat] + ghosts, axis=0)[self.outside]

    @staticmethod
    def _flux(q, system, xp):
        pairs = [e.flux(q[..., s], xp) for e, s in system.slices()]
        return (xp.concatenate([p[0] for p in pairs], axis=-1),
                xp.concatenate([p[1] for p in pairs], axis=-1))

    def _numerical_flux(self, a, b, system, xp):
        parts = []
        for e, s in system.slices():
            qa, qb = a[..., s], b[..., s]
            fa, ga = e.flux(qa, xp)
            fb, gb = e.flux(qb, xp)
            speed = xp.maximum(e.max_speed(qa, xp), e.max_speed(qb, xp))
            parts.append(0.5 * (self.edge_nx * (fa + fb) + self.edge_ny * (ga + gb)
                                + speed[..., None] * (qa - qb)))
        return xp.concatenate(parts, axis=-1)


def nodes(mesh, order):
    """(x, y) of the nodes, [K, Np]."""
    e = element.reference(order)
    corner = np.stack([-(e.r + e.s), 1 + e.r, 1 + e.s]) / 2         # [3, Np]
    return mesh.x @ corner, mesh.y @ corner


def cubature(mesh, order, boundary_tags, xp_name='jax'):
    """Set the discretization up on a mesh. `boundary_tags` are the tags the
    system has a condition for; a boundary edge without one is refused."""
    xp = backend.get(xp_name)
    e = element.reference(order)
    k, ng = len(mesh.area), len(e.edge_w)

    present = set(np.unique(mesh.tag).tolist()) - {INTERIOR}
    missing = present - set(boundary_tags)
    if missing:
        names = ', '.join('edges without a tag' if t == UNTAGGED else f'tag {t}'
                          for t in sorted(missing))
        raise ValueError(f'no boundary condition for {names}; conditions were given for '
                         f'tags {sorted(boundary_tags)}')

    x, y = nodes(mesh, order)
    J = mesh.area / 2
    xr, xs = (mesh.x[:, 1] - mesh.x[:, 0]) / 2, (mesh.x[:, 2] - mesh.x[:, 0]) / 2
    yr, ys = (mesh.y[:, 1] - mesh.y[:, 0]) / 2, (mesh.y[:, 2] - mesh.y[:, 0]) / 2

    # The neighbour runs along the shared edge the other way.
    g = np.arange(ng)
    across = (3 * mesh.nbr + mesh.nbr_edge)[..., None] * ng + (ng - 1 - g)
    nx, ny = np.repeat(mesh.nx, ng, axis=1), np.repeat(mesh.ny, ng, axis=1)
    ex, ey = x @ e.interp.T, y @ e.interp.T
    outside = across.reshape(k, 3 * ng)
    tags, boundary, ghosts = tuple(sorted(present)), [], 3 * k * ng
    tag = np.repeat(mesh.tag, ng, axis=1)
    for t in tags:
        at = np.flatnonzero(tag == t)
        outside.ravel()[at] = ghosts + np.arange(len(at))
        ghosts += len(at)
        boundary.append((at,) + tuple(v.ravel()[at] for v in (nx, ny, ex, ey)))
    # JAX would not report an index out of range (plan.md); NumPy would, here.
    assert outside.min() >= 0 and outside.max() < ghosts

    def put(a):
        return xp.asarray(np.ascontiguousarray(a))

    def column(a):
        return put(a[:, None, None])

    return Cubature(
        V=put(e.V), Dr=put(e.Dr), Ds=put(e.Ds), interp=put(e.interp),
        inv_mass=put(e.inv_mass), cub_w=put(e.cub_w[:, None]), x=put(x), y=put(y),
        cub_x=put(x @ e.V.T), cub_y=put(y @ e.V.T), J=column(J),
        metric=(column(ys), column(-xs), column(-yr), column(xr)),
        edge_nx=put(nx[..., None]), edge_ny=put(ny[..., None]),
        edge_w=put((np.repeat(mesh.length / 2, ng, axis=1)
                    * np.tile(e.edge_w, 3))[..., None]),
        outside=put(outside), boundary=tuple(tuple(put(a) for a in b) for b in boundary),
        size=float(mesh.inradius.min() * abs(e.r[1] - e.r[0])),
        tags=tags, order=order, xp_name=xp_name)
