"""Triangle meshes: Gmsh 2.2 ASCII to the flat arrays the operator gathers from.

NumPy only, run once at set-up. Everything is checked here, because JAX does
not check: an index out of range is clamped or dropped there, never reported.

Local edge e of a triangle runs from its vertex e to its vertex (e+1) mod 3,
counter-clockwise, so a shared edge is traversed in opposite directions by the
two elements that share it.
"""

from typing import NamedTuple

import numpy as np

INTERIOR = -1        # tag of an edge shared by two triangles
UNTAGGED = -2        # tag of a boundary edge the file has no line element for

_LINE, _TRIANGLE, _POINT = 1, 2, 15


class MeshError(ValueError):
    """A mesh that cannot be used; the message names the file and the reason."""


class Raw(NamedTuple):
    """What a mesh file says, triangles made counter-clockwise."""
    vx: np.ndarray         # [V] vertex coordinates
    vy: np.ndarray
    tri: np.ndarray        # [K, 3] vertex indices, 0-based
    seg: np.ndarray        # [S, 2] boundary line elements
    seg_tag: np.ndarray    # [S]    their physical tags


class Mesh(NamedTuple):
    """Per-element arrays; K triangles, edges numbered as in the module text."""
    x: np.ndarray          # [K, 3] vertex coordinates
    y: np.ndarray
    area: np.ndarray       # [K]
    inradius: np.ndarray   # [K]    radius of the inscribed circle
    nx: np.ndarray         # [K, 3] outward unit normal of each edge
    ny: np.ndarray
    length: np.ndarray     # [K, 3]
    nbr: np.ndarray        # [K, 3] element across each edge; itself on a boundary
    nbr_edge: np.ndarray   # [K, 3] which edge of that element; itself on a boundary
    tag: np.ndarray        # [K, 3] physical tag, or INTERIOR, or UNTAGGED


def load(path, length=None):
    """Read a mesh file and build its arrays, with its vertices over `length` if one is given."""
    try:
        raw = read_gmsh22(path)
        return build(raw if length is None else raw._replace(vx=raw.vx / length, vy=raw.vy / length))
    except MeshError as e:
        if str(e).startswith(str(path)):
            raise
        raise MeshError(f'{path}: {e}') from None
    except (ValueError, IndexError) as e:
        raise MeshError(f'{path}: damaged or cut off: {e}') from None


def read_gmsh22(path):
    """Read a Gmsh 2.2 ASCII file. Point elements are ignored; any element
    that is not a point, a line or a three-node triangle is refused."""
    with open(path, encoding='ascii', errors='replace') as fh:
        lines = [ln.strip() for ln in fh]
    if lines[0] != '$MeshFormat':
        raise MeshError(f'{path}: not a Gmsh mesh: it starts with {lines[0][:40]!r}, '
                        "not '$MeshFormat'")
    if lines[1].split()[:2] != ['2.2', '0']:
        raise MeshError(f'{path}: expected Gmsh format 2.2 ASCII ("2.2 0 8"), found '
                        f'{lines[1]!r}. Export it with "gmsh -format msh22"')

    def section(name):
        try:
            i, end = lines.index('$' + name), lines.index('$End' + name)
        except ValueError:
            raise MeshError(f'{path}: no complete ${name} section') from None
        n = int(lines[i + 1])
        body = lines[i + 2:end]
        if len(body) != n:
            raise MeshError(f'{path}: ${name} declares {n} entries and holds {len(body)}')
        return body

    nodes = np.array([ln.split() for ln in section('Nodes')], dtype=np.float64).reshape(-1, 4)
    ids = nodes[:, 0].astype(np.int64)
    if len(ids) == 0 or ids.min() < 0 or len(np.unique(ids)) != len(ids):
        raise MeshError(f'{path}: node numbers are missing, negative or repeated')
    if np.any(nodes[:, 3] != 0.0):
        raise MeshError(f'{path}: not planar, some node has z != 0')
    lookup = np.full(ids.max() + 1, -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))

    tri, seg, seg_tag = [], [], []
    for ln in section('Elements'):
        p = [int(v) for v in ln.split()]
        kind, vertices = p[1], p[3 + p[2]:]
        if kind == _TRIANGLE:
            tri.append(vertices)
        elif kind == _LINE:
            seg.append(vertices)
            seg_tag.append(p[3] if p[2] else UNTAGGED)
        elif kind != _POINT:
            raise MeshError(f'{path}: element {p[0]} has Gmsh type {kind}; only points (15), '
                            'lines (1) and three-node triangles (2) are supported')
    if not tri:
        raise MeshError(f'{path}: no triangles ({len(seg)} line elements were found)')
    tri = np.array(tri, dtype=np.int64)
    seg = np.array(seg, dtype=np.int64).reshape(-1, 2)
    for a in (tri, seg):
        if a.size and (a.min() < 0 or a.max() >= len(lookup) or (lookup[a] < 0).any()):
            raise MeshError(f'{path}: an element names a node that is not in $Nodes')
    tri, seg = lookup[tri], lookup[seg]

    x, y = nodes[:, 1].copy(), nodes[:, 2].copy()
    twice = _twice_area(x[tri], y[tri])
    if (twice == 0).any():
        raise MeshError(f'{path}: triangle {np.argmin(np.abs(twice))} has zero area')
    clockwise = twice < 0
    tri[clockwise] = tri[clockwise][:, [0, 2, 1]]
    return Raw(x, y, tri, seg, np.array(seg_tag, dtype=np.int64))


def _twice_area(x, y):
    return ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
            - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))


def build(raw):
    """Geometry, connectivity and boundary tags of a mesh."""
    vx, vy, tri, seg, seg_tag = raw
    nv, k = len(vx), len(tri)
    nxt = np.array([1, 2, 0])
    x, y = vx[tri], vy[tri]
    area = 0.5 * _twice_area(x, y)
    if (area <= 0).any():
        raise MeshError('a triangle is clockwise or degenerate')
    dx, dy = x[:, nxt] - x, y[:, nxt] - y
    length = np.hypot(dx, dy)

    def edge_key(a, b):
        return np.minimum(a, b) * nv + np.maximum(a, b)

    # The two sides of an edge are adjacent once the edges are sorted by key.
    key = edge_key(tri, tri[:, nxt]).ravel()
    order = np.argsort(key, kind='stable')
    pair = key[order][1:] == key[order][:-1]
    if (pair[1:] & pair[:-1]).any():
        raise MeshError('an edge is shared by more than two triangles')
    one, two = order[:-1][pair], order[1:][pair]
    across = np.arange(3 * k)
    across[one], across[two] = two, one
    if not np.array_equal(tri.ravel()[one], tri[:, nxt].ravel()[two]):
        raise MeshError('two triangles that share an edge overlap')

    inside = across != np.arange(3 * k)
    tag = np.where(inside, INTERIOR, UNTAGGED)
    if len(seg):
        skey = edge_key(seg[:, 0], seg[:, 1])
        so = np.argsort(skey, kind='stable')
        skey, stag = skey[so], seg_tag[so]
        if (stag[1:] != stag[:-1])[skey[1:] == skey[:-1]].any():
            raise MeshError('two line elements put different tags on one edge')
        if not np.isin(skey, key[~inside]).all():
            raise MeshError('a line element is not a boundary edge of the triangles')
        if (stag < 0).any():
            raise MeshError('a line element has no physical tag, or a negative one')
        at = np.minimum(np.searchsorted(skey, key), len(skey) - 1)
        tag = np.where(skey[at] == key, stag[at], tag)

    return Mesh(x=x, y=y, area=area, inradius=2 * area / length.sum(axis=1),
                nx=dy / length, ny=-dx / length, length=length,
                nbr=(across // 3).reshape(k, 3), nbr_edge=(across % 3).reshape(k, 3),
                tag=tag.reshape(k, 3))
