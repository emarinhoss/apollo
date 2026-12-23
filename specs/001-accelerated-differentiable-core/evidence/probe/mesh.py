"""Triangle meshes for the stack probe: read Gmsh 2.2, refine, build P1 DG maps.

NumPy only, and deliberately free of any solver stack: every backend under
test (NumPy, JAX on CPU, JAX on a GPU) is handed the same arrays, so a
difference between backends cannot come from here.

The DG layout is the simplest one that can be compared with the C++ solver:
linear elements, three nodes per triangle at the vertices, counter-clockwise.
Local edge e runs from local node e to local node (e+1) mod 3.

Everything a right-hand side needs is a GATHER through precomputed index
arrays. There is no scatter in the forward operator, which is what makes it
safe to run on a GPU without atomics and without run-to-run reordering.
"""

import numpy as np


def read_gmsh22(path):
    """Read a Gmsh 2.2 ASCII mesh: vertices, triangles, tagged boundary lines.

    Refuses anything else. A mesh that is read "mostly" is worse than one that
    is not read: a dropped element type becomes a hole in the domain.
    """
    lines = open(path).read().split('\n')
    if lines[0].strip() != '$MeshFormat' or not lines[1].startswith('2.2 0'):
        raise ValueError(f'{path}: not a Gmsh 2.2 ASCII mesh ({lines[1]!r})')
    i = lines.index('$Nodes')
    n = int(lines[i + 1])
    ids = np.empty(n, dtype=np.int64)
    xyz = np.empty((n, 3))
    for r, ln in enumerate(lines[i + 2:i + 2 + n]):
        p = ln.split()
        ids[r] = int(p[0])
        xyz[r] = [float(p[1]), float(p[2]), float(p[3])]
    if np.abs(xyz[:, 2]).max() != 0.0:
        raise ValueError(f'{path}: not planar (z != 0)')
    lookup = np.full(ids.max() + 1, -1, dtype=np.int64)
    lookup[ids] = np.arange(n)

    i = lines.index('$Elements')
    n = int(lines[i + 1])
    tri, seg, seg_tag = [], [], []
    for ln in lines[i + 2:i + 2 + n]:
        p = ln.split()
        kind, ntags = int(p[1]), int(p[2])
        nodes = [int(v) for v in p[3 + ntags:]]
        if kind == 2:
            tri.append(nodes)
        elif kind == 1:
            seg.append(nodes)
            seg_tag.append(int(p[3]) if ntags else 0)
        elif kind == 15:
            continue
        else:
            raise ValueError(f'{path}: element type {kind} is not handled')
    tri = lookup[np.array(tri, dtype=np.int64)]
    seg = lookup[np.array(seg, dtype=np.int64).reshape(-1, 2)]
    if (tri < 0).any() or (seg < 0).any():
        raise ValueError(f'{path}: an element names a node that is not in $Nodes')
    return _oriented(dict(vx=xyz[:, 0].copy(), vy=xyz[:, 1].copy(), tri=tri,
                          seg=seg, seg_tag=np.array(seg_tag, dtype=np.int64)))


def _oriented(m):
    """Make every triangle counter-clockwise."""
    x, y = m['vx'][m['tri']], m['vy'][m['tri']]
    a2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    if (a2 == 0).any():
        raise ValueError('degenerate triangle in mesh')
    flip = a2 < 0
    m['tri'][flip] = m['tri'][flip][:, [0, 2, 1]]
    return m


def refine(m):
    """Split every triangle into four (and every boundary line into two).

    New vertices sit at edge midpoints, so a curved boundary stays the polygon
    it already was. That is fine for scaling studies and wrong for convergence
    studies on curved domains; do not use it for those.
    """
    nv = len(m['vx'])
    tri = m['tri']
    a = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    b = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    uniq, inv = np.unique(key, return_inverse=True)
    lo, hi = uniq // nv, uniq % nv
    vx = np.concatenate([m['vx'], 0.5 * (m['vx'][lo] + m['vx'][hi])])
    vy = np.concatenate([m['vy'], 0.5 * (m['vy'][lo] + m['vy'][hi])])
    k = len(tri)
    m01, m12, m20 = nv + inv[:k], nv + inv[k:2 * k], nv + inv[2 * k:]
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    new = np.concatenate([np.stack([v0, m01, m20], 1), np.stack([m01, v1, m12], 1),
                          np.stack([m20, m12, v2], 1), np.stack([m01, m12, m20], 1)])
    s = m['seg']
    skey = np.minimum(s[:, 0], s[:, 1]) * nv + np.maximum(s[:, 0], s[:, 1])
    pos = np.searchsorted(uniq, skey)
    if (pos >= len(uniq)).any() or (uniq[np.minimum(pos, len(uniq) - 1)] != skey).any():
        raise ValueError('a boundary line is not an edge of any triangle')
    mid = nv + pos
    seg = np.concatenate([np.stack([s[:, 0], mid], 1), np.stack([mid, s[:, 1]], 1)])
    return _oriented(dict(vx=vx, vy=vy, tri=new, seg=seg,
                          seg_tag=np.concatenate([m['seg_tag'], m['seg_tag']])))


def p1_dg(m):
    """Geometry and connectivity of a P1 nodal DG space on the mesh.

    Returns NumPy arrays (K = number of triangles):
      x, y        [K,3]  node coordinates
      area        [K]
      gx, gy      [K,3]  gradient of basis function i (constant per element)
      nx, ny, L   [K,3]  outward unit normal and length of edge e
      nbr_a/_b    [K,3]  flat index (3*k' + local) of the NEIGHBOUR's node that
                         coincides with this edge's first / second node; on a
                         boundary edge, the element's own node
      bnd         [K,3]  True on boundary edges
      btag        [K,3]  physical tag of the boundary line (0 if none)
      rmin        [K]    inscribed-circle radius, for time-step estimates
    """
    vx, vy, tri = m['vx'], m['vy'], m['tri']
    nv, k = len(vx), len(tri)
    nxt = np.array([1, 2, 0])
    prv = np.array([2, 0, 1])
    x, y = vx[tri], vy[tri]
    area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                  - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    if (area <= 0).any():
        raise ValueError('mesh is not counter-clockwise; use read_gmsh22 or refine')
    gx = (y[:, nxt] - y[:, prv]) / (2 * area[:, None])
    gy = (x[:, prv] - x[:, nxt]) / (2 * area[:, None])
    dx, dy = x[:, nxt] - x, y[:, nxt] - y
    length = np.hypot(dx, dy)
    nx, ny = dy / length, -dx / length

    a, b = tri, tri[:, nxt]
    key = (np.minimum(a, b) * nv + np.maximum(a, b)).ravel()
    order = np.argsort(key, kind='stable')
    sk = key[order]
    same = sk[1:] == sk[:-1]
    if (same[1:] & same[:-1]).any():
        raise ValueError('an edge is shared by more than two triangles')
    nbr = np.full(3 * k, -1, dtype=np.int64)
    nbr[order[:-1][same]] = order[1:][same]
    nbr[order[1:][same]] = order[:-1][same]
    nbr = nbr.reshape(k, 3)
    ke, ee = nbr // 3, nbr % 3
    own_a = 3 * np.arange(k)[:, None] + np.arange(3)[None, :]
    own_b = 3 * np.arange(k)[:, None] + nxt[None, :]
    bnd = nbr < 0
    # The neighbour traverses the shared edge the other way round, so this
    # edge's first node is the neighbour edge's second.
    nbr_a = np.where(bnd, own_a, 3 * ke + nxt[ee])
    nbr_b = np.where(bnd, own_b, 3 * ke + ee)
    xf, yf = x.ravel(), y.ravel()
    if not (np.array_equal(xf[nbr_a], xf[own_a]) and np.array_equal(yf[nbr_a], yf[own_a])
            and np.array_equal(xf[nbr_b], xf[own_b]) and np.array_equal(yf[nbr_b], yf[own_b])):
        raise ValueError('neighbour maps do not land on coincident nodes')

    btag = np.zeros((k, 3), dtype=np.int64)
    if len(m['seg']):
        s = m['seg']
        skey = np.minimum(s[:, 0], s[:, 1]) * nv + np.maximum(s[:, 0], s[:, 1])
        o = np.argsort(skey)
        pos = np.searchsorted(skey[o], key.reshape(k, 3)[bnd])
        pos = np.minimum(pos, len(skey) - 1)
        hit = skey[o][pos] == key.reshape(k, 3)[bnd]
        tags = np.where(hit, m['seg_tag'][o][pos], 0)
        btag[bnd] = tags
    rmin = 2 * area / length.sum(axis=1)
    return dict(x=x, y=y, area=area, gx=gx, gy=gy, nx=nx, ny=ny, L=length,
                nbr_a=nbr_a, nbr_b=nbr_b, bnd=bnd, btag=btag, rmin=rmin)
