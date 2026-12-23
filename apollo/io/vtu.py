""".vtu frames in the layout PETSc writes (see test/vtu.py): raw appended data,
8-byte length prefixes, one piece, the state as cell data
solutiondg.(node*neq + component)."""

import numpy as np

from apollo.core import backend
from apollo.io import provenance
from apollo.io.frames import atomically

_TYPES = {'f8': 'Float64', 'i8': 'Int64', 'u1': 'UInt8'}
_NODES = (3, 6, 10)       # P1, P2, P3


def write(path, mesh, u, configuration, block):
    """Write nodal state u [K, Np, Neq] on `mesh`. The points are each
    triangle's own three vertices; at P1 they are the three nodes."""
    text, prov = provenance.stamp(configuration, block)
    u = np.asarray(backend.require_float64(u, 'state'))
    k = len(mesh.area)
    if u.ndim != 3 or len(u) != k or u.shape[1] not in _NODES:
        raise ValueError(f'state has shape {u.shape}, expected ({k}, 3, 6 or 10, Neq)')

    appended, offset = [], 0

    def declare(name, values, kind):
        nonlocal offset
        data = np.ascontiguousarray(values, dtype='<' + kind)
        ncomp = data.shape[1] if data.ndim > 1 else 1
        line = (f'<DataArray type="{_TYPES[kind]}" Name="{name}" NumberOfComponents="{ncomp}" '
                f'format="appended" offset="{offset}"/>')
        appended.append(np.uint64(data.nbytes).astype('<u8').tobytes() + data.tobytes())
        offset += 8 + data.nbytes
        return line

    points = np.stack([mesh.x.ravel(), mesh.y.ravel(), np.zeros(3 * k)], axis=1)
    position = declare('Position', points, 'f8')
    cells = [declare('connectivity', np.arange(3 * k), 'i8'),
             declare('offsets', 3 * np.arange(1, k + 1), 'i8'),
             declare('types', np.full(k, 5), 'u1')]                  # 5: triangle
    flat = u.reshape(k, -1)
    data = [declare(f'solutiondg.{i}', flat[:, i], 'f8') for i in range(flat.shape[1])]

    # An XML comment may not hold "--"; JSON may spell the second one \u002d.
    note = '{"configuration":%s,"provenance":%s}' % (text, prov)
    head = '\n'.join([
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt64">',
        '<!-- apollo ' + note.replace('--', '-\\u002d') + ' -->',
        '<UnstructuredGrid>',
        f'<Piece NumberOfPoints="{3 * k}" NumberOfCells="{k}">',
        '<Points>', position, '</Points>',
        '<Cells>', *cells, '</Cells>',
        '<CellData>', *data, '</CellData>',
        '</Piece>', '</UnstructuredGrid>',
        '<AppendedData encoding="raw">', '_'])

    def fill(fh):
        fh.write(head.encode('ascii'))
        fh.writelines(appended)
        fh.write(b'\n</AppendedData>\n</VTKFile>\n')
    atomically(path, fill)
