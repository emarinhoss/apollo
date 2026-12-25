"""Mesh set-up, over every mesh the repository ships."""

import importlib.util
import os
import tempfile
import unittest

import numpy as np

from apollo.core import mesh

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')
PULSE = os.path.join(EXAMPLES, 'maxwell', 'circularPulse', 'square.msh')
NO_TRIANGLES = os.path.join(EXAMPLES, 'advection', 'periodic.msh')
NO_LINES = {os.path.join(EXAMPLES, *p) for p in (
    ('advection', 'matlabMesh.msh'), ('advection', 'square_filtered.msh'),
    ('euler', 'isentropicVortex', 'square_fine.msh'))}

SQUARE = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
$EndNodes
$Elements
{n}
{elements}
$EndElements
"""
TWO = ['1 2 2 9 1 1 2 3', '2 2 2 9 1 1 3 4']


def shipped():
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(EXAMPLES)
                  for f in fs if f.endswith('.msh') and 'results' not in d.split(os.sep))


def asymmetric_edges(m):
    """How many edges are not the neighbour of their own neighbour."""
    k = np.arange(len(m.nbr))[:, None]
    e = np.arange(3)[None, :]
    back = (m.nbr[m.nbr, m.nbr_edge] == k) & (m.nbr_edge[m.nbr, m.nbr_edge] == e)
    return int((~back).sum())


class ShippedMeshes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = shipped()
        cls.meshes = {p: mesh.load(p) for p in cls.paths if p != NO_TRIANGLES}

    def each(self, check):
        for p, m in self.meshes.items():
            with self.subTest(os.path.relpath(p, EXAMPLES)):
                check(m)

    def test_73_of_74_load_and_the_other_is_refused(self):
        self.assertEqual(len(self.paths), 74)
        self.assertEqual(len(self.meshes), 73)
        with self.assertRaisesRegex(mesh.MeshError, r'periodic\.msh: no triangles'):
            mesh.load(NO_TRIANGLES)

    def test_area_equals_the_boundary_integral(self):
        nxt = [1, 2, 0]
        def check(m):
            b = m.tag != mesh.INTERIOR
            xm, ym = 0.5 * (m.x + m.x[:, nxt]), 0.5 * (m.y + m.y[:, nxt])
            around = 0.5 * ((xm * m.nx + ym * m.ny) * m.length)[b].sum()
            self.assertAlmostEqual(m.area.sum() / around, 1.0, delta=1e-12)
        self.each(check)

    def test_neighbours_are_matched_once_and_symmetrically(self):
        def check(m):
            self.assertEqual(asymmetric_edges(m), 0)
            own = (m.nbr == np.arange(len(m.nbr))[:, None]) & (m.nbr_edge == np.arange(3))
            np.testing.assert_array_equal(own, m.tag != mesh.INTERIOR)
            # each edge is named exactly once, so nothing is matched twice
            self.assertEqual(len(np.unique(3 * m.nbr + m.nbr_edge)), 3 * len(m.nbr))
        self.each(check)

    def test_shared_edges_coincide_with_opposite_normals(self):
        nxt = np.array([1, 2, 0])
        def check(m):
            i = m.tag == mesh.INTERIOR
            for v in (m.x, m.y):
                np.testing.assert_array_equal(v[m.nbr, nxt[m.nbr_edge]][i], v[i])
                np.testing.assert_array_equal(v[m.nbr, m.nbr_edge][i], v[:, nxt][i])
            self.assertLess(np.abs(m.nx[m.nbr, m.nbr_edge] + m.nx)[i].max(), 1e-15)
            self.assertLess(np.abs(m.ny[m.nbr, m.nbr_edge] + m.ny)[i].max(), 1e-15)
        self.each(check)

    def test_normals_close_each_element(self):
        def check(m):
            self.assertLess(np.abs((m.nx * m.length).sum(axis=1)).max(), 1e-13)
            self.assertLess(np.abs((m.ny * m.length).sum(axis=1)).max(), 1e-13)
        self.each(check)

    def test_only_the_three_meshes_without_lines_have_untagged_edges(self):
        found = {p for p, m in self.meshes.items() if (m.tag == mesh.UNTAGGED).any()}
        self.assertEqual(found, NO_LINES)

    def test_every_boundary_edge_has_the_tag_of_its_own_line(self):
        """Read here from the file itself, by the coordinates of the two ends.
        The C++ solver ignores the tags (known-issues 24), so parity cannot see
        an exchange of two."""
        path = os.path.join(EXAMPLES, 'advection', 'plain_square_reg.msh')
        with open(path) as fh:
            lines = [ln.split() for ln in fh]
        i, j = lines.index(['$Nodes']), lines.index(['$Elements'])
        at = {p[0]: (float(p[1]), float(p[2])) for p in lines[i + 2:i + 2 + int(lines[i + 1][0])]}
        want = {frozenset((at[p[-2]], at[p[-1]])): int(p[3])
                for p in lines[j + 2:j + 2 + int(lines[j + 1][0])] if p[1] == '1'}
        self.assertEqual(set(want.values()), {1, 2, 3, 4})
        m, nxt = self.meshes[path], [1, 2, 0]
        got = {frozenset(((m.x[k, e], m.y[k, e]), (m.x[k, nxt[e]], m.y[k, nxt[e]]))): m.tag[k, e]
               for k, e in np.argwhere(m.tag != mesh.INTERIOR)}
        self.assertEqual(got, want)

    def test_pulse_mesh_equals_the_evidence_probe(self):
        path = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core',
                            'evidence', 'probe', 'mesh.py')
        spec = importlib.util.spec_from_file_location('probe_mesh', path)
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        ref = probe.p1_dg(probe.read_gmsh22(PULSE))
        m = self.meshes[PULSE]
        for ours, theirs in (('x', 'x'), ('y', 'y'), ('area', 'area'), ('nx', 'nx'),
                             ('ny', 'ny'), ('length', 'L'), ('inradius', 'rmin')):
            np.testing.assert_array_equal(getattr(m, ours), ref[theirs], ours)
        bnd = m.tag != mesh.INTERIOR
        np.testing.assert_array_equal(bnd, ref['bnd'])
        np.testing.assert_array_equal(m.tag[bnd], ref['btag'][bnd])
        # the probe stores node indices: ours, seen from the neighbour's side
        nxt = np.array([1, 2, 0])
        i = ~bnd
        np.testing.assert_array_equal((3 * m.nbr + nxt[m.nbr_edge])[i], ref['nbr_a'][i])
        np.testing.assert_array_equal((3 * m.nbr + m.nbr_edge)[i], ref['nbr_b'][i])


class Refusals(unittest.TestCase):
    def load(self, elements, replace=('', '')):
        text = SQUARE.format(n=len(elements), elements='\n'.join(elements))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'm.msh')
            with open(path, 'w') as fh:
                fh.write(text.replace(*replace) if replace[0] else text)
            return mesh.load(path)

    def test_clockwise_triangles_and_points_are_accepted(self):
        m = self.load(['1 15 2 0 1 1', '2 2 2 9 1 1 3 2', '3 2 2 9 1 1 3 4',
                       '4 1 2 5 1 1 2'])
        np.testing.assert_allclose(m.area, 0.5)
        self.assertEqual(sorted(m.tag.ravel().tolist()), [-2, -2, -2, -1, -1, 5])

    def test_each_refusal_names_the_file_and_the_cause(self):
        cases = [
            (TWO, ('2.2 0 8', '4.1 0 8'), "found '4.1 0 8'"),
            (TWO, ('2.2 0 8', '2.2 1 8'), "found '2.2 1 8'"),
            (TWO, ('$MeshFormat\n2.2', 'solid\n2.2'), 'not a Gmsh mesh'),
            (TWO, ('3 1 1 0', '3 1 1 0.5'), 'not planar'),
            (TWO, ('$EndElements', ''), 'no complete .Elements'),
            (TWO, ('$Nodes\n4', '$Nodes\n5'), 'declares 5 entries and holds 4'),
            (TWO + ['3 3 2 0 1 1 2 3 4'], ('', ''), 'Gmsh type 3'),
            (['1 2 2 9 1 1 2 7'], ('', ''), 'names a node'),
            (['1 2 2 9 1 1 2 2'], ('', ''), 'zero area'),
            (TWO + ['3 1 2 5 1 1 3'], ('', ''), 'not a boundary edge'),
            (TWO + ['3 1 2 5 1 1 2', '4 1 2 6 1 2 1'], ('', ''), 'different tags'),
            (TWO + ['3 1 0 1 2'], ('', ''), 'no physical tag'),
            (TWO + ['3 2 2 9 1 1 2 4'], ('', ''), 'overlap'),
            (TWO + ['3 2 2 9 1 1 3 2'], ('', ''), 'more than two triangles'),
        ]
        for elements, replace, message in cases:
            with self.subTest(message):
                with self.assertRaisesRegex(mesh.MeshError, r'm\.msh: .*' + message):
                    self.load(elements, replace)


if __name__ == '__main__':
    unittest.main()
