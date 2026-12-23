"""The hook into the frozen solver. Needs src/build-opt/apollo."""

import os
import tempfile
import unittest

import numpy as np

from apollo.core import element, mesh
from apollo.verify import oracle

EXAMPLES = os.path.join(oracle.REPO, 'examples', 'unstructuredDG')
PULSE = os.path.join(EXAMPLES, 'maxwell', 'circularPulse', 'circularPulse.pin')
ADVECTION = os.path.join(EXAMPLES, 'advection', 'advection.pin')


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class Hook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = tmp.name
        cls.pulse = oracle.Oracle(PULSE, os.path.join(cls.work, 'p1'), order=1)

    def test_two_evaluations_are_bit_identical(self):
        a, b = self.pulse.evaluate(), self.pulse.evaluate()
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertGreater(np.abs(a[1]).max(), 0)

    def test_an_injected_state_round_trips(self):
        """The state comes back unchanged and the residual file holds a
        residual: zero on the line cells, where the injected state is not."""
        shape = self.pulse.evaluate()[0].shape
        v = np.random.default_rng(1).standard_normal(shape)
        u, f, _ = self.pulse.evaluate(state=v)
        np.testing.assert_array_equal(u, v)
        self.assertEqual(shape[0], 4304 + 160)
        self.assertEqual(np.abs(f[4304:]).max(), 0.0)
        self.assertGreater(np.abs(f[:4304]).max(), 0)

    def test_layout_at_p1_p2_p3(self):
        for p in (1, 2, 3):
            with self.subTest(order=p):
                o = oracle.Oracle(PULSE, os.path.join(self.work, f'layout{p}'), order=p)
                lay = o.layout()
                e, m = element.reference(p), mesh.load(o.mesh_path)
                self.assertEqual(lay.x.shape, (4464, len(e.r)))
                self.assertEqual(lay.triangles.sum(), 4304)
                # same triangles, same order, and the nodes of element.py
                shape = np.stack([-(e.r + e.s), 1 + e.r, 1 + e.s]) / 2
                for ours, theirs in ((m.x @ shape, lay.x), (m.y @ shape, lay.y)):
                    self.assertLess(np.abs(ours - theirs[:4304]).max(), 1e-14)

    def test_more_than_one_rank_is_refused(self):
        with self.assertRaisesRegex(oracle.OracleError, 'one rank only'):
            self.pulse.evaluate(ranks=2)

    def test_a_state_of_the_wrong_length_is_refused(self):
        with self.assertRaisesRegex(oracle.OracleError, 'the state vector needs 857088'):
            self.pulse.evaluate(state=np.zeros(8))

    def test_the_time_can_be_chosen(self):
        self.assertEqual(self.pulse.evaluate(time=0.125)[2]['time'], 0.125)

    def test_the_solver_applies_only_the_first_boundary_condition(self):
        """notes/T102.md: tags 1-4 are in the mesh, and are ignored."""
        def deck(names):
            def edit(text):
                text = oracle.replace_once(text, r"^   Gridname = 'square\.msh'",
                                           "   Gridname = 'plain_square_reg.msh'")
                parts = text.split('value = 0.0')
                self.assertEqual(len(parts), 5)
                text = parts[0] + ''.join(f'value = {i + 1}.0{p}' for i, p in enumerate(parts[1:]))
                return text.replace('[wall1,wall2,wall3,wall4]', f'[{names}]')
            return oracle.Oracle(ADVECTION, os.path.join(self.work, 'bc'), edit=edit).evaluate()[1]
        np.testing.assert_array_equal(deck('wall3,wall1,wall2,wall4'), deck('wall3'))
        self.assertGreater(np.abs(deck('wall3') - deck('wall1')).max(), 1e-3)


if __name__ == '__main__':
    unittest.main()
