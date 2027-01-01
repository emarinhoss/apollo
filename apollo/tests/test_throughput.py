"""The measurements of T503, rehearsed small on the CPU: what each one says."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import jax
import numpy as np

from apollo.config import parameters
from apollo.core import driver, grad
from apollo.io import provenance
from apollo.sweep import throughput
from apollo.tests import test_sweep

H = 6e-3                        # 102 triangles: 6 nodes, 18 components, 8 bytes
STATE = 102 * 6 * 18 * 8


class Measured(unittest.TestCase):
    # what each pass takes by the clock the program is given: the first, with its compilation, 100 s
    PASSES = {'alone': (100, 1, 2, 3, 4), 'batch-3': (100, 2), 'forward': (100, 7), 'reverse': (100, 9)}

    @classmethod
    def setUpClass(cls):
        cls.said = {}
        for item, passes in cls.PASSES.items():
            read = iter(np.cumsum([x for p in passes for x in (0, p)]).tolist())
            with mock.patch.object(throughput, 'clock', lambda: next(read)):
                cls.said[item] = throughput.measure(item, 1, H)

    def test_what_every_item_says(self):
        for item, r in self.said.items():
            with self.subTest(item):
                self.assertEqual((r['item'], r['frames'], r['triangles'], r['frame_seconds_of_the_column']),
                                 (item, 1, 102, 1e-7))
                provenance.require_complete(r['provenance'])
                self.assertIsNone(r['peak'])                  # a CPU keeps no count
                self.assertEqual(r['first_pass_seconds'], 100)

    def test_the_rates(self):
        alone, batched = self.said['alone'], self.said['batch-3']
        self.assertEqual(alone['members'], throughput.ALONE)
        self.assertEqual(alone['seconds'], [1, 2, 3, 4])
        self.assertEqual(alone['members_per_hour'], 3600 * 4 / 10)
        self.assertEqual(alone['steps'], [alone['steps'][0]] * 4)     # the speed of light bounds the step
        self.assertGreater(alone['steps'][0], 100)
        self.assertEqual((batched['members'], batched['steps'], batched['failed']), (3, [alone['steps'][0]] * 3, []))
        self.assertEqual((batched['seconds'], batched['members_per_hour']), (2, 3600 * 3 / 2))
        self.assertEqual((self.said['forward']['seconds'], self.said['reverse']['seconds']), (7, 9))

    def test_what_is_named_for_memory(self):
        batched, forward, reverse = (self.said[k]['named'] for k in ('batch-3', 'forward', 'reverse'))
        self.assertEqual(batched['beside'], 9 * STATE)
        self.assertGreater(batched['program'], 3 * STATE)
        self.assertEqual(forward['beside'], 3 * STATE)       # the state and its two derivatives
        self.assertGreater(forward['program'], 3 * STATE)
        # an L4 had up to 5.1 states beside a reverse program (notes/T401.md): six are named
        self.assertGreaterEqual(reverse['beside'], 6 * STATE)
        self.assertGreater(reverse['program'], 3 * STATE)
        for k in ('forward', 'reverse'):
            self.assertEqual(self.said[k]['steps'], self.said['alone']['steps'][0])

    def test_six_states_are_named_beside_the_reverse_program(self):
        """An L4 had up to 5.1 beside it (notes/T401.md): what is there, and six."""
        p = test_sweep.vortex_case()[2]
        values, make = parameters.of(p, ['euler.gas_gamma'])
        record = grad.held(list(driver.run(p.disc, *make(values), p.loop))[:2])
        run = grad.Run(p.disc, make, record)
        there = {id(v) for v in jax.tree.leaves((p.disc, values)) if isinstance(v, jax.Array)}
        others = sum(v.nbytes for v in jax.live_arrays() if id(v) not in there)
        said = run.memory(values)
        self.assertEqual(said.beside - others, 6 * np.asarray(p.u0).nbytes)

    def test_the_members(self):
        m = throughput.members(18)
        self.assertEqual(m.shape, (18, 2))
        np.testing.assert_array_equal(m[16:], m[:2])
        np.testing.assert_allclose(m[0], [30e-4, 3e-5])
        self.assertEqual(throughput.items([1, 8]), ['alone', 'batch-1', 'batch-8', 'forward', 'reverse'])
        with self.assertRaisesRegex(ValueError, 'unknown item'):
            throughput.measure('other', 1, H)


class Kept(unittest.TestCase):
    def test_each_item_is_written_and_left_alone_if_there(self):
        out = os.path.join(tempfile.mkdtemp(), 'out')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(throughput.main(['run', out, '--batches', '2', '--frames', '1', '--h', str(H)]), 0)
        self.assertEqual(sorted(os.listdir(out)), sorted(f'{i}.json' for i in throughput.items([2])))
        with open(os.path.join(out, 'batch-2.json')) as fh:
            self.assertEqual(json.load(fh)['members'], 2)
        stamps = {n: os.stat(os.path.join(out, n)).st_mtime_ns for n in os.listdir(out)}
        said = []
        self.assertEqual(throughput.run(out, 'cpu', [2], 1, H, said.append), [])
        self.assertEqual(said, [])
        self.assertEqual({n: os.stat(os.path.join(out, n)).st_mtime_ns for n in os.listdir(out)}, stamps)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(throughput.main(['show', out]), 0)
        lines = shown.getvalue().splitlines()
        self.assertEqual([l.split()[0] for l in lines[1:]], ['alone', 'batch-2', 'forward', 'reverse'])
        self.assertIn('members/h', lines[0])

    def test_what_is_shown_of_stored_items(self):
        out = tempfile.mkdtemp()
        block = provenance.gather({'what': 'a test'}, jax.numpy.zeros(1))
        for name, r in (('alone', dict(steps=[10, 10, 10], seconds=[1.0, 3.0, 2.0], named=None, peak=None)),
                        ('batch-2', dict(steps=[10, 10], seconds=4.0, members_per_hour=1800.0,
                                         named=dict(program=5000000, beside=2000000), peak=9000000))):
            with open(os.path.join(out, name + '.json'), 'w') as fh:
                json.dump(dict(item=name, provenance=block, **r), fh)
        _, alone, batched = (line.split() for line in throughput.show(out).splitlines())
        self.assertEqual(alone[:3], ['alone', '10', '2.00'])
        self.assertEqual(batched[:6], ['batch-2', '10', '4.00', '1800.0', '7.0', '9.0'])

    def test_an_item_that_fails_is_said_and_nothing_to_show_is_refused(self):
        out = os.path.join(tempfile.mkdtemp(), 'out')
        said = []
        failed = throughput.run(out, 'gpu', [2], 1, H, said.append)          # there is no GPU here
        self.assertEqual(failed, throughput.items([2]))
        self.assertTrue(all(s.endswith('failed') for s in said))
        with self.assertRaisesRegex(ValueError, 'no measurement'):
            throughput.show(out)


if __name__ == '__main__':
    unittest.main()
