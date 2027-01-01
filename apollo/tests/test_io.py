"""Frames, provenance and restart."""

import dataclasses
import functools
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from apollo.core import backend, dg, driver, mesh
from apollo.core.parts import System
from apollo.core.physics import euler
from apollo.io import frames, provenance, vtu
from apollo.tests.test_driver import GAMMA, MESH, Heating
from apollo.verify import oracle
from apollo.verify.oracle import REPO


def load(name):
    """A module of the repository's test/, which the stdlib `test` package hides."""
    spec = importlib.util.spec_from_file_location('apollo_tests_' + name,
                                                  os.path.join(REPO, 'test', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


reader = load('vtu')
CONFIG = {'case': 'heated gas', 'note': 'a -- b --- c', 'rate': 30.0, 'order': 1,
          'times': [0.0, 0.04, 0.08, 0.12]}


@functools.cache
def shared():
    """One mesh, straight run and provenance block for all the tests."""
    m = mesh.load(MESH)
    disc = dg.cubature(m, 1, (1,), 'jax')
    gas = System(equations=(euler.Euler(GAMMA),), boundaries={1: euler.SlipWall()},
                 sources=(Heating(CONFIG['rate']),))
    x = np.asarray(disc.x)
    u0 = np.tile(np.array([1, 0, 0, 0, 1.0]), x.shape + (1,))
    u0[..., 4] += 0.1 * np.sin(3 * x)
    loop = driver.TimeLoop(times=tuple(CONFIG['times']))
    straight = list(driver.run(disc, gas, u0, loop))
    return dict(mesh=m, disc=disc, gas=gas, u0=u0, loop=loop, straight=straight,
                block=provenance.gather(CONFIG, straight[0].u))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, value in shared().items():
            setattr(cls, name, value)

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def path(self, name='frame.npz'):
        return os.path.join(self.dir, name)


class Provenance(Base):
    def test_gathered_block(self):
        b = self.block
        provenance.require_complete(b)
        self.assertRegex(b['commit'], r'^[0-9a-f]{40}(-dirty)?$')
        self.assertTrue(b['device'].startswith('cpu '), b['device'])
        self.assertIn('without a device driver', b['driver'])
        self.assertEqual(b['precision'], 'float64')
        self.assertEqual(b['versions']['numpy'], np.__version__)
        self.assertTrue(b['date'].endswith('+00:00'), b['date'])
        backwards = dict(reversed(list(CONFIG.items())))
        self.assertEqual(b['configuration_hash'], provenance.configuration_hash(backwards))

    def test_every_missing_field_is_refused_and_leaves_no_file(self):
        versions = [('versions', k) for k in provenance.VERSIONS]
        for key in [(k,) for k in provenance.FIELDS if k != 'versions'] + versions:
            for value in (None, ''):                            # absent, empty
                block = json.loads(json.dumps(self.block))
                d = block if len(key) == 1 else block['versions']
                if value is None:
                    del d[key[-1]]
                else:
                    d[key[-1]] = value
                for write in (lambda p: frames.write(p, self.straight[1], CONFIG, block),
                              lambda p: vtu.write(p, self.mesh, self.u0, CONFIG, block)):
                    with self.subTest(key=key, value=value):
                        with self.assertRaises(provenance.IncompleteProvenance) as c:
                            write(self.path())
                        self.assertEqual(c.exception.missing, ('.'.join(key),))
                        self.assertEqual(os.listdir(self.dir), [])
        with self.assertRaises(provenance.IncompleteProvenance) as c:
            provenance.require_complete({})
        self.assertEqual(len(c.exception.missing), 10)

    def test_other_refusals_at_writing(self):
        f = self.straight[1]
        single = dataclasses.replace(f, u=np.asarray(f.u).astype(np.float32))
        for why, frame, config, block in (
                ('float64', single, CONFIG, self.block),
                ('another configuration', f, {**CONFIG, 'rate': 31.0}, self.block),
                ('precision', f, CONFIG, {**self.block, 'precision': 'float32'}),
                ('not JSON', f, {'a': float('nan')}, self.block),
                ('survive', f, {'a': (1, 2)}, self.block),
                ('non-empty', f, {}, self.block)):
            with self.subTest(why), self.assertRaisesRegex(
                    (provenance.ProvenanceError, backend.PrecisionError), why):
                frames.write(self.path(), frame, config, block)
            self.assertEqual(os.listdir(self.dir), [])

    def test_nothing_is_invented(self):
        with mock.patch.dict(os.environ, {'PATH': self.dir}):
            with self.assertRaisesRegex(provenance.ProvenanceError, 'git failed'):
                provenance.gather(CONFIG, self.straight[0].u)
        with self.assertRaisesRegex(provenance.ProvenanceError, 'jax array'):
            provenance.gather(CONFIG, self.u0)
        with mock.patch.object(provenance, '_REPO', os.path.join(REPO, 'apollo')):
            with self.assertRaisesRegex(provenance.ProvenanceError, 'not the top'):
                provenance.gather(CONFIG, self.straight[0].u)

    def test_a_changed_tree_is_marked(self):
        def git(status):
            def run(args, **_):
                out = {'--show-toplevel': REPO, 'HEAD': 'abc', '--porcelain': status}[args[-1]]
                return mock.Mock(stdout=out + '\n')
            with mock.patch('subprocess.run', run):
                return provenance._commit()
        self.assertEqual(git(''), 'abc')
        self.assertEqual(git(' M apollo/io/vtu.py'), 'abc-dirty')


class Native(Base):
    def test_round_trip(self):
        fixed = dataclasses.replace(self.straight[2], fixed_dt=0.001, within_bound=False)
        for want in (self.straight[0], self.straight[2], fixed):
            frames.write(self.path(), want, CONFIG, self.block)
            got, config, block = frames.read(self.path())
            self.assertEqual((config, block), (CONFIG, self.block))
            np.testing.assert_array_equal(got.u, np.asarray(want.u))
            self.assertEqual(got.u.dtype, np.float64)
            for f in dataclasses.fields(driver.Frame):
                if f.name != 'u':
                    a, b = getattr(got, f.name), getattr(want, f.name)
                    self.assertEqual((f.name, type(a), a), (f.name, type(b), b))
        self.assertEqual(os.listdir(self.dir), ['frame.npz'])

    def test_a_failed_write_keeps_the_old_file(self):
        frames.write(self.path(), self.straight[1], CONFIG, self.block)
        with mock.patch('numpy.savez', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                frames.write(self.path(), self.straight[2], CONFIG, self.block)
        self.assertEqual(os.listdir(self.dir), ['frame.npz'])
        self.assertEqual(frames.read(self.path()).frame.index, 1)

    def test_what_a_killed_write_left_does_not_stay_or_stop_the_next(self):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, 'x')
        gone = subprocess.Popen([sys.executable, '-c', ''])
        gone.wait()
        left = [f'{path}.{gone.pid}.tmp', f'{path}.{os.getpid()}.tmp']
        kept = [f'{path}.{os.getppid()}.tmp', f'{path}.note.tmp', f'{path}y.{gone.pid}.tmp']
        for name in left + kept:
            with open(name, 'w') as fh:
                fh.write('half')
        frames.atomically(path, lambda fh: fh.write(b'whole'))
        with open(path, 'rb') as fh:
            self.assertEqual(fh.read(), b'whole')
        self.assertEqual(sorted(os.listdir(folder)), sorted(['x', *map(os.path.basename, kept)]))

    def test_a_clone_without_the_commit_of_the_source_is_said(self):
        oracle.require_history('HEAD')
        with self.assertRaisesRegex(SystemExit, 'history is missing'):
            oracle.require_history('0' * 40)

    def test_damaged_files_are_refused(self):
        frames.write(self.path(), self.straight[1], CONFIG, self.block)
        with np.load(self.path()) as z:
            entries = {n: z[n] for n in z.files}
        for name in ('u', 'bound', 'provenance'):
            np.savez(self.path('short.npz'), **{n: v for n, v in entries.items() if n != name})
            with self.subTest(name), self.assertRaisesRegex(frames.FrameError, f'no entry {name}'):
                frames.read(self.path('short.npz'))
        np.savez(self.path('obj.npz'), **{**entries, 'u': np.array([{}], dtype=object)})
        with self.assertRaisesRegex(frames.FrameError, 'allow_pickle'):
            frames.read(self.path('obj.npz'))
        with open(self.path(), 'rb') as fh:
            half = fh.read()[:2000]
        with open(self.path('cut.npz'), 'wb') as fh:
            fh.write(half)
        with self.assertRaisesRegex(frames.FrameError, 'cannot be read'):
            frames.read(self.path('cut.npz'))


class Vtu(Base):
    def test_read_back(self):
        rng = np.random.default_rng(1)
        k = len(self.mesh.area)
        for nodes in (3, 6, 10):                                  # P1, P2, P3
            u = rng.standard_normal((k, nodes, 5))
            vtu.write(self.path('a.vtu'), self.mesh, u, CONFIG, self.block)
            got = reader.read(self.path('a.vtu'))
            with self.subTest(nodes=nodes):
                for node in range(nodes):
                    for c in range(5):
                        np.testing.assert_array_equal(got[f'solutiondg.{node * 5 + c}'],
                                                      u[:, node, c])
                self.assertEqual(len([n for n in got if n.startswith('solutiondg.')]), nodes * 5)
                cells = got['connectivity'].reshape(-1, 3)
                np.testing.assert_array_equal(got['Position'][cells, 0], self.mesh.x)
                np.testing.assert_array_equal(got['Position'][cells, 1], self.mesh.y)
                np.testing.assert_array_equal(got['Position'][:, 2], 0)
                np.testing.assert_array_equal(got['offsets'], 3 * np.arange(1, k + 1))
                np.testing.assert_array_equal(got['types'], 5)

    def test_p1_nodes_through_deckrun(self):
        with mock.patch.dict(sys.modules, {'vtu': reader}), mock.patch.object(sys, 'path',
                                                                             list(sys.path)):
            deckrun = load('deckrun')
        u = np.asarray(self.straight[-1].u)
        vtu.write(self.path('a.vtu'), self.mesh, u, CONFIG, self.block)
        x, y, got = deckrun.nodal(reader.read(self.path('a.vtu')), range(5), neq=5)
        # deckrun lists node 0 of every cell, then node 1, then node 2
        np.testing.assert_array_equal(x.reshape(3, -1).T, np.asarray(self.disc.x))
        np.testing.assert_array_equal(y.reshape(3, -1).T, np.asarray(self.disc.y))
        for c in range(5):
            np.testing.assert_array_equal(got[c].reshape(3, -1).T, u[..., c])

    def test_carries_configuration_and_provenance(self):
        vtu.write(self.path('a.vtu'), self.mesh, self.u0, CONFIG, self.block)
        with open(self.path('a.vtu'), 'rb') as fh:
            comment = re.search(rb'<!-- apollo (.*?) -->', fh.read()).group(1)
        self.assertNotIn(b'--', comment)
        self.assertEqual(json.loads(comment),
                         {'configuration': CONFIG, 'provenance': self.block})

    def test_wrong_shapes_are_refused(self):
        for u in (self.u0[1:], self.u0[:, :2], self.u0[..., 0]):
            with self.assertRaisesRegex(ValueError, 'shape'):
                vtu.write(self.path('a.vtu'), self.mesh, u, CONFIG, self.block)
        self.assertEqual(os.listdir(self.dir), [])


class Restart(Base):
    def stored(self, index):
        frames.write(self.path(), self.straight[index], CONFIG, self.block)
        return self.path()

    def test_resumed_equals_straight_bit_for_bit(self):
        # the case is one in which dt depends on the state
        self.assertGreater(len({f.dt for f in self.straight[1:]}), 2)
        self.assertGreater(sum(f.refusals for f in self.straight), 0)
        for k in (0, 1, 2):
            resumed = list(frames.resume(self.stored(k), self.disc, self.gas, self.loop, CONFIG))
            self.assertEqual([f.index for f in resumed], list(range(k + 1, 4)))
            for got, want in zip(resumed, self.straight[k + 1:]):
                with self.subTest(start=k, frame=want.index):
                    np.testing.assert_array_equal(np.asarray(got.u), np.asarray(want.u))
                    self.assertEqual(dataclasses.replace(got, u=None),
                                     dataclasses.replace(want, u=None))

    def test_refusals(self):
        path = self.stored(1)
        other = dg.cubature(self.mesh, 2, (1,), 'jax')
        times = self.loop.times
        for why, disc, change, config in (
                ('hashes differ', self.disc, {}, {**CONFIG, 'rate': 31.0}),
                ('shape', other, {}, CONFIG),
                ('not one of the output times', self.disc, {'times': (0.0, 0.05, 0.12)}, CONFIG),
                ('number 2', self.disc, {'times': (0.0, 0.02) + times[1:]}, CONFIG),
                ('finished', self.disc, {'times': times[:2]}, CONFIG),
                ('integrator', self.disc, {'integrator': 'ssprk33'}, CONFIG),
                ('cfl', self.disc, {'cfl': 0.2}, CONFIG),
                ('positivity', self.disc, {'positivity': 'none'}, CONFIG),
                ('safety', self.disc, {'safety': 0.5}, CONFIG),
                ('fixed_dt', self.disc, {'fixed_dt': 0.001}, CONFIG)):
            with self.subTest(why), self.assertRaisesRegex(frames.RestartError, why):
                frames.resume(path, disc, self.gas, dataclasses.replace(self.loop, **change),
                              config)
        with self.assertRaisesRegex(ValueError, 'first'):
            next(driver.run(self.disc, self.gas, self.u0, self.loop, first=4))


if __name__ == '__main__':
    unittest.main()
