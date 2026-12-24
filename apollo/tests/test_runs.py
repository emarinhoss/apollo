"""The operations on runs, from Python and from the command line, and what each
of them refuses."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from apollo.config import estimate
from apollo.core import driver
from apollo.tests.test_problem import ROOT, configuration
from apollo.tools import cli, runs

PULSE = os.path.join(ROOT, 'maxwell', 'circularPulse')


def shell(*args):
    """(exit status, the JSON printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        status = cli.main([str(a) for a in args])
    return status, json.loads(out.getvalue())


class Case(unittest.TestCase):
    """A pulse on the deck's coarser mesh, 3 frames, already run once."""

    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.work)
        cls.source = cls.write(cls, 'pulse')
        cls.done = os.path.join(cls.work, 'done')
        cls.result = shell('run', cls.source, '--meshes', PULSE, '--out', cls.done)

    def write(self, name, change=lambda d: None):
        d = configuration('maxwell/circularPulse/circularPulse.pin').canonical()
        d.update(mesh='grid.msh', end=0.06, frames=3)
        change(d)
        path = os.path.join(self.work, name + '.json')
        with open(path, 'w') as fh:
            json.dump(d, fh)
        return path

    def folder(self):
        """A name for a new run, and copies of the finished one."""
        return os.path.join(tempfile.mkdtemp(dir=self.work), 'run')

    def copy(self):
        return shutil.copytree(self.done, self.folder())

    def refused(self, code, *args):
        with self.subTest(code=code, args=args[0]):
            status, said = shell(*args)
            self.assertEqual((status, said.get('refused')), (2, code), said)
            return said


class Operations(Case):
    def test_validate(self):
        status, said = shell('validate', os.path.join(PULSE, 'circularPulse.pin'))
        self.assertEqual((status, said['triangles'], said['unknowns']), (0, 4304, 103296))
        self.assertEqual(said['components'][:2], ['maxwell.Ex', 'maxwell.Ey'])
        self.assertTrue(any('rks2' in d for d in said['differences_from_the_cpp_solver']))

    def test_run_leaves_everything_needed(self):
        status, said = self.result
        self.assertEqual((status, said['status'], said['frames']), (0, 'finished', 4))
        self.assertEqual(said['score']['steps'], 1)
        self.assertEqual(set(os.listdir(self.done)), {
            'configuration.json', 'estimate.json', 'run.json', 'grid.msh',
            *(f'frame_{i:04d}.{e}' for i in range(4) for e in ('npz', 'vtu'))})
        with open(os.path.join(self.done, 'configuration.json')) as fh:
            self.assertEqual(json.load(fh), runs.read_configuration(self.source).canonical())

    def test_estimate(self):
        status, said = shell('estimate', self.source, '--meshes', PULSE)
        self.assertEqual((status, said['steps']), (0, self.result[1]['actual']['steps']))

    def test_an_interrupted_run_resumes_to_the_same_answer(self):
        folder = self.folder()
        write, n = runs.frames_.write, []

        def killed(*a):
            if len(n) == 2:
                raise KeyboardInterrupt
            n.append(write(*a))
        with mock.patch.object(runs.frames_, 'write', killed), self.assertRaises(KeyboardInterrupt):
            runs.run(self.source, folder, meshes=PULSE, vtu=False)
        self.assertEqual(shell('diagnose', folder)[1]['status'], 'running')
        status, said = shell('resume', folder)
        self.assertEqual((status, said['status'], said['resumed']), (0, 'finished', [1]))
        self.assertTrue(shell('compare', self.done, folder)[1]['identical'])

    def test_compare_against_a_known_difference(self):
        b = self.copy()
        path = os.path.join(b, 'frame_0003.npz')
        stored = runs.frames_.read(path)
        u = stored.frame.u.copy()
        u[..., 5] *= 1.5
        u[..., 2] += 0.25
        os.remove(path)
        runs.frames_.write(path, stored.frame.__class__(**{**vars(stored.frame), 'u': u}),
                           stored.configuration, stored.provenance)
        said = shell('compare', self.done, b)[1]
        self.assertFalse(said['identical'])
        c = said['components']
        for k in ('max_relative', 'l2_relative'):
            self.assertAlmostEqual(c['maxwell.Bz'][k], 0.5, delta=1e-12)
        self.assertAlmostEqual(c['maxwell.Ez']['max'], 0.25, delta=1e-12)
        area = shell('validate', self.source, '--meshes', PULSE)[1]
        self.assertEqual(area['triangles'], 224)
        d = runs._Run(self.done).problem().disc
        self.assertAlmostEqual(c['maxwell.Ez']['l2'],
                               0.25 * np.sqrt((d.cub_w * d.J).sum()), delta=1e-12)
        self.assertEqual(c['maxwell.Ex']['max'], 0)
        self.assertIsNone(c['maxwell.Ez']['max_relative'])
        self.assertTrue(shell('compare', self.done, b, '--frame', 1)[1]['identical'])

    def test_compare_names_what_was_changed(self):
        def change(d):
            d['equations'][0]['chi'] = 0.5
        b = self.folder()
        runs.run(self.write('chi', change), b, meshes=PULSE, vtu=False)
        self.assertEqual(shell('compare', self.done, b)[1]['changed_in_the_configuration'],
                         ['equations[0].chi'])

    def test_diagnose(self):
        status, said = shell('diagnose', self.done)
        self.assertEqual((status, said['status'], said['complete']), (0, 'finished', True))
        self.assertEqual([f['index'] for f in said['frames']], [0, 1, 2, 3])
        frame = runs._Run(self.done).frame(3)
        bz, p = frame.u[..., 5], runs._Run(self.done).problem()
        e = said['frames'][3]['components']['maxwell.Bz']
        self.assertEqual((e['min'], e['max']), (bz.min(), bz.max()))
        self.assertGreater(bz.max(), 0)
        at = np.isclose(p.disc.x, e['peak_at'][0]) & np.isclose(p.disc.y, e['peak_at'][1])
        self.assertAlmostEqual(np.abs(bz[at]).max(), np.abs(bz).max(), delta=0)
        self.assertAlmostEqual(e['integral'], (p.disc.J[..., 0] * p.disc.cub_w[..., 0] *
                                               (p.disc.V @ frame.u)[..., 5]).sum(), delta=1e-15)
        name = 'euler/isentropicVortex/isentropicVortex.pin'
        c = configuration(name).model_copy(update=dict(mesh='grid.msh', end=0.01))
        source, folder = os.path.join(self.work, 'v.json'), self.folder()
        with open(source, 'w') as fh:
            json.dump(c.canonical(), fh)
        runs.run(source, folder, meshes=os.path.join(ROOT, os.path.dirname(name)), vtu=False)
        fluid = runs.diagnose(folder)['frames'][0]['fluids']['euler']
        u = runs._Run(folder).frame(0).u
        self.assertEqual(fluid['min_density'], u[..., 0].min())
        self.assertAlmostEqual(fluid['min_pressure'], (0.4 * (u[..., 4] - (
            u[..., 1:4] ** 2).sum(axis=-1) / 2 / u[..., 0])).min(), delta=1e-14)


class Refusals(Case):
    """Every code in runs.CODES is provoked here; the last test counts them."""
    seen = set()

    def refused(self, code, *args):
        self.seen.add(code)
        return super().refused(code, *args)

    def test_sources(self):
        run = ('--meshes', PULSE)
        self.refused('missing_source', 'validate', os.path.join(self.work, 'no.pin'))
        self.refused('missing_source', 'validate', os.path.join(PULSE, 'grid.msh'))
        bad = os.path.join(self.work, 'bad.inp')
        with open(bad, 'w') as fh:
            fh.write('<warpx>\n Simulaton = a\n</warpx>\n')
        self.assertIn("did you mean 'Simulation'?", self.refused('invalid_deck', 'validate',
                                                                 bad)['message'])
        self.refused('missing_mesh', 'validate', self.source)
        text = os.path.join(self.work, 'text.msh')
        with open(text, 'w') as fh:
            fh.write('hello')
        self.refused('invalid_mesh', 'validate', self.write(
            't', lambda d: d.update(mesh='text.msh')))
        said = self.refused('unsupported', 'validate', os.path.join(
            ROOT, 'euler/eulerPulse/eulerCircularPulse.pin'))
        self.assertEqual((said['key'], said['value'], said['supported']),
                         ('Numerical_Flux', 'HLL', ['LF']))
        self.refused('inconsistent', 'validate', self.write(
            'i', lambda d: d['initial']['expressions'].pop()), *run)
        self.refused('inconsistent', 'validate', self.write(
            'n', lambda d: d['initial']['expressions'].__setitem__(0, '1/0')), *run)

    def test_configurations(self):
        def edit(f):
            return self.refused('invalid_configuration', 'validate', self.write('c', f))['message']
        self.assertIn("unknown key 'frame' at frame; did you mean 'frames'?",
                      edit(lambda d: d.update(frame=1)))
        self.assertIn("unknown key 'c_0'", edit(lambda d: d['equations'][0].update(c_0=1)))
        self.assertIn("Valid: kind, name, c0, chi, gamma",
                      edit(lambda d: d['equations'][0].update(c_0=1)))
        self.assertIn("did you mean 'phMaxwellEqn'?",
                      edit(lambda d: d['equations'][0].update(kind='phMaxwelEqn')))
        self.assertIn('frames: expected a whole number', edit(lambda d: d.update(frames=1.5)))
        self.assertIn('without a folder', edit(lambda d: d.update(mesh='../grid.msh')))
        path = os.path.join(self.work, 'twice.json')
        for text in ('{"a": 1, "a": 2}', '{', '[]'):
            with open(path, 'w') as fh:
                fh.write(text)
            self.refused('invalid_configuration', 'validate', path)

    def test_run(self):
        self.refused('folder_in_use', 'run', self.source, '--meshes', PULSE, '--out', self.done)
        new = self.folder()
        said = self.refused('over_budget', 'run', self.source, '--meshes', PULSE, '--out', new,
                            '--budget', '1e-6')
        self.assertGreater(said['estimated_seconds'], 1e-6)
        self.assertFalse(os.path.exists(new))
        with mock.patch.object(estimate, 'estimate', side_effect=estimate.EstimateError('x')):
            self.refused('no_estimate', 'estimate', self.source, '--meshes', PULSE)
        advance = driver._compiled

        def explode(integrator, steps):
            return lambda disc, system, u, *a: advance(integrator, steps)(
                disc, system, u, *a) * (np.nan if a[0] > 0.01 else 1)
        with mock.patch.object(driver, '_compiled', explode), mock.patch.object(
                runs, '_estimate', lambda p: mock.Mock(seconds=0)), mock.patch.object(
                runs.dataclasses, 'asdict', lambda e: {}):
            self.refused('run_failed', 'run', self.source, '--meshes', PULSE, '--out', new)
        said = runs.diagnose(new)
        self.assertEqual((said['status'], len(said['frames'])), ('failed', 2))
        self.assertIn('not finite', said['reason'])

    def test_folders(self):
        self.refused('not_a_run', 'diagnose', self.work)
        self.refused('cannot_resume', 'resume', self.done)
        for command in ('resume', 'diagnose'):
            a = self.copy()
            with open(os.path.join(a, 'grid.msh'), 'a') as fh:
                fh.write('\n')
            self.refused('not_a_run', command, a)
        a = self.copy()
        shutil.copy(self.write('other', lambda d: d.update(cfl=0.1)),
                    os.path.join(a, 'configuration.json'))
        self.refused('not_a_run', 'diagnose', a)
        os.remove(os.path.join(a, 'frame_0003.npz'))
        self.refused('cannot_resume', 'resume', a)
        for i in range(3):
            os.remove(os.path.join(a, f'frame_{i:04d}.npz'))
        self.refused('cannot_resume', 'resume', a)
        a = self.copy()
        with open(os.path.join(a, 'frame_0003.npz'), 'r+b') as fh:
            fh.truncate(1000)
        self.refused('missing_frame', 'diagnose', a)

    def test_comparisons(self):
        def other(name, change):
            folder = self.folder()
            runs.run(self.write(name, change), folder, meshes=PULSE, vtu=False)
            return folder
        self.refused('missing_frame', 'compare', self.done, self.done, '--frame', 9)
        self.refused('different_times', 'compare', self.done,
                     other('t', lambda d: d.update(end=0.05)))
        self.refused('different_orders', 'compare', self.done,
                     other('o', lambda d: d.update(order=2)))
        self.refused('different_components', 'compare', self.done,
                     other('n', lambda d: d['equations'][0].update(name='light')))
        a = self.copy()
        with open(os.path.join(a, 'grid.msh'), 'a') as fh:
            fh.write('\n')
        status = os.path.join(a, 'run.json')
        with open(status) as fh:
            data = json.load(fh)
        data['mesh_sha256'] = runs._sha256(os.path.join(a, 'grid.msh'))
        with open(status, 'w') as fh:
            json.dump(data, fh)
        self.refused('different_meshes', 'compare', self.done, a)

    def test_zz_every_code_was_seen(self):
        self.assertEqual(set(runs.CODES) - self.seen,
                         {'outside_root', 'over_limit'})      # test_server.py


if __name__ == '__main__':
    unittest.main()
