"""The operations on runs, from Python and from the command line, and what each
of them refuses."""

import contextlib
import dataclasses
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import jax
import numpy as np

from apollo.config import estimate, problem
from apollo.core import driver
from apollo.tests.test_io import load
from apollo.tests.test_problem import ROOT, configuration
from apollo.tools import cli, runs
from apollo.verify import column, units as comparison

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
        """A name for a new run. Brackets are for whoever uses it as a pattern."""
        return os.path.join(tempfile.mkdtemp(dir=self.work), 'run [1]')

    def keep(self, folder, last):
        """Take the frames after `last` away."""
        for i in range(last + 1, 4):
            os.remove(os.path.join(folder, f'frame_{i:04d}.npz'))
        return folder

    def record(self, folder, **changes):
        path = os.path.join(folder, 'run.json')
        with open(path) as fh:
            data = json.load(fh)
        with open(path, 'w') as fh:
            json.dump(dict(data, **changes), fh)
        return folder

    def rewrite(self, folder, change, **scalars):
        """Replace the last frame by one with a changed state."""
        path = os.path.join(folder, 'frame_0003.npz')
        stored = runs.frames_.read(path)
        u = stored.frame.u.copy()
        change(u)
        runs.frames_.write(path, type(stored.frame)(**{**vars(stored.frame), 'u': u, **scalars}),
                           stored.configuration, stored.provenance)
        return folder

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
            'configuration.json', 'estimate.json', 'run.json', 'grid.msh', '.lock',
            *(f'frame_{i:04d}.{e}' for i in range(4) for e in ('npz', 'vtu'))})
        with open(os.path.join(self.done, 'configuration.json')) as fh:
            self.assertEqual(json.load(fh), runs.read_configuration(self.source).canonical())

    def test_what_each_frame_took_and_the_memory(self):
        with open(os.path.join(self.done, 'run.json')) as fh:
            said = json.load(fh)
        self.assertEqual(len(said['frame_seconds']), 4)
        self.assertGreater(min(said['frame_seconds']), 0)
        self.assertAlmostEqual(sum(said['frame_seconds']), said['actual']['seconds'], delta=0.1)
        with open(os.path.join(self.done, 'estimate.json')) as fh:
            e = json.load(fh)
        self.assertEqual(said['memory']['estimated_bytes'], e['memory_bytes'])
        self.assertIn('device_peak_bytes', said['memory'])
        # scored without the compilation that the estimate had paid for
        self.assertTrue(said['actual']['after_estimate'])
        self.assertAlmostEqual(said['score']['seconds'], said['actual']['seconds'] / (
            e['seconds'] - e['first_loop_seconds']), delta=1e-12)
        self.assertGreater(e['first_loop_seconds'], 0)
        # a resumed run keeps the seconds of the frames it did not do again
        a = self.keep(self.copy(), 1)
        self.record(a, frame_seconds=[1.0, 2.0, 100.0])
        shell('resume', a)
        with open(os.path.join(a, 'run.json')) as fh:
            again = json.load(fh)['frame_seconds']
        self.assertEqual((len(again), again[:2]), (4, [1.0, 2.0]))
        self.assertLess(max(again[2:]), 50)

    def test_a_run_whose_cores_change_still_finishes(self):
        # taskset on a running process: what it did is kept, and only the score is not made
        folder, here = self.folder(), runs.costs.here
        said_of = iter((0, 1))
        with mock.patch.object(runs.costs, 'here', lambda u: (
                here(u)[0], here(u)[1] + next(said_of))):
            runs.run(self.source, folder, meshes=PULSE, vtu=False)
        with open(os.path.join(folder, 'run.json')) as fh:
            said = json.load(fh)
        self.assertEqual((said['status'], said['score'], len(said['frame_seconds'])),
                         ('finished', None, 4))
        self.assertIn('the estimate is for cores', said['not_scored'])

    def test_a_device_can_be_asked_for(self):
        folder = self.folder()
        said = shell('run', self.source, '--meshes', PULSE, '--out', folder, '--no-vtu',
                     '--device', 'cpu')[1]
        self.assertTrue(said['actual']['device'].startswith('cpu '))
        self.assertTrue(shell('compare', self.done, folder)[1]['identical'])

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
        self.assertNotIn('actual', said)
        self.assertEqual(said['actual_since_resume']['steps'],
                         self.result[1]['actual']['steps'] * 2 / 3)
        self.assertFalse([f for f in os.listdir(folder) if f.endswith('.vtu')])

    def test_a_run_resumed_twice_after_a_failure(self):
        folder = self.record(self.keep(self.copy(), 1), status='failed', reason='why', resumed=[0])
        said = shell('resume', folder, '--budget', 1000)[1]
        self.assertEqual(said['resumed'], [0, 1])
        self.assertNotIn('reason', said)

    def test_the_vtu_is_there_once_the_frame_is(self):
        """`resume` starts from the last .npz and would not write an older .vtu."""
        folder, write = self.folder(), runs.frames_.write

        def killed(path, *a):
            self.assertTrue(os.path.exists(path[:-4] + '.vtu'))
            write(path, *a)
        with mock.patch.object(runs.frames_, 'write', killed):
            runs.run(self.source, folder, meshes=PULSE)

    def test_the_notes_of_the_conversion_are_kept_with_the_run(self):
        name = 'advection/advection.pin'
        folder, pin = self.folder(), os.path.join(ROOT, name)
        with mock.patch.object(runs, '_go_on', side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            runs.run(pin, folder, vtu=False)
        with open(os.path.join(folder, 'run.json')) as fh:
            kept = json.load(fh)['notes']
        self.assertIn('<hyperbolic> sets filterOrder, which the C++ solver does not read', kept)
        self.assertEqual(kept, shell('validate', pin)[1]['notes'])

    def test_resume_holds_what_is_left_against_the_budget(self):
        """Two of three frames are left of a run estimated at 90 s."""
        whole = mock.Mock(seconds=90.0)
        with mock.patch.object(runs, '_estimate', return_value=whole):
            said = self.refused('over_budget', 'resume', self.keep(self.copy(), 1),
                                '--budget', '59')
            self.assertAlmostEqual(said['estimated_seconds'], 60, delta=1e-9)
            self.assertEqual(shell('resume', self.keep(self.copy(), 1), '--budget', '61')[0], 0)

    def test_the_peak_is_where_the_magnitude_is_largest(self):
        def change(u):
            u[..., 2] = 0.5
            u[11, 2, 2] = -2.0
        said = shell('diagnose', self.rewrite(self.copy(), change))[1]['frames'][3]
        d = runs._Run(self.done).problem().disc
        self.assertEqual(said['components']['maxwell.Ez']['peak_at'], [d.x[11, 2], d.y[11, 2]])

    def test_what_is_noted(self):
        name = 'advection/advection.pin'
        self.assertIn('<hyperbolic> sets filterOrder, which the C++ solver does not read',
                      shell('validate', os.path.join(ROOT, name))[1]['notes'])
        frames = [mock.Mock(steps=2, refusals=n, index=n, limited=n) for n in (1, 2)]
        p = mock.Mock()
        p.configuration.canonical.return_value = {'a': 1}
        with mock.patch.multiple(runs, provenance=mock.DEFAULT, frames_=mock.DEFAULT,
                                 costs=mock.DEFAULT) as m:
            m['costs'].here.return_value = 'd', 1
            done = runs._go_on(p, frames, self.work, False, {}, 0)[0]
            self.assertEqual(done['limited'], 3)
            self.assertEqual(m['costs'].Actual.call_args.args[3:5], (4, 3))

    def test_compare_against_a_known_difference(self):
        b = self.copy()

        def change(u):
            u[..., 5] *= 1.5
            u[..., 2] -= 0.25
        self.rewrite(b, change)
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

    def test_compare_calls_identical_only_what_is(self):
        """One value of 5376 changed by its last bit, or by less than any
        tolerance would see, in a component that is zero otherwise."""
        def last_bit(u):
            at = np.unravel_index(np.abs(u[..., 5]).argmax(), u.shape[:2])
            u[at + (5,)] = np.nextafter(u[at + (5,)], np.inf)

        def tiny(u):
            u[7, 1, 2] += 1e-300
        self.assertIs(shell('compare', self.done, self.copy())[1]['identical'], True)
        for change, n in ((last_bit, 'maxwell.Bz'), (tiny, 'maxwell.Ez')):
            with self.subTest(change.__name__):
                b = self.rewrite(self.copy(), change)
                for pair in ((self.done, b), (b, self.done)):
                    said = shell('compare', *pair)[1]
                    self.assertIs(said['identical'], False)
                    self.assertEqual([k for k, c in said['components'].items() if c['max'] > 0], [n])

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
        self.assertEqual([f['refusals'] for f in said['frames']], [0] * 4)
        a = self.rewrite(self.copy(), lambda u: None, refusals=5)
        self.assertEqual(shell('diagnose', a)[1]['frames'][3]['refusals'], 5)
        self.assertFalse(shell('diagnose', self.keep(a, 2))[1]['complete'])
        a = self.copy()
        os.remove(os.path.join(a, 'frame_0001.npz'))
        self.assertFalse(shell('diagnose', a)[1]['complete'])
        name = 'euler/isentropicVortex/isentropicVortex.pin'
        c = configuration(name).model_copy(update=dict(mesh='grid.msh', end=0.01))
        source, folder = os.path.join(self.work, 'v.json'), self.folder()
        with open(source, 'w') as fh:
            json.dump(c.canonical(), fh)
        runs.run(source, folder, meshes=os.path.join(ROOT, os.path.dirname(name)), vtu=False)
        fluids = runs.diagnose(folder)['frames'][0]['fluids']
        fluid = fluids['euler']
        u = runs._Run(folder).frame(0).u
        self.assertEqual(fluid['min_density'], u[..., 0].min())
        self.assertAlmostEqual(fluid['min_pressure'], (0.4 * (u[..., 4] - (
            u[..., 1:4] ** 2).sum(axis=-1) / 2 / u[..., 0])).min(), delta=1e-14)


    def test_every_fluid_is_diagnosed(self):
        c = configuration('multifluid/rmf_frc/antenna/vacuum.pin')
        p = problem.build(c, os.path.join(ROOT, 'multifluid/rmf_frc/antenna'), 'numpy')
        run = mock.Mock(indices=[0], status={'status': 'x'}, folder='f')
        run.problem.return_value = p
        run.frame.return_value = mock.Mock(u=p.u0, t=0.0)
        with mock.patch.object(runs, '_Run', return_value=run):
            fluids = runs.diagnose('f')['frames'][0]['fluids']
        self.assertEqual(set(fluids), {'eulerElc', 'eulerIon'})
        self.assertEqual(fluids['eulerIon']['min_density'], p.u0[..., 5].min())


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
            fh.write('$MeshFormat\n2.2 0 8\n')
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
        self.refused('inconsistent', 'validate', self.write(
            's', lambda d: d.update(end=float(np.nextafter(0, 1)))), *run)
        c = configuration('euler/isentropicVortex/isentropicVortex.pin').canonical()
        c['initial']['expressions'][0] = '-1'
        path = os.path.join(self.work, 'negative.json')
        with open(path, 'w') as fh:
            json.dump(c, fh)
        self.assertIn('not admissible', self.refused(
            'inconsistent', 'validate', path, '--meshes',
            os.path.join(ROOT, 'euler/isentropicVortex'))['message'])
        with open(bad, 'wb') as fh:
            fh.write(b'<warpx>\xe9')
        self.refused('invalid_deck', 'validate', bad)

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
        self.assertIn("did you mean 'constants'?", edit(
            lambda d: d['initial'].update(constant={})))
        wall = {'kind': 'eulerWallBC', 'name': 'w'}
        gas = {'kind': 'eulerEqn', 'name': 'g', 'gas_gama': 1.4}

        def limited(d, **k):
            d.update(limiters=[{'kind': 'tuAliabadiLimiter', 'name': 'l', 'Equations': [
                dict(gas, **k)], 'boundaryConditions': ['w']}], boundaries=[wall])
        self.assertIn("did you mean 'gas_gamma'?", edit(limited))
        self.assertIn("'eulerEq' at", edit(lambda d: limited(d, kind='eulerEq')))
        self.assertIn("did you mean 'InpRange'?", edit(lambda d: d.update(integrals=[
            {'kind': 'MagneticFlux', 'name': 'f', 'InpRnge': [1], 'OutRange': [1]}])))
        self.assertIn('frames: expected a whole number', edit(lambda d: d.update(frames=1.5)))
        self.assertIn('without a folder', edit(lambda d: d.update(mesh='../grid.msh')))
        with open(self.source) as fh:
            text = fh.read()
        path = os.path.join(self.work, 'twice.json')
        with open(path, 'w') as fh:
            fh.write(text[:-1] + ', "cfl": 0.1}')       # valid but for that
        self.assertIn("the key 'cfl' is given twice", self.refused(
            'invalid_configuration', 'validate', path)['message'])
        for text in ('{"a": 1, "a": 2}', '{', '[]', '[' * 100000):
            with open(path, 'w') as fh:
                fh.write(text)
            self.refused('invalid_configuration', 'validate', path)

    def test_run(self):
        self.refused('folder_in_use', 'run', self.source, '--meshes', PULSE, '--out', self.done)
        for budget in ('nan', '0', '-inf'):
            self.refused('invalid_budget', 'run', self.source, '--meshes', PULSE, '--out',
                         self.folder(), '--budget=' + budget)
            self.refused('invalid_budget', 'resume', self.done, '--budget=' + budget)
        self.refused('over_budget', 'resume', self.keep(self.copy(), 1), '--budget', '1e-6')
        self.refused('cannot_write', 'run', self.source, '--meshes', PULSE, '--out',
                     '/proc/nothing/run')
        self.refused('folder_in_use', 'run', self.source, '--meshes', PULSE, '--out', self.source)
        with mock.patch.object(runs.provenance, 'gather',
                               side_effect=runs.provenance.ProvenanceError('no git')):
            new = self.folder()
            self.refused('no_provenance', 'run', self.source, '--meshes', PULSE, '--out', new)
            self.assertFalse(os.path.exists(new))
            self.refused('no_provenance', 'resume', self.keep(self.copy(), 1))
        with mock.patch.object(runs.frames_, 'write', side_effect=OSError('disk full')):
            self.refused('cannot_write', 'run', self.source, '--meshes', PULSE, '--out', new)
        new = self.folder()
        said = self.refused('over_budget', 'run', self.source, '--meshes', PULSE, '--out', new,
                            '--budget', '1e-6')
        self.assertGreater(said['estimated_seconds'], 1e-6)
        self.assertFalse(os.path.exists(new))
        with mock.patch.object(estimate, 'estimate', side_effect=estimate.EstimateError('x')):
            self.refused('no_estimate', 'estimate', self.source, '--meshes', PULSE)
        advance = driver._compiled

        def explode(integrator, steps=None, limited=False):
            return lambda disc, system, u, *a: advance(integrator, steps, limited)(
                disc, system, u, *a) * (np.nan if a[0] > 0.01 else 1)
        with mock.patch.object(driver, '_compiled', explode), mock.patch.object(
                runs, '_estimate', lambda p: estimate.Estimate(
                    'h', 'd', 1, 1, True, 'm', 1.0, 1, 1.0, 0.0)):
            self.refused('run_failed', 'run', self.source, '--meshes', PULSE, '--out', new)
        said = runs.diagnose(new)
        self.assertEqual((said['status'], len(said['frames'])), ('failed', 2))
        self.assertIn('not finite', said['reason'])

    def test_no_other_device_and_no_other_precision(self):
        """A GPU that is not there is never replaced by the CPU."""
        devices = jax.devices

        def no_gpu(platform=None):
            if platform == 'gpu':
                raise RuntimeError("Unknown backend: 'gpu' requested")
            return devices(platform)
        new, left = self.folder(), self.keep(self.copy(), 1)
        with mock.patch.object(jax, 'devices', no_gpu):
            for args in (('run', self.source, '--meshes', PULSE, '--out', new),
                         ('estimate', self.source, '--meshes', PULSE), ('resume', left)):
                said = self.refused('no_such_device', *args, '--device', 'gpu')
                self.assertIn('no gpu is visible to JAX', said['message'])
        self.assertFalse(os.path.exists(new))
        self.assertEqual(runs._Run(left).indices, [0, 1])
        build = problem.build

        def single(*a):
            p = build(*a)
            return dataclasses.replace(p, disc=dataclasses.replace(
                p.disc, inv_mass=p.disc.inv_mass.astype(np.float32)))
        with mock.patch.object(problem, 'build', single):
            for args in (('run', self.source, '--meshes', PULSE, '--out', new),
                         ('estimate', self.source, '--meshes', PULSE), ('resume', left)):
                self.assertIn('inv_mass', self.refused('not_double', *args)['message'])
        self.assertFalse(os.path.exists(new))

    def test_a_refused_run_leaves_the_folder_as_it_was(self):
        def listing(folder):
            return {n: os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder)}
        for files, code, more in (
                ({'notes.txt': 'mine'}, 'folder_in_use', ()),
                ({'notes.txt': 'mine', '.lock': 'pid 4711'}, 'folder_in_use', ()),
                ({}, 'over_budget', ('--budget', '1e-6')),
                ({'.lock': 'pid 4711'}, 'over_budget', ('--budget', '1e-6'))):
            folder = self.folder()
            os.mkdir(folder)
            for n, text in files.items():
                with open(os.path.join(folder, n), 'w') as fh:
                    fh.write(text)
            before = listing(folder)
            self.refused(code, 'run', self.source, '--meshes', PULSE, '--out', folder, *more)
            with self.subTest(files=files):
                self.assertEqual(listing(folder), before)

    def test_two_at_once_in_one_folder(self):
        a = self.keep(self.copy(), 1)
        with runs._claimed(a):
            self.refused('folder_in_use', 'resume', a)
        empty = self.folder()
        os.mkdir(empty)
        with runs._claimed(empty):
            self.refused('folder_in_use', 'run', self.source, '--meshes', PULSE, '--out', empty)
        self.assertEqual(os.listdir(empty), ['.lock'])
        self.assertEqual(shell('resume', a)[0], 0)

    def test_folders(self):
        self.refused('not_a_run', 'diagnose', self.work)
        self.refused('cannot_resume', 'resume', self.done)
        for command in ('resume', 'diagnose'):
            a = self.copy()
            with open(os.path.join(a, 'grid.msh'), 'a') as fh:
                fh.write('\n')
            self.refused('not_a_run', command, a)
        self.refused('not_a_run', 'diagnose', self.record(self.copy(), vtu='yes'))
        a = self.copy()
        os.replace(os.path.join(a, 'frame_0002.npz'), os.path.join(a, 'frame_0003.npz'))
        self.refused('not_a_run', 'diagnose', a)
        for text in ('', '[]', '{}'):
            with open(os.path.join(a, 'run.json'), 'w') as fh:
                fh.write(text)
            self.refused('not_a_run', 'resume', a)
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
        self.refused('different_times', 'compare', self.done,
                     other('u', lambda d: d.update(end=0.060001)))
        self.refused('different_orders', 'compare', self.done,
                     other('o', lambda d: d.update(order=2)))
        self.refused('different_components', 'compare', self.done,
                     other('n', lambda d: d['equations'][0].update(name='light')))
        a = self.copy()
        with open(os.path.join(a, 'grid.msh'), 'a') as fh:
            fh.write('\n')
        self.record(a, mesh_sha256=runs._sha256(os.path.join(a, 'grid.msh')))
        self.refused('different_meshes', 'compare', self.done, a)

    def test_zz_every_code_was_seen(self):
        self.assertEqual(set(runs.CODES) - self.seen,
                         {'outside_root', 'over_limit'})      # test_server.py


class WithReferences(unittest.TestCase):
    """The column at 30 G with reference values (specs/002-normalized-multifluid, N04): 4 frames
    of 65 steps, as a run, as a run stopped after frame 2 and resumed, and without them."""

    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.work)
        c = comparison.the_column(cls.work).model_copy(update=dict(end=5e-8, frames=4))
        cls.c, cls.folder = c, {}
        for name, made in (('with', c), ('without', problem.in_si(c))):
            source = os.path.join(cls.work, name + '.json')
            with open(source, 'w') as fh:
                json.dump(made.canonical(), fh)
            cls.folder[name] = os.path.join(cls.work, name)
            runs.run(source, cls.folder[name], meshes=cls.work)
        cls.folder['resumed'] = shutil.copytree(cls.folder['with'], os.path.join(cls.work, 'resumed'))
        for i in (3, 4):
            for end in ('npz', 'vtu'):
                os.remove(os.path.join(cls.folder['resumed'], f'frame_{i:04d}.{end}'))
        runs.resume(cls.folder['resumed'])

    def frames(self, name):
        return [runs.frames_.read(os.path.join(self.folder[name], f'frame_{i:04d}.npz')) for i in range(5)]

    def test_a_resumed_run_is_the_same_bit_for_bit(self):
        for a, b in zip(self.frames('with'), self.frames('resumed')):
            np.testing.assert_array_equal(a.frame.u, b.frame.u)
            for f in dataclasses.fields(driver.Frame):
                if f.name != 'u':
                    self.assertEqual(getattr(a.frame, f.name), getattr(b.frame, f.name), f.name)

    def test_the_frames_are_in_si_and_hold_the_configuration_given(self):
        for i, (a, b) in enumerate(zip(self.frames('with'), self.frames('without'))):
            self.assertEqual(a.configuration, self.c.canonical())
            self.assertEqual((a.frame.t, a.frame.steps), (b.frame.t, 65 if i else 0))
            self.assertEqual(b.frame.steps, a.frame.steps)
            for key in ('dt', 'last_dt', 'bound'):
                self.assertAlmostEqual(getattr(a.frame, key) * 1e10, getattr(b.frame, key) * 1e10, 11)

    @staticmethod
    def apart(run, other):
        """([frame, component] the largest difference, the largest value of `other`)."""
        return (np.array([np.abs(a - b).max(axis=(0, 1)) for a, b in zip(run, other)]),
                np.array([np.abs(b).max(axis=(0, 1)) for b in other]))

    def test_the_frames_are_those_of_the_run_in_si(self):
        """Each component to 1e-11 of its largest value in the run. And at every frame, over the
        largest value there, to ten times what the last bit of the initial state makes of the run
        in SI: at the first frame the drive has hardly begun, and the momenta are what cancels."""
        run, si = ([f.frame.u for f in self.frames(n)] for n in ('with', 'without'))
        off, size = self.apart(run, si)
        most = size.max(axis=0)
        self.assertGreaterEqual((most > 0).sum(), 17)           # all but phi, which this column does not have
        self.assertTrue((off <= 1e-11 * most).all(), off / np.where(most > 0, most, 1))

        p = problem.build(problem.in_si(self.c), self.work)
        signs = np.random.default_rng(0).choice([-1, 1], p.u0.shape)
        moved = np.where(p.u0 == 0, 0, np.nextafter(p.u0, signs * np.inf))
        control, _ = self.apart([np.asarray(f.u) for f in p.run(moved)], si)
        ours, theirs = ((d / np.where(size > 0, size, 1)).max(axis=1) for d in (off, control))
        print('\nwith references, over the run:', *(f'{v:.1e}' for v in (off / np.where(most > 0, most, 1)).max(axis=1)),
              '\n                   by frame:', *(f'{v:.1e}' for v in ours),
              '\none ulp in SI,     by frame:', *(f'{v:.1e}' for v in theirs), file=sys.stderr)
        self.assertTrue((theirs > 0).all())
        self.assertTrue((ours <= 10 * theirs).all(), (ours, theirs))

    def test_the_vtu_is_in_si_on_the_mesh_of_the_file(self):
        reader = load('vtu')
        a, b = (reader.read(os.path.join(self.folder[n], 'frame_0004.vtu')) for n in ('with', 'without'))
        u = self.frames('with')[4].frame.u
        np.testing.assert_array_equal(a['Position'], b['Position'])
        for i in (0, 4, 15, 17):
            np.testing.assert_array_equal(a[f'solutiondg.{i}'], u[:, 0, i])

    def table(self, *args):
        out = io.StringIO()
        with mock.patch('sys.argv', ['column', *args]), contextlib.redirect_stdout(out):
            column.main()
        return out.getvalue().splitlines()

    def test_the_readers_of_the_column_say_the_same(self):
        said, want = (self.table('table', self.folder[n]) for n in ('with', 'without'))
        self.assertEqual(len(want), 5)
        self.assertEqual(said, want)
        apart = [json.loads(r) for r in self.table('against', self.folder['with'], '--other', self.folder['without'])]
        self.assertEqual(len(apart), 4)
        for r in apart:
            self.assertEqual(r['differ_in'], ['references'])
            self.assertLess(abs(r['well_G'] - r['other_well_G']), 1e-9)
            self.assertLess(r['transverse_field_rms'], 1e-11)

    def test_the_operations_that_read_a_run(self):
        a, b = (runs.diagnose(self.folder[n])['frames'][-1] for n in ('with', 'without'))
        for fluid in a['fluids']:
            for key, v in a['fluids'][fluid].items():
                self.assertAlmostEqual(v / b['fluids'][fluid][key], 1.0, 10)
        for name, v in a['components'].items():
            self.assertLess(np.hypot(*v['peak_at']), column.RADIUS * 1.001)
        said = runs.compare(self.folder['with'], self.folder['without'])
        self.assertEqual(said['changed_in_the_configuration'], ['references'])
        self.assertLess(max(v['max_relative'] or 0 for v in said['components'].values()), 1e-11)


if __name__ == '__main__':
    unittest.main()
