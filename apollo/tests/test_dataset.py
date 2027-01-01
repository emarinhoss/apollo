"""A dataset of a sweep: resumed byte for byte, complete or refused, and every member in it (T502)."""

import contextlib
import copy
import functools
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from apollo.config import parameters
from apollo.core import backend
from apollo.io import frames, provenance
from apollo.sweep import batch, column, dataset
from apollo.verify.oracle import REPO
from apollo.tests import test_sweep

jnp = backend.get('jax')
# the vortex: at gammas 1.2 to 1.9 the least density stays above 0.34 but for 1.2 at frame 2;
# a gamma of 0.5 leaves no pressure, and the member fails at its start
MEMBERS = [[1.4], [1.9], [0.5], [1.2], [1.5]]
RULE = {'least_density': [0.34, None]}


def observe(p):
    def look(f):
        return {'least_density': float(np.asarray(f.u)[..., 0].min())}
    return look


@functools.cache
def planned():
    """A plan of the vortex with three batches, never run: copies of it are."""
    c, folder, _ = test_sweep.vortex_case()
    work = os.path.join(tempfile.mkdtemp(), 'planned')
    dataset.make_plan(work, c, os.path.join(folder, c.mesh), list(test_sweep.VORTEX), MEMBERS, 2, RULE, 'test')
    return work


def copy_of_the_plan():
    work = os.path.join(tempfile.mkdtemp(), 'sweep')
    shutil.copytree(planned(), work)
    return work


@functools.cache
def done():
    work = copy_of_the_plan()
    return work, dataset.run(work, observe, 'test')


def bytes_of(folder):
    with open(os.path.join(folder, dataset.DATASET), 'rb') as fh:
        return fh.read()


class Rows(unittest.TestCase):
    def test_every_member_has_a_row_that_says_what_became_of_it(self):
        work, rows = done()
        rows = sorted(rows, key=lambda r: r['member'])
        self.assertEqual([r['member'] for r in rows], [0, 1, 2, 3, 4])
        self.assertEqual([r['status'] for r in rows], ['sound', 'sound', 'failed', 'unsound', 'sound'])
        sound, _, gone, broken, _ = rows
        self.assertEqual((broken['unsound_from'], broken['sound_to'], broken['broke']), (2, 1, ['least_density']))
        self.assertEqual(len(broken['frames']['t']), 3, 'its frames end with the one that broke the rule, here the last')
        self.assertEqual((sound['unsound_from'], sound['sound_to'], sound['broke'], sound['failed']),
                         (None, 2, [], None))
        self.assertEqual((gone['sound_to'], gone['unsound_from'], gone['failed']['frame']), (None, None, 0))
        self.assertIn('not admissible', gone['failed']['reason'])
        self.assertEqual((gone['frames'], gone['steps'], gone['ranges']), ({}, 0, {}))

    def test_what_a_row_holds(self):
        work, rows = done()
        plan = dataset.read_plan(work)
        by = {r['member']: r for r in rows}
        r = by[3]
        self.assertEqual(sorted(r), sorted(dataset.ROW))
        self.assertEqual(r['values'], {'euler.gas_gamma': 1.2})
        self.assertEqual(r['batch'], {'number': 1, 'members': [2, 3]})
        self.assertEqual(r['mesh_sha256'], provenance.sha256(os.path.join(work, plan['configuration']['mesh'])))
        self.assertEqual(r['rule'], RULE)
        provenance.require_complete(r['provenance'])
        c = test_sweep.vortex_case()[0]
        self.assertEqual(r['provenance']['configuration_hash'],
                         parameters.written(c, ['euler.gas_gamma'], [1.2]).hash())
        self.assertEqual(r['provenance']['date'], plan['provenance']['date'])
        f = r['frames']
        self.assertEqual(sorted(f), ['least_density', 'limited', 'refusals', 'steps', 't'])
        self.assertEqual((f['steps'], f['t']), ([0, 4, 4], [0.0, 0.05, 0.1]))
        self.assertEqual((r['steps'], r['limited'], r['refusals']), (8, 0, 0))
        self.assertEqual(r['ranges'], {k: [min(f[k]), max(f[k])] for k in ('least_density', 'limited', 'refusals')})
        with open(os.path.join(work, dataset.LOG)) as fh:
            said = [json.loads(line) for line in fh]
        self.assertEqual([s['batch'] for s in said], [0, 1, 2])
        self.assertTrue(all(s['ended'] >= s['began'] for s in said))
        self.assertEqual(dataset.read(work), rows)

    def test_a_row_that_is_not_complete_is_refused(self):
        work, rows = done()
        plan = dataset.read_plan(work)
        good = [r for r in rows if r['member'] == 0][0]
        dataset.require_row(good, plan, 0)

        def without(*path):
            r = copy.deepcopy(good)
            d = r
            for k in path[:-1]:
                d = d[k]
            del d[path[-1]]
            return r
        cases = [without(k) for k in dataset.ROW]
        cases += [without('provenance', k) for k in provenance.FIELDS]
        cases += [without('provenance', 'versions', k) for k in provenance.VERSIONS]
        for key, value in (('mesh_sha256', ''), ('batch', {'number': 0, 'members': [0]}), ('batch', None),
                           ('member', 7), ('status', 'fine'), ('rule', {}), ('values', {'euler.gas_gamma': 1.3})):
            cases.append(dict(good, **{key: value}))
        for key in dataset.PINNED:
            cases.append(dict(good, provenance=dict(good['provenance'], **{key: 'other'})))
        cases.append(dict(good, provenance=dict(good['provenance'], configuration_hash='0' * 64)))
        for k, r in enumerate(cases):
            with self.subTest(k), self.assertRaises(dataset.RowRefused):
                dataset.require_row(r, plan, 0)

    def test_a_row_in_the_dataset_is_held_when_it_is_read(self):
        work = copy_of_the_plan()
        rows = done()[1]
        path = os.path.join(work, dataset.DATASET)
        for case, change in (('no hash', lambda r: r['provenance'].pop('configuration_hash')),
                             ('no batch', lambda r: r.pop('batch')),
                             ('a member left out', None)):
            with self.subTest(case):
                some = copy.deepcopy(rows)
                if change:
                    change(some[1])
                else:
                    del some[1]
                with open(path, 'w') as fh:
                    fh.write(''.join(map(dataset._line, some)))
                with self.assertRaises(dataset.RowRefused):
                    dataset.read(work)


def seen(*frames):
    """Frames as `look` and the sweep keep them, from (least density, limited, refusals)."""
    return [dict(least_density=d, limited=n, refusals=r, steps=4 if i else 0, t=0.05 * i)
            for i, (d, n, r) in enumerate(frames)]


class Itself(unittest.TestCase):
    """What a row says of its member is what its frames say (gates/G5.md 3.7, 3.12, 3.15)."""

    def row(self, frames, failed=None):
        work, _ = done()
        plan = dataset.read_plan(work)
        return dataset.row(plan, 0, 0, frames, failed, dict(plan['provenance']))

    def test_the_first_frame_outside_the_rule_the_start_and_the_totals(self):
        r = self.row(seen((0.5, 0, 0), (0.3, 0, 0), (0.2, 0, 0)))
        self.assertEqual((r['status'], r['unsound_from'], r['sound_to']), ('unsound', 1, 0))
        r = self.row(seen((0.1, 0, 0), (0.5, 0, 0), (0.5, 0, 0)))
        self.assertEqual((r['status'], r['unsound_from'], r['sound_to']), ('sound', None, 2))
        r = self.row(seen((0.5, 0, 0), (0.5, 2, 1), (0.5, 3, 1)))
        self.assertEqual((r['limited'], r['refusals']), (5, 2))
        r = self.row(seen((0.5, 0, 0), (0.5, 0, 1)), batch.Failure(2, 0.1, 6, 'gave up'))
        self.assertEqual((r['status'], r['refusals']), ('failed', 7))

    def test_what_a_row_says_twice_is_held(self):
        work, rows = done()
        plan = dataset.read_plan(work)
        by = {r['member']: r for r in rows}

        def altered(member, change):
            r = copy.deepcopy(by[member])
            change(r)
            with self.assertRaises(dataset.SweepError):
                dataset.require_row(r, plan, r['batch']['number'])
        altered(3, lambda r: r.update(status='sound'))
        altered(3, lambda r: r.update(status='sound', unsound_from=None, sound_to=2, broke=[]))
        altered(3, lambda r: r.update(unsound_from=1, sound_to=0))
        altered(2, lambda r: r.update(status='sound', failed=None))
        altered(0, lambda r: r.update(status='failed'))
        altered(3, lambda r: r['frames']['least_density'].__setitem__(2, 0.9))
        altered(0, lambda r: r.update(steps=r['steps'] + 100))
        altered(0, lambda r: r['ranges'].update(least_density=[0.0, 9.0]))
        altered(0, lambda r: r.update(frames={k: v[:-1] for k, v in r['frames'].items()}))
        altered(0, lambda r: r.update(frames={}))
        altered(0, lambda r: r['frames'].update(t=r['frames']['t'][:-1]))

    def test_a_frame_after_the_first_outside_the_rule_is_refused(self):
        work, _ = done()
        plan = dataset.read_plan(work)
        r = self.row(seen((0.5, 0, 0), (0.3, 0, 0), (0.5, 0, 0)))
        self.assertEqual(r['unsound_from'], 1)                      # it says so, and is otherwise itself
        with self.assertRaisesRegex(dataset.RowRefused, 'after its first frame outside'):
            dataset.require_row(r, plan, 0)

    def test_each_pinned_key_that_is_complete_and_not_the_plans(self):
        work, rows = done()
        plan = dataset.read_plan(work)
        good = next(r for r in rows if r['member'] == 0)
        other = dict(commit='0' * 40, device='gpu x', driver='1.2.3', precision='float32',
                     versions=dict(plan['provenance']['versions'], numpy='0.0.1'), date='2000-01-01T00:00:00+00:00')
        self.assertEqual(sorted(other), sorted(dataset.PINNED))
        for key, value in other.items():
            with self.subTest(key):
                r = dict(good, provenance=dict(good['provenance'], **{key: value}))
                provenance.require_complete(r['provenance'])
                with self.assertRaisesRegex(dataset.RowRefused, f'its {key} is not'):
                    dataset.require_row(r, plan, 0)

    def test_a_plan_whose_batches_leave_a_member_out(self):
        folder = copy_of_the_plan()
        plan = dataset.read_plan(folder)
        plan['batches'] = plan['batches'][:-1]
        with open(os.path.join(folder, dataset.PLAN), 'w') as fh:
            json.dump(plan, fh)
        with self.assertRaisesRegex(dataset.SweepError, 'every member once'):
            dataset.read_plan(folder)

    def test_a_batch_is_put_there_whole(self):
        folder = copy_of_the_plan()

        def stopped(*a):
            raise KeyboardInterrupt
        with mock.patch.object(frames.os, 'replace', stopped), self.assertRaises(KeyboardInterrupt):
            dataset.run(folder, observe, 'test')
        self.assertEqual([n for n in os.listdir(folder) if n.startswith('batch')], [])


class Ruled(unittest.TestCase):
    """A member leaves the rule before the last frame: gamma 1.9 at frame 2 of 4, above 0.38."""

    @staticmethod
    def sweep(size, members, rule, observe_=observe):
        c, folder, _ = test_sweep.vortex_case()
        c = c.model_copy(update=dict(end=0.2, frames=4))
        work = os.path.join(tempfile.mkdtemp(), 's')
        dataset.make_plan(work, c, os.path.join(folder, c.mesh), list(test_sweep.VORTEX), members, size, rule, 'test')
        return work, dataset.run(work, observe_, 'test')

    def test_its_row_ends_there_and_is_the_same_from_a_batch_of_one(self):
        rule = {'least_density': [0.33, 0.38], 'refusals': [None, 0]}
        together, alone_ = self.sweep(2, [[1.4], [1.9]], rule), self.sweep(1, [[1.4], [1.9]], rule)
        r = together[1][1]
        self.assertEqual((r['status'], r['unsound_from'], r['sound_to'], r['broke']),
                         ('unsound', 2, 1, ['least_density']))
        self.assertEqual((len(r['frames']['t']), r['steps']), (3, 12))
        self.assertEqual(len(together[1][0]['frames']['t']), 5)
        for a, b in zip(together[1], alone_[1]):
            self.assertEqual({k: v for k, v in a.items() if k not in ('batch', 'provenance')},
                             {k: v for k, v in b.items() if k not in ('batch', 'provenance')})

    def test_a_number_that_is_not_finite_is_a_row_and_the_sweep_goes_on(self):
        for bad in (float('nan'), float('inf')):
            def observe_(p, bad=bad):
                def look(f):
                    gamma_19 = float(np.asarray(f.u)[..., 0].min()) > 0.38      # gamma 1.9 from frame 2
                    return {'least_density': 0.35, 'other': bad if gamma_19 else 1.0}
                return look
            with self.subTest(bad=bad):
                work, rows = self.sweep(1, [[1.9], [1.4]], {'least_density': [0.34, None]}, observe_)
                self.assertEqual((rows[0]['status'], rows[0]['unsound_from'], rows[0]['broke']),
                                 ('unsound', 2, ['other']))
                self.assertEqual(rows[0]['frames']['other'], [1.0, 1.0, None])
                self.assertEqual(rows[1]['status'], 'sound')
                self.assertEqual(dataset.read(work), rows)

    def test_a_rule_the_observer_cannot_answer_is_refused_before_a_batch(self):
        c, folder, _ = test_sweep.vortex_case()
        work = os.path.join(tempfile.mkdtemp(), 's')
        dataset.make_plan(work, c, os.path.join(folder, c.mesh), list(test_sweep.VORTEX), [[1.4]], 1,
                          {'greatest_density': [None, 2.0]}, 'test')
        with mock.patch.object(batch, 'run', side_effect=AssertionError('a batch was computed')), \
                self.assertRaisesRegex(dataset.SweepError, 'greatest_density'):
            dataset.run(work, observe, 'test')


class Resumed(unittest.TestCase):
    def test_a_sweep_stopped_between_batches_gives_the_same_bytes(self):
        work = copy_of_the_plan()

        class Stop(Exception):
            pass

        def stop(number, of, seconds):
            raise Stop
        with self.assertRaises(Stop):
            dataset.run(work, observe, 'test', stop)
        self.assertEqual(sorted(n for n in os.listdir(work) if n.startswith('batch')), ['batch_0000.jsonl'])
        self.assertFalse(os.path.exists(os.path.join(work, dataset.DATASET)))
        with self.assertRaisesRegex(dataset.SweepError, 'not finished'):
            dataset.read(work)
        dataset.run(work, observe, 'test')
        self.assertEqual(bytes_of(work), bytes_of(done()[0]))

    def test_a_batch_that_is_written_is_not_run_again_but_is_held(self):
        work = copy_of_the_plan()
        shutil.copy(os.path.join(done()[0], 'batch_0001.jsonl'), work)
        said = []
        dataset.run(work, observe, 'test', lambda n, of, s: said.append(n))
        self.assertEqual(said, [0, 2])
        self.assertEqual(bytes_of(work), bytes_of(done()[0]))
        with open(os.path.join(work, 'batch_0001.jsonl')) as fh:
            lines = fh.read().splitlines()
        with open(os.path.join(work, 'batch_0001.jsonl'), 'w') as fh:
            fh.write(lines[0] + '\n')                               # a member is missing
        os.remove(os.path.join(work, 'batch_0000.jsonl'))
        said.clear()
        with self.assertRaises(dataset.RowRefused):
            dataset.run(work, observe, 'test', lambda n, of, s: said.append(n))
        self.assertEqual(said, [], 'what is there is held before anything more is computed')
        self.assertFalse(os.path.exists(os.path.join(work, 'batch_0000.jsonl')))

    def test_what_is_not_resumed(self):
        work = copy_of_the_plan()
        with self.assertRaisesRegex(dataset.SweepError, "made for 'test'"):
            dataset.run(work, observe, 'other')
        path = os.path.join(work, dataset.PLAN)
        plan = dataset.read_plan(work)
        for key, value in (('commit', 'abc'), ('device', 'gpu x')):
            with self.subTest(key):
                changed = copy.deepcopy(plan)
                changed['provenance'][key] = value
                with open(path, 'w') as fh:
                    json.dump(changed, fh)
                with self.assertRaisesRegex(dataset.SweepError, f'planned with {key}'):
                    dataset.run(work, observe, 'test')
        with open(path, 'w') as fh:
            json.dump(plan, fh)
        with open(os.path.join(work, plan['configuration']['mesh']), 'a') as fh:
            fh.write('\n')
        with self.assertRaisesRegex(dataset.SweepError, 'not the mesh'):
            dataset.run(work, observe, 'test')
        self.assertEqual([n for n in os.listdir(work) if n.startswith('batch')], [])

    def test_no_sweep_goes_on_with_any_pinned_key_that_is_not_the_plans(self):
        plan = dataset.read_plan(planned())
        for key, value in (('commit', '0' * 40), ('device', 'gpu x'), ('driver', '1.2.3'), ('precision', 'float32'),
                           ('versions', dict(plan['provenance']['versions'], numpy='0.0.1'))):
            with self.subTest(key):
                folder = copy_of_the_plan()
                changed = copy.deepcopy(plan)
                changed['provenance'][key] = value
                with open(os.path.join(folder, dataset.PLAN), 'w') as fh:
                    json.dump(changed, fh)
                with self.assertRaisesRegex(dataset.SweepError, f'planned with {key}'):
                    dataset.run(folder, observe, 'test')

    def test_what_is_not_planned(self):
        c, folder, _ = test_sweep.vortex_case()
        mesh = os.path.join(folder, c.mesh)
        for k, (names, members, size, rule) in enumerate((
                (['euler.gas_gamma'], [], 2, RULE),
                (['euler.gas_gamma'], [[1.4, 2.0]], 2, RULE),
                (['euler.gas_gamma'], [[float('inf')]], 2, RULE),
                (['euler.gas_gamma'], [[1.4]], 0, RULE),
                (['euler.gas_gamma'], [[1.4]], 2, {'x': [1]}),
                (['initial.beta'], [[1.4]], 2, RULE))):
            with self.subTest(k), self.assertRaises((dataset.SweepError, parameters.NotAParameter)):
                dataset.make_plan(os.path.join(tempfile.mkdtemp(), 's'), c, mesh, names, members, size, rule, 't')
        with self.assertRaisesRegex(dataset.SweepError, 'planned once'):
            dataset.make_plan(planned(), c, mesh, ['euler.gas_gamma'], [[1.4]], 1, RULE, 't')
        with self.assertRaisesRegex(dataset.SweepError, 'holds no'):
            dataset.read_plan(tempfile.mkdtemp())

    def test_a_rule_bounds_what_a_frame_has(self):
        for rule, seen, bad in (({'a': [1, None]}, {'a': 0.5}, ['a']), ({'a': [None, 1]}, {'a': 2}, ['a']),
                                ({'a': [None, 1]}, {'a': 1}, []), ({'a': [None, 1]}, {'a': float('nan')}, ['a'])):
            self.assertEqual(dataset._broken(rule, seen), bad)
        with self.assertRaisesRegex(dataset.SweepError, "'b'"):
            dataset._broken({'b': [0, 1]}, {'a': 0})


class Column(unittest.TestCase):
    """T404's column, small, by its command line: and a sweep that is killed."""

    @classmethod
    def setUpClass(cls):
        work = tempfile.mkdtemp()
        cls.straight, cls.killed = os.path.join(work, 'straight'), os.path.join(work, 'killed')
        cls.said = io.StringIO()
        with contextlib.redirect_stdout(cls.said):
            cls.code = column.main(['plan', cls.straight, '--gauss', '20', '30', '40', '50', '60',
                                    '--resistivity', '5e-5', '--batch', '2', '--end', '1e-8', '--frames', '1',
                                    '--h', '6e-3', '--rise-time', '1e-6'])
        shutil.copytree(cls.straight, cls.killed)

    def command(self, *a):
        return [sys.executable, '-m', 'apollo.sweep.column', *a]

    def test_a_sweep_killed_in_a_batch_resumes_to_the_same_bytes(self):
        self.assertEqual(self.code, 0)
        said = json.loads(self.said.getvalue())
        self.assertEqual((said['members'], said['batches'], said['prototype']), (5, 3, True))
        subprocess.run(self.command('run', self.straight), cwd=REPO, check=True, stdout=subprocess.DEVNULL)
        process = subprocess.Popen(self.command('run', self.killed), cwd=REPO, stdout=subprocess.DEVNULL)
        first = os.path.join(self.killed, 'batch_0000.jsonl')
        began = time.time()
        while not os.path.exists(first):
            self.assertIsNone(process.poll(), 'the sweep ended before its first batch was there')
            self.assertLess(time.time() - began, 600)
            time.sleep(0.05)
        process.send_signal(signal.SIGKILL)
        process.wait()
        self.assertFalse(os.path.exists(os.path.join(self.killed, 'batch_0002.jsonl')), 'it was not stopped')
        subprocess.run(self.command('run', self.killed), cwd=REPO, check=True, stdout=subprocess.DEVNULL)
        self.assertEqual(bytes_of(self.killed), bytes_of(self.straight))
        rows = dataset.read(self.straight)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(column.main(['show', self.straight]), 0)
        self.assertEqual(shown.getvalue().rstrip('\n'), column.table(rows))
        self.assertEqual(len(shown.getvalue().splitlines()), 6)
        for r in rows:
            self.assertEqual(sorted(r['frames']), sorted([
                'well_G', 'least_density', 'greatest_density', 'greatest_speed_over_c0', 'gauss_over_ne',
                'limited', 'refusals', 'steps', 't']))
        by = {r['member']: r for r in rows}
        self.assertEqual(by[0]['values'], {'edge.B_rmf': 20 * 1e-4, 'friction.resistivity': 5e-5})
        self.assertEqual(by[0]['rule'], column.RULE)
        # ten nanoseconds into a rise of a microsecond: there is no well yet
        self.assertTrue(all(abs(by[k]['frames']['well_G'][-1]) < 1e-6 for k in range(5)))

    def test_the_rule_is_that_of_evidence_stx(self):
        self.assertEqual(column.RULE, {'limited': [None, 0], 'refusals': [None, 0],
                                       'greatest_speed_over_c0': [None, 0.3], 'least_density': [0.5, None],
                                       'greatest_density': [None, 1.5], 'gauss_over_ne': [None, 0.3]})

    def test_the_drive_a_plan_holds_is_worked_out_from_its_step(self):
        """gates/G5.md 3.8: 1,415 G on the sweep's mesh, 512 G on the tests'."""
        self.assertAlmostEqual(column.held('ssprk104'), 4.92, places=2)
        for h, held, past, plasma in ((6e-3, 500, 520, 2.61), (2.5e-3, 1400, 1430, 1.09)):
            with self.subTest(h=h):
                folder = os.path.join(tempfile.mkdtemp(), 's')
                made = column.plan(folder, [30, held], [5e-5], 1, end=4.2e-6, frames=21, h=h)
                step = made['step']
                self.assertAlmostEqual(step['plasma_frequency_times_step'], plasma, places=2)
                self.assertEqual(len(step['with_the_cyclotron_frequency_times_step']), 2)
                self.assertLess(max(step['with_the_cyclotron_frequency_times_step']), step['holds'])
                with self.assertRaisesRegex(dataset.SweepError, f'{past}'):
                    column.plan(os.path.join(tempfile.mkdtemp(), 's'), [30, past], [5e-5], 1, end=4.2e-6,
                                frames=21, h=h)

    def test_the_observer_reads_the_column_it_is_given(self):
        work = tempfile.mkdtemp()
        column.plan(os.path.join(work, 's'), [30], [5e-5], 1, end=1e-8, frames=1, h=6e-3)
        plan = dataset.read_plan(os.path.join(work, 's'))
        from apollo.config import problem, schema
        p = problem.build(schema.Configuration.model_validate(plan['configuration']), os.path.join(work, 's'))
        u = np.array(p.u0)
        u[..., 15] -= 2e-4                             # 2 G below the applied field everywhere
        u[..., 1] = 0.1 * 3e6 * u[..., 0]              # electrons at a tenth of the speed of light
        seen = column.observer(p)(type('F', (), dict(index=1, u=jnp.asarray(u), limited=3))())
        self.assertAlmostEqual(seen['well_G'], 2.0, places=9)
        self.assertAlmostEqual(seen['greatest_speed_over_c0'], 0.1)
        self.assertEqual((seen['least_density'], seen['greatest_density']), (1.0, 1.0))
        self.assertNotIn('limited', seen)

    def test_what_the_column_refuses(self):
        for gauss, resistivity in (([float('nan')], [5e-5]), ([0], [5e-5]), ([30], [0]), ([], [5e-5])):
            with self.subTest(gauss=gauss, resistivity=resistivity), self.assertRaises(dataset.SweepError):
                column.members(gauss, resistivity)
        self.assertEqual(column.members([10, 20], [1e-5, 2e-5]),
                         [[10 * 1e-4, 1e-5], [10 * 1e-4, 2e-5], [20 * 1e-4, 1e-5], [20 * 1e-4, 2e-5]])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(column.main(['show', tempfile.mkdtemp()]), 2)
        self.assertIn('refused', err.getvalue())


if __name__ == '__main__':
    unittest.main()
