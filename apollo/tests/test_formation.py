"""The comparison of the formation run with the solver's frames, on frames made up
here: what it measures, and what it refuses to compare (T305)."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from apollo.config import schema
from apollo.core import driver
from apollo.io import frames as frames_, provenance
from apollo.tests.test_config import FORMATION, texts
from apollo.tests.test_problem import ROOT
from apollo.verify import folders, formation
from apollo.verify.oracle import REPO

DISC = os.path.join(ROOT, os.path.dirname(FORMATION), 'disc.msh')
BLOCK = {'commit': 'c', 'device': 'd', 'driver': 'r', 'precision': 'float64', 'date': 'now',
         'versions': dict.fromkeys(provenance.VERSIONS, '1')}


def write_vtu(path, u):
    """The state in PETSc's layout, as test/vtu.py reads it."""
    k, n, neq = u.shape
    arrays = {f'solutiondg.{node * neq + c}': u[:, node, c] for node in range(n) for c in range(neq)}
    head, body = [], b''
    for name, v in arrays.items():
        head.append(f'<DataArray type="Float64" Name="{name}" NumberOfComponents="1" '
                    f'format="appended" offset="{len(body)}" />')
        body += np.uint64(v.nbytes).tobytes() + v.astype('<f8').tobytes()
    with open(path, 'wb') as fh:
        fh.write(('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" '
                  'byte_order="LittleEndian" header_type="UInt64">\n<UnstructuredGrid><Piece>'
                  '<CellData>' + ''.join(head) + '</CellData></Piece></UnstructuredGrid>\n'
                  '<AppendedData encoding="raw">\n_').encode() + body + b'\n</AppendedData>\n</VTKFile>\n')


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.work)
        cls.solved = cls.solver('run', 1, 1.0)
        cls.half = cls.solver('half', 2, 1.001)
        cls.window = formation.window(cls.solved, cls.half, 2)
        cls.core = cls.core_run('core', 1.0015)

    @classmethod
    def state(cls, factor, n):
        rng = np.random.default_rng(n)
        u = np.zeros((11989, 3, 18))
        u[..., 0], u[..., 5] = 9.1e-11, 1.67e-7
        u[..., 4], u[..., 9], u[..., 15] = 720.0, 360.0, 6e-3
        wave = 1 + 0.01 * rng.uniform(-1, 1, u.shape[:2])
        u[..., 12] = 200.0 * n * factor * wave          # Ez, where a "step" makes a difference
        u[..., 0] *= 1 + 1e-3 * (factor - 1)
        return u

    @classmethod
    def solver(cls, name, divide, factor, change=lambda t: t, frames=3):
        folder = os.path.join(cls.work, name)
        os.makedirs(folder)
        text = change(texts()[FORMATION])
        if divide != 1:
            text = text.replace('cfl = 0.3333333333333333', f'cfl = {1 / divide / 3!r}')
        with open(os.path.join(folder, 'formation.inp'), 'w') as fh:
            fh.write(text)
        shutil.copy(DISC, folder)
        with open(os.path.join(folder, 'what.json'), 'w') as fh:
            json.dump({'deck': 'formation.pin', 'divide_step': divide}, fh)
        with open(os.path.join(folder, 'formation.checkpoint.meta'), 'w') as fh:
            fh.write(f'# c\nframe {frames - 1}\ntime 0\n')
        for n in range(frames):
            write_vtu(os.path.join(folder, f'formation_{n}.vtu'), cls.state(factor, n))
        return formation.SolverRun(folder)

    @classmethod
    def core_run(cls, name, factor, change=lambda d: None, mesh=lambda path: None, late=0.0):
        folder = os.path.join(cls.work, name)
        os.makedirs(folder)
        d = cls.solved.configuration.canonical()
        d.update(end=d['start'] + (d['end'] - d['start']) * 2 / 240, frames=2, cfl=0.5)
        change(d)
        c = schema.Configuration.model_validate(d)
        shutil.copy(DISC, folder)
        mesh(os.path.join(folder, 'disc.msh'))
        with open(os.path.join(folder, 'configuration.json'), 'w') as fh:
            json.dump(c.canonical(), fh)
        with open(os.path.join(folder, 'run.json'), 'w') as fh:
            json.dump({'status': 'finished', 'vtu': False, 'resumed': [], 'mesh_sha256':
                       provenance.sha256(os.path.join(folder, 'disc.msh'))}, fh)
        for n in range(3):
            f = driver.Frame(u=cls.state(factor, n), t=cls.solved.time(n) * (1 + late), index=n, steps=1, dt=1.0,
                             last_dt=1.0, refusals=0, bound=1.0, within_bound=True, integrator='ssprk104',
                             cfl=c.cfl, safety=0.9, fixed_dt=None, positivity='zhang-shu', limited=0)
            frames_.write(os.path.join(folder, f'frame_{n:04d}.npz'), f, c.canonical(),
                          dict(BLOCK, configuration_hash=c.hash()))
        return folders.Folder(folder)


class Comparison(Case):
    def test_the_window_is_twice_the_solvers_own_step_error(self):
        w = self.window
        self.assertEqual([f['frame'] for f in w['frames']], [1, 2])
        e = w['components'].index('maxwell.Ez')
        u, v = (r.state(2) for r in (self.solved, self.half))
        size = 3e6 * 6e-3                               # c0 times the bias field
        self.assertAlmostEqual(w['frames'][1]['tolerance'][e],
                               2 * np.abs(u - v)[..., 12].max() / size, delta=1e-15)
        rows = formation.solver_alone(self.solved, self.half)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[1]['over_the_floors']['eulerElc'][0], 99.9, delta=0.2)

    def test_what_is_within_and_what_is_not(self):
        # 1.5 of the solver's own difference: within twice that
        rows = formation.compare(self.window, self.solved, self.core)
        self.assertEqual([r['within'] for r in rows], [True, True])
        for r in rows:
            self.assertAlmostEqual(r['worst_share'], 0.75, delta=1e-3)
        rows = formation.compare(self.window, self.solved, self.core_run('far', 1.003))
        self.assertEqual([r['within'] for r in rows], [False, False])
        self.assertAlmostEqual(rows[1]['worst_share'], 1.5, delta=1e-3)

    def test_a_component_the_solver_has_exactly(self):
        """No tolerance: the same value is within it, and nothing else is."""
        by = self.window['components'].index('maxwell.By')
        self.assertEqual(self.window['frames'][0]['tolerance'][by], 0)
        core = self.core_run('by', 1.0015)
        state = type(self).state(1.0015, 1)
        state[5, 0, by] = 1e-20
        f = core.frame(1)
        frames_.write(os.path.join(core.folder, 'frame_0001.npz'), type(f)(**{**vars(f), 'u': state}),
                      core.configuration.canonical(), dict(BLOCK, configuration_hash=core.configuration.hash()))
        row = formation.compare(self.window, self.solved, core, last=1)[0]
        self.assertEqual((row['within'], row['worst'], row['worst_share']),
                         (False, 'maxwell.By', np.inf))

    def refused(self, why, *args):
        with self.subTest(why), self.assertRaisesRegex(formation.Incomparable, why):
            formation.compare(*args)

    def test_a_run_of_another_deck_is_refused(self):
        """The mutation tasks.md asks for: the frames are the same numbers, on the
        same mesh, from a deck with another drive."""
        def weaker(d):
            d['sources'][-1]['B_rmf'] = 30e-4
        self.refused(r'another problem: sources\[7\].B_rmf differ', self.window, self.solved,
                     self.core_run('weaker', 1.0015, weaker))
        self.refused('another problem: sources', self.window, self.solved, self.core_run(
            'no antenna', 1.0015, lambda d: d['sources'].pop()))

        def started_otherwise(d):
            d['initial']['constants']['Bz'] *= 2
        self.refused('another problem: initial', self.window, self.solved,
                     self.core_run('start', 1.0015, started_otherwise))

        def touched(path):
            with open(path, 'a') as fh:
                fh.write('\n')
        self.refused('on another mesh', self.window, self.solved,
                     self.core_run('mesh', 1.0015, mesh=touched))
        self.refused('is at t =', self.window, self.solved, self.core_run('late', 1.0015, late=1e-6))

    def test_solver_frames_of_another_deck_are_refused(self):
        other = self.solver('other', 1, 1.0, lambda t: t.replace('B_rmf = 0.005', 'B_rmf = 0.003'))
        self.refused('is of another deck', self.window, other, self.core)
        self.refused('is of another deck', self.window, self.half, self.core)
        changed = self.solver('changed', 1, 1.0)
        write_vtu(changed.path(1), self.state(1.0001, 1))
        self.refused('not the frame the window was made from', self.window, changed, self.core)

    def test_a_right_hand_side_is_held_to_1e_13_of_its_terms(self):
        """What the command says of rows on either side of the bound, for each backend."""
        path = os.path.join(self.work, 'window.json')
        with open(path, 'w') as fh:
            json.dump(self.window, fh)
        for numpy, jax, status in ((9e-14, 9e-14, 0), (2e-13, 1e-15, 1), (1e-15, 2e-13, 1)):
            rows = [dict(numpy=1e-15, jax=1e-15), dict(numpy=numpy, jax=jax)]
            with self.subTest(numpy=numpy, jax=jax), \
                    mock.patch.object(formation, 'right_hand_sides', lambda *a: rows), \
                    mock.patch('sys.argv', ['formation', 'rhs', path, self.solved.folder]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(formation.main(), status)

    def test_what_a_window_cannot_be_made_of(self):
        for why, args in (('half the step', (self.solved, self.solved, 2)),
                          ('need the frames 1 to 3', (self.solved, self.half, 3)),
                          ('not the same problem', (self.solved, self.solver(
                              'half of another', 2, 1.0, lambda t: t.replace(
                                  'B_rmf = 0.005', 'B_rmf = 0.003')), 2))):
            with self.subTest(why), self.assertRaisesRegex(formation.Incomparable, why):
                formation.window(*args)
        low = self.solver('low', 1, 1.0)
        u = self.state(1.0, 2)
        u[77, 1, 0] = 0.9 * 9.1e-13
        write_vtu(low.path(2), u)
        with self.assertRaisesRegex(formation.Incomparable, 'below a floor'):
            formation.window(low, self.half, 2)
        self.assertEqual(formation.window(low, self.half, 1)['last'], 1)


class EdgeRecord(Case):
    """evidence/edge/edge.py: the table of a run says what made it (T304, FR-014)."""

    def table(self, folder):
        program = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'edge',
                               'edge.py')
        work, name = os.path.split(folder)
        out = os.path.join(self.work, 'table.json')
        r = subprocess.run([sys.executable, program, 'table', work, name, '--out', out],
                           capture_output=True, text=True)
        if r.returncode:
            return r.stderr
        with open(out) as fh:
            return json.load(fh)

    def test_it_names_the_commit_the_device_and_the_versions(self):
        said = self.table(self.core.folder)
        self.assertEqual(said['status'], 'finished')
        self.assertEqual({k: said['provenance'][k] for k in ('commit', 'device', 'versions')},
                         {k: BLOCK[k] for k in ('commit', 'device', 'versions')})
        self.assertEqual(said['provenance']['configuration_hash'], self.core.configuration.hash())

    def test_a_run_resumed_on_another_machine_names_both(self):
        core = self.core_run('two machines', 1.0015)
        frames_.write(os.path.join(core.folder, 'frame_0002.npz'), core.frame(2), core.configuration.canonical(),
                      dict(BLOCK, device='another', configuration_hash=core.configuration.hash()))
        parts = self.table(core.folder)['provenance']['parts']
        self.assertEqual([(q['device'], q['first_frame'], q['last_frame']) for q in parts],
                         [('d', 0, 1), ('another', 2, 2)])

    def test_frames_of_two_commits_have_no_table(self):
        core = self.core_run('two commits', 1.0015)
        frames_.write(os.path.join(core.folder, 'frame_0002.npz'), core.frame(2), core.configuration.canonical(),
                      dict(BLOCK, commit='another', configuration_hash=core.configuration.hash()))
        self.assertIn('not all made by one commit: c and another', self.table(core.folder))


if __name__ == '__main__':
    unittest.main()
