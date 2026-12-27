"""T301's notebook, its code cells executed in order without a browser, and what is
left: a finished run and its zip, or neither.

The cells are run by gates/G3/review/notebook.py, which gives each `!` line to
the shell as IPython does. IPython is not among the pinned packages."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from apollo.verify.oracle import REPO

PROGRAM = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'gates', 'G3', 'review',
                       'notebook.py')


class Notebook(unittest.TestCase):
    def executed(self, device):
        with tempfile.TemporaryDirectory() as root:
            os.symlink(REPO, os.path.join(root, 'apollo'))      # so the notebook clones nothing
            out = os.path.join(root, 'said.json')
            r = subprocess.run([sys.executable, PROGRAM, root, out, '--case', 'pulse', '--device', device],
                               capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS='cpu'))
            self.assertTrue(os.path.exists(out), r.stdout + r.stderr)
            with open(out) as fh:
                return json.load(fh)

    def test_on_the_cpu_a_finished_run_and_its_zip_are_left(self):
        said = self.executed('cpu')
        self.assertEqual([c['raised'] for c in said['cells']], [None] * said['code_cells'], said)
        self.assertEqual((said['run']['status'], said['run']['steps']), ('finished', 1045))
        self.assertEqual(said['zip'], ['configuration.json', 'estimate.json', 'frame_0005.npz', 'run.json'])

    def test_with_a_gpu_asked_for_and_none_there_neither_is(self):
        said = self.executed('gpu')
        self.assertEqual((said['run_folder_left'], said['zip_left']), (False, False), said)
        # it stops at the record that is not there, and has not gone on with the CPU
        self.assertIn('FileNotFoundError', said['cells'][-1]['raised'])
        ran = [status for c in said['cells'] for name, status in c['commands'] if name == 'python']
        self.assertEqual(ran, [2])


if __name__ == '__main__':
    unittest.main()
