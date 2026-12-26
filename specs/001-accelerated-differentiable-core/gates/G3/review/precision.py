"""Gate G3 review: T301 says a run is refused "if any array is not float64". Any?

    python3 specs/001-accelerated-differentiable-core/gates/G3/review/precision.py OUT.json

The milestone's test puts one array of the discretization into single
precision. Here every array of real numbers that a run is made of (the
discretization, the system with its boundary conditions and sources, the
initial state) is put into single precision in turn, one at a time, and the
check that `run`, `estimate` and `resume` make (`runs._doubles`) is asked each
time. For the pulse deck and for the formation deck.

And the other half of the task's acceptance: `python3 -m apollo run`, `estimate`
and the one-command runner, asked for a GPU on a machine that has none, each
answer with `no_such_device`, exit status 2, and leave no run folder.

Exit status 1 if an array in single precision goes through, or a command asked
for a GPU does anything but refuse.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)

import jax                                                             # noqa: E402

from apollo.tools import runs                                         # noqa: E402

EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')
DECKS = {'pulse': 'maxwell/circularPulse/circularPulse.json',
         'formation': 'multifluid/rmf_frc/phase3/03-formation/formation.json'}
CASE = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'formation', 'case.py')


def arrays(name):
    source = os.path.join(EXAMPLES, DECKS[name])
    p, _, _ = runs._problem(source, None)
    runs._doubles(p)                                    # as it is, it goes through
    tree = (p.disc, p.system, p.u0)
    leaves, shape = jax.tree_util.tree_flatten(tree)
    paths = [jax.tree_util.keystr(k) for k, _ in jax.tree_util.tree_leaves_with_path(tree)]
    rows = []
    for i, (leaf, path) in enumerate(zip(leaves, paths)):
        dtype = getattr(leaf, 'dtype', None)
        if dtype is None or not np.issubdtype(dtype, np.inexact):
            continue
        single = list(leaves)
        single[i] = np.asarray(leaf).astype(np.float32 if np.issubdtype(dtype, np.floating) else np.complex64)
        disc, system, u0 = jax.tree_util.tree_unflatten(shape, single)

        class Other:                                    # what _doubles looks at, and nothing else
            pass
        q = Other()
        q.disc, q.system, q.u0 = disc, system, u0
        try:
            runs._doubles(q)
            refused, said = False, ''
        except runs.Refusal as e:
            refused, said = e.code == 'not_double', str(e)[:160]
        rows.append({'deck': name, 'array': path, 'shape': list(np.shape(leaf)), 'refused': refused,
                     'names_it': path.split('.')[-1].strip("[]'") in said, 'said': said})
    return rows


def no_gpu():
    rows = []
    with tempfile.TemporaryDirectory() as work:
        source = os.path.join(EXAMPLES, DECKS['pulse'])
        for name, command in (
                ('run', [sys.executable, '-m', 'apollo', 'run', source, '--out', os.path.join(work, 'a'),
                         '--device', 'gpu', '--no-vtu']),
                ('estimate', [sys.executable, '-m', 'apollo', 'estimate', source, '--device', 'gpu']),
                ('case.py, which asks for a GPU unless told otherwise',
                 [sys.executable, CASE, 'pulse', '--out', os.path.join(work, 'b')]),
                ('run, a device nobody knows', [sys.executable, '-m', 'apollo', 'run', source, '--out',
                                               os.path.join(work, 'c'), '--device', 'cuda', '--no-vtu'])):
            r = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
            try:
                said = json.loads(r.stdout)
            except ValueError:
                said = {'not_json': (r.stdout + r.stderr)[-300:]}
            rows.append({'command': name, 'exit': r.returncode, 'refused': said.get('refused'),
                         'message': str(said.get('message', said))[:200],
                         'run_folders_left': sorted(d for d in os.listdir(work)
                                                    if os.path.isdir(os.path.join(work, d)))})
    return rows


def main():
    out = sys.argv[1]
    if jax.devices()[0].platform != 'cpu':
        sys.exit('this check is for a machine without a GPU')
    said = {'jax': jax.__version__, 'arrays': [r for name in DECKS for r in arrays(name)], 'no_gpu': no_gpu()}
    through = [r for r in said['arrays'] if not r['refused']]
    wrong = [r for r in said['no_gpu'] if not (r['exit'] == 2 and r['refused'] == 'no_such_device'
                                               and not r['run_folders_left'])]
    for name in DECKS:
        mine = [r for r in said['arrays'] if r['deck'] == name]
        print(f'{name}: {len(mine)} arrays put into single precision one at a time, '
              f'{sum(r["refused"] for r in mine)} refused, {sum(r["names_it"] for r in mine)} by name')
    for r in said['no_gpu']:
        print(f'{r["command"]}: exit {r["exit"]}, {r["refused"]}; left {r["run_folders_left"]}')
    said['went_through'], said['not_refused'] = through, wrong
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    sys.exit(1 if through or wrong else 0)


if __name__ == '__main__':
    main()
