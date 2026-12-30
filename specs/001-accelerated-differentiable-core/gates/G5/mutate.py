"""Milestone 5: every mutation its notes name, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G5/mutate.py CLONE OUT.json [part of a name ...]

The program of gates/G3/mutate.py with another list: one substitution in a clean
clone, the test modules named with it in a fresh interpreter, the file restored.
"seen" is a run in which a test fails; the control changes nothing and has to come
out unseen. Each record names the commit of the clone it was made in.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH, PARAMETERS = 'apollo/sweep/batch.py', 'apollo/config/parameters.py'

# name, file, old, new, the test modules (or module.Class.test) that should notice
DEFECTS = [
    ('control: nothing is changed', BATCH, 'maxsize=4', 'maxsize=4', ['test_sweep']),
    # --- T501: the four of tasks.md -------------------------------------------------------------
    ('T501: one parameter is shared across the batch', BATCH,
     'mapped(disc, values, u,', 'mapped(disc, values.at[:, 0].set(values[0, 0]), u,', ['test_sweep.Held']),
    ('T501: every member is given the smallest step of the batch', BATCH,
     'driver.planned(loop, t0, t1, target[k])', 'driver.planned(loop, t0, t1, min(target[j] for j in pending))',
     ['test_sweep.Held']),
    ('T501: the limiter\'s count of a member is the batch\'s', BATCH,
     'limited=int(counts[k])', 'limited=int(counts.sum())', ['test_sweep.Held']),
    ('T501: a member that is refused stops the batch', BATCH,
     '                    failed[k] = True\n                    out[k] = Failure(index',
     '                    raise driver.RunFailure(\'stopped\')\n                    out[k] = Failure(index',
     ['test_sweep.Held']),
    ('T501: a member that is refused is passed with the batch', BATCH,
     'within, accepted = driver.judged(loop, sound, allowed[k], after, dt[k])',
     'within, accepted = driver.judged(loop, sound, allowed[k], after, dt[k])[0], True', ['test_sweep.Held']),
    # --- T501: more -----------------------------------------------------------------------------
    ('T501: a member that failed is run again at the next frame', BATCH,
     '                    failed[k] = True\n                    out[k] = Failure(index',
     '                    out[k] = Failure(index', ['test_sweep.Held']),
    ('T501: every member aims at the step of the first', BATCH,
     'target = [loop.safety * a for a in allowed]', 'target = [loop.safety * allowed[0]] * size',
     ['test_sweep.Held']),
    ('T501: a start that is not admissible is run', BATCH,
     'if driver.finite(u[k]) and allowed[k] > 0:', 'if True:', ['test_sweep.Refused']),
    ('T501: a value goes into every block that has its key', PARAMETERS,
     "at = [b for b in blocks if b['name'] == block and key in b]", 'at = [b for b in blocks if key in b]',
     ['test_sweep.Written']),
]


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('g3_mutate', os.path.join(HERE, '..', 'G3', 'mutate.py'))
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    program.DEFECTS = DEFECTS
    sys.exit(program.main())
