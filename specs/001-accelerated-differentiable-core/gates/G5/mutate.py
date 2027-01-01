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
DATASET, SWEPT = 'apollo/sweep/dataset.py', 'apollo/sweep/column.py'
THROUGHPUT, GRAD = 'apollo/sweep/throughput.py', 'apollo/core/grad.py'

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
     'within, accepted = driver.judged(loop, sound, allowed[k], after, dt[k])[0], True',
     ['test_sweep.Stopped.test_a_refusal_that_is_not_allowed_is_not_tried_again']),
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
    # --- T502: the three of tasks.md ------------------------------------------------------------
    ('T502: the configuration hash is dropped from a row', DATASET,
     "provenance=dict(block, configuration_hash=_configuration(plan, member).hash(),\n"
     "                        date=plan['provenance']['date']),",
     "provenance={k: v for k, v in dict(block, date=plan['provenance']['date']).items()\n"
     "                    if k != 'configuration_hash'},", ['test_dataset']),
    ('T502: a batch is made again from the members that are left', DATASET,
     "    for number in range(len(plan['batches'])):                  # what is there is held before more is made",
     "    todo = [(todo[0][0], [m for _, b in todo for m in b])] if todo else []\n"
     "    for number in range(len(plan['batches'])):                  # what is there is held before more is made",
     ['test_dataset.Resumed']),
    ('T502: a member that is not sound is left out', DATASET,
     'return [row(plan, number, m, seen[k], failed[k], block) for k, m in enumerate(members)]',
     "return [r for k, m in enumerate(members) if (r := row(plan, number, m, seen[k], failed[k], block))['status']"
     " == 'sound']", ['test_dataset.Rows']),
    # --- T502: more -----------------------------------------------------------------------------
    ('T502: a row has the date of its own making', DATASET,
     "                        date=plan['provenance']['date']),", '                        ),', ['test_dataset']),
    ('T502: a sweep goes on at another commit or on another device', DATASET,
     "if key != 'date' and here[key] != plan['provenance'][key]:", 'if False:', ['test_dataset.Resumed']),
    ('T502: a batch that is there is not held', DATASET,
     '            _read_batch(folder, plan, number)\n', '            pass\n', ['test_dataset.Resumed']),
    ('T502: a row is not held to its mesh', DATASET,
     "if row['mesh_sha256'] != plan['mesh_sha256']:", 'if False:', ['test_dataset.Rows']),
    ('T502: a least bound is not looked at', DATASET,
     '(least is None or v >= least) and ', '', ['test_dataset']),
    ('T502: an unsound member is called sound to its last frame', DATASET,
     'last = len(seen) - 1 if unsound_from is None else unsound_from - 1', 'last = len(seen) - 1',
     ['test_dataset.Rows']),
    ('T502: a drive past what the step holds is swept', SWEPT, '    if past:\n', '    if False:\n',
     ['test_dataset.Column.test_the_drive_a_plan_holds_is_worked_out_from_its_step']),
    # --- after the review of Gate G5: actions 4, 5 and 14 ------------------------------------------
    ('G5: a member that leaves the rule is not stopped', BATCH, '                        stopped[k] = True\n',
     '                        stopped[k] = False\n', ['test_sweep.Stopped', 'test_dataset.Ruled']),
    ('G5: a member refused under a rule that allows none is tried again', BATCH,
     'ruled_out = most_refusals is not None and refusals[k] > most_refusals', 'ruled_out = False',
     ['test_sweep.Stopped']),
    ('G5: a row is not held to itself', DATASET, '    _require_its_own(row, plan, refuse)\n', '',
     ['test_dataset.Itself']),
    ('G5: a number that is not finite and not bounded is inside the rule', DATASET,
     'return bad + [name for name, v in seen.items() if name not in rule and not _finite(v)]', 'return bad',
     ['test_dataset.Ruled']),
    ('T502: the well is read with the wrong sign of the applied field', SWEPT,
     "depth = column.well(p.disc, p.mesh, p.configuration.boundaries[0].B_axial)",
     "depth = column.well(p.disc, p.mesh, 0.0)", ['test_dataset.Column.test_the_observer_reads_the_column_it_is_given']),
    # --- T503, which names no mutation ------------------------------------------------------------
    ('T503: the states held beside the reverse program are two, not six', GRAD,
     'HELD = 6', 'HELD = 2', ['test_throughput.Measured']),
    ('T503: the first member alone is timed with its compilation', THROUGHPUT,
     'run = times[1:]', 'run = times[:-1]', ['test_throughput.Measured']),
    ('T503: a batch is rated by its first pass', THROUGHPUT,
     "members_per_hour=3600 * len(values) / taken[1], named", "members_per_hour=3600 * len(values) / taken[0], named",
     ['test_throughput.Measured']),
    ('T503: an item that is there is measured again', THROUGHPUT,
     'if os.path.exists(path):\n            continue', 'if False:\n            continue', ['test_throughput.Kept']),
    ('T503: an item that fails is not said', THROUGHPUT,
     'failed.append(item)', 'pass', ['test_throughput.Kept']),
]


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('g3_mutate', os.path.join(HERE, '..', 'G3', 'mutate.py'))
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    program.DEFECTS = DEFECTS
    sys.exit(program.main())
