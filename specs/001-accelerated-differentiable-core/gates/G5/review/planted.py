"""Gate G5 review: defects of the reviewer's own, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G5/review/planted.py CLONE OUT.json [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G5/review/planted.py CLONE OUT.json --rest [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G5/review/planted.py CLONE OUT.json --modules=a,b part of a name ...
    python3 specs/001-accelerated-differentiable-core/gates/G5/review/planted.py CLONE OUT.json --evidence part of a name ...

None of these is among the mutations of the milestone (gates/G5/mutate.py). The
first group is in the batch of runs, the second in the dataset and the sweep of
the column, the third in the two programs that measure (sizes.py and
throughput.py), and the last in apollo/core/driver.py: Milestone 5 moved what
`driver.run` decides about a frame into functions that the batch calls too, and
two defects of the earlier reviews that were written for those lines can no
longer be planted (gates/G4/review/stored.py names them). They are written here
for the lines as they are, with five more.

The program is gates/G3/review/planted.py with another list: one substitution in
a clean clone, the test modules named with it in a fresh interpreter (`unittest
-f`, so a record names the first test that failed and no other), the file
restored. "seen" is a run in which a test fails; the control changes nothing and
has to come out unseen. The exit status is 0 whatever is seen: what is not seen
is the finding. --rest plants what the first pass did not see once more and runs
every other module of the suite that imports the changed file. --modules=a,b runs
those modules against the defects named: the review's second pass was the 17 the
first did not see against test_sweep, test_dataset and test_throughput whole
(results/planted-modules.json). --evidence plants
the defects named and asks `python3 -m apollo.sweep.gate_g5 --check` in place of
the tests: whether the committed evidence would still be reproduced.
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH, DATASET, SWEPT = (f'apollo/sweep/{n}.py' for n in ('batch', 'dataset', 'column'))
SIZES, THROUGHPUT, DRIVER = 'apollo/sweep/sizes.py', 'apollo/sweep/throughput.py', 'apollo/core/driver.py'

HELD = ['test_sweep.Held']
LOOP = ['test_driver', 'test_limiter', 'test_sweep.Held']

# name, file, old, new, the test modules (or module.Class) that should notice
DEFECTS = [
    ('control: nothing is changed', BATCH, 'maxsize=4', 'maxsize=4', ['test_sweep', 'test_dataset.Rows']),
    # --- the batch of runs ------------------------------------------------------------------------
    ('batch: the bound at the end of a frame is asked of the first member\'s system', BATCH,
     'after = driver.allowed_step(disc, systems[k], loop, cfl, new[k], t1)',
     'after = driver.allowed_step(disc, systems[0], loop, cfl, new[k], t1)', HELD),
    ('batch: a frame says the least bound of the batch, not its member\'s', BATCH,
     'refusals=refusals[k], bound=after, within_bound=within,',
     'refusals=refusals[k], bound=min(after, *allowed), within_bound=within,', HELD),
    ('batch: a refusal of one member is counted for every member', BATCH,
     '                refusals[k] += 1\n', '                refusals = [r + 1 for r in refusals]\n', HELD),
    ('batch: after a refusal a member aims at the step of the first that is still pending', BATCH,
     'target[k] = driver.target_again(loop, sound, after, dt[k])',
     'target[k] = driver.target_again(loop, sound, after, dt[pending[0]])', HELD),
    ('batch: one member that is not finite makes every member unsound', BATCH,
     'sound = driver.finite(new[k]) and after > 0', 'sound = driver.finite(new) and after > 0', HELD),
    ('batch: a member that gives up is told where by the first member\'s run', BATCH,
     'disc, systems[k], loop, cfl, u[k], index, t0, t1, dt[k], steps[k], refusals[k], sound, after))',
     'disc, systems[0], loop, cfl, u[0], index, t0, t1, dt[k], steps[k], refusals[k], sound, after))', HELD),
    ('batch: a member accepted before another is tried again goes on from the state before the frame', BATCH,
     'reached = reached.at[k].set(new[k])', 'reached = new', HELD),
    ('batch: every member starts from the first member\'s state', BATCH,
     'u = jnp.stack(starts)', 'u = jnp.stack([starts[0]] * len(starts))', HELD),
    ('batch: a value that is not finite is run', BATCH,
     'if not bool(jnp.isfinite(values).all()):', 'if False:', ['test_sweep.Refused']),
    ('batch: members of another precision are run', BATCH,
     "values = jnp.asarray(backend.require_float64(jnp.asarray(members), 'members'))",
     'values = jnp.asarray(members, dtype=float)', ['test_sweep.Refused']),
    # --- the dataset and the sweep of the column ----------------------------------------------------
    ('dataset: a member is called unsound from the last frame that breaks the rule, not the first', DATASET,
     '            unsound_from, broke = index, bad\n            break\n',
     '            unsound_from, broke = index, bad\n', ['test_dataset']),
    ('dataset: the start is judged by the rule', DATASET,
     "bad = _broken(plan['rule'], frame) if index else []", "bad = _broken(plan['rule'], frame)",
     ['test_dataset']),
    ('dataset: the refusals of a member that gave up are left out of its total', DATASET,
     "refusals=sum(f['refusals'] for f in seen) + (failed.refusals if failed else 0),",
     "refusals=sum(f['refusals'] for f in seen),", ['test_dataset']),
    ('dataset: the limiter\'s total is the largest count of a frame', DATASET,
     "limited=sum(f['limited'] for f in seen),", "limited=max((f['limited'] for f in seen), default=0),",
     ['test_dataset']),
    ('dataset: every row has the hash of the plan\'s configuration', DATASET,
     "provenance=dict(block, configuration_hash=_configuration(plan, member).hash(),\n", 'provenance=dict(block,\n',
     ['test_dataset.Rows']),
    ('dataset: a row with other versions than the plan\'s is taken, and a sweep goes on with them', DATASET,
     "PINNED = ('commit', 'device', 'driver', 'precision', 'versions', 'date')",
     "PINNED = ('commit', 'device', 'driver', 'precision', 'date')", ['test_dataset']),
    ('dataset: a sweep goes on with another driver, precision or version', DATASET,
     "if key != 'date' and here[key] != plan['provenance'][key]:",
     "if key in ('commit', 'device') and here[key] != plan['provenance'][key]:", ['test_dataset.Resumed']),
    ('dataset: a plan whose batches leave a member out is taken', DATASET,
     "    if every != list(range(len(plan['members']))):", '    if False:', ['test_dataset']),
    ('dataset: a batch\'s rows are written in place and not put there whole', DATASET,
     "    _write(_batch_file(folder, number), ''.join(map(_line, rows)))",
     "    with open(_batch_file(folder, number), 'w') as fh:\n        fh.write(''.join(map(_line, rows)))",
     ['test_dataset']),
    ('column: the rule lets the electrons reach half the speed of light', SWEPT,
     "'greatest_speed_over_c0': [None, 0.3]", "'greatest_speed_over_c0': [None, 0.5]", ['test_dataset.Column']),
    ('column: the rule allows a frame that the limiter acted in', SWEPT,
     "RULE = {'limited': [None, 0],", "RULE = {'limited': [None, None],", ['test_dataset.Column']),
    # --- the programs that measure ----------------------------------------------------------------
    ('sizes: a batch is said to have the bits of every one before it, compared or not', SIZES,
     'same_bits_as=[m for m, v in seen.items() if all(np.array_equal(a, b) for a, b in zip(u, v))],',
     'same_bits_as=list(seen),', ['test_sweep.Sizes']),
    ('sizes: a batch is compared with itself in place of the member alone', SIZES,
     'from_alone=[independence.difference(q.system, a, f.u)[1] for a, f in zip(u, single)],',
     'from_alone=[independence.difference(q.system, a, a)[1] for a, f in zip(u, single)],', ['test_sweep.Sizes']),
    ('throughput: what is named for memory is shown without the states beside the program', THROUGHPUT,
     "named = None if r['named'] is None else (r['named']['program'] + r['named']['beside']) / 1e6",
     "named = None if r['named'] is None else r['named']['program'] / 1e6", ['test_throughput']),
    ('throughput: the steps shown for members run alone are their sum', THROUGHPUT,
     "steps = r['steps'] if isinstance(r['steps'], int) else max(r['steps'])",
     "steps = r['steps'] if isinstance(r['steps'], int) else sum(r['steps'])", ['test_throughput']),
    # --- what driver.run decides about a frame, as Milestone 5 left the lines ----------------------
    ('driver: the bound at the start of a frame is not looked at', DRIVER,
     'within = sound and dt <= min(allowed, after) * (1 + 1e-12)', 'within = sound and dt <= after * (1 + 1e-12)',
     LOOP),
    ('driver: an attempt that outran its bound is accepted', DRIVER,
     'return within, within or (sound and loop.fixed_dt is not None)', 'return within, sound', LOOP),
    ('driver: a run gives up one refusal early', DRIVER,
     'return loop.fixed_dt is not None or refusals > loop.max_refusals',
     'return loop.fixed_dt is not None or refusals >= loop.max_refusals', LOOP),
    ('driver: a state that is not finite is tried again with the same step', DRIVER,
     'return min(loop.safety * after, dt / 1.1) if sound else dt / 2',
     'return min(loop.safety * after, dt / 1.1) if sound else dt', LOOP),
    ('driver: the safety factor is not applied after a refusal', DRIVER,
     'return min(loop.safety * after, dt / 1.1) if sound else dt / 2',
     'return min(after, dt / 1.1) if sound else dt / 2', LOOP),
    ('driver: a frame of one fixed step takes the whole fixed step', DRIVER,
     'dt = last if steps == 1 else loop.fixed_dt', 'dt = loop.fixed_dt', LOOP),
    ('driver: the bound is asked of the state before the limiter', DRIVER,
     '    if limiter.acts(system, loop.positivity):\n        u = _positive()(disc, system, u)[0]',
     '    if False:\n        u = _positive()(disc, system, u)[0]', LOOP),
]

WIDER = []


def by_the_evidence(checkout, out, only):
    """Each defect named, planted, and the gate's own check asked in place of the tests."""
    clean_clone = ('git', '-C', checkout, 'status', '--porcelain')
    if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
        sys.exit(f'{checkout} is not a clean clone; this program rewrites files in it')
    results = {}
    if os.path.exists(out):
        with open(out) as fh:
            results = json.load(fh)
    command = [sys.executable, '-m', 'apollo.sweep.gate_g5', '--check']
    for name, path, old, new, _ in DEFECTS:
        if not any(o in name for o in only):
            continue
        full = os.path.join(checkout, path)
        with open(full) as fh:
            clean = fh.read()
        if clean.count(old) != 1 and old != new:
            sys.exit(f'{name}: the text to replace occurs {clean.count(old)} times in {path}')
        began = time.time()
        try:
            with open(full, 'w') as fh:
                fh.write(clean.replace(old, new))
            r = subprocess.run(command, cwd=checkout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                               capture_output=True, text=True)
        finally:
            with open(full, 'w') as fh:
                fh.write(clean)
        if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
            sys.exit('the clone was not restored')
        said = (r.stdout + r.stderr).strip().splitlines()
        results[name] = dict(file=path, old=old, new=new, command='python3 -m apollo.sweep.gate_g5 --check',
                             exit=r.returncode, says=[ln[:200] for ln in said[-4:]], seconds=round(time.time() - began))
        print(f'{"seen  " if r.returncode else "UNSEEN"} {name}: exit {r.returncode} ({results[name]["seconds"]} s) '
              f'{(said[-1] if said else "")[:140]}', flush=True)
        with open(out, 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    if '--evidence' in sys.argv:
        sys.exit(by_the_evidence(sys.argv[1], sys.argv[2], [a for a in sys.argv[3:] if a != '--evidence']))
    spec = importlib.util.spec_from_file_location(
        'g3_planted', os.path.join(HERE, '..', '..', 'G3', 'review', 'planted.py'))
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    program.DEFECTS, program.WIDER = DEFECTS, WIDER
    sys.exit(program.main())
