"""Milestone 3: every mutation its notes name, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G3/mutate.py CLONE OUT.json [part of a name ...]

Each is one substitution in a clean clone made for the purpose: this rewrites
files in it, restores them, and checks that it did. The test modules named with
a defect run in a fresh interpreter. "seen" is a run in which a test fails; the
control changes nothing and has to come out unseen. Each record names the commit of
the clone it was made in. Defects from the open
actions that gates/G2/mutate.py already has are run with that program, by the
names they have there. Exit status 1 unless everything but the control is seen.
"""
import json
import os
import re
import subprocess
import sys
import time

EXPR, PROBLEM, DECK = (f'apollo/config/{n}.py' for n in ('expressions', 'problem', 'deck'))
INDEPENDENCE, FORMATION = 'apollo/verify/independence.py', 'apollo/verify/formation.py'
LIMITER, HELD, DG, FRAMES = ('apollo/core/limiter.py', 'apollo/core/component_first.py',
                             'apollo/core/dg.py', 'apollo/io/frames.py')
RUNS, DRIVER, MESH, BACKEND = 'apollo/tools/runs.py', 'apollo/core/driver.py', 'apollo/core/mesh.py', \
    'apollo/core/backend.py'

# name, file, old, new, the test modules (or module.Class.test) that should notice
DEFECTS = [
    ('control: nothing is changed', RUNS, "LOCK = '.lock'", "LOCK = '.lock'",
     ['test_config', 'test_mesh', 'test_runs']),
    ('G1-1: the lines are paired with the tags in reverse order', MESH,
     'skey, stag = skey[so], seg_tag[so]', 'skey, stag = skey[so], seg_tag[so][::-1]',
     ['test_mesh']),
    ('G1-2: a refused frame is redone without the safety factor', DRIVER,
     'min(loop.safety * after, dt / 1.1)', 'min(after, dt / 1.1)', ['test_driver.Loop']),
    ('G2-1: the lock is opened before the folder is looked at', RUNS,
     '    look()                              # before the lock is opened, which makes the file\n',
     '', ['test_runs']),
    ('G2-1: the lock is emptied when it is opened', RUNS, "LOCK), 'a')", "LOCK), 'w')", ['test_runs']),
    ('G2-1: a lock that was there is taken away', RUNS, ' and not locked:', ':', ['test_runs']),
    ('G2-2: a statement may assign to a constant of the deck', EXPR,
     'if name in _CONSTANTS or name in initial.constants:', 'if name in _CONSTANTS:', ['test_problem']),
    ('G2-2: a statement may assign to _pi and _e', EXPR,
     'if name in _CONSTANTS or name in initial.constants:', 'if name in initial.constants:',
     ['test_problem']),
    ('G2-2: a NaN may go into min', EXPR, "if token in ('min', 'max', 'sign') and",
     "if token in ('max', 'sign') and", ['test_problem']),
    ('G2-2: a NaN may go into max', EXPR, "if token in ('min', 'max', 'sign') and",
     "if token in ('min', 'sign') and", ['test_problem']),
    ('G2-2: a NaN may go into sign', EXPR, "if token in ('min', 'max', 'sign') and",
     "if token in ('min', 'max') and", ['test_problem']),
    ('G2-2: a NaN in a condition is refused as well', EXPR, "if token in ('min', 'max', 'sign') and",
     "if token in ('min', 'max', 'sign', 'if') and", ['test_problem']),
    ('G2-2: the formulas of asinh, acosh and atanh are not among the differences', PROBLEM,
     'if formulas:', 'if False:', ['test_problem']),
    ('G2-3: a mistyped constant is not answered with the nearest', DECK, '    if alike:\n',
     '    if False:\n', ['test_config']),
    ('G2-3: a name nothing defines gets no note either', DECK,
     "    reader.notes.append(f'<{block.name}>: {said}')\n", '', ['test_config']),
    ('G2-3: PerStep without the nearest name', DECK,
     'nearest(\n                step, [b.name', 'str(\n                [step] and [b.name', ['test_config']),
    ('G2-3: SubSolvers without the nearest name', DECK,
     'nearest(\n            schemes[0], [b.name', 'str(\n            [b.name', ['test_config']),
    ('G2-3: Simulation without the nearest name', DECK,
     'nearest(named, [b.name', 'str([b.name', ['test_config']),
    *((f'G2-5: section {n} is not named', PROBLEM, f'section {n})', 'section ?)', ['test_problem'])
      for n in (16, 20, 24, 25, 26, 27, 29)),
    # --- T301 --------------------------------------------------------------------------------
    ('T301: a GPU that is not there is replaced by the CPU', BACKEND,
     '''        raise DeviceError(f"no {platform} is visible''',
     '''        return jax.devices()[0]
        raise DeviceError(f"no {platform} is visible''', ['test_backend', 'test_runs']),
    ('T301: a run whose cores were changed fails after its last frame', RUNS,
     'except costs.EstimateError as why:', 'except KeyError as why:', ['test_runs']),
    ('T301: run does not use the device asked for', RUNS,
     '''    with _on(device):
        p, notes''', '''    with _on(None):
        p, notes''', ['test_runs']),
    ('T301: an array in single precision goes through', RUNS,
     "backend.require_double((p.disc, p.system, p.u0), 'problem')", 'pass', ['test_runs']),
    ('T301: the score counts the first loop that the estimate compiled', RUNS,
     'dataclasses.replace(actual, after_estimate=True)', 'actual', ['test_runs']),
    ('T301: a resumed run forgets what its first frames took', RUNS,
     "r.status.get('frame_seconds', [])[:first + 1]", '[]', ['test_runs']),
    # --- T303 --------------------------------------------------------------------------------
    ('T303: the limiter is disabled', LIMITER, "return name != 'none' and bool(fluids(system))",
     'return False', ['test_limiter']),
    ('T303: it does not act in the stages, only at the end of a step', DRIVER,
     'w, n = limiter.limit(disc, system, w)', 'n = 0', ['test_limiter']),
    ('T303: it does not act at the end of a step, only in the stages', DRIVER,
     '        u, n = limiter.limit(disc, system, u) if limited else (u, 0)\n        return u, n + sum(counts)',
     '        n = 0\n        return u, n + sum(counts)',
     ['test_limiter']),
    ('T303: the stages are not counted', DRIVER, 'return u, n + sum(counts)', 'return u, n',
     ['test_limiter']),
    ('T303: the pressure is not looked at', LIMITER,
     'second = _factor(least, p, sound, xp)', 'second = ones', ['test_limiter']),
    ('T303: the density is not looked at', LIMITER,
     'first = _factor(least, rho, sound, xp)', 'first = ones', ['test_limiter']),
    ('T303: above P1 only the nodes are looked at', LIMITER,
     'points = q if disc.order == 1 else', 'points = q if True else', ['test_limiter']),
    ('T303: the mean is that of the nodes, not of the element', LIMITER,
     'weight = (disc.cub_w * disc.V).sum(axis=0) / disc.cub_w.sum()',
     'weight = xp.ones(u.shape[1]) / u.shape[1]', ['test_limiter']),
    ('T303: an element without a sound mean is scaled too', LIMITER,
     'low = sound & (least', 'low = (least', ['test_limiter']),
    ('T303: a fluid that is not the first is scaled in the wrong place', LIMITER,
     'factors += [ones] * (s.start - at) +', 'factors +=', ['test_limiter']),
    ('T303: a scaled element is scaled again on its own round-off', LIMITER,
     '(1 - 1.01 * FRACTION)', '(1 - FRACTION)', ['test_limiter']),
    ('T303: a refused run does not say where', DRIVER, "else ': ' + _where(", "else '' and _where(",
     ['test_limiter']),
    ('T303: resume does not look at the positivity', FRAMES,
     "\n                         ('positivity', loop.positivity)", '', ['test_io']),
    ('T303: the positivity of a configuration is not passed on', PROBLEM,
     'positivity=c.positivity', "positivity='zhang-shu'", ['test_problem']),
    # --- T306 --------------------------------------------------------------------------------
    ('T306: a component is read from the other end', HELD,
     'else self._first[key[1]]', 'else self._first[-1 - key[1]]', ['test_component_first']),
    ('T306: what depends on the component is taken for one number', HELD,
     'if shape[-1] == 1 and len(shape) <= self.ndim:', 'if len(shape) <= self.ndim:',
     ['test_component_first']),
    ('T306: a difference is taken the wrong way round', HELD,
     'done = self._with(other, lambda a, b: op(b, a))', 'done = self._with(other, op)',
     ['test_component_first']),
    ('T306: the product is not with the transpose', HELD, 'jnp.matmul(a.first, m.T)',
     'jnp.matmul(a.first, m.reshape(m.T.shape))', ['test_component_first']),
    ('T306: a stack kept apart loses its last part', HELD,
     'Held(parts=list(arrays))', 'Held(parts=list(arrays[:-1]) + [0 * arrays[-1]])',
     ['test_component_first']),
    ('T306: a single equation set is held so too', DG,
     'if xp is np or len(system.equations) == 1:', 'if xp is np:', ['test_component_first']),
    # --- T302 --------------------------------------------------------------------------------
    ('T302: threads runs both on every core', INDEPENDENCE,
     "label, device='cpu', cores=None):", "label, device='cpu', cores=None):\n    cores = None",
     ['test_independence.Threads']),
    ('T302: a batch is measured against itself', INDEPENDENCE,
     'alone = [single(u) for u in states]', 'alone = together(states)', ['test_independence.Batch']),
    ('T302: a component is measured against its own round-off', INDEPENDENCE,
     'out[s] = [field] * 3 + [field / c] * 4 + [field]', 'out[s] = most[s]', ['test_independence.Sizes']),
    ('T302: the run beside itself starts from the same values', INDEPENDENCE,
     '(u, *(u * (1 + 2e-16 * np', '(u, *(u * (1 + 0 * np', ['test_independence.Rounding']),
    ('T302: every run beside it starts from the same signs', INDEPENDENCE,
     '2e-16 * np.random.default_rng(k)', '2e-16 * np.random.default_rng(9)', ['test_independence.Rounding']),
    # --- T305 --------------------------------------------------------------------------------
    ('T305: frames of another deck are compared', FORMATION, '    if changed:\n', '    if False:\n',
     ['test_formation']),
    ('T305: frames on another mesh are compared', FORMATION,
     "if core.status['mesh_sha256'] != w['mesh_sha256']:", 'if False:', ['test_formation']),
    ('T305: a window for another deck or step is used', FORMATION,
     "if run.configuration.hash() != w['configuration_hash'] or run.mesh_sha256 != w['mesh_sha256']:",
     'if False:', ['test_formation']),
    ('T305: another frame than the window was made from is used', FORMATION,
     "if _digest(run, n) != f['sha256']:", 'if False:', ['test_formation']),
    ('T305: frames at other times are compared', FORMATION,
     "if not np.isclose(ours.t, f['time'], rtol=1e-12, atol=0):", 'if False:', ['test_formation']),
    ('T305: the window goes on below a floor', FORMATION,
     "if min(min(v) for r in rows for v in r['over_the_floors'].values()) < 1:", 'if False:',
     ['test_formation']),
    ('T305: a difference above the tolerance is within', FORMATION,
     'within=bool((share <= 1).all())', 'within=True', ['test_formation']),
]


def run(checkout, modules):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    began = time.time()
    r = subprocess.run([sys.executable, '-m', 'unittest', '-f', *(f'apollo.tests.{m}' for m in modules)],
                       cwd=checkout, env=env, capture_output=True, text=True)
    said = (r.stdout + r.stderr).strip().splitlines()
    return {'exit': r.returncode, 'verdict': said[-1] if said else '',
            'failing': sorted({ln for ln in said if re.match('(FAIL|ERROR):', ln)})[:3],
            'says': next((ln[:300] for ln in said if re.match(r'[\w.]*(Error|Failure|Refusal)\b', ln)), ''),
            'seconds': round(time.time() - began)}


def main():
    checkout, out, *only = sys.argv[1:]
    git = ('git', '-C', checkout, 'status', '--porcelain')
    if subprocess.run(git, check=True, capture_output=True, text=True).stdout:
        sys.exit(f'{checkout} is not a clean clone; this program rewrites files in it')
    commit = subprocess.run(('git', '-C', checkout, 'rev-parse', 'HEAD'), check=True, capture_output=True, text=True).stdout.strip()
    results = {}
    if os.path.exists(out):
        with open(out) as fh:
            results = json.load(fh)
    for name, path, old, new, modules in DEFECTS:
        if only and not any(o in name for o in only):
            continue
        full = os.path.join(checkout, path)
        with open(full) as fh:
            clean = fh.read()
        if clean.count(old) != 1:
            sys.exit(f'{name}: the text to replace occurs {clean.count(old)} times in {path}')
        try:
            with open(full, 'w') as fh:
                fh.write(clean.replace(old, new))
            results[name] = dict(commit=commit, file=path, tests=modules, **run(checkout, modules))
        finally:
            with open(full, 'w') as fh:
                fh.write(clean)
        if subprocess.run(git, check=True, capture_output=True, text=True).stdout:
            sys.exit('the clone was not restored')
        r = results[name]
        print(f'{"seen  " if r["exit"] else "UNSEEN"} {name}: {r["verdict"]} ({r["seconds"]} s) '
              f'{r["says"][:160]}', flush=True)
        with open(out, 'w') as fh:
            json.dump(results, fh, indent=1)
    wrong = [n for n, r in results.items() if (r['exit'] == 0) != n.startswith('control')]
    sys.exit(f'not as it should be: {wrong}' if wrong else 0)


if __name__ == '__main__':
    main()
