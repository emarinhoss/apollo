"""Gate G3 review: defects of the reviewer's own, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/planted.py CLONE OUT.json [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/planted.py CLONE OUT.json --wider [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/planted.py CLONE OUT.json --rest [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/planted.py CLONE OUT.json --modules=a,b part of a name ...

None of these is among the mutations of the milestone (gates/G3/mutate.py). Each
is one substitution in a clean clone made for the purpose: the file is
rewritten, the test modules named with the defect run in a fresh interpreter,
the file is restored, and the clone is checked to be clean again. "seen" is a
run in which a test fails. The control changes nothing and has to come out
unseen. The exit status is 0 whatever is seen: what is not seen is the finding.

With APOLLO_BIN set the tests that need the frozen solver run too.

--wider is the second pass, for what the first did not see. The defect is
planted again and the modules of WIDER are run that import the changed file and
were not run whole the first time: WIDER is the eight modules written for the
limiter, the driver, the run tools and the two verification programs. Whether a
module imports a file is asked of a fresh interpreter. A defect whose file no
other module of WIDER imports is recorded as that, with nothing run. What
"unseen" means after this pass is "by these eight".

--rest is the third pass, for what the first two did not see. The defect is
planted once more and every other module of the suite is run that imports the
changed file: every apollo/tests/test_*.py of the clone, without the modules of
WIDER and those of the first pass. After it "unseen" means: by every test
module that has loaded the changed file once it is imported. A module that
loads the file only inside a test, or runs it as a program of its own, is not
found this way.

--modules=a,b runs those modules against the defects named, whatever the passes
say. It is for a module that reaches a changed file through a program it
starts: test_independence runs `python3 -m apollo run` in a process of its own,
and that command makes an estimate. test_server starts the server, and loads
what the server loads when it is imported, so the passes find it.
"""
import json
import os
import re
import subprocess
import sys
import time

LIMITER, DRIVER, HELD = (f'apollo/core/{n}.py' for n in ('limiter', 'driver', 'component_first'))
FORMATION, INDEPENDENCE = 'apollo/verify/formation.py', 'apollo/verify/independence.py'
RUNS, BACKEND, SCHEMA, ESTIMATE = ('apollo/tools/runs.py', 'apollo/core/backend.py',
                                   'apollo/config/schema.py', 'apollo/config/estimate.py')
LOOP = ['test_driver', 'test_limiter', 'test_estimate', 'test_runs', 'test_formation']

# name, file, old, new, the test modules that should notice
DEFECTS = [
    ('control: nothing is changed', LIMITER, 'FRACTION = 1e-3', 'FRACTION = 1e-3', ['test_limiter']),
    # --- the limiter -------------------------------------------------------------------------
    ('limiter: an element scaled for its pressure alone is not counted', LIMITER,
     'count = count + ((first < 1) | (second < 1)).sum()', 'count = count + (first < 1).sum()',
     ['test_limiter']),
    ('limiter: above P1 the points on the edges are not looked at', LIMITER,
     '[q, xp.matmul(disc.V, q), xp.matmul(disc.interp, q)], axis=1)',
     '[q, xp.matmul(disc.V, q)], axis=1)', ['test_limiter']),
    ('limiter: it acts only once a value is not positive', LIMITER,
     'low = sound & (least < FRACTION * mean)', 'low = sound & (least <= 0)', ['test_limiter']),
    ('limiter: the pressure is looked at with the density as it was before it was scaled', LIMITER,
     '[rho[..., None] + first[..., None] * (points[..., :1] - rho[..., None]),',
     '[points[..., :1],', ['test_limiter']),
    ('limiter: the place named is that of the largest value', LIMITER,
     'k, n = np.unravel_index(np.nanargmin(v), v.shape)',
     'k, n = np.unravel_index(np.nanargmax(v), v.shape)', ['test_limiter']),
    ('limiter: momentum and energy are scaled with the density', LIMITER,
     '[first * second] + [second] * (s.stop - s.start - 1)',
     '[first * second] * (s.stop - s.start)', ['test_limiter']),
    # --- the driver --------------------------------------------------------------------------
    ('driver: the last step of a limited frame is taken at the time after it', DRIVER,
     'return one(carry, t0 + (steps - 1) * dt, last_dt)', 'return one(carry, t0 + steps * dt, last_dt)',
     LOOP),
    ('driver: every step of a limited frame is taken at the time the frame begins', DRIVER,
     'return one(carry, t0 + i * dt, dt), None', 'return one(carry, t0, dt), None', LOOP),
    ('driver: a frame is accepted if its step is within the larger of the two bounds', DRIVER,
     'within = sound and dt <= min(allowed, after) * (1 + 1e-12)',
     'within = sound and dt <= max(allowed, after) * (1 + 1e-12)', ['test_driver', 'test_limiter']),
    ('driver: after a state that is not finite the frame is tried again with the same step', DRIVER,
     'if sound else dt / 2', 'if sound else dt', ['test_driver', 'test_limiter']),
    ('driver: the bound is read from the state before it is limited', DRIVER,
     'u = _positive()(disc, system, u)[0]', 'pass', ['test_driver', 'test_limiter']),
    ('driver: where a limited run went wrong is looked for without the limiter', DRIVER,
     'acts = limiter.acts(system, loop.positivity)', 'acts = False', ['test_driver', 'test_limiter']),
    # --- the comparison with the solver's frames ---------------------------------------------
    ('formation: a difference is the mean over the nodes, not the largest', FORMATION,
     'return np.abs(a - b).max(axis=(0, 1)) / size', 'return np.abs(a - b).mean(axis=(0, 1)) / size',
     ['test_formation']),
    ('formation: the tolerance is four times the difference of the two steps', FORMATION,
     "tolerance=[FACTOR * e for e in r['step_error']]) for r in rows])",
     "tolerance=[FACTOR * FACTOR * e for e in r['step_error']]) for r in rows])", ['test_formation']),
    ('formation: the floor is held against the largest density', FORMATION,
     'said[block.name] = [float(q[..., 0].min() / block.minDensity),',
     'said[block.name] = [float(q[..., 0].max() / block.minDensity),', ['test_formation']),
    ('formation: the frame the solver is still writing is read', FORMATION,
     'return list(range(last + 1))', 'return list(range(last + 2))', ['test_formation']),
    ('formation: a run from another initial state is the same problem', FORMATION,
     "'dt', 'end', 'frames', 'name'):", "'dt', 'end', 'frames', 'name', 'initial'):",
     ['test_formation']),
    ('formation: a right-hand side may differ by a thousandth of its terms', FORMATION,
     "for n in ('numpy', 'jax')) > 1e-13)", "for n in ('numpy', 'jax')) > 1e-3)", ['test_formation']),
    ('formation: the component named is the one that agrees best', FORMATION,
     'worst = int(share.argmax())', 'worst = int(share.argmin())', ['test_formation']),
    ('formation: only the first frame of the window is compared', FORMATION,
     "for f in w['frames'][:last]:", "for f in w['frames'][:1]:", ['test_formation']),
    # --- independence ------------------------------------------------------------------------
    ('independence: a difference that is not a number is passed over', INDEPENDENCE,
     'float(d.max() if np.isfinite(d).all() else np.inf)', 'float(np.nanmax(d))',
     ['test_independence.Sizes', 'test_independence.Rounding']),
    ('independence: each position of a batch is compared with itself', INDEPENDENCE,
     'places = [difference(p.system, a, same[0]) for a in same]',
     'places = [difference(p.system, a, a) for a in same]', ['test_independence.Batch']),
    ('independence: a momentum is measured against the smaller of its two sizes', INDEPENDENCE,
     'momentum = max(most[s.start + 1:s.start + 4].max(), (q[..., 0] * sound).max())',
     'momentum = min(most[s.start + 1:s.start + 4].max(), (q[..., 0] * sound).max())',
     ['test_independence.Sizes']),
    ('independence: one compiled loop beside itself starts from the same values', INDEPENDENCE,
     'for v in (u, u * (1 + 2e-16 * signs)):', 'for v in (u, u * (1 + 0 * signs)):',
     ['test_independence.Rounding']),
    # --- the operator with the component first -------------------------------------------------
    ('component first: a negation is lost', HELD, 'Held.__neg__ = lambda self: Held(-self.first)',
     'Held.__neg__ = lambda self: Held(self.first)', ['test_component_first']),
    ('component first: of two sources kept apart only the first is added', HELD,
     'return Held(parts=[a + b for a, b in zip(self._parts, other._parts)])',
     'return Held(parts=[a + 0 * b for a, b in zip(self._parts, other._parts)])',
     ['test_component_first']),
    # --- the run tools -------------------------------------------------------------------------
    ('runs: the seconds of a frame are those since the run began', RUNS, '            began = now\n', '',
     ['test_runs']),
    ('runs: the count of a run is that of its last frame', RUNS,
     "status['limited'] = status.get('limited', 0) + f.limited", "status['limited'] = f.limited",
     ['test_runs']),
    ('runs: resume goes on with the default device whatever was asked for', RUNS,
     'with _on(device), _claimed(folder):', 'with _on(None), _claimed(folder):', ['test_runs']),
    ('runs: estimate is made on the default device whatever was asked for', RUNS,
     '    with _on(device):\n        return dataclasses.asdict(',
     '    with _on(None):\n        return dataclasses.asdict(', ['test_runs', 'test_estimate']),
    ('backend: a device name nobody knows is taken for the default device', BACKEND,
     '''        raise DeviceError(f'unknown device {platform!r}: ask for one of {", ".join(PLATFORMS)}')''',
     '        return None', ['test_backend', 'test_runs']),
    ('schema: a configuration that does not say gets no limiter', SCHEMA,
     "positivity: Literal['zhang-shu', 'none'] = 'zhang-shu'",
     "positivity: Literal['zhang-shu', 'none'] = 'none'", ['test_config', 'test_problem', 'test_runs']),
    ('estimate: the loop it times is the one without the limiter', ESTIMATE,
     'advance = driver.frame_loop(p.system, loop, n)', 'advance = driver._compiled(loop.integrator, n)',
     ['test_estimate', 'test_runs']),
]


WIDER = ['test_driver', 'test_limiter', 'test_formation', 'test_independence', 'test_estimate',
         'test_runs', 'test_io', 'test_problem']


def imports(checkout, module, path, known={}):
    """Whether the test module, imported in a fresh interpreter, has loaded the file at `path`."""
    if module not in known:
        r = subprocess.run([sys.executable, '-c', 'import importlib, sys\n'
                            f'importlib.import_module("apollo.tests.{module}")\n'
                            'print("\\n".join(sorted(m for m in sys.modules if m.startswith("apollo."))))'],
                           cwd=checkout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                           capture_output=True, text=True, check=True)
        known[module] = set(r.stdout.split())
    return path[:-3].replace('/', '.') in known[module]


def suite(checkout):
    """Every test module of the clone."""
    return sorted(f[:-3] for f in os.listdir(os.path.join(checkout, 'apollo', 'tests'))
                  if re.fullmatch(r'test_\w+\.py', f))


def run(checkout, modules):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    began = time.time()
    r = subprocess.run([sys.executable, '-m', 'unittest', '-f', *(f'apollo.tests.{m}' for m in modules)],
                       cwd=checkout, env=env, capture_output=True, text=True)
    said = (r.stdout + r.stderr).strip().splitlines()
    return {'exit': r.returncode, 'verdict': said[-1] if said else '',
            'failing': sorted({ln for ln in said if re.match('(FAIL|ERROR):', ln)})[:3],
            'says': next((ln[:300] for ln in said if re.match(r'[\w.]*(Error|Failure|Refusal)\b', ln)), ''),
            'ran': next((ln for ln in said if ln.startswith('Ran ')), ''),
            'seconds': round(time.time() - began)}


def main():
    checkout, out, *only = sys.argv[1:]
    wider, rest = '--wider' in only, '--rest' in only
    given = [o.split('=', 1)[1].split(',') for o in only if o.startswith('--modules=')]
    only = [o for o in only if o not in ('--wider', '--rest') and not o.startswith('--modules=')]
    if wider + rest + len(given) > 1:
        sys.exit('--wider, --rest and --modules are passes of their own: one at a time')
    if given and not only:
        sys.exit('--modules is for the defects named with it')
    git = ('git', '-C', checkout, 'status', '--porcelain')
    if subprocess.run(git, check=True, capture_output=True, text=True).stdout:
        sys.exit(f'{checkout} is not a clean clone; this program rewrites files in it')
    results = {}
    if os.path.exists(out):
        with open(out) as fh:
            results = json.load(fh)
    for name, path, old, new, modules in DEFECTS:
        if only and not any(o in name for o in only):
            continue
        first = modules
        if given:
            modules = given[0]
        if wider or rest:
            reach = [m for m in (suite(checkout) if rest else WIDER) if imports(checkout, m, path)]
            modules = [m for m in reach if m not in first and not (rest and m in WIDER)]
            if not modules:
                results[name] = dict(file=path, old=old, new=new, tests=[], first_pass=first, import_the_file=reach,
                                     exit=0, verdict='no other module of the %s imports the file'
                                     % ('suite' if rest else 'eight'))
                print(f'UNSEEN {name}: {results[name]["verdict"]}', flush=True)
                with open(out, 'w') as fh:
                    json.dump(results, fh, indent=1)
                continue
        full = os.path.join(checkout, path)
        with open(full) as fh:
            clean = fh.read()
        if clean.count(old) != 1:
            sys.exit(f'{name}: the text to replace occurs {clean.count(old)} times in {path}')
        try:
            with open(full, 'w') as fh:
                fh.write(clean.replace(old, new))
            results[name] = dict(file=path, old=old, new=new, tests=modules, **run(checkout, modules))
            if wider or rest:
                results[name].update(first_pass=first, import_the_file=reach)
            if given:
                results[name].update(first_pass=first)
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
    control = [n for n, r in results.items() if n.startswith('control') and r['exit']]
    sys.exit(f'the control was seen: {control}' if control else 0)


if __name__ == '__main__':
    main()
