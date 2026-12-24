"""Gate G2 review: plant defects of the reviewer's own choosing in Milestone 2's
code and see which tests fail.

    git clone . /tmp/g2-clone && git -C /tmp/g2-clone checkout dcf72f4
    python3 specs/001-accelerated-differentiable-core/gates/G2/mutate.py /tmp/g2-clone OUT.json [name ...]

Each defect is one textual substitution in a clean checkout of the delivered
Milestone 2. Test modules run in a fresh interpreter with no bytecode cache; the
file is restored afterwards and its restoration checked. **Give it a clone made
for the purpose**: it rewrites files, and it refuses a checkout that has changes
in it.

Which modules run: those named with the defect, or with G2_ALL=1 the five of
Milestone 2 (test_config, test_problem, test_estimate, test_runs, test_server).
With APOLLO_BIN unset the tests that need the frozen solver skip themselves.
G2_FAILFAST=1 stops a run at its first failure.

The results in results/mutations.json are of two passes: every defect against
the modules named with it; then each defect that pass did not see against all
five modules with the frozen solver present (G2_ALL=1, APOLLO_BIN set), whose
result is kept under "second_pass".

A "seen" is a run in which a test fails. The first entry changes nothing: it has
to come out unseen, or the machine was too busy for the tests that measure time.
"""
import json
import os
import subprocess
import sys
import time

CHECKOUT, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
ALL = ['test_config', 'test_problem', 'test_estimate', 'test_runs', 'test_server']
EVERY = bool(os.environ.get('G2_ALL'))
FAILFAST = ['-f'] if os.environ.get('G2_FAILFAST') else []

DECK, SCHEMA, PROBLEM = 'apollo/config/deck.py', 'apollo/config/schema.py', 'apollo/config/problem.py'
EXPR, ESTIMATE = 'apollo/config/expressions.py', 'apollo/config/estimate.py'
RUNS, SERVER, CLI = 'apollo/tools/runs.py', 'apollo/tools/server.py', 'apollo/tools/cli.py'
C, P, E, R, S = ['test_config'], ['test_problem'], ['test_estimate'], ['test_runs'], ['test_server']

# name, file, old, new, the test modules that should notice.
# A name that begins with a task number is that task's own mutation in tasks.md.
DEFECTS = [
    ('control: nothing is changed', RUNS, "LOCK = '.lock'", "LOCK = '.lock'", ALL),
    # --- decks to configurations -------------------------------------------------------------
    ('T201: the serialiser drops a key (safety)', SCHEMA,
     "return self.model_dump(mode='json', exclude_none=True)",
     "return {k: v for k, v in self.model_dump(mode='json', exclude_none=True).items() "
     "if k != 'safety'}", C + R),
    ('T201: the serialiser drops a key (integrator)', SCHEMA,
     "return self.model_dump(mode='json', exclude_none=True)",
     "return {k: v for k, v in self.model_dump(mode='json', exclude_none=True).items() "
     "if k != 'integrator'}", C + R),
    ('T201: the serialiser drops a key that has no default (cfl)', SCHEMA,
     "return self.model_dump(mode='json', exclude_none=True)",
     "return {k: v for k, v in self.model_dump(mode='json', exclude_none=True).items() "
     "if k != 'cfl'}", C + R),
    ('deck: an unknown key is passed over', DECK,
     """self.fail(block, f"unknown key '{key}'{nearest(key, valid)}")""",
     'unread = (*unread, key)', C),
    ('T202: the word that was meant is not suggested', DECK,
     'close = difflib.get_close_matches(str(word), valid, 1, 0.5)', 'close = []', C + P),
    ('T202: the file is left out of an error of the deck', DECK,
     "raise DeckError(f'{self.where}, block <{block.name}>: {why}')",
     "raise DeckError(f'block <{block.name}>: {why}')", C + P),
    ('deck: 1.5 is taken for the polynomial order 1', DECK,
     'if isinstance(order, float) and order.is_integer():', 'if isinstance(order, float):', C),
    ('deck: the size in DataStructure is not checked', DECK,
     "if size != [0, 'dg', nodes * len(initial.expressions)]:", 'if False:', C),
    ('deck: a line of the .pin that is neither block nor key = value is passed over', DECK,
     'if whole.strip() and not re.fullmatch(', 'if False and not re.fullmatch(', C),
    ('deck: a key set twice in a block keeps the last value', DECK,
     'if key in stack[-1].values:', 'if False:', C),
    ('deck: a block that nothing names gets no note', DECK,
     "r.notes.append(f'<{block.name}> is in <{scope.name}>, but nothing names it')", 'pass', C),
    ('deck: a key the solver does not read gets no note', DECK,
     "self.notes.append(f'<{block.name}> sets {key}, which the C++ solver does not read')",
     'pass', C),
    ('schema: NaN and infinity are accepted for a real', SCHEMA,
     'BeforeValidator(_number), Field(allow_inf_nan=False),', 'BeforeValidator(_number),', C),
    ('schema: 6.5 is accepted for an integer, as 6', SCHEMA,
     'if _number(v) != int(v):', 'if _number(v) != _number(v):', C),
    ('schema: true is accepted for a number', SCHEMA,
     'if isinstance(v, bool) or not isinstance(v, (int, float)):',
     'if not isinstance(v, (int, float)):', C),
    ('schema: -0.0 is kept, and changes the hash', SCHEMA,
     'AfterValidator(lambda v: v + 0.0)]', 'AfterValidator(lambda v: v)]', C),
    ('schema: an unknown key of a configuration file is passed over', SCHEMA,
     "model_config = ConfigDict(extra='forbid', frozen=True)",
     "model_config = ConfigDict(extra='ignore', frozen=True)", C + R),
    # --- configurations to problems ----------------------------------------------------------
    ('problem: of several boundary conditions the k-th goes to tag k + 1', PROBLEM,
     'boundaries={t: conditions[0 if alone else t - 1] for t in tags},',
     'boundaries={t: conditions[0 if alone else t % len(conditions)] for t in tags},', P),
    ('problem: a conductor radius of 0 is a conductor on the axis, not free space', PROBLEM,
     'conductor = b.conductor_radius if (b.conductor_radius or 0) > 0 else np.inf',
     'conductor = b.conductor_radius if b.conductor_radius is not None else np.inf', P),
    ('problem: the initial state is evaluated at the start time, not at 0', PROBLEM,
     'u0 = expressions.evaluate(c.initial, np.asarray(disc.x), np.asarray(disc.y))',
     'u0 = expressions.evaluate(c.initial, np.asarray(disc.x), np.asarray(disc.y), c.start)', P),
    ('problem: the frames between the first and the last come too early', PROBLEM,
     'times = tuple(c.start + (c.end - c.start) * i / c.frames for i in range(c.frames))',
     'times = tuple(c.start + (c.end - c.start) * i / (c.frames + 1) for i in range(c.frames))',
     P + R),
    ('problem: a limiter is not refused', PROBLEM,
     "for part in ('limiters', 'integrals'):", "for part in ('integrals',):", P),
    ('problem: an area integral is not refused', PROBLEM,
     "for part in ('limiters', 'integrals'):", "for part in ('limiters',):", P),
    ('problem: an HLL flux is run as the LF flux', PROBLEM,
     "FLUXES = (None, 'LF')", "FLUXES = (None, 'LF', 'HLL')", P),
    ('problem: the floors are not among the stated differences', PROBLEM,
     'if floors:', 'if False:', P),
    ('problem: the slip wall is not among the stated differences', PROBLEM,
     "if any(b.kind == 'eulerWallBC' for b in c.boundaries):", 'if False:', P),
    ('problem: the integrator is not among the stated differences', PROBLEM,
     "if c.integrator != 'rks2':", 'if False:', P),
    ('problem: a source may read other components than its part does', PROBLEM,
     'if b.OutRange != out or (inp is not None and b.InpRange != inp) or [',
     'if b.OutRange != out or [', P),
    ('problem: a source may write other components than its part does', PROBLEM,
     'if b.OutRange != out or (inp is not None and b.InpRange != inp) or [',
     'if (inp is not None and b.InpRange != inp) or [', P),
    ('problem: the charge source gets chi and epsilon0 exchanged', PROBLEM,
     'twofluid.Charge(b.charge, b.mass, b.epsilon0, b.chi, f, e)',
     'twofluid.Charge(b.charge, b.mass, b.chi, b.epsilon0, f, e)', P),
    ('problem: the resistivity gets the ion mass for the electron mass', PROBLEM,
     'b.charge, b.me, b.mi, b.gas_gamma, b.resistivity, e, i)',
     'b.charge, b.mi, b.me, b.gas_gamma, b.resistivity, e, i)', P),
    ('problem: the safety factor of the configuration is not passed on', PROBLEM,
     'cfl=c.cfl, safety=c.safety)', 'cfl=c.cfl)', P),
    ('problem: the integrator of the configuration is not passed on', PROBLEM,
     'loop = driver.TimeLoop(times=times, integrator=c.integrator,',
     'loop = driver.TimeLoop(times=times,', P + R),
    ('problem: the cfl number of the configuration is not passed on', PROBLEM,
     'integrator=c.integrator, cfl=c.cfl,', 'integrator=c.integrator,', P + E),
    ('problem: a boundary condition of another equation set is accepted', PROBLEM,
     'if kinds != needs:', 'if False:', P),
    ('problem: the numbers of components and of initial expressions may differ', PROBLEM,
     'if first != len(c.initial.expressions):', 'if False:', P),
    # --- the expressions of the initial condition --------------------------------------------
    ('expressions: ^ goes from right to left', EXPR,
     "        while self.peek() == '^':\n            self.next()\n"
     "            v = np.power(v, self.signed() if self.peek() == '-' else self.atom())",
     "        if self.peek() == '^':\n            self.next()\n"
     "            v = np.power(v, self.signed())", P),
    ('expressions: log is the natural logarithm', EXPR, "'log': np.log10,", "'log': np.log,", P),
    ('expressions: if takes every number but 0 for true', EXPR,
     'return np.where(np.asarray(args[0]) == 1, args[1], args[2])',
     'return np.where(np.asarray(args[0]) != 0, args[1], args[2])', P),
    ('expressions: min and max look at their first two arguments only', EXPR,
     'for a in args[1:]:', 'for a in args[1:2]:', P),
    ('expressions: tanh is tan', EXPR, "'tanh': np.tanh,", "'tanh': np.tan,", P),
    ('expressions: sin is cos', EXPR, "'sin': np.sin,", "'sin': np.cos,", P),
    ('expressions: exp is 2^x', EXPR, "'exp': np.exp,", "'exp': np.exp2,", P),
    ('expressions: sign is abs', EXPR, "'sign': np.sign,", "'sign': np.abs,", P),
    ('expressions: atan is atanh', EXPR, "'atan': np.arctan,", "'atan': np.arctanh,", P),
    ('expressions: log2 is log10', EXPR, "'log2': np.log2,", "'log2': np.log10,", P),
    ('expressions: _e is 2.7', EXPR, "'_e': np.e}", "'_e': 2.7}", P),
    ('expressions: a result that is not finite is passed on', EXPR,
     'if not np.isfinite(v).all():', 'if False:', P),
    ('expressions: a constant may have the name of a coordinate', EXPR,
     'if name in values:', 'if False:', P),
    ('expressions: a minus directly before _ is not refused', EXPR,
     "if '-_' in text:", 'if False:', P),
    # --- the cost estimate -------------------------------------------------------------------
    ('estimate: the steps of a frame are rounded down', 'apollo/core/driver.py',
     'return max(1, math.ceil(length / target))', 'return max(1, math.floor(length / target))',
     E + ['test_driver']),
    ('T203: the score does not look at the device', ESTIMATE,
     "for name in ('configuration_hash', 'device', 'cores'):",
     "for name in ('configuration_hash', 'cores'):", E + R),
    ('estimate: the score does not look at the configuration', ESTIMATE,
     "for name in ('configuration_hash', 'device', 'cores'):",
     "for name in ('device', 'cores'):", E + R),
    ('estimate: the score does not look at the number of cores', ESTIMATE,
     "for name in ('configuration_hash', 'device', 'cores'):",
     "for name in ('configuration_hash', 'device'):", E + R),
    ('estimate: the memory leaves out what the program needs for itself', ESTIMATE,
     'return int(m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes)',
     'return int(m.argument_size_in_bytes + m.output_size_in_bytes)', E),
    ('estimate: the compilation is left out of the time', ESTIMATE,
     'seconds=per_step * sum(counts) + compile_seconds * len(set(counts)))',
     'seconds=per_step * sum(counts))', E),
    ('estimate: the time is that of the first frame only', ESTIMATE,
     'seconds=per_step * sum(counts) + compile_seconds * len(set(counts)))',
     'seconds=per_step * counts[0] + compile_seconds * len(set(counts)))', E + R),
    ('estimate: steps are called exact with a fluid nearly as fast as light', ESTIMATE,
     'v.ndim > 0 and 2 * v.max() >= most for v in speeds)',
     'v.ndim > 0 and v.max() >= most for v in speeds)', E),
    ('estimate: an initial state without a timestep bound gets an estimate', ESTIMATE,
     'if bound == math.inf and np.isfinite(p.u0).all():', 'if False:', E),
    # --- runs ----------------------------------------------------------------------------------
    ('T204: a folder that is not empty is run into', RUNS,
     'if set(os.listdir(folder)) - {LOCK}:', 'if False:', R),
    ('T204: two runs may go on in one folder', RUNS,
     'fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)', 'pass', R),
    ('T204: the budget is not held against the estimate', RUNS,
     '        _within(budget_seconds, e.seconds)\n', '', R),
    ('T204: a budget of 0 or less is accepted', RUNS,
     'if seconds is not None and not seconds > 0:', 'if False:', R),
    ('T204: resume does not look at the budget', RUNS,
     '    if budget_seconds is not None:\n        _within(budget_seconds, _estimate(p).seconds',
     '    if False:\n        _within(budget_seconds, _estimate(p).seconds', R),
    ('runs: resume holds the whole estimate against the budget, not what is left', RUNS,
     '_estimate(p).seconds * (1 - first / p.configuration.frames))', '_estimate(p).seconds)', R),
    ('T204: compare does not look at the meshes', RUNS,
     "if a.status['mesh_sha256'] != b.status['mesh_sha256']:", 'if False:', R),
    ('T204: compare does not look at the orders', RUNS, 'if ca.order != cb.order:', 'if False:', R),
    ('T204: compare does not look at the times', RUNS,
     'if not np.isclose(fa.t, fb.t, rtol=1e-12, atol=0):', 'if False:', R),
    ('T204: compare does not look at the components', RUNS, 'if names != others:', 'if False:', R),
    ('runs: compare takes the relative difference over the second run', RUNS,
     'diff, base = fb.u - fa.u, fa.u', 'diff, base = fb.u - fa.u, fb.u', R),
    ('runs: compare says identical for runs that differ', RUNS,
     "'identical': bool(np.array_equal(fa.u, fb.u)),",
     "'identical': bool(np.allclose(fa.u, fb.u)),", R),
    ('T204: a mesh changed since the run began is accepted', RUNS,
     "if _sha256(self.mesh) != self.status['mesh_sha256']:", 'if False:', R),
    ('T204: a frame of another configuration is accepted', RUNS,
     "if stored.provenance['configuration_hash'] != self.configuration.hash():", 'if False:', R),
    ('T204: a frame under another number is accepted', RUNS,
     "if stored.frame.index != int(re.search(r'(\\d+)\\.npz$', path)[1]):", 'if False:', R),
    ('runs: diagnose calls every run complete', RUNS,
     "'complete': r.indices == list(range(c.frames + 1)),", "'complete': True,", R),
    ('runs: the integral in diagnose leaves out the weights', RUNS,
     "'integral': float((w[..., 0] * (d.V @ f.u)[..., i]).sum()),",
     "'integral': float((d.V @ f.u)[..., i].sum()),", R),
    ('runs: diagnose gives the place of the largest value, not of the largest size', RUNS,
     'at = np.unravel_index(np.abs(v).argmax(), v.shape)',
     'at = np.unravel_index(v.argmax(), v.shape)', R),
    ('runs: a key given twice in a configuration file keeps the last', RUNS,
     'data = json.load(fh, object_pairs_hook=_no_repeats)', 'data = json.load(fh)', R),
    ('runs: a run that failed stays recorded as running', RUNS,
     "_write_json(path, dict(status, status='failed', reason=str(e)))", 'pass', R),
    ('runs: a source that is neither deck nor configuration is read as a deck', RUNS,
     "if not source.endswith(('.pin', '.inp')):", 'if False:', R),
    ('runs: the estimate is not stored with the run', RUNS,
     "    _write_json(os.path.join(folder, 'estimate.json'), dataclasses.asdict(e))\n", '', R),
    ('runs: the notes of the deck are not stored with the run', RUNS,
     "'resumed': [], 'notes': list(notes),", "'resumed': [], 'notes': [],", R),
    # --- the server and the command line -----------------------------------------------------
    ('T205: a budget above the limit of the server is accepted', SERVER,
     'if budget_seconds > limit:', 'if False:', S),
    ('server: a path outside the root is accepted', SERVER,
     'if os.path.commonpath([root, full]) != root:', 'if False:', S),
    ('server: a link out of a run folder is followed', SERVER,
     '            _under(root, os.path.join(folder, name))', '            pass', S),
    ('server: a mesh outside the root is read', SERVER,
     '_under(root, os.path.join(folder, runs.mesh_of(source)))', 'runs.mesh_of(source)', S),
    ('server: run writes .vtu files as well', SERVER,
     'within_limit(budget_seconds), vtu=False),', 'within_limit(budget_seconds), vtu=True),', S),
    ('command line: a refusal ends with status 0', CLI,
     'result, status = e.as_dict(), 2', 'result, status = e.as_dict(), 0', R),
]


def run(modules):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    began = time.time()
    r = subprocess.run([sys.executable, '-m', 'unittest'] + FAILFAST
                       + [f'apollo.tests.{m}' for m in modules],
                       cwd=CHECKOUT, env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    verdict = tail[-1] if tail else ''
    failing = sorted({ln.split()[1] for ln in tail if ln.startswith(('FAIL:', 'ERROR:'))})
    return dict(exit=r.returncode, verdict=verdict, failing=failing[:12],
                failing_count=len(failing), seconds=round(time.time() - began),
                with_the_solver=bool(os.environ.get('APOLLO_BIN')))


def main():
    status = subprocess.run(['git', 'status', '--short'], cwd=CHECKOUT, capture_output=True, text=True)
    if status.returncode or status.stdout.strip():
        sys.exit(f'{CHECKOUT} is not a clean git checkout; this program rewrites files in it')
    names = [d[0] for d in DEFECTS]
    if len(set(names)) != len(names) or ONLY - set(names):
        sys.exit(f'a name is given twice or is not in the list: {sorted(ONLY - set(names))}')
    try:
        with open(OUT) as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {}
    for name, path, old, new, modules in DEFECTS:
        modules = ALL if EVERY else modules
        if (ONLY and name not in ONLY) or (not ONLY and name in results):
            continue
        full = os.path.join(CHECKOUT, path)
        with open(full) as fh:
            clean = fh.read()
        if clean.count(old) != 1:
            results[name] = dict(error=f'the text to replace occurs {clean.count(old)} times')
            print(name, '->', results[name], flush=True)
            continue
        try:
            with open(full, 'w') as fh:
                fh.write(clean.replace(old, new))
            results[name] = dict(file=path, tests=modules, **run(modules))
        finally:
            with open(full, 'w') as fh:
                fh.write(clean)
        status = subprocess.run(['git', 'status', '--short'], cwd=CHECKOUT, capture_output=True,
                                text=True).stdout.strip()
        assert status == '', f'the checkout was not restored: {status}'
        r = results[name]
        print(f'{"SEEN  " if r["exit"] else "UNSEEN"} {name}: {r["verdict"]} '
              f'({r["failing_count"]} failing, {r["seconds"]} s)', flush=True)
        with open(OUT, 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
