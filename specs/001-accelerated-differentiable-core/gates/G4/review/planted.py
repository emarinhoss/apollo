"""Gate G4 review: defects of the reviewer's own, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json --wider [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json --rest [part of a name ...]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json --evidence part of a name ...
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json --together FIRST.json [...]
                                [--modules test_fit,test_edge] [--limit SECONDS] [--only PART] [--without PART]

None of these is among the mutations of the milestone (gates/G4/mutate.py), but
for seven: the six at the end of the list and "driver: every step of a frame is
taken at the time of its first". Those are mutations of this milestone and the
last, and defects of the last review and of the first, whose text the
milestone's work has moved, so that the programs that hold them no longer find
it (stored.py beside this file counts them). They are written here for the
lines as they are now. The program is gates/G3/review/planted.py with another
list and other modules for its second pass: one substitution in a clean clone,
the test modules named with it in a fresh interpreter, the file restored. "seen"
is a run in which a test fails; the control changes nothing and has to come out
unseen. The exit status is 0 whatever is seen: what is not seen is the finding.

--wider plants what the first pass did not see once more and runs the modules
of WIDER that import the changed file and were not run whole the first time;
--rest does the same with every other module of the suite. --evidence plants the
defects named and asks `python3 -m apollo.verify.gate_g4 --check` in place of
the tests: whether the committed evidence would still be reproduced.

--together FIRST.json [...] is what this review used in place of --wider and
--rest, which take a run of half the suite for every defect: every defect that
the results named have as unseen is planted at once, and the whole suite is run
once (APOLLO_BIN names the solver, so that nothing is skipped). The tests that
fail are then run again, a class at a time: with all of those defects that no
earlier class has been found to see, and if one fails beside them, with halves
of them down to one defect alone, which says which it sees. The pass keeps
what it has in OUT.json and a start after a stop takes up from there. With
--modules the first run is of those test modules alone, in place of the suite;
--limit stops any one run after that many seconds, and a run that is stopped is
not a pass; --only and --without choose among the defects by part of a name.
What is left is unseen by every test of the suite, planted beside the others:
that one of them hides what another would show is possible and was not looked
for.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GRAD, DRIVER, TWOFLUID = 'apollo/core/grad.py', 'apollo/core/driver.py', 'apollo/core/physics/twofluid.py'
PARAMETERS, PROBLEM, ESTIMATE = (f'apollo/config/{n}.py' for n in ('parameters', 'problem', 'estimate'))
LEAST, RUNS, SAMPLE = (f'apollo/fit/{n}.py' for n in ('least_squares', 'runs', 'sample'))
INVERSE, COLUMN, COLUMN_FIT, INDEPENDENCE = (f'apollo/verify/{n}.py' for n in (
    'inverse', 'column', 'column_fit', 'independence'))

LOOP = ['test_driver', 'test_limiter', 'test_estimate', 'test_runs', 'test_formation']
EDGE = ['test_edge.Applied', 'test_edge.EmptyColumn', 'test_edge.SmallSignal']
REFUSED = ['test_problem.Refusals', 'test_edge.CoilEdge', 'test_edge.Supply', 'test_edge.Applied', 'test_edge.Column']
# the two tests of the coils' edge that run nothing, and what is refused without its two runs
COILS = ['test_edge.CoilEdge.test_what_it_imposes_and_what_it_leaves', 'test_edge.CoilEdge.test_what_is_refused']
REFUSED_FIRST = ['test_problem.Refusals', COILS[1], 'test_edge.Supply', 'test_edge.Applied', 'test_edge.Column']

COIL_WALL = ('jump = 2 * (along - (by * nx - bx * ny))\n'
             '        blocks = [(s, mirror_momentum(q[..., s:s + 5], nx, ny, xp)) for s in self.fluids]')

# name, file, old, new, the test modules (or module.Class) that should notice
DEFECTS = [
    ('control: nothing is changed', GRAD, 'CHUNK = 32', 'CHUNK = 32', ['test_grad.StepsHeld']),
    # --- T401: derivatives -------------------------------------------------------------------
    ('grad: what the loss asks at the start is not carried back', GRAD,
     '        slope = slope + pulls[0]\n', '        slope = slope + 0 * pulls[0]\n', ['test_grad']),
    ('grad: reverse mode leaves out that the start depends on the values', GRAD,
     'gathered, pull(slope)[0])', 'gathered, pull(0 * slope)[0])', ['test_grad']),
    ('grad: reverse mode takes every step of a frame at the time of its first', GRAD,
     'w, t0 + i * dt, h)[0]', 'w, t0, h)[0]', ['test_grad']),
    ('grad: reverse mode takes the last step of a frame at the size of the others', GRAD,
     'h = self.jnp.where(i == steps - 1, last_dt, dt)', 'h = dt', ['test_grad']),
    ('grad: reverse mode takes one step more than a frame has', GRAD,
     'jax.lax.cond(i < steps,', 'jax.lax.cond(i <= steps,', ['test_grad']),
    ('grad: forward mode with one value forgets what was pushed so far', GRAD,
     'u, n, one = along(seeds[0], du[0])', 'u, n, one = along(seeds[0], 0 * du[0])', ['test_grad']),
    ('grad: forward mode with several values forgets what was pushed so far', GRAD,
     'return jax.vmap(along, out_axes=(None, None, 0))(seeds, du)',
     'return jax.vmap(along, out_axes=(None, None, 0))(seeds, 0 * du)', ['test_grad.ThreeWays']),
    ('grad: forward mode starts from a state that does not depend on the values', GRAD,
     'du = self._start_pushed(values, seeds)', 'du = 0 * self._start_pushed(values, seeds)', ['test_grad.ThreeWays']),
    ('grad: the states held beside the program are two, not six', GRAD, 'HELD = 6', 'HELD = 2',
     ['test_grad.Cost']),
    ('grad: the record takes the last step of a frame for one of the others', GRAD,
     'last_dt=tuple(f.last_dt for f in kept)', 'last_dt=tuple(f.dt for f in kept)', ['test_grad.StepsHeld']),
    ('grad: values of single precision are taken', GRAD,
     "values = backend.require_float64(self.jnp.asarray(values), 'values')", 'values = self.jnp.asarray(values)',
     ['test_grad.StepsHeld']),
    ('grad: the host is said to keep the states before the chunks alone', GRAD,
     'host=(self._chunks() + len(self.record.steps) + 1) * int(u.nbytes)', 'host=self._chunks() * int(u.nbytes)',
     ['test_grad.Cost']),
    ('driver: every step of a frame is taken at the time of its first', DRIVER,
     'one(disc, system, carry[0], t0 + i * dt, jnp.where(', 'one(disc, system, carry[0], t0, jnp.where(',
     LOOP + ['test_grad']),
    ('parameters: of two numbers of one block the second undoes the first', PARAMETERS,
     'new[block] = dataclasses.replace(new[block], **{field: v})',
     'new[block] = dataclasses.replace(parts[block][2], **{field: v})', ['test_grad.Names']),
    ('parameters: a number of a boundary is put at its first tag alone', PARAMETERS,
     '**dict.fromkeys(tags, part)})', '**dict.fromkeys(tags[:1], part)})', ['test_grad.Names']),
    ('parameters: a key is taken though the part has another value for it', PARAMETERS,
     'if isinstance(v, float) and field in fields and getattr(part, field) == v:',
     'if isinstance(v, float) and field in fields:', ['test_grad.Names']),
    ('parameters: what sets the steps is not refused as that', PARAMETERS, 'if name in _STEPS:', 'if False:',
     ['test_grad.Names']),
    ('parameters: the corner is looked for at chi alone', PARAMETERS,
     "and key in ('chi', 'gamma') and", "and key in ('chi',) and", ['test_grad.Names']),
    # --- T402 and T403: the fit ----------------------------------------------------------------
    ('fit: the degrees of freedom are the number of data', LEAST, 'freedom = len(r) - len(s)', 'freedom = len(r)',
     ['test_fit']),
    ('fit: an unknown sigma is taken from the residuals over the number of data', LEAST,
     'J = J / max((chi2 / max(len(r) - len(s), 1)) ** 0.5, np.finfo(float).tiny)',
     'J = J / max((chi2 / len(r)) ** 0.5, np.finfo(float).tiny)', ['test_fit']),
    ('fit: what the run resolves is not looked at', LEAST,
     'enough = np.linalg.norm(np.broadcast_to(resolution, data.shape) * weight)',
     'enough = 0 * np.linalg.norm(np.broadcast_to(resolution, data.shape) * weight)', ['test_fit']),
    ('fit: the count of the limiter is that of the last evaluation alone', LEAST,
     "limited += getattr(seen, 'limited', 0)", "limited = getattr(seen, 'limited', 0)", ['test_fit']),
    ('fit: a step is taken though the sum of squares does not fall', LEAST,
     'if new is not None and new[0] @ new[0] < r @ r:', 'if new is not None:', ['test_fit']),
    ('fit: a parameter with a sigma above its scale is called identified', LEAST,
     'identified = (np.sqrt(np.diag(C)) <= most * scale) & ~(np.abs(none) > SHARE).any(axis=0)',
     'identified = ~(np.abs(none) > SHARE).any(axis=0)',
     ['test_fit.Search', 'test_fit.Uncertainty.test_what_the_data_do_not_constrain_has_no_value']),
    ('fit: what is not identified is given a value all the same', LEAST,
     'values=np.where(identified, at, np.nan)', 'values=at',
     ['test_fit.Search', 'test_fit.Uncertainty.test_what_the_data_do_not_constrain_has_no_value']),
    ('fit: the search goes on to a hundredth of what was asked', LEAST,
     '<= max(enough, within * one):', '<= max(enough, 0.01 * within * one):',
     ['test_fit.Search', 'test_fit.Vortex.test_the_error_falls_at_the_design_order']),   # the second: by --together
    ('runs: one step more is said to change nothing', RUNS,
     "what='a run with one step more in every frame') - here",
     "what='a run with one step more in every frame') * 0",       # the second test: found by --together
     ['test_fit.Search', 'test_fit.Uncertainty.test_the_steps_are_held_until_a_state_does_not_allow_them']),
    ('runs: the count of the limiter in a forward pass is not passed on', RUNS,
     '                limited += n\n', '                limited += 0 * n\n', ['test_fit.Search']),
    ('runs: the refusals of the run whose steps are held are not counted', RUNS,
     'self.refusals += sum(f.refusals for f in frames)', 'self.refusals += 0',
     ['test_fit.Search', 'test_fit.Uncertainty.test_the_steps_are_held_until_a_state_does_not_allow_them']),
    ('runs: a state is asked about the step before it alone', RUNS,
     'if not bound >= max(dt[max(i - 1, 0)], dt[min(i, len(dt) - 1)]) * (1 - 1e-12):',
     'if not bound >= dt[max(i - 1, 0)] * (1 - 1e-12):',
     ['test_fit.Uncertainty.test_the_steps_are_held_until_a_state_does_not_allow_them', 'test_fit.Search']),
    ('runs: the cost of a fit leaves out one of its three runs', RUNS,
     'return run_seconds * (3 + PASS * parameters * evaluations)',
     'return run_seconds * (2 + PASS * parameters * evaluations)', ['test_fit.Search']),
    ('sample: a point outside the mesh is given the nearest triangle', SAMPLE,
     'if (inside[k, n] < -1e-9).any():', 'if False:', ['test_fit']),
    ('sample: the two coordinates inside a triangle are exchanged', SAMPLE,
     'basis = element.vandermonde(order, 2 * a[k, n] - 1, 2 * b[k, n] - 1)',
     'basis = element.vandermonde(order, 2 * b[k, n] - 1, 2 * a[k, n] - 1)', ['test_fit', 'test_edge.Column']),
    ('inverse: the order is counted by the number of triangles, not by their side', INVERSE,
     "rows[-1]['observed_order'] = float(np.log(max(a['errors']) / max(b['errors']))\n"
     "                                               / np.log(np.sqrt(b['triangles'] / a['triangles'])))",
     "rows[-1]['observed_order'] = float(np.log(max(a['errors']) / max(b['errors']))\n"
     "                                               / np.log(b['triangles'] / a['triangles']) * 4)", ['test_fit']),
    ('inverse: the error of a fit is its smallest, not its largest', INVERSE,
     "return float((np.abs(found.values - TRUTH) / SCALE).max())",
     "return float((np.abs(found.values - TRUTH) / SCALE).min())", ['test_fit']),
    # --- T404: the published column ------------------------------------------------------------
    ('column: the interval that 1.7 allows is twice as wide', COLUMN_FIT,
     'ALLOWED = ALLOWED * (1.65 / 1.7) ** 2, ALLOWED * (1.75 / 1.7) ** 2',
     'ALLOWED = ALLOWED * (1.6 / 1.7) ** 2, ALLOWED * (1.8 / 1.7) ** 2', ['test_edge.Fitting']),
    ('column: the mesh gives the smaller of its two shifts to the uncertainty', COLUMN_FIT,
     'of_the_mesh=max(map(abs, meshes)))', 'of_the_mesh=min(map(abs, meshes)))', ['test_edge.Fitting']),
    ('column: the mesh is called converged whatever the two runs say', COLUMN_FIT,
     "mesh_converged=len(meshes) > 1 and max(meshes) - min(meshes) < parts['of_the_mesh'] / 2,",
     'mesh_converged=True,', ['test_edge.Fitting']),
    ('column: the uncertainty leaves out the digitization', COLUMN_FIT,
     "of_the_digitization=abs(f['of_the_first_digitization'] - f['of_the_second']) / 2,",
     'of_the_digitization=0.0,', ['test_edge.Fitting']),
    ('column: the interval is not widened where chi2 is above its freedom', COLUMN_FIT,
     "of_the_residuals=f['sigma'] * max(1.0, np.sqrt(f['chi2'] / f['freedom'])),", "of_the_residuals=f['sigma'],",
     ['test_edge.Fitting']),
    ('column: the fitted value agrees wherever it is', COLUMN_FIT, 'agrees=ALLOWED[0] <= value <= ALLOWED[1],',
     'agrees=True,', ['test_edge.Fitting']),
    ('column: a prediction holds whatever its half height', COLUMN_FIT,
     'abs(a - b) <= 0.2 and abs(m / n - 1) <= 0.05', 'abs(m / n - 1) <= 0.05', ['test_edge.Fitting']),
    ('column: a prediction holds whatever its mean', COLUMN_FIT,
     'abs(a - b) <= 0.2 and abs(m / n - 1) <= 0.05', 'abs(a - b) <= 0.2', ['test_edge.Fitting']),
    ('column: a prediction holds though the limiter acted', COLUMN_FIT,
     "said['holds'] = bool(r['limited'] == 0 and r['refusals'] == 0 and", "said['holds'] = bool(r['refusals'] == 0 and",
     ['test_edge.Fitting']),
    ('column: a prediction holds though a step was refused', COLUMN_FIT,
     "said['holds'] = bool(r['limited'] == 0 and r['refusals'] == 0 and", "said['holds'] = bool(r['limited'] == 0 and",
     ['test_edge.Fitting']),
    ('column: the mutation is seen at any distance from the fit', COLUMN_FIT, 'counts and off > 5 and',
     'counts and off > 0 and', ['test_edge.Fitting']),
    ('column: the mutation is seen inside the interval too', COLUMN_FIT,
     'off > 5 and not ALLOWED[0] <= last <= ALLOWED[1]))', 'off > 5))', ['test_edge.Fitting']),
    ('column: the bracketing search ends before a run is made at its least', COLUMN_FIT,
     'converged = bool(len(path) > 1 and sides and abs(at - path[-1]) < width)',
     'converged = bool(sides and abs(at - path[-1]) < width)', ['test_edge.Fitting']),
    ('column: the search by whole runs ends at twice a sigma', COLUMN_FIT, 'converged = abs(step) < width',
     'converged = abs(step) < 2 * width', ['test_edge.Fitting']),
    ('column: a step is chosen 0.5 G from the well at half of it', COLUMN_FIT,
     "good = [c for c, d in apart.items() if d <= 0.2 and not", "good = [c for c, d in apart.items() if d <= 0.5 and not",
     ['test_edge.Fitting']),
    ('column: a step is chosen whose run was refused a step', COLUMN_FIT,
     "and not (at[c]['limited'] or at[c]['refusals'])]", "and not at[c]['limited']]", ['test_edge.Fitting']),
    ('column: the digitized zero of time is worth 0.01 us', COLUMN_FIT,
     'return np.hypot(2.0, 0.1 * np.gradient(well, t))', 'return np.hypot(2.0, 0.01 * np.gradient(well, t))',
     ['test_edge.Fitting']),
    ('column: the well is read at one point beside the axis', COLUMN,
     'return lambda u: (axial - (w * u[k][..., bz]).sum(axis=1).mean()) / GAUSS',
     'return lambda u: (axial - (w * u[k][..., bz]).sum(axis=1)[0]) / GAUSS', ['test_edge']),
    ('column: the charge of the electrons is left out of Gauss', COLUMN,
     'rho = charge * (q[..., 5] / masses[1] - q[..., 0] / masses[0])', 'rho = charge * (q[..., 5] / masses[1])',
     ['test_edge.Column']),
    # --- the edges and the supply (T404, T405) -------------------------------------------------
    ('edge: the driven edge leaves the axial field as it is inside', TWOFLUID,
     '2 * self.B_axial - bz, -phi, psi], axis=-1))]', 'bz, -phi, psi], axis=-1))]', EDGE),
    ('edge: the driven edge does not turn phi over', TWOFLUID,
     '2 * self.B_axial - bz, -phi, psi], axis=-1))]', '2 * self.B_axial - bz, phi, psi], axis=-1))]', EDGE),
    ('edge: the rate of the rise is not the derivative of the rise', TWOFLUID,
     'df = 30 * (s * (1 - s)) ** 2 / self.rise_time', 'df = 30 * (s * (1 - s)) / self.rise_time', EDGE),
    ('edge: the electrons outside have no energy of motion', TWOFLUID,
     'energy = self.pressure / (self.gas_gamma - 1) + 0.5 * self.density * sum(a * a for a in v)',
     'energy = self.pressure / (self.gas_gamma - 1) + 0 * sum(a * a for a in v)', EDGE),
    ('edge: the ions cross the driven edge as they are', TWOFLUID,
     'blocks.append((self.ions, mirror_momentum(q[..., self.ions:self.ions + 5], nx, ny, xp)))',
     'blocks.append((self.ions, q[..., self.ions:self.ions + 5]))', EDGE),
    ("edge: the coils' edge leaves the axial field as it is inside", TWOFLUID,
     '2 * xp.interp(t, self.times, self.axial) - bz, -phi, -psi]', 'bz, -phi, -psi]', COILS),
    ("edge: the coils' edge does not turn psi over", TWOFLUID, '- bz, -phi, -psi], axis=-1)))',
     '- bz, -phi, psi], axis=-1)))', COILS),
    ("edge: the coils' edge does not turn phi over", TWOFLUID, '- bz, -phi, -psi], axis=-1)))',
     '- bz, phi, -psi], axis=-1)))', COILS),
    ('edge: on a side of the polygon the radial field is left out of what is held', TWOFLUID,
     'along = self.azimuthal(x, y, t, xp) * cos + (bx * x + by * y) / r * sin',
     'along = self.azimuthal(x, y, t, xp) * cos', COILS),
    ("edge: the fluids cross the coils' edge as they are", TWOFLUID, COIL_WALL,
     COIL_WALL.replace('mirror_momentum(q[..., s:s + 5], nx, ny, xp)', 'q[..., s:s + 5]'), COILS),
    ("edge: the coils' field is that of the first time of its table", TWOFLUID,
     'return 2 * xp.interp(t, self.times, self.vacuum)', 'return 2 * xp.interp(self.times[0], self.times, self.vacuum)',
     COILS),
    ("supply: each fluid comes at the other's temperature", TWOFLUID,
     'self.electrons + 4: heat * self.electron_temperature,', 'self.electrons + 4: heat * self.ion_temperature,',
     ['test_edge.Supply']),
    ('supply: it takes plasma away where there is more than its density', TWOFLUID,
     'rate = xp.maximum(self.density - q[..., self.ions] / self.ion_mass, 0.0) / self.time',
     'rate = (self.density - q[..., self.ions] / self.ion_mass) / self.time', ['test_edge.Supply']),
    ("problem: a coils' edge whose times do not rise is taken", PROBLEM,
     'or not len(t) == len(b.vacuum) == len(b.axial) or not (np.diff(t) > 0).all():',
     'or not len(t) == len(b.vacuum) == len(b.axial):', REFUSED_FIRST),
    ('problem: a driven edge with nothing outside it is taken', PROBLEM,
     'if min(b.rise_time, b.density, b.pressure, b.gas_gamma - 1) <= 0:',
     'if min(b.rise_time, b.pressure, b.gas_gamma - 1) <= 0:', REFUSED_FIRST),
    ('problem: a supply with a time of 0 is taken', PROBLEM,
     'if min(b.density, b.time, b.me, b.mi, b.electron_temperature, b.ion_temperature, b.gas_gamma - 1) <= 0:',
     'if min(b.density, b.me, b.mi, b.electron_temperature, b.ion_temperature, b.gas_gamma - 1) <= 0:',
     REFUSED_FIRST),
    # --- carried from Gate G3 --------------------------------------------------------------------
    ('independence: two measures of what rounding does are enough', INDEPENDENCE, 'AT_LEAST = 3', 'AT_LEAST = 2',
     ['test_independence']),
    ('independence: a comparison is read against measures by any route', INDEPENDENCE,
     "if measured['what'] != 'rounding-run':", 'if False:', ['test_independence']),
    ('independence: the bound is five times the largest measure', INDEPENDENCE,
     'TIMES = 10\nAT_LEAST', 'TIMES = 5\nAT_LEAST',
     ['test_independence']),
    ('estimate: a compilation is counted for every number of steps', ESTIMATE,
     'seconds=per_step * sum(counts) + compile_seconds,',
     'seconds=per_step * sum(counts) + compile_seconds * len(set(counts)),', ['test_estimate']),
    # --- mutations of this and the last milestone whose text has moved since they were seen ---------
    ('moved, T402: the samples are of another time', INVERSE, 'def data(sampled_at=END, at=None):',
     'def data(sampled_at=END + 0.05, at=None):', ['test_fit.Vortex']),
    ('moved, T303: the limiter does not act at the end of a step, only in the stages', DRIVER,
     '        u, n = limiter.limit(disc, system, u) if limited else (u, 0)\n        return u, n + sum(counts)',
     '        n = 0\n        return u, n + sum(counts)', ['test_limiter', 'test_driver']),
    ('moved, T303: the stages are not counted', DRIVER, 'return u, n + sum(counts)', 'return u, n',
     ['test_limiter', 'test_driver']),
    ('moved, G3 review: the last step of a frame is taken at the time after it', DRIVER,
     'one(disc, system, carry[0], t0 + i * dt, jnp.where(',
     'one(disc, system, carry[0], t0 + jnp.where(i == steps - 1, i + 1, i) * dt, jnp.where(', LOOP),
    ('moved, G3 review: the loop the estimate times is the one without the limiter', ESTIMATE,
     'advance = driver.frame_loop(p.system, loop)', 'advance = driver._compiled(loop.integrator)',
     ['test_estimate', 'test_runs']),
    ('moved, G1 review: every step one step late in time', DRIVER,
     'one(disc, system, carry[0], t0 + i * dt, jnp.where(',
     'one(disc, system, carry[0], t0 + (i + 1) * dt, jnp.where(', ['test_driver', 'test_exact']),
]

WIDER = ['test_grad', 'test_fit', 'test_edge', 'test_driver', 'test_estimate', 'test_independence',
         'test_formation', 'test_problem', 'test_runs', 'test_limiter']
TESTS = 295                 # of the whole suite at the gate's commit, none skipped where the solver is built


def by_the_evidence(checkout, out, only):
    """Each defect named, planted, and the gate's own check asked in place of the tests."""
    import json
    import subprocess
    import time
    clean_clone = ('git', '-C', checkout, 'status', '--porcelain')
    if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
        sys.exit(f'{checkout} is not a clean clone; this program rewrites files in it')
    results = {}
    if os.path.exists(out):
        with open(out) as fh:
            results = json.load(fh)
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
            r = subprocess.run([sys.executable, '-m', 'apollo.verify.gate_g4', '--check'], cwd=checkout,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
        finally:
            with open(full, 'w') as fh:
                fh.write(clean)
        if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
            sys.exit('the clone was not restored')
        said = (r.stdout + r.stderr).strip().splitlines()
        results[name] = dict(file=path, old=old, new=new, command='python3 -m apollo.verify.gate_g4 --check',
                             exit=r.returncode, says=[ln[:200] for ln in said[-4:]], seconds=round(time.time() - began))
        print(f'{"seen  " if r.returncode else "UNSEEN"} {name}: exit {r.returncode} ({results[name]["seconds"]} s) '
              f'{(said[-1] if said else "")[:140]}', flush=True)
        with open(out, 'w') as fh:
            json.dump(results, fh, indent=1)


def together(checkout, out, earlier, modules=(), limit=None, only=(), without=()):
    """Every defect that the results in `earlier` have as unseen, planted at once, and the whole
    suite run, or the modules named. The tests that fail are then run a class at a time with
    halves of those defects, down to one defect alone."""
    import json
    import re
    import subprocess
    import time
    clean_clone = ('git', '-C', checkout, 'status', '--porcelain')
    if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
        sys.exit(f'{checkout} is not a clean clone; this program rewrites files in it')
    unseen = set()
    for path in earlier:
        with open(path) as fh:
            unseen |= {name for name, r in json.load(fh).items() if not r['exit']}
    chosen = [d for d in DEFECTS if d[0] in unseen and d[2] != d[3]
              and (not only or any(part in d[0] for part in only)) and not any(part in d[0] for part in without)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')

    def planted(defects):
        """The files as they were, after writing them with `defects`; and the defects whose text
        another of them has. Each is placed where its text is in the clean file."""
        clean, spans, left = {}, {}, []
        for name, path, old, new, _ in defects:
            full = os.path.join(checkout, path)
            if full not in clean:
                with open(full) as fh:
                    clean[full] = fh.read()
            if clean[full].count(old) != 1:
                sys.exit(f'{name}: the text to replace occurs {clean[full].count(old)} times in {path}')
            at = clean[full].index(old)
            if any(at < b and a < at + len(old) for a, b, _ in spans.get(full, [])):
                left.append(name)
                continue
            spans.setdefault(full, []).append((at, at + len(old), new))
        for full, places in spans.items():
            text = clean[full]
            for a, b, new in sorted(places, reverse=True):
                text = text[:a] + new + text[b:]
            with open(full, 'w') as fh:
                fh.write(text)
        return clean, left

    def restore(clean):
        for full, text in clean.items():
            with open(full, 'w') as fh:
                fh.write(text)
        if subprocess.run(clean_clone, check=True, capture_output=True, text=True).stdout:
            sys.exit('the clone was not restored')

    whole = ('setUpClass', 'tearDownClass', 'setUpModule', 'tearDownModule')    # then the class or the module fails

    def failing(command):
        try:
            r = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return None, [], f'did not end in {limit} s and was stopped'
        said = (r.stdout + r.stderr).splitlines()
        tests = sorted({m.group(2) if m.group(2).endswith('.' + m.group(1)) or m.group(1) in whole
                        else f'{m.group(2)}.{m.group(1)}'
                        for m in (re.match(r'(?:FAIL|ERROR): (\w+) \(([\w.]+)\)', ln) for ln in said) if m})
        return r.returncode, tests, next((ln for ln in reversed(said) if ln.startswith(('OK', 'FAILED'))), '')

    began = time.time()
    if os.path.exists(out):                         # an earlier start of this pass, stopped
        with open(out) as fh:
            said = json.load(fh)
        left = said['did_not_fit_beside_the_others']
    else:
        clean, left = planted(chosen)
        command = [sys.executable, 'apollo/tests/run.py', '--expect-tests', str(TESTS), '--expect-skips', '0']
        if modules:                                 # those alone, in one interpreter
            command = [sys.executable, '-m', 'unittest', *(f'apollo.tests.{m}' for m in modules)]
        try:
            status, tests, verdict = failing(command)
        finally:
            restore(clean)
        said = dict(planted_together=[d[0] for d in chosen if d[0] not in left], did_not_fit_beside_the_others=left,
                    suite=dict(modules=list(modules) or 'all', limit_s=limit, exit=status, verdict=verdict,
                               failing=tests, seconds=round(time.time() - began)),
                    alone={})
        with open(out, 'w') as fh:
            json.dump(said, fh, indent=1)
    print(json.dumps(said['suite']), flush=True)
    if said['suite']['exit'] is None:
        sys.exit('the run with every defect planted did not end in its limit: nothing is said of any of them')
    if said['suite']['exit'] and not said['suite']['failing']:
        sys.exit('the run with every defect planted failed and named no test')

    def with_planted(defects, tests):
        """The tests of `tests` that fail with these defects planted."""
        clean, _ = planted(defects)
        try:
            status, failed, verdict = failing([sys.executable, '-m', 'unittest', *tests])
            return failed or ([verdict or 'the run itself'] if status != 0 else [])
        finally:
            restore(clean)

    def responsible(defects, tests):
        """{defect: the tests that fail with it alone}, found by halves: a half that the tests pass
        beside is taken to have none, so a defect that fails a test only beside another is not found."""
        failed = with_planted(defects, tests)
        if not failed:
            return {}
        if len(defects) == 1:
            return {defects[0][0]: failed}
        half = len(defects) // 2
        return {**responsible(defects[:half], tests), **responsible(defects[half:], tests)}

    classes = {}                                    # a class at a time: what it sets up is made once
    for test in said['suite']['failing']:
        classes.setdefault(test.rsplit('.', 1)[0], []).append(test)
    for group, tests in classes.items():            # which of the defects, alone, fails a test of it
        if group in said['alone']:
            continue
        if failing([sys.executable, '-m', 'unittest', *tests])[0] != 0:
            sys.exit(f'{tests} fail in the clean clone when they are run without the others, or do not end')
        seen = {name for found in said['alone'].values() for name in found}
        rest = [d for d in chosen if d[0] not in left and d[0] not in seen]     # one test that sees one is enough
        said['alone'][group] = responsible(rest, tests) if rest else {}
        print(group, json.dumps(said['alone'][group]), flush=True)
        with open(out, 'w') as fh:
            json.dump(said, fh, indent=1)
    seen = {name for found in said['alone'].values() for name in found}
    said = {k: said[k] for k in ('planted_together', 'did_not_fit_beside_the_others', 'suite', 'alone')}
    said['seen_by_a_test_of_those_run'] = sorted(seen)      # `suite` says which were run: all, or the modules named
    said['seen_by_none_of_those_run'] = [n for n in said['planted_together'] if n not in seen]
    said['seconds_of_the_last_start'] = round(time.time() - began)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    print(json.dumps({k: said[k] for k in ('seen_by_a_test_of_those_run', 'seen_by_none_of_those_run',
                                           'did_not_fit_beside_the_others')}, indent=1))


if __name__ == '__main__':
    if '--evidence' in sys.argv:
        sys.exit(by_the_evidence(sys.argv[1], sys.argv[2], [a for a in sys.argv[3:] if a != '--evidence']))
    if '--together' in sys.argv:
        rest, options = [a for a in sys.argv[3:] if a != '--together'], dict(modules=[], only=[], without=[])
        limit = None
        while any(a in rest for a in ('--modules', '--limit', '--only', '--without')):
            at = next(i for i, a in enumerate(rest) if a in ('--modules', '--limit', '--only', '--without'))
            key, value = rest[at][2:], rest[at + 1]
            del rest[at:at + 2]
            if key == 'limit':
                limit = float(value)
            elif key == 'modules':
                options['modules'] += value.split(',')
            else:
                options[key].append(value)
        sys.exit(together(sys.argv[1], sys.argv[2], rest, limit=limit, **options))
    spec = importlib.util.spec_from_file_location(
        'g3_planted', os.path.join(HERE, '..', '..', 'G3', 'review', 'planted.py'))
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    program.DEFECTS, program.WIDER = DEFECTS, WIDER
    sys.exit(program.main())
