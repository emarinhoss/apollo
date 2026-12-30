"""Milestone 4: every mutation its notes name, planted one at a time.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G4/mutate.py CLONE OUT.json [part of a name ...]

The program is gates/G3/mutate.py with another list: a substitution in a clean
clone, the test modules named with it in a fresh interpreter, the file restored.
Exit status 1 unless everything but the control is seen.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER, GRAD = 'apollo/core/driver.py', 'apollo/core/grad.py'
PARAMETERS, INVERSE = 'apollo/config/parameters.py', 'apollo/verify/inverse.py'
LEAST, INDEPENDENCE = 'apollo/fit/least_squares.py', 'apollo/verify/independence.py'
TWOFLUID = 'apollo/core/physics/twofluid.py'
SPEC = 'specs/001-accelerated-differentiable-core/'

OWN_STEPS = '''        end = [t + d * (n - 1) + e for t, d, e, n in self.record.intervals()]
        loop = driver.TimeLoop(times=(self.record.starts[0], *end), integrator=self.record.integrator,
                               positivity=self.record.positivity)
        self = Run(self.disc, self.make, held(list(driver.run(self.disc, *self.make(values), loop))))
'''
DETACHED = '''stage=lambda f, seen=[]: lambda w, s: (
            seen.append(1), jax.tree.map(jax.lax.stop_gradient, f(w, s)) if len(seen) % 10 == 3
            else jax.checkpoint(f)(w, s))[1])'''

COIL_JUMP = 'jump = 2 * (along - (by * nx - bx * ny))\n'
NORMAL_HELD = '''jump, a = 0 * along, 2 * pi * self.frequency * t + self.phase
        off = 2 * (2 * xp.interp(t, self.times, self.vacuum) * (xp.cos(a) * nx + xp.sin(a) * ny) - (bx * nx + by * ny))
        bx, by = bx + off * nx, by + off * ny
'''

# name, file, old, new, the test modules (or module.Class.test) that should notice
DEFECTS = [
    ('control: nothing is changed', GRAD, 'CHUNK = 32', 'CHUNK = 32', ['test_grad.StepsHeld']),
    ('G3-2: the table of the edge run does not name the commit', SPEC + 'evidence/edge/edge.py',
     "if k != 'date'}", "if k not in ('date', 'commit')}", ['test_formation.EdgeRecord']),
    ('G3-3: the notebook asks for a case that is not there', SPEC + 'evidence/formation/case.ipynb',
     'case.py {CASE} --out', 'case.py {CASE}x --out', ['test_notebook']),
    ('G3-4: the bound is twice the smallest measure', INDEPENDENCE, 'return TIMES * max(measures)',
     'return 2 * min(measures)', ['test_independence.Bound']),
    # --- T401 --------------------------------------------------------------------------------
    ('T401: the compiled loop is keyed on the number of steps', DRIVER,
     'frame_loop(system, loop)(disc, system, u, t0, dt, last, steps)',
     'frame_loop(system, loop, steps)(disc, system, u, t0, dt, last)', ['test_driver.Loop']),
    ('T401: the last step of a frame has the size of the others', DRIVER,
     'jnp.where(i == steps - 1, last_dt, dt)', 'dt', ['test_driver.Loop']),
    ('T401: each run of a difference chooses its own steps', GRAD,
     "        _, u = self._start(values)\n        yield u, 0\n",
     OWN_STEPS + "        _, u = self._start(values)\n        yield u, 0\n", ['test_grad.StepsHeld']),
    ('T401: one stage is detached from the tape', GRAD, 'stage=jax.checkpoint)', DETACHED,
     ['test_grad.ThreeWays']),
    ('T401: the tape of a step is kept', GRAD, '        @jax.checkpoint\n        def body', '        def body',
     ['test_grad.Cost']),
    ('T401: the tape of every stage is kept', GRAD, 'stage=jax.checkpoint)', 'stage=lambda f: f)',
     ['test_grad.Cost']),
    ('T401: only the program is named, not what is beside it', GRAD, 'beside = int(others + HELD * u.nbytes)',
     'beside = 0', ['test_grad.Cost']),
    ('T401: the loss of every frame is asked of the last', GRAD, 'slope + pulls[index], index',
     'slope + pulls[-1], index', ['test_grad.ThreeWays']),
    ('T401: a constant of the initial condition is accepted', PARAMETERS,
     "if block == 'initial' and key in", "if False and key in", ['test_grad.Names']),
    ('T401: a derivative is taken at the corner of the wave speed', PARAMETERS,
     "if b.kind == 'phMaxwellEqn' and", 'if False and', ['test_grad.Names']),
    # --- T402 --------------------------------------------------------------------------------
    ('T402: the samples are of another time', INVERSE, 'def data(sampled_at=END, at=None):',
     'def data(sampled_at=END + 0.05, at=None):', ['test_fit.Vortex']),
    # --- T403 --------------------------------------------------------------------------------
    ('T403: the covariance is halved', LEAST, 'C = half @ half.T', 'C = 0.5 * half @ half.T',
     ['test_fit.Uncertainty.test_the_interval_of_one_sigma_covers_the_truth_as_often_as_it_should']),
    ('T403: every parameter is called identified', LEAST, 'C[~identified], C[:, ~identified] = np.nan, np.nan',
     'identified[:] = True', ['test_fit.Search', 'test_fit.Uncertainty']),
    ('T403: a fit that was stopped is called converged', LEAST,
     "converged, reason = False, f'stopped", "converged, reason = True, f'stopped", ['test_fit.Search']),
    ('T403: steps that a state does not allow are kept', 'apollo/fit/runs.py',
     'if fresh or self._allowed(values, states):', 'if True:', ['test_fit.Uncertainty']),
    # --- T404 --------------------------------------------------------------------------------
    ('T404: the whole applied field is written into the ghost state, as the C++ solver does', TWOFLUID,
     '2 * az - ez, bx + jump * nx, by + jump * ny,', 'az, ax + 0 * bx, ay + 0 * by,',
     ['test_edge.EmptyColumn.test_the_cleaning_potential_is_not_fed']),
    ('T404: the applied electric field turns the other way', TWOFLUID,
     'return dby * x - dbx * y,', 'return dbx * y - dby * x,', ['test_edge.Applied', 'test_edge.EmptyColumn']),
    ('T404: the electrons cannot cross the edge', TWOFLUID,
     'blocks.append((self.electrons, self._reservoir(q[..., self.electrons:self.electrons + 5], xp)))',
     'blocks.append((self.electrons, mirror_momentum(q[..., self.electrons:self.electrons + 5], nx, ny, xp)))',
     ['test_edge.Applied']),
    ('T404: the slope of the curve is not in the sigma of a point', 'apollo/verify/column_fit.py',
     'np.hypot(2.0, 0.1 * np.gradient(well, t))', '0 * t + 2.0', ['test_edge.Fitting']),
    ('T404: a step is chosen whose run was limited', 'apollo/verify/column_fit.py',
     "if d <= 0.2 and not (at[c]['limited'] or at[c]['refusals'])", 'if d <= 0.2', ['test_edge.Fitting']),
    ('T404: a prediction holds whatever its late difference', 'apollo/verify/column_fit.py',
     "and said['late_most_G'] < 32)", ')', ['test_edge.Fitting']),
    ('T404: a mutation counts though a run behind it was limited', 'apollo/verify/column_fit.py',
     "sound = m['refusals'] == 0 and not any(sum(r['limited']) for r in m['runs'])", "sound = m['refusals'] == 0",
     ['test_edge.Fitting']),
    ('T404: the search by whole runs counts without converging', 'apollo/verify/column_fit.py',
     'sound and counts and off > 5', 'sound and off > 5', ['test_edge.Fitting']),
    ('T404: the bracketing search says it converged at its first least', 'apollo/verify/column_fit.py',
     'converged = bool(len(path) > 1 and sides and abs(at - path[-1]) < width)', 'converged = True',
     ['test_edge.Fitting']),
    # --- T405, the edge of evidence/stx/PROPOSAL.md --------------------------------------------
    ('T405: the normal field is held and not the tangential one', TWOFLUID, COIL_JUMP, NORMAL_HELD,
     ['test_edge.CoilEdge.test_the_field_falls_off_as_the_closed_form_says']),
    ('T405: the field is held at the angle of the side and not of the circle', TWOFLUID,
     'r = root(x * x + y * y, xp)\n        cos', 'x, y, r = nx, ny, 1.0\n        cos',
     ['test_edge.CoilEdge.test_from_rest_the_field_comes_in_as_another_method_has_it']),
    ('T405: what is held is the field of the coils and not twice that', TWOFLUID,
     'return 2 * xp.interp(t, self.times, self.vacuum)', 'return xp.interp(t, self.times, self.vacuum)',
     ['test_edge.CoilEdge.test_what_it_imposes_and_what_it_leaves']),
    ('T405: the supply puts in ions alone', TWOFLUID, '{self.electrons: rate * self.electron_mass, self.electrons + 4',
     '{self.electrons + 4', ['test_edge.Supply'])]


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('g3_mutate', os.path.join(HERE, '..', 'G3', 'mutate.py'))
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    program.DEFECTS = DEFECTS
    sys.exit(program.main())
