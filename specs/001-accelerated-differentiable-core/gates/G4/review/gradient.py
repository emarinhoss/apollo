"""Gate G4 review: the derivatives of T401, on cases and by routes the milestone did not take.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/gradient.py column OUT.json [--frames 30]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/gradient.py frames OUT.json [--steps 40] [--frames 3]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/gradient.py block OUT.json
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/gradient.py still OUT.json

The milestone's tables (apollo/verify/derivatives.py) ask one number of the last
frame of a run of one frame. Its reverse mode is held to forward mode over 40
steps at most, and the derivative that T404's fit used, over 58,320 steps, is
held to a difference of one side at one step of a thousandth.

`column`: T404's column as its fit had it (column_fit.problem: P2 on 2.5 mm, the
rise of 1 us, the chosen cfl), over the first --frames of its 30 frames, with the
steps of a run at column_fit.START held as the fit held them. Two runs on this
machine, at the fitted value of gates/G4/results/T404/fit-1us/fit.json and a
thousandth below it, each in a process of its own. The fit stored its wells,
their slopes from forward mode, and a difference with a run a thousandth above.
From those and the two runs, frame by frame:

- the wells of this machine beside those of the fit's;
- the difference of one side below, of this machine alone;
- the central difference, the mean of the two differences of one side, each
  taken on one machine, against the slopes the fit used.

A frame is 1,944 steps and about seven minutes of one core for each of the
three runs. They are kept after every frame in OUT.json.work and taken up from
there when the program is started again, with more frames too; remove that
folder afterwards. --stop-after is for trying that.

`frames`: reverse mode, which the fit did not use, over several frames. With
--case column it is T404's column as its fit had it, over FRAMES frames of
STEPS steps with the default chunk, along the resistivity and the amplitude of
the drive; the number asks every frame for the mean square of the axial field
over its size, frame i weighted 1 + i. Reverse against forward, and forward
against a central difference at a relative step of 1e-5. Without --case it is
the formation deck and the electrons' axial momentum: 11,989 triangles, which
this program did not finish in two hours on the review's machine beside its
other work.

`block`: config/parameters.py with two numbers of one block of the formation
deck. The system it makes has to carry both, and a forward pass along each has
to be what it is when the number is asked for alone.

`still`: whether a run can have a frame without a step, and if it can, whether
reverse mode still carries what the loss asks at that frame.
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)

import jax                                                             # noqa: E402

from apollo.config import parameters, problem as problems             # noqa: E402
from apollo.core import backend, driver, grad, timestep               # noqa: E402
from apollo.io import provenance                                      # noqa: E402
from apollo.verify import column, column_fit, independence            # noqa: E402

jnp = backend.get('jax')
STOPPED = 3
FIT = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'gates', 'G4', 'results', 'T404', 'fit-1us')


def keep(out, what, said, u):
    block = {k: v for k, v in provenance.gather({'what': what}, jnp.asarray(u)).items() if k != 'configuration_hash'}
    with open(out, 'w') as fh:
        json.dump(dict(what=what, provenance=block, **said), fh, indent=1)


def worst(a, b):
    """The largest |a/b - 1|."""
    return float(np.abs(np.asarray(a) / np.asarray(b) - 1).max())


def chosen_cfl():
    with open(os.path.join(FIT, 'chosen.json')) as fh:
        return json.load(fh)['cfl']


def mesh_of(folder):
    import hashlib
    found = {n: hashlib.sha256(open(os.path.join(folder, n), 'rb').read()).hexdigest()
             for n in sorted(os.listdir(folder)) if n.endswith('.msh')}
    if not found:
        sys.exit(f'no mesh in {folder}')
    return found


def put(path, said):
    with open(path + '.new', 'w') as fh:
        json.dump(said, fh)
    os.replace(path + '.new', path)


def keep_state(stem, n, u):
    """The state after frame n, and no older one: what is in the .json names the one to take up."""
    np.save(f'{stem}-{n}.new.npy', np.asarray(u))
    os.replace(f'{stem}-{n}.new.npy', f'{stem}-{n}.npy')


def forget(stem, n):
    if os.path.exists(f'{stem}-{n}.npy'):
        os.remove(f'{stem}-{n}.npy')


def record_of(said):
    return grad.Held(**{k: tuple(said[k]) for k in ('starts', 'steps', 'dt', 'last_dt')},
                     integrator=said['integrator'], positivity=said['positivity'])


def first(said, frames):
    """The record of the first `frames` frames."""
    return dict(said, **{k: said[k][:frames] for k in ('starts', 'steps', 'dt', 'last_dt', 'limited', 'refusals')})


def held_run(p, stem, frames, stop_after=None):
    """The first `frames` frames of the run at column_fit.START whose steps are held, as
    runs.Model.hold makes it, kept after every frame and taken up where it was left."""
    loop = dataclasses.replace(p.loop, times=tuple(p.loop.times[:frames + 1]))
    _, make = parameters.of(p, [column_fit.NAME])
    system, u = make(jnp.asarray([column_fit.START]))
    said = dict(starts=[], steps=[], dt=[], last_dt=[], limited=[], refusals=[], seconds=0.0)
    if os.path.exists(stem + '.json'):
        with open(stem + '.json') as fh:
            said = json.load(fh)
        u = jnp.asarray(np.load(f'{stem}-{len(said["steps"])}.npy'))
    at, began, t = len(said['steps']), time.time(), None
    if at >= frames:
        return first(said, frames)
    for f in driver.run(p.disc, system, u, loop, first=at):
        if f.index > at:
            said['starts'].append(t)
            for k in ('steps', 'dt', 'last_dt', 'limited', 'refusals'):
                said[k].append(getattr(f, k))
            said['seconds'] += time.time() - began
            keep_state(stem, f.index, f.u)
            put(stem + '.json', dict(said, integrator=f.integrator, positivity=f.positivity))
            forget(stem, f.index - 1)
            if stop_after and f.index - at == stop_after and f.index < frames:
                sys.exit(STOPPED)
        began, t = time.time(), f.t
    with open(stem + '.json') as fh:
        return first(json.load(fh), frames)


def one_run(record, value, out, frames, stop_after=None):
    """One run of the column at `value` with the steps of the first `frames` frames of `record`:
    the well at every frame, kept after every frame and taken up where it was left."""
    cfl, stem = chosen_cfl(), out[:-len('.json')]
    with open(record) as fh:
        record = first(json.load(fh), frames)
    said = dict(value=value, well_G=[], limited=0, seconds=0.0)
    if os.path.exists(out):
        with open(out) as fh:
            said = json.load(fh)
        if said['value'] != value:
            sys.exit(f'{out} is of another value')
    done = len(said['well_G'])
    if done >= frames:
        return
    with tempfile.TemporaryDirectory() as work:
        p = column_fit.problem(30.0, work, figure=30.0, cfl=cfl)
        said['mesh'] = mesh_of(work)
        depth = column.well(p.disc, p.mesh, p.configuration.boundaries[0].B_axial)
        _, make = parameters.of(p, [column_fit.NAME])
        if done:
            left = jnp.asarray(np.load(f'{stem}-{done}.npy'))
            rest = dict(record, **{k: record[k][done:] for k in ('starts', 'steps', 'dt', 'last_dt')})
            run = grad.Run(p.disc, lambda values: (make(values)[0], left), record_of(rest))
        else:
            run = grad.Run(p.disc, make, record_of(record))
        began = time.time()
        for i, (u, n) in enumerate(run.states(np.array([value]))):
            if i:
                said['well_G'].append(float(depth(u)))
                said['limited'] += n
                said['seconds'] += time.time() - began
                keep_state(stem, done + i, u)
                put(out, said)
                forget(stem, done + i - 1)
                if stop_after and i == stop_after and len(said['well_G']) < len(record['steps']):
                    sys.exit(STOPPED)
            began = time.time()


def the_column(out, frames, stop_after=None):
    with open(os.path.join(FIT, 'fit.json')) as fh:
        stored = json.load(fh)
    cfl, eta, h = chosen_cfl(), stored['resistivity'], stored['nearby']
    below, work = eta * (1 - h), out + '.work'
    said, began = dict(cfl=cfl, resistivity=eta, held_at=column_fit.START, below=below), time.time()
    p = column_fit.problem(30.0, os.path.join(work, 'mesh'), figure=30.0, cfl=cfl)
    if not 1 <= frames <= len(p.loop.times) - 1:
        sys.exit(f'the fit has {len(p.loop.times) - 1} frames')
    held = held_run(p, os.path.join(work, 'held'), frames, stop_after)
    with open(os.path.join(work, 'held.json')) as fh:
        held_all = json.load(fh)                            # an earlier start may have gone further
    said.update(frames=frames, frames_of_the_fit=len(stored['well_G']), steps=int(sum(held['steps'])),
                steps_of_the_fit=stored['steps'], end_us=p.loop.times[frames] * 1e6,
                triangles=int(p.disc.x.shape[0]), order=p.configuration.order,
                limited_in_the_held_run=int(sum(held['limited'])), refusals_in_the_held_run=int(sum(held['refusals'])))
    print(json.dumps(said), flush=True)
    # the two runs with those steps, each in a process of its own, at once
    more = ['--frames', str(frames)] + (['--stop-after', str(stop_after)] if stop_after else [])
    runs = {name: (os.path.join(work, name + '.json'), value) for name, value in (('at', eta), ('below', below))}
    children = [subprocess.Popen([sys.executable, os.path.abspath(__file__), 'one', path, '--record',
                                  os.path.join(work, 'held.json'), '--value', repr(value), *more])
                for path, value in runs.values()]
    ended = [c.wait() for c in children]
    if any(ended):
        sys.exit(STOPPED if set(ended) <= {0, STOPPED} else 'a run of the column failed')
    got = {}
    for name, (path, _) in runs.items():
        with open(path) as fh:
            got[name] = json.load(fh)
    if any(g['mesh'] != mesh_of(os.path.join(work, 'mesh')) or len(g['well_G']) < frames for g in got.values()):
        sys.exit('the runs were not on the mesh of the held run, or not whole')
    at, down = (np.array(got[name]['well_G'][:frames]) for name in ('at', 'below'))
    said.update(well_G=at.tolist(), well_below_G=down.tolist(),
                kept_in_the_folder=dict(
                    frames=[len(held_all['steps'])] + [len(got[n]['well_G']) for n in ('at', 'below')],
                    limited=[int(sum(held_all['limited']))] + [got[n]['limited'] for n in ('at', 'below')],
                    seconds=[held_all['seconds']] + [got[n]['seconds'] for n in ('at', 'below')]))
    one_side_here = (at - down) / (eta - below)
    said['one_side_below_G_per_ohm_m'] = one_side_here.tolist()
    # beside what the fit stored for these frames: its wells, their slopes, its difference of one side
    theirs, slope, one_side_theirs = (np.array(stored[k][:frames]) for k in (
        'well_G', 'slope_G_per_ohm_m', 'difference_G_per_ohm_m'))
    central, large = (one_side_theirs + one_side_here) / 2, np.abs(slope).max()
    clear = np.abs(slope) > 0.01 * large                    # not the frames where the slope passes 0
    said['against_what_the_fit_stored'] = dict(
        their_device=stored['provenance']['device'], t_us=stored['t_us'][:frames],
        times_the_same=bool(np.allclose(np.array(stored['t_us'][:frames]) * 1e-6, p.loop.times[1:frames + 1],
                                        rtol=1e-12)),
        well_largest_difference_G=float(np.abs(at - theirs).max()),
        well_largest_over_the_deepest=float(np.abs(at - theirs).max() / np.abs(theirs).max()),
        their_one_side_above_over_the_largest_slope=float(np.abs(one_side_theirs - slope).max() / large),
        this_one_side_below_over_the_largest_slope=float(np.abs(one_side_here - slope).max() / large),
        central_over_the_largest_slope=float(np.abs(central - slope).max() / large),
        central_largest_of_a_frame_over_its_own_slope=worst(central[clear], slope[clear]),
        frames_left_out_of_that=int((~clear).sum()), central_G_per_ohm_m=central.tolist(),
        slope_G_per_ohm_m=slope.tolist(), their_one_side_above_G_per_ohm_m=one_side_theirs.tolist())
    said['seconds_of_this_start'] = time.time() - began
    keep(out, 'column', said, p.u0)
    print(json.dumps({k: v for k, v in said.items() if not isinstance(v, list)}), flush=True)


def the_frames(out, steps, frames, case='formation'):
    if case == 'column':                    # T404's column as its fit had it; the loss is of the axial field
        work = tempfile.mkdtemp()
        p = column_fit.problem(30.0, work, figure=30.0, cfl=chosen_cfl())
        c, names, of = p.configuration, ('friction.resistivity', 'edge.B_rmf'), 'maxwell.Bz'
    else:
        c, meshes = independence.configuration(case)
        p = problems.build(c, meshes)
        names, of = ('Resistivity.resistivity', 'rmfAntenna.B_rmf'), 'eulerElc.rho_w'
    values, make = parameters.of(p, names)
    loop, u = p.loop, jnp.asarray(p.u0)
    dt = loop.safety * float(timestep.bound(p.disc, u, loop.times[0], p.system, loop.cfl))
    t0 = loop.times[0]
    loop = dataclasses.replace(loop, times=tuple(t0 + k * steps * dt * (1 - 1e-9) for k in range(frames + 1)))
    began = time.time()
    kept = list(driver.run(p.disc, p.system, p.u0, loop))
    record = grad.held(kept)
    index = problems.names(c, p.system).index(of)
    size = float(independence.sizes(p.system, np.asarray(kept[-1].u))[index])

    def loss(i, v):
        return (1 + i) * ((v[..., index] / size) ** 2).mean()
    said = dict(case=case, parameters=list(names), values=np.asarray(values).tolist(), steps=list(record.steps),
                the_number_is_of=of, order=c.order, chunk=grad.CHUNK, triangles=int(kept[-1].u.shape[0]),
                limited=int(sum(f.limited for f in kept)),
                seconds_of_the_run=time.time() - began)
    print(json.dumps(said), flush=True)
    run = grad.Run(p.disc, make, record)
    t, total, slopes = time.time(), 0.0, np.zeros(len(names))
    for i, (v, dv, _) in enumerate(run.forward(values)):
        total += float(loss(i, v))
        slopes += [float(jax.jvp(lambda w: loss(i, w), (v,), (d,))[1]) for d in dv]
    said.update(number=total, forward=slopes.tolist(), seconds_of_the_forward_pass=time.time() - t)
    keep(out, 'frames', said, p.u0)
    t = time.time()
    again, back = run.reverse(values, loss)
    said.update(reverse=np.asarray(back).tolist(), seconds_of_the_reverse_pass=time.time() - t,
                number_of_the_reverse_pass_over_the_other_less_1=float(again) / total - 1,
                reverse_against_forward=np.abs(np.asarray(back) / slopes - 1).tolist())
    keep(out, 'frames', said, p.u0)
    print(json.dumps({k: said[k] for k in ('forward', 'reverse', 'reverse_against_forward')}), flush=True)

    def at(w):
        return sum(float(loss(i, v)) for i, (v, _) in enumerate(run.states(w)))
    t, h, apart = time.time(), 1e-5, []
    for k in range(len(names)):
        d = np.zeros(len(names))
        d[k] = h * abs(float(values[k]))
        apart.append(abs((at(np.asarray(values) + d) - at(np.asarray(values) - d)) / (2 * d[k]) / slopes[k] - 1))
    said.update(relative_step_of_the_differences=h, differences_against_forward=apart,
                seconds_of_the_differences=time.time() - t, seconds=time.time() - began)
    keep(out, 'frames', said, p.u0)
    print(json.dumps({k: said[k] for k in ('differences_against_forward', 'seconds')}), flush=True)


def one_block(out):
    c, meshes = independence.configuration('formation')
    p = problems.build(c, meshes)
    both = ('Resistivity.resistivity', 'Resistivity.me')
    values, make = parameters.of(p, both)
    moved = np.asarray(values) * np.array([2.0, 3.0])
    system, _ = make(jnp.asarray(moved))
    part = next(s for s in system.sources if type(s).__name__ == 'Resistivity')
    carried = dict(resistivity=float(part.resistivity) / float(values[0]),
                   electron_mass=float(part.electron_mass) / float(values[1]))
    loop, u = p.loop, jnp.asarray(p.u0)
    dt = loop.safety * float(timestep.bound(p.disc, u, loop.times[0], p.system, loop.cfl))
    loop = dataclasses.replace(loop, times=(loop.times[0], loop.times[0] + 6 * dt * (1 - 1e-9)))
    record = grad.held(list(driver.run(p.disc, p.system, p.u0, loop)))
    together = [np.asarray(dv) for _, dv, _ in grad.Run(p.disc, make, record).forward(values)][-1]
    apart = []
    for k, name in enumerate(both):
        v, alone = parameters.of(p, [name])
        one = [np.asarray(dv) for _, dv, _ in grad.Run(p.disc, alone, record).forward(v)][-1][0]
        apart.append(float(np.abs(together[k] - one).max() / np.abs(one).max()))
    said = dict(parameters=list(both), asked_for=[2.0, 3.0], the_system_made_has=carried,
                both_carried=bool(abs(carried['resistivity'] - 2) < 1e-12 and abs(carried['electron_mass'] - 3) < 1e-12),
                steps=list(record.steps), each_of_two_against_itself_alone=apart)
    keep(out, 'block', said, p.u0)
    print(json.dumps(said), flush=True)


def a_still_frame(out):
    """A gas at rest that a source heats: the energy is 1 + rate t."""
    from apollo.core import dg, mesh
    from apollo.core.parts import System
    from apollo.core.physics import euler
    from apollo.tests import test_driver
    d = dg.cubature(mesh.load(test_driver.MESH), 1, (1,), 'jax')
    gas = System(equations=(euler.Euler(5 / 3),), boundaries={1: euler.SlipWall()})
    still = np.tile(np.array([1, 0, 0, 0, 1.0]), d.x.shape + (1,))

    def make(p):
        return dataclasses.replace(gas, sources=(test_driver.Heating(p[0]),)), jnp.asarray(still)
    values, said = jnp.asarray([0.3]), {}
    for name, times in (('three frames', (0.0, 0.02, 0.05)), ('the second without a step', (0.0, 0.02, 0.02, 0.05))):
        try:
            frames = list(driver.run(d, *make(values), driver.TimeLoop(times=times)))
        except Exception as why:                                # whatever the driver refuses it with
            said[name] = dict(refused=f'{type(why).__name__}: {why}'[:300])
            continue
        record = grad.held(frames)
        run = grad.Run(d, make, record, chunk=3)
        _, back = run.reverse(values, lambda i, u: u[..., 4].mean() if i else 0.0)
        # the energy at a frame is 1 + rate t, and the loss adds the frames after the start
        said[name] = dict(steps=list(record.steps), slope=float(back[0]), exact=float(sum(times[1:])),
                          off=float(back[0]) / float(sum(times[1:])) - 1)
    keep(out, 'still', said, jnp.asarray(still))
    print(json.dumps(said), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('column', 'one', 'frames', 'block', 'still'))
    ap.add_argument('out')
    ap.add_argument('--frames', type=int, help='of `column`: so many of the fit\'s 30 frames, from the start; '
                    'of `frames`: the frames of the run')
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--case', default='formation', help="of `frames`: 'column', or a case of apollo.verify.independence")
    ap.add_argument('--record', help='of `one`, which `column` starts: the steps to take')
    ap.add_argument('--value', type=float, help='of `one`: the resistivity')
    ap.add_argument('--stop-after', type=int, help='of `column`: leave each run after so many frames, as if stopped '
                    'from outside, with exit status 3; for trying that it is taken up as it was left')
    a = ap.parse_args()
    if a.what == 'column':
        the_column(a.out, a.frames or 30, a.stop_after)
    elif a.what == 'one':
        one_run(a.record, a.value, a.out, a.frames or 30, a.stop_after)
    elif a.what == 'frames':
        the_frames(a.out, a.steps, a.frames or 3, a.case)
    elif a.what == 'block':
        one_block(a.out)
    else:
        a_still_frame(a.out)


if __name__ == '__main__':
    main()
