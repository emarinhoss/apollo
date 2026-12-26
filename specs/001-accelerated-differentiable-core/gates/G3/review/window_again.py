"""Gate G3 review: the comparison window made again from the solver alone, and one frame of the core held to it.

    python3 .../gates/G3/review/window_again.py frames RUN [HALF] --out OUT.json
    python3 .../gates/G3/review/window_again.py core RUN HALF CORE --out OUT.json [--last N]
    python3 .../gates/G3/review/window_again.py core RUN HALF CORE --out OUT.json --own-window
    python3 .../gates/G3/review/window_again.py core RUN HALF CORE --out OUT.json --own-window --other CORE2 ...

RUN and HALF are folders of evidence/formation/cpp_frames.py that the review
made itself, in a clean clone with a solver it built: the frozen solver on the
formation deck at the deck's step and at half of it. CORE is a run folder of the
new core that the review made itself (evidence/formation/case.py).

`frames` asks whether the committed window is what the solver alone gives. For
each frame of the window that RUN has, the SHA-256 of the solver's state is set
beside the one in window.json; and for each frame that HALF has too, twice the
largest difference between the two steps is set beside the window's tolerance.
The states are read here, with test/vtu.py and nothing of the milestone's.

`core` asks what the milestone's comparison says of a run made here, and says
it a second way. First `apollo.verify.formation.compare`, the milestone's own.
Then this program's own arithmetic on the same three sets of frames: the
largest difference between the core and the solver at its step, and between
the core and the solver at HALF its step, each over the tolerance. A core that
is right in time is nearer the solver's better answer than its worse one:
second order puts the first at about 2/3 of the tolerance and the second at
about 1/6. It also holds frame 0 of both to each other, which says that the two
files number their elements, nodes and components alike. And it holds the core
to the solver's two runs extrapolated, the second plus a third of its
difference from the first, which is where a solver of second order puts the
answer.

With --other the core's frames in further folders, runs of the same case at
another `cfl`, are held to those of CORE: the largest difference of each
component over the same tolerance. That is the core's own error in time, seen
without the solver.

With --own-window the committed window is not used, and the milestone's
comparison with it: RUN, HALF and CORE may then be frames at another time than
the window's, such as the first eighth of the first interval
(cpp_frames.py --part 8 --until 1, and the core's configuration with its end
brought forward to match), which costs an eighth of the frame. The tolerance is
made here by the window's rule, twice the difference of the solver's two steps,
and the three sets of frames have to be at one time.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'test'))
WINDOW = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'formation',
                      'window.json')
NEQ = 18


def last_frame(folder):
    """The last frame the solver has finished: the one its checkpoint names."""
    with open(os.path.join(folder, 'formation.checkpoint.meta')) as fh:
        return next(int(ln.split()[1]) for ln in fh if ln.startswith('frame '))


def time_of(folder, n):
    """The time of the solver's frame n: its checkpoint has the end of the run and the number of frames."""
    with open(os.path.join(folder, 'formation.checkpoint.meta')) as fh:
        said = dict(ln.split()[:2] for ln in fh if not ln.startswith('#') and len(ln.split()) >= 2)
    return float(said['tend']) * n / int(said['nout'])


def state(folder, n):
    """[K, 3, 18] from the solver's frame n, read here."""
    import vtu
    data = vtu.read(os.path.join(folder, f'formation_{n}.vtu'))
    u = np.stack([[data[f'solutiondg.{node * NEQ + c}'] for c in range(NEQ)] for node in range(3)])
    return np.ascontiguousarray(u.transpose(2, 0, 1)).astype(np.float64)


def frames(a):
    with open(WINDOW) as fh:
        w = json.load(fh)
    have = last_frame(a.run)
    half = last_frame(a.half) if a.half else 0
    rows = []
    for f in w['frames']:
        n = f['frame']
        if n > have:
            continue
        u = state(a.run, n)
        row = {'frame': n, 'sha256_here': hashlib.sha256(u.tobytes()).hexdigest(),
               'sha256_of_the_window': f['sha256']}
        row['same_state'] = row['sha256_here'] == row['sha256_of_the_window']
        if n <= half:
            v = state(a.half, n)
            mine = 2.0 * np.abs(u - v).max(axis=(0, 1))                 # in the units of each component
            # the window has it over a size; the ratio of two components' tolerances does not
            # need the size, and neither does equality once the size is taken from the window
            from apollo.verify import formation, independence
            run = formation.SolverRun(a.run)
            size = independence.sizes(run.system, u)
            theirs = np.array(f['tolerance']) * size
            row['tolerance_largest_relative_difference'] = float(
                np.abs(mine / np.where(theirs > 0, theirs, 1) - 1)[theirs > 0].max())
            row['tolerance_same'] = bool(np.array_equal(mine / size, np.array(f['tolerance'])))
        rows.append(row)
        print(json.dumps(row), flush=True)
    said = {'run': os.path.basename(os.path.abspath(a.run)), 'frames_the_solver_has_here': have,
            'frames_at_half_its_step': half, 'rows': rows}
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(said, fh, indent=1)
    return int(not all(r['same_state'] and r.get('tolerance_same', True) for r in rows) or not rows)


def core(a):
    from apollo.io import frames as stored
    from apollo.verify import folders, formation
    with open(WINDOW) as fh:
        w = json.load(fh)
    if a.own_window:
        said = {'theirs': []}
        frames_here = [{'frame': n} for n in range(1, 1 + min(last_frame(a.run), last_frame(a.half)))]
    else:
        said = {'theirs': formation.compare(w, formation.SolverRun(a.run), folders.Folder(a.core), a.last)}
        frames_here = w['frames'][:a.last]
    for r in said['theirs']:
        print(f"the milestone's compare, frame {r['frame']}: {r['worst_share']:.6f} of the tolerance in "
              f"{r['worst']}; within: {r['within']}; scalings {r['limited']}")

    def ours(n):
        return np.asarray(stored.read(os.path.join(a.core, f'frame_{n:04d}.npz')).frame.u)
    start = np.abs(ours(0) - state(a.run, 0))
    scale = np.abs(state(a.run, 0)).max(axis=(0, 1))
    said['frame_0'] = {'largest_difference_over_the_largest_value_of_its_component':
                       float((start.max(axis=(0, 1)) / np.where(scale > 0, scale, 1)).max()),
                       'identical': bool((start == 0).all())}
    print('frame 0 of the core against frame 0 of the solver:', json.dumps(said['frame_0']))
    said['here'] = []
    for f in frames_here:
        n = f['frame']
        if n > min(last_frame(a.run), last_frame(a.half)):
            break
        u, v, c = state(a.run, n), state(a.half, n), ours(n)
        times = [time_of(a.run, n), time_of(a.half, n),
                 float(stored.read(os.path.join(a.core, f'frame_{n:04d}.npz')).frame.t)]
        if max(times) - min(times) > 1e-9 * max(times):
            sys.exit(f'frame {n} is at {times} in the three folders: not one time')
        allowed = 2.0 * np.abs(u - v).max(axis=(0, 1))
        ok = allowed > 0
        at_step = (np.abs(c - u).max(axis=(0, 1))[ok] / allowed[ok])
        at_half = (np.abs(c - v).max(axis=(0, 1))[ok] / allowed[ok])
        # where a solver of second order puts the answer, from its two runs: v + (v - u) / 3
        beyond = (np.abs(c - (v + (v - u) / 3)).max(axis=(0, 1))[ok] / allowed[ok])
        row = {'frame': n, 't': times[0], 'against_the_solver_at_its_step': float(at_step.max()),
               'against_the_solver_at_half_its_step': float(at_half.max()),
               'against_the_two_extrapolated_at_second_order': float(beyond.max()),
               'each_component_at_its_step': at_step.tolist(),
               'each_component_at_half_its_step': at_half.tolist(),
               'each_component_extrapolated': beyond.tolist(),
               'components_nearer_the_half_step': int((at_half < at_step).sum()),
               'components': int(ok.sum())}
        for other in a.other or []:
            theirs = stored.read(os.path.join(other, f'frame_{n:04d}.npz')).frame
            if abs(float(theirs.t) - times[0]) > 1e-9 * times[0]:
                sys.exit(f'frame {n} of {other} is at {float(theirs.t)}, not at {times[0]}')
            share = np.abs(np.asarray(theirs.u) - c).max(axis=(0, 1))[ok] / allowed[ok]
            with open(os.path.join(other, 'configuration.json')) as fh:
                cfl = json.load(fh)['cfl']
            row.setdefault('other_runs_of_the_core_against_this_one', []).append(
                {'folder': os.path.basename(other.rstrip('/')), 'cfl': cfl, 'steps': int(theirs.steps),
                 'largest_over_the_tolerance': float(share.max()), 'least_over_the_tolerance': float(share.min()),
                 'each_component': share.tolist()})
        with open(os.path.join(a.core, 'configuration.json')) as fh:
            row['cfl'] = json.load(fh)['cfl']
        row['steps'] = int(stored.read(os.path.join(a.core, f'frame_{n:04d}.npz')).frame.steps)
        said['here'].append(row)
        print(json.dumps({k: v for k, v in row.items() if not k.startswith('each')
                          and k != 'other_runs_of_the_core_against_this_one'}), flush=True)
        for o in row.get('other_runs_of_the_core_against_this_one', []):
            print('   ', json.dumps({k: v for k, v in o.items() if k != 'each_component'}), flush=True)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(said, fh, indent=1)
    if a.own_window:
        return int(not all(r['against_the_solver_at_its_step'] <= 1 for r in said['here']) or not said['here'])
    return int(not all(r['within'] for r in said['theirs']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('frames', 'core'))
    ap.add_argument('run')
    ap.add_argument('half', nargs='?')
    ap.add_argument('core', nargs='?')
    ap.add_argument('--out')
    ap.add_argument('--last', type=int)
    ap.add_argument('--own-window', action='store_true')
    ap.add_argument('--other', nargs='*')
    a = ap.parse_args()
    return frames(a) if a.what == 'frames' else core(a)


if __name__ == '__main__':
    sys.exit(main())
