"""The formation run timed on the card that is here, with its window checked on that card.

    python3 .../evidence/formation/timed_window.py job --out FOLDER [--work FOLDER] [--rehearse]
    python3 .../evidence/formation/timed_window.py score FOLDER [--solver RUN [--steps STEPS]] [--out FILE]

`job` is for a rented machine that gives back a few kilobytes and no frame. It
does three things, in this order, and writes what each found as soon as it has it:

    run      `case.py formation`, the command that T305 timed: 21 output intervals at
             the deck's cfl. run.json is what timed_run.py says of the folder
    steps    `solver_steps.py` over the window: the core stepped as the C++ solver steps
    window   every frame of the run inside the window against the frame of `steps`, node
             by node, by the committed window and with its arithmetic: window.json

The solver's own frames are megabytes each and are not on that machine. In their
place stand the frames of `steps`, which were the solver's to 5e-13 of each
component's size at Gate G3 (gates/G3/results/T305/compare-solver-steps-T4.json).
That was on a T4, and how near they are depends on the machine: `score --steps`
holds a folder of solver_steps.py made anywhere to the solver's frames node by
node. So it is asked again of the card itself, by what a log can carry. For every frame of
`steps` and every component, `window` writes SUMS sums of the values under signs
that are a function of a fixed text. Each sum is exact, so it is the same on every
machine for the same values. `score --solver RUN` takes the same sums of the
frames in RUN, a folder of cpp_frames.py holding the very frames the window was
made from, and says how far apart the two are. Over signs drawn at random, the
square of such a sum of a difference has the sum of the squares of the difference
as its mean, and no node differs by more than the root of that. It is an
estimate: for a difference at one node it is exact, and for one spread over many
the root of the mean of SUMS = 4 such squares is under a third of the true root
about once in fifty times (a chi-square of four degrees under 4/9).

--rehearse does all of it on a CPU in a few minutes: five of the solver's steps,
and the run to the time they reach.

`score` prints what the documents quote, with the arithmetic of
apollo/verify/gate_g3.py for the time to 1.73 periods, and writes it with --out.
Beside each frame of the window it sets the runs of Gate G3, which were held to
the solver's own frames: the 18 differences of a run that is the same run are
theirs to what rounding leaves, whatever stood in for the solver here.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 4))
sys.path[:0] = [REPO, HERE]
import case                                                      # noqa: E402
import timed_run                                                 # noqa: E402

SPEC = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core')
WINDOW = os.path.join(HERE, 'window.json')
T305 = os.path.join(SPEC, 'gates', 'G3', 'results', 'T305')
# the runs of Gate G3 against the solver's own frames, the L4's first; then the core as
# the solver steps against them, and the first frame the review of that gate ran itself
AT_G3 = {name: os.path.join(T305, f'compare-run-{name}.json') for name in ('L4', 'T4', 'cpu')}
RUNS_AT_G3 = {'L4': 'run-L4-jax0.12.2.json', 'T4': 'run-T4-jax0.11.1.json', 'cpu': 'run-cpu-jax0.12.2.json'}
STEPS_AT_G3 = os.path.join(T305, 'compare-solver-steps-T4.json')
REVIEW_AT_G3 = os.path.join(SPEC, 'gates', 'G3', 'review', 'results', 'window-core.json')
BASELINES = ('container-4core-xeon', 'container-4core-xeon-2.3GHz-clean-src')
SIGNS, SUMS = 'apollo formation window, signs', 4
THRESHOLD = 41.0                # minutes: SC-005, accepted on 2026-12-23
RUNNING = []                    # the commands that are running, for a signal


class NotComparable(ValueError):
    """The two folders are not of the runs that the window compares."""


def note(fd, *words):
    """A line for this program's output, and for the job's log at once if `fd` is
    the descriptor job.sh keeps for that."""
    line = time.strftime('%H:%M:%S ', time.gmtime()) + ' '.join(map(str, words))
    print(line, flush=True)
    if fd is not None:
        try:
            os.write(fd, (line + '\n').encode())
        except OSError:
            pass


def call(argv, limit=None):
    """(status, standard output, the end of the error output, seconds) of a command
    run in the repository's top folder. At `limit` seconds it is stopped with
    everything it started, and its status is None."""
    began = time.perf_counter()
    p = subprocess.Popen(argv, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    RUNNING.append(p)
    try:
        out, err = p.communicate(timeout=limit)
        status = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        status = None
    finally:
        RUNNING.remove(p)
    return status, out, err[-1500:], time.perf_counter() - began


def stopped(number, frame):
    for p in RUNNING:
        os.killpg(p.pid, signal.SIGKILL)
    sys.exit(f'stopped by signal {number}')


def machine(rehearse, device):
    """What is here, asked of a process of its own: this one holds no memory of the card."""
    ask = ('import json, jax, jaxlib, numpy, scipy; print(json.dumps({"jax": jax.__version__, '
           '"jaxlib": jaxlib.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__, '
           '"platform": jax.default_backend(), "devices": [str(d) for d in jax.devices()]}))')
    status, out, err, _ = call([sys.executable, '-c', ask])
    if status:
        sys.exit(f'JAX does not start here: {err}')
    seen = json.loads(out.splitlines()[-1])
    if device == 'gpu' and seen['platform'] != 'gpu':
        sys.exit('JAX does not see a GPU here: nothing was run')
    card = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                           '--format=csv,noheader'], capture_output=True, text=True).stdout.strip() \
        if shutil.which('nvidia-smi') else ''
    commit = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    with open('/proc/cpuinfo') as fh:
        cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    return dict(card=card, python=sys.version.split()[0], versions=seen, commit=commit, cpu=cpu,
                cores_shown=os.cpu_count(), cores_allowed=len(os.sched_getaffinity(0)),
                date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), command=' '.join(sys.argv),
                rehearsal=bool(rehearse), parts={}, failed=[])


def run(work, device, end=None, limit=None):
    """The folder of the timed run and how its command went. With `end`, which is
    the rehearsal's, the same deck is run to that time in one frame, by the line
    that case.py ends with."""
    folder = os.path.join(work, 'formation')
    if end is None:
        argv = [sys.executable, os.path.join(HERE, 'case.py'), 'formation', '--out', folder, '--device', device]
    else:
        c, meshes = case.configuration('formation')
        c.update(end=end, frames=1)
        with open(folder + '.json', 'w') as fh:
            json.dump(c, fh, indent=1)
        argv = [sys.executable, '-m', 'apollo', 'run', folder + '.json', '--meshes', meshes, '--out', folder,
                '--device', device, '--no-vtu']
    status, out, err, seconds = call(argv, limit)
    try:
        said = json.loads(out)
        answer = {k: said.get(k) for k in ('status', 'refused', 'message', 'score', 'not_scored', 'memory',
                                           'limited', 'actual')}
    except ValueError:
        answer = {'not_json': out[-500:]}
    return folder, dict(status=status, seconds=seconds, stopped_at_its_limit=status is None, answer=answer,
                        errors='' if status == 0 else err)


def steps(work, device, frames=None, count=None, limit=None):
    """The folder of the core stepped as the solver steps, and how its command went."""
    folder = os.path.join(work, 'steps')
    argv = [sys.executable, os.path.join(HERE, 'solver_steps.py'), '--out', folder, '--device', device,
            *(['--steps', str(count)] if count else ['--frames', str(frames)])]
    status, out, err, seconds = call(argv, limit)
    return folder, dict(status=status, seconds=seconds, stopped_at_its_limit=status is None,
                        errors='' if status == 0 else err)


def signs(k, n):
    """n signs, each 1 or -1: a function of SIGNS, k and n and of nothing else."""
    raw = b''.join(hashlib.sha256(f'{SIGNS} {k} {i}'.encode()).digest() for i in range(-(-n // 256)))
    return 1.0 - 2.0 * np.unpackbits(np.frombuffer(raw, np.uint8))[:n]


def sums(u):
    """[SUMS][Neq] the sum of each component's values under each set of signs,
    correctly rounded, whatever the order and the machine."""
    u = np.asarray(u, dtype=np.float64)
    flat = u.reshape(-1, u.shape[-1])
    return [[math.fsum((s * flat[:, c]).tolist()) for c in range(flat.shape[1])]
            for s in (signs(k, len(flat)) for k in range(SUMS))]


def different(a, b):
    """The keys that make two configurations different problems: as
    formation.SolverRun.same_problem has them."""
    from apollo.config import schema
    ours, theirs = (c.canonical() for c in (a, b))
    for d in (ours, theirs):
        for key in ('cfl', 'safety', 'integrator', 'positivity', 'dt', 'end', 'frames', 'name'):
            d.pop(key)
    return schema.changed(ours, theirs)


def window(w, stepped_folder, run_folder, rehearse=False):
    """[row per frame of the window], and the sums of the frames of `steps`: what
    formation.compare says of a run, with the core's rendering of the solver's
    steps where it has the solver's frames. In a rehearsal the one frame is
    compared at the time it has, which is not the window's."""
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')       # nothing here needs the card
    import solver_steps
    from apollo.config import problem as problems
    from apollo.core import mesh as meshes
    from apollo.io import provenance
    from apollo.verify import folders, formation, independence
    path = os.path.join(case.EXAMPLES, os.path.dirname(case.FORMATION), 'disc.msh')
    core, stepped = folders.Folder(run_folder), solver_steps.Steps(stepped_folder, provenance.sha256(path))
    for r in (core, stepped):
        if r.status['mesh_sha256'] != w['mesh_sha256']:
            raise NotComparable(f'{r.folder} is on another mesh than the window')
    changed = different(stepped.configuration, core.configuration)
    if changed:
        raise NotComparable(f'{core.folder} is a run of another problem: {", ".join(changed)} differ')
    c = stepped.configuration
    if (c.integrator, c.positivity) != ('rks2', 'none'):
        raise NotComparable(f'{stepped.folder} was not stepped as the solver steps')
    m = meshes.load(path)
    system = problems.system(c, set(np.unique(m.tag).tolist()) - {meshes.INTERIOR})
    if problems.names(c, system) != w['components']:
        raise NotComparable('the components are not the window\'s')
    rows, summed = [], []
    for f in w['frames'][:1 if rehearse else None]:
        n = f['frame']
        ours, theirs = core.frame(n), stepped.frame(n)
        for t in (theirs.t,) if rehearse else (theirs.t, f['time']):
            if not np.isclose(ours.t, t, rtol=1e-12, atol=0):
                raise NotComparable(f'frame {n} of {core.folder} is at t = {ours.t!r}, and is compared at {t!r}')
        u = np.asarray(theirs.u)
        if not np.isfinite(u).all():
            raise NotComparable(f'frame {n} of {stepped.folder} is not finite')
        size = independence.sizes(system, u)
        over = formation._over(size, np.asarray(ours.u), u)
        allowed = np.array(f['tolerance'])
        share = np.where(over == 0, 0, np.where(allowed > 0, over / np.where(allowed > 0, allowed, 1), np.inf))
        worst = int(share.argmax())
        rows.append(dict(frame=n, time=ours.t, difference=over.tolist(), of_the_tolerance=share.tolist(),
                         worst=w['components'][worst], worst_share=float(share[worst]),
                         within=bool((share <= 1).all()), limited=ours.limited, steps=ours.steps,
                         steps_as_the_solver=theirs.steps))
        summed.append(dict(frame=n, time=theirs.t, values=int(u[..., 0].size), size=size.tolist(),
                           sums=sums(u)))
    return rows, summed


def write(folder, name, said):
    with open(os.path.join(folder, name), 'w') as fh:
        json.dump(said, fh, indent=1)
        fh.write('\n')


def job(a):
    signal.signal(signal.SIGTERM, stopped)
    out, work = os.path.abspath(a.out), os.path.abspath(a.work or a.out.rstrip('/') + '-work')
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    device = a.device or ('cpu' if a.rehearse else 'gpu')
    with open(WINDOW) as fh:
        w = json.load(fh)
    here = machine(a.rehearse, device)
    note(a.log_fd, 'here:', here['card'] or here['cpu'], 'JAX', here['versions']['jax'], here['versions']['platform'],
         'commit', here['commit'][:7])

    def part(name, how):
        here['parts'][name] = how
        if how.get('status') != 0:
            here['failed'].append(name)
        write(out, 'machine.json', here)
        note(a.log_fd, name, 'over:', f"{how['seconds']:.0f} s,", 'status', how.get('status'))

    def timed(end=None):
        folder, how = run(work, device, end, a.run_limit * 60)
        try:
            write(out, 'run.json', timed_run.summary(folder))
        except (Exception, SystemExit) as e:        # a run that was cut: what its folder says
            how['not_summarized'] = f'{type(e).__name__}: {e}'
            if os.path.isfile(os.path.join(folder, 'run.json')):
                shutil.copy(os.path.join(folder, 'run.json'), os.path.join(out, 'run-as-it-was-left.json'))
        part('run', how)
        return folder

    def stepped(**which):
        folder, how = steps(work, device, limit=a.steps_limit * 60, **which)
        part('steps', how)
        return folder

    if a.rehearse:                      # five of the solver's steps first: the run goes to where they end
        s = stepped(count=5)
        with open(os.path.join(s, 'steps.json')) as fh:
            end = json.load(fh)['frames'][-1]['time']
        r = timed(end)
    else:
        r = timed()
        s = stepped(frames=w['last'])
    began = time.perf_counter()
    try:
        rows, summed = window(w, s, r, a.rehearse)
        with open(os.path.join(s, 'steps.json')) as fh:
            as_the_solver = json.load(fh)
        write(out, 'window.json', dict(
            against='the core stepped as the C++ solver steps, on the same machine (solver_steps.py)',
            window=dict(sha256=hashlib.sha256(open(WINDOW, 'rb').read()).hexdigest(), last=w['last'],
                        factor=w['factor'], configuration_hash=w['configuration_hash'],
                        mesh_sha256=w['mesh_sha256'], components=w['components']),
            rehearsal=bool(a.rehearse), rows=rows, signs=SIGNS, sums=summed,
            steps=dict(seconds=as_the_solver['seconds'], frames=as_the_solver['frames'],
                       device=as_the_solver['provenance'].get('device'))))
        part('window', dict(status=0, seconds=time.perf_counter() - began,
                            within=all(x['within'] for x in rows),
                            worst=max(x['worst_share'] for x in rows)))
    except Exception as e:              # whatever it was, the run's own time is already written
        part('window', dict(status=1, seconds=time.perf_counter() - began, errors=f'{type(e).__name__}: {e}'))
    note(a.log_fd, 'TIMED WINDOW FAILED ' + ' '.join(here['failed']) if here['failed'] else 'TIMED WINDOW DONE')
    return 1 if here['failed'] else 0


def baselines():
    """[(machine, minutes)] of the C++ solver on one core to 1.73 periods: not runs,
    its measured seconds per step times its steps, as gate_g3.timings has them."""
    from apollo.verify import gate_g3
    rows = []
    for name in BASELINES:
        with open(os.path.join(SPEC, 'evidence', 'baseline', 'results', name + '.json')) as fh:
            b = json.load(fh)
        this, = (c for c in b['cases'] if c['name'] == 'formation_short')
        n = round(gate_g3.CORE_IN_PERIODS * gate_g3.PERIOD / this['runs'][0]['dt_first'])
        rows.append(dict(cpu=b['provenance']['cpu'], steps=n, seconds_per_step=this['summary']['s_per_step'],
                         minutes=this['summary']['s_per_step'] * n / 60))
    return rows


def against_the_solver(summed, folder, w):
    """For every frame that both have: the sums of the frame of `steps` less the
    sums of the solver's own frame, over the component's size."""
    from apollo.verify import formation
    solver = formation.SolverRun(folder)
    if solver.configuration.hash() != w['configuration_hash'] or solver.mesh_sha256 != w['mesh_sha256']:
        raise NotComparable(f'{folder} is of another deck, step or mesh than the window')
    rows = []
    for s in summed:
        f, = (f for f in w['frames'] if f['frame'] == s['frame'])
        if s['frame'] not in solver.frames():
            continue
        theirs = solver.state(s['frame'])
        if hashlib.sha256(theirs.tobytes()).hexdigest() != f['sha256']:
            raise NotComparable(f'{solver.path(s["frame"])} is not the frame the window was made from')
        apart = (np.array(s['sums']) - np.array(sums(theirs))) / np.array(s['size'])
        root = np.sqrt((apart ** 2).mean(axis=0))
        rows.append(dict(frame=s['frame'], values=s['values'], largest_sum_apart=float(np.abs(apart).max()),
                         root_of_the_squares=root.tolist(), largest_root=float(root.max()),
                         least_tolerance=float(min(f['tolerance'])),
                         largest_root_over_its_tolerance=float((root / np.array(f['tolerance'])).max())))
    return rows


def elsewhere(folder, solver_folder, w, summed):
    """A folder of solver_steps.py made on another machine, for the frames that it and
    the solver's folder both have: against the solver's own frame node by node, as
    T305 compared; the same pair by the sums, which says what the estimate of the
    sums is worth where the truth is known; and the job's frame less this one, by
    the sums."""
    import solver_steps
    from apollo.io import provenance
    from apollo.verify import formation, independence
    solver = formation.SolverRun(solver_folder)
    steps = solver_steps.Steps(folder, provenance.sha256(os.path.join(
        case.EXAMPLES, os.path.dirname(case.FORMATION), 'disc.msh')))
    with open(os.path.join(folder, 'steps.json')) as fh:
        made = json.load(fh)['provenance']
    rows = []
    for f in w['frames']:
        n = f['frame']
        if n not in solver.frames() or not os.path.isfile(os.path.join(folder, f'frame_{n:04d}.npz')):
            continue
        row, = formation.compare(dict(w, frames=[f]), solver, steps)
        ours, theirs = np.asarray(steps.frame(n).u, dtype=np.float64), solver.state(n)
        size = np.asarray(independence.sizes(solver.system, theirs))
        flat = (ours - theirs).reshape(-1, ours.shape[-1])
        mine = np.array(sums(ours))
        root = np.sqrt((((mine - np.array(sums(theirs))) / size) ** 2).mean(axis=0))
        true = np.sqrt((flat ** 2).sum(axis=0)) / size
        if not (true > 0).all():
            raise NotComparable(f'frame {n} of {folder} is the solver\'s own in a component, to the last bit: '
                                'there is no difference to try the sums on')
        said = dict(frame=n, worst_share=row['worst_share'], worst=row['worst'],
                    largest_difference=max(row['difference']), difference=row['difference'],
                    root_by_the_sums=root.tolist(), root=true.tolist(),
                    sums_over_the_root=[float((root / true).min()), float((root / true).max())],
                    largest_node_over_the_sums=[float((np.array(row['difference']) / root).min()),
                                                float((np.array(row['difference']) / root).max())])
        job = [x for x in summed if x['frame'] == n]
        if job:
            apart = (np.array(job[0]['sums']) - mine) / np.array(job[0]['size'])
            said['the_job_less_this_by_the_sums'] = float(np.sqrt((apart ** 2).mean(axis=0)).max())
        rows.append(said)
    return dict(device=made['device'], commit=made['commit'], versions=made['versions'], frames=rows)


def the_end(r, c0):
    """Where a run parts from the others: its steps before the last interval, the
    steps of the last, and how fast its fastest electrons are when it ends."""
    last = max(int(k) for k in r['frame_steps'])
    in_the_last = r['frame_steps'][str(last)] if str(last) in r['frame_steps'] else r['frame_steps'][last]
    return dict(steps_before_the_last_interval=r['steps'] - in_the_last, steps_in_the_last_interval=in_the_last,
                refusals=r['refusals'], limited=r['limited'],
                greatest_electron_speed_at_the_end_over_c0=r['greatest_electron_speed_at_the_end'] / c0)


def score(a):
    from apollo.verify import gate_g3
    with open(os.path.join(a.folder, 'run.json')) as fh:
        r = json.load(fh)
    with open(os.path.join(a.folder, 'machine.json')) as fh:
        here = json.load(fh)
    seconds = r['frame_seconds']
    times = np.linspace(0, r['end'], r['frames'] + 1)[:len(seconds)]
    reached = float(times[-1] / gate_g3.PERIOD)
    whole = reached >= gate_g3.CORE_IN_PERIODS
    minutes = gate_g3.to_the_end(seconds, times) / 60 if whole else None
    n = {int(k): v for k, v in r['frame_steps'].items()}
    each = seconds[1] / n[1]
    said = dict(hardware=r['hardware'], card=here['card'], jax=r['versions']['jax'], commit=r['commit'],
                cfl=r['cfl'], status=r['status'], steps=r['steps'], refusals=r['refusals'], limited=r['limited'],
                periods_reached=reached, minutes_to_the_end_of_the_solver=minutes,
                minutes_in_all=sum(seconds) / 60, minutes_of_the_whole_command=here['parts']['run']['seconds'] / 60,
                threshold_minutes=THRESHOLD, under_the_threshold=bool(whole and minutes < THRESHOLD),
                seconds_per_step_first_interval=each,
                minutes_of_the_kept_steps_at_that=each * r['steps'] / 60,
                seconds_beyond_the_steps={i: seconds[i] - each * n[i] for i in range(2, len(seconds)) if i in n},
                greatest_electron_speed_at_the_end=r['greatest_electron_speed_at_the_end'],
                solver=[dict(b, times_faster=b['minutes'] / minutes if whole else None) for b in baselines()])
    print(f"{said['card'] or said['hardware']}, JAX {said['jax']}, commit {said['commit'][:7]}: {said['steps']} steps, "
          f"{reached:.2f} periods reached, status {said['status']}, {said['limited']} scalings")
    print('minutes to 1.73 periods:', 'not reached' if not whole else f'{minutes:.2f}',
          f"(threshold {THRESHOLD:.0f}: {'under' if said['under_the_threshold'] else 'NOT under'}); "
          f"{said['minutes_in_all']:.2f} for the frames in all, {said['minutes_of_the_whole_command']:.2f} for "
          'the command with its estimate')
    for b in said['solver']:
        print(f"  the C++ solver on one core of {b['cpu']}: {b['minutes']:.0f} minutes, not a run"
              + ('' if not whole else f": {b['times_faster']:.1f} times"))
    beyond = said['seconds_beyond_the_steps']
    print(f'seconds per step in the first interval: {each:.5f}; beyond the steps in intervals 2 to 6: '
          + ' '.join(f'{beyond[i]:.1f}' for i in range(2, 7) if i in beyond))
    print(f"the {said['steps']} steps that were kept, at that: {said['minutes_of_the_kept_steps_at_that']:.2f} "
          'minutes; more than a second beyond its steps: '
          + (', '.join(f'interval {i} by {v:.1f} s' for i, v in beyond.items() if abs(v) > 1) or 'no interval')
          + f"; together {sum(v for v in beyond.values() if abs(v) > 1) / 60:.2f} minutes")
    with open(os.path.join(case.EXAMPLES, case.FORMATION)) as fh:
        c0, = (e['c0'] for e in json.load(fh)['equations'] if 'c0' in e)
    said['the_end'] = {'here': the_end(r, c0)}
    for name, file in RUNS_AT_G3.items():
        with open(os.path.join(T305, file)) as fh:
            said['the_end'][name] = the_end(json.load(fh), c0)
    for name, e in said['the_end'].items():
        print(f"the end, {name}: {e['steps_before_the_last_interval']} steps before the last interval and "
              f"{e['steps_in_the_last_interval']} in it, {e['refusals']} refused, {e['limited']} scalings, the "
              f"fastest electrons at {e['greatest_electron_speed_at_the_end_over_c0']:.1f} times the deck's c0")
    path = os.path.join(a.folder, 'window.json')
    if os.path.isfile(path):
        with open(path) as fh:
            mine = json.load(fh)
        with open(WINDOW) as fh:
            w = json.load(fh)
        if mine['window']['sha256'] != hashlib.sha256(open(WINDOW, 'rb').read()).hexdigest():
            raise NotComparable('the job compared by another window than the committed one')
        at_g3 = {}
        for name, path in AT_G3.items():
            with open(path) as fh:
                at_g3[name] = {x['frame']: x for x in json.load(fh)}
        with open(REVIEW_AT_G3) as fh:
            at_g3["the review's cpu"] = {x['frame']: x for x in json.load(fh)['theirs']}
        said['window'] = []
        if mine['rehearsal']:
            print('a rehearsal: its frames are not at the times of the window, and nothing of Gate G3 is set '
                  'beside them')
            at_g3 = {name: {} for name in at_g3}

        def same_time(x, then):
            return x['frame'] in then and abs(x['time'] - then[x['frame']]['time']) <= 1e-12 * abs(x['time'])

        for x in mine['rows']:
            apart = {name: max(abs(p - q) / max(abs(p), abs(q)) for p, q in
                               zip(x['difference'], then[x['frame']]['difference']))
                     for name, then in at_g3.items() if same_time(x, then)}
            then = at_g3['L4'].get(x['frame']) if same_time(x, at_g3['L4']) else None
            said['window'].append(dict(frame=x['frame'], worst_share=x['worst_share'], worst=x['worst'],
                                       within=x['within'], limited=x['limited'], steps=x['steps'],
                                       l4_against_the_solver=None if then is None else then['worst_share'],
                                       differences_apart_from=apart))
            print(f"frame {x['frame']}: {x['worst_share']:.4f} of the tolerance in {x['worst']}, "
                  f"{'within' if x['within'] else 'NOT WITHIN'}; {x['steps']} steps, {x['limited']} scalings"
                  + ('' if then is None else f"; the L4 against the solver's own frame {then['worst_share']:.4f}")
                  + ('' if not apart else '; the 18 differences are those of Gate G3 to '
                     + ', '.join(f'{v:.1e} ({name})' for name, v in apart.items()) + ' of themselves'))
        names = list(AT_G3)
        said['gate_g3_among_themselves'] = {
            f'{p} and {q}': max(max(abs(x - y) / max(abs(x), abs(y)) for x, y in
                                    zip(at_g3[p][f]['difference'], at_g3[q][f]['difference']))
                                for f in at_g3[p] if f in at_g3[q])
            for i, p in enumerate(names) for q in names[i + 1:] if set(at_g3[p]) & set(at_g3[q])}
        if said['gate_g3_among_themselves']:
            print('the runs of Gate G3 among themselves, over their frames, at most:',
                  ', '.join(f'{v:.1e} ({k})' for k, v in said['gate_g3_among_themselves'].items()))
        if any(x['differences_apart_from'] for x in said['window']):
            said['differences_apart_from'] = {
                name: max(x['differences_apart_from'][name] for x in said['window']
                          if name in x['differences_apart_from'])
                for name in at_g3 if any(name in x['differences_apart_from'] for x in said['window'])}
            print('over the frames, at most:', ', '.join(f'{v:.1e} ({name})' for name, v in
                                                         said['differences_apart_from'].items()))
        said['steps_as_the_solver'] = mine['steps']
        if a.solver:
            with open(STEPS_AT_G3) as fh:
                nodes = {x['frame']: x['difference'] for x in json.load(fh)}
            said['sums_against_the_solver'] = against_the_solver(mine['sums'], a.solver, w)
            for x in said['sums_against_the_solver']:
                print(f"frame {x['frame']} of the steps against the solver's own, {SUMS} sums over {x['values']} "
                      f"values a component: apart by at most {x['largest_sum_apart']:.1e} of the size. The root "
                      f"of the mean of their squares, which estimates the root of the sum of the squares of the "
                      f"difference over the nodes, and no node differs by more than that: at most "
                      f"{x['largest_root']:.1e} of the size, and {x['largest_root_over_its_tolerance']:.1e} of "
                      'its tolerance')
                if x['frame'] in nodes:
                    over = [r / d for r, d in zip(x['root_of_the_squares'], nodes[x['frame']])]
                    x['root_over_the_largest_node_on_the_t4'] = [min(over), max(over)]
                    print(f"  beside the largest node-by-node difference of the same frame on the T4 at Gate G3: "
                          f"{min(over):.0f} to {max(over):.0f} times it over the components, where a root over "
                          f"{x['values']} values can be 1 to {math.sqrt(x['values']):.0f} times the largest")
        if a.solver and a.steps:
            e = said['steps_elsewhere'] = elsewhere(a.steps, a.solver, w, mine['sums'])
            for x in e['frames']:
                print(f"frame {x['frame']} of the steps made on {e['device']} at {e['commit'][:7]}"
                      f"{'-dirty' if e['commit'].endswith('-dirty') else ''}, against the "
                      f"solver's own node by node: {x['worst_share']:.1e} of the tolerance in {x['worst']}, "
                      f"{x['largest_difference']:.1e} of the size at most. By the sums of that pair, the root is "
                      f"{x['sums_over_the_root'][0]:.2f} to {x['sums_over_the_root'][1]:.2f} of the true one over "
                      f"the components, and the largest node {x['largest_node_over_the_sums'][0]:.3f} to "
                      f"{x['largest_node_over_the_sums'][1]:.3f} of what the sums say"
                      + ('' if 'the_job_less_this_by_the_sums' not in x else
                         f"; the job's frame less this one, by the sums: {x['the_job_less_this_by_the_sums']:.1e} "
                         'of the size at most'))
    if a.out:
        write(os.path.dirname(os.path.abspath(a.out)), os.path.basename(a.out), said)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='what', required=True)
    j = sub.add_parser('job')
    j.add_argument('--out', required=True, help='the few files that are sent back')
    j.add_argument('--work', help='the run folders, which stay on the machine')
    j.add_argument('--rehearse', action='store_true', help='on the CPU, everything short')
    j.add_argument('--device', choices=('gpu', 'cpu'), help='gpu, and cpu in a rehearsal')
    j.add_argument('--run-limit', type=float, default=46, help='minutes the run may take')
    j.add_argument('--steps-limit', type=float, default=6, help='minutes the steps may take')
    j.add_argument('--log-fd', type=int, help='a descriptor for notes: 3 under job.sh')
    s = sub.add_parser('score')
    s.add_argument('folder')
    s.add_argument('--solver', help='a folder of cpp_frames.py at the deck\'s step')
    s.add_argument('--steps', help='with --solver: a folder of solver_steps.py made on another machine')
    s.add_argument('--out')
    a = ap.parse_args()
    return job(a) if a.what == 'job' else score(a)


if __name__ == '__main__':
    sys.exit(main())
