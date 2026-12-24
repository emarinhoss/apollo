#!/usr/bin/env python3
"""Gate G2 review: three things about a run folder, from the command line.

    python3 specs/001-accelerated-differentiable-core/gates/G2/runs.py [--keep FOLDER]

(two to four minutes)

Everything goes through `python3 -m apollo`, as a user's would. The deck is the
shipped pulse deck with its end brought forward to 0.4 of its duration, in five
frames, written as a configuration beside a copy of its mesh.

1. Killed and resumed. One run is left alone. A second is killed with SIGKILL
   as soon as its second frame is on disk, then resumed. `compare` has to call
   the two identical at the last frame.
2. Over budget. A run whose estimate is above its budget has to be refused with
   the estimate in the answer, and leave no folder.
3. A folder that is not empty. The run has to be refused, and the folder has to
   be afterwards what it was before: the same names, the same sizes.

Exit status 1 if any of the three is not so.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from apollo.config import deck      # noqa: E402

PULSE = os.path.join(REPO, 'examples', 'unstructuredDG', 'maxwell', 'circularPulse')


def apollo(*args):
    """(exit status, the JSON it printed)."""
    r = subprocess.run([sys.executable, '-m', 'apollo', *args], cwd=REPO,
                       capture_output=True, text=True)
    try:
        return r.returncode, json.loads(r.stdout)
    except ValueError:
        raise SystemExit(f'python3 -m apollo {" ".join(args)} printed no JSON:\n'
                         + r.stdout + r.stderr) from None


def listing(folder):
    return {name: os.path.getsize(os.path.join(folder, name)) for name in sorted(os.listdir(folder))}


def killed_and_resumed(work, source):
    a, b = os.path.join(work, 'alone'), os.path.join(work, 'killed')
    status, alone = apollo('run', source, '--out', a, '--budget', '600', '--no-vtu')
    if status:
        raise SystemExit(f'the run that is left alone was refused: {alone}')
    run = subprocess.Popen([sys.executable, '-m', 'apollo', 'run', source, '--out', b,
                            '--budget', '600', '--no-vtu'], cwd=REPO,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    second = os.path.join(b, 'frame_0002.npz')
    start = time.time()
    while not os.path.exists(second):
        if run.poll() is not None or time.time() - start > 600:
            raise SystemExit('the second run ended, or took ten minutes, before its second frame')
        time.sleep(0.02)
    run.send_signal(signal.SIGKILL)
    run.wait()
    with open(os.path.join(b, 'run.json')) as fh:
        said = json.load(fh)['status']
    frames = sorted(n for n in os.listdir(b) if n.startswith('frame_'))
    status, resumed = apollo('resume', b, '--budget', '600')
    _, same = apollo('compare', a, b)
    print(f'1. killed with SIGKILL when {frames[-1]} was on disk; run.json said "{said}". '
          f'resume: exit {status}, status "{resumed.get("status")}", resumed from frame '
          f'{resumed.get("resumed")}. The run left alone took {alone["actual"]["steps"]} steps.')
    print(f'   compare at frames {same.get("frames")}: identical {same.get("identical")}, '
          f'largest difference {max(c["max"] for c in same["components"].values()):g}')
    return status == 0 and same.get('identical') is True and len(frames) < 6


def over_budget(work, source):
    folder = os.path.join(work, 'dear')
    status, said = apollo('run', source, '--out', folder, '--budget', '0.001')
    print(f'2. a budget of 0.001 s: exit {status}, refused "{said.get("refused")}", estimate '
          f'{said.get("estimated_seconds", float("nan")):.1f} s in the answer; the folder '
          f'{"exists" if os.path.exists(folder) else "does not exist"} afterwards')
    return status == 2 and said.get('refused') == 'over_budget' and not os.path.exists(folder)


def not_empty(work, source):
    good = True
    for name, files in (('mine', {'notes.txt': 'not a run\n'}),
                        ('theirs', {'notes.txt': 'not a run\n', '.lock': 'held by pid 4711\n'})):
        folder = os.path.join(work, name)
        os.mkdir(folder)
        for n, text in files.items():
            with open(os.path.join(folder, n), 'w') as fh:
                fh.write(text)
        before = listing(folder)
        status, said = apollo('run', source, '--out', folder, '--budget', '600')
        after = listing(folder)
        print(f'3. into a folder with {before}: exit {status}, refused "{said.get("refused")}"; '
              f'afterwards it has {after}' + ('' if after == before else '   <-- CHANGED'))
        good = good and status == 2 and said.get('refused') == 'folder_in_use' and after == before
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--keep', help='work here and leave everything; otherwise a temporary folder')
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp()
    os.makedirs(work, exist_ok=True)
    try:
        c = deck.convert(os.path.join(PULSE, 'circularPulse.pin')).configuration
        c = c.model_copy(update=dict(end=c.start + 0.4 * (c.end - c.start), frames=5))
        source = os.path.join(work, 'pulse.json')
        with open(source, 'w') as fh:
            json.dump(c.canonical(), fh)
        shutil.copy(os.path.join(PULSE, c.mesh), work)
        good = [killed_and_resumed(work, source), over_budget(work, source),
                not_empty(work, source)]
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    for k, ok in enumerate(good, 1):
        print(f'{k}: {"as it should be" if ok else "NOT as it should be"}')
    sys.exit(not all(good))


if __name__ == '__main__':
    main()
