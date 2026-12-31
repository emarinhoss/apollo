"""Gate G5 review: a sweep killed at one point after another, and what is left behind.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/killed.py WORK OUT.json [TRIALS]

The specification asks for a sweep "interrupted at an arbitrary point" (Story 4,
scenario 2); the milestone's test kills one sweep once, when its first batch is
written. Here the sweep of the column by its command line (six members in three
batches, small, as apollo/tests/test_dataset.py has it) is killed with SIGKILL
when a file appears and a delay after it, the file and the delay changing from
trial to trial: the plan alone, the first batch, the second, the last, the
dataset itself. Some trials are killed a second time on the way. Every one is
then run to its end, and its dataset.jsonl compared byte for byte with that of a
sweep nobody stopped.

Then the case no kill by the clock can be aimed at, a kill inside the writing of a
batch, is made by hand: the temporary file that `frames.atomically` leaves behind
is put there, half a batch in it, once under another process's number and once
under the number of the process that goes on.
"""
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)

PLAN = ['--gauss', '20', '30', '40', '50', '60', '70', '--resistivity', '5e-5', '--batch', '2', '--end', '1e-8',
        '--frames', '1', '--h', '6e-3', '--rise-time', '1e-6']
WHEN = ['plan.json', 'batch_0000.jsonl', 'batch_0001.jsonl', 'batch_0002.jsonl', 'dataset.jsonl']
DELAYS = [0.0, 0.002, 0.01, 0.05, 0.2, 1.0]


def command(*a):
    return [sys.executable, '-m', 'apollo.sweep.column', *a]


def run(folder):
    return subprocess.run(command('run', folder), cwd=REPO, capture_output=True, text=True)


def killed_run(folder, file, delay, began_with):
    """Start the sweep, kill it `delay` after `file` is there (if it was not there
    before), and say what was there when it died."""
    process = subprocess.Popen(command('run', folder), cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    path = os.path.join(folder, file)
    while process.poll() is None and (not os.path.exists(path) or file in began_with):
        if file in began_with:                  # it is there already: kill by the clock alone
            break
        time.sleep(0.001)
    time.sleep(delay)
    ended_before = process.poll() is not None
    process.send_signal(signal.SIGKILL)
    process.wait()
    return dict(killed_after=file, delay=delay, it_had_ended=ended_before, left=sorted(os.listdir(folder)))


def data(folder):
    path = os.path.join(folder, 'dataset.jsonl')
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as fh:
        return fh.read()


def main():
    work, out = sys.argv[1:3]
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    os.makedirs(work, exist_ok=True)
    planned, straight = os.path.join(work, 'planned'), os.path.join(work, 'straight')
    if not os.path.exists(planned):
        subprocess.run(command('plan', planned, *PLAN), cwd=REPO, check=True, stdout=subprocess.DEVNULL)
    if not os.path.exists(straight):
        shutil.copytree(planned, straight)
        r = run(straight)
        assert r.returncode == 0, r.stderr[-400:]
    whole = data(straight)
    rng, said = random.Random(5), []
    for k in range(trials):
        folder = os.path.join(work, f'trial-{k:02d}')
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(planned, folder)
        kills = [killed_run(folder, WHEN[k % len(WHEN)], rng.choice(DELAYS), ['plan.json'] if k % len(WHEN) == 0 else [])]
        if k % 3 == 2:                                     # and once more on the way
            kills.append(killed_run(folder, rng.choice(WHEN[1:]), rng.choice(DELAYS), kills[0]['left']))
        r = run(folder)
        said.append(dict(trial=k, kills=kills, the_run_to_the_end_exits=r.returncode, it_says=r.stderr.strip()[-300:],
                         the_same_bytes=data(folder) == whole,
                         temporary_files_left=[n for n in os.listdir(folder) if n.endswith('.tmp')]))
        print(json.dumps(said[-1]), flush=True)

    # a kill inside the writing of a batch, by hand
    by_hand = []
    with open(os.path.join(straight, 'batch_0001.jsonl')) as fh:
        half = fh.read()[:400]
    for label, pid in (('under another process\'s number', 1), ('under the number of the process that goes on', None)):
        folder = os.path.join(work, 'by-hand-' + ('other' if pid else 'same'))
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(planned, folder)
        shutil.copy(os.path.join(straight, 'batch_0000.jsonl'), folder)
        program = ('import os, sys\n'
                   'sys.path.insert(0, sys.argv[2])\n'
                   'from apollo.sweep import column\n'
                   'folder, pid = sys.argv[1], sys.argv[3]\n'
                   'name = os.path.join(folder, "batch_0001.jsonl." + (pid if pid != "mine" else str(os.getpid())) + ".tmp")\n'
                   'open(name, "w").write(sys.argv[4])\n'
                   'column.run(folder)\n')
        outcomes = []
        for attempt in (1, 2):                             # the second is a plain start, if the first stopped
            r = (subprocess.run([sys.executable, '-c', program, folder, REPO, str(pid) if pid else 'mine', half],
                                cwd=REPO, capture_output=True, text=True) if attempt == 1 else run(folder))
            outcomes.append(dict(attempt=attempt, exits=r.returncode, it_says=r.stderr.strip().splitlines()[-1:] or [''],
                                 the_same_bytes=data(folder) == whole,
                                 temporary_files_left=[n for n in os.listdir(folder) if n.endswith('.tmp')]))
            if r.returncode == 0:
                break
        by_hand.append(dict(a_half_written_batch_is_left=label, attempts=outcomes))
        print(json.dumps(by_hand[-1]), flush=True)
    with open(out, 'w') as fh:
        json.dump(dict(what='a sweep of six members in three batches, killed and run to its end', plan=PLAN,
                       trials=said, the_same_bytes_in=sum(s['the_same_bytes'] for s in said), of=len(said),
                       a_kill_inside_the_writing_of_a_batch=by_hand), fh, indent=1)


if __name__ == '__main__':
    main()
