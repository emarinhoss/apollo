"""Gate G5 review: what becomes of a sweep when the tree it runs from changes under it.

    git clone . CLONE
    python3 specs/001-accelerated-differentiable-core/gates/G5/review/tree_changes.py CLONE WORK OUT.json

A dataset's rows are of one commit, and a tree with anything uncommitted in it has
a commit of its own, `<id>-dirty`. The review found out what that costs by doing
it: it merged a commit into the tree its own sweep was running from, and the batch
that ended next was refused after it had been computed. Here that is made again,
small, in a clone this program is given and may write in (the column's sweep of
apollo/tests/test_dataset.py, six members in three batches):

 1. a sweep nobody touches, for its bytes;
 2. the same plan, and a file that git does not know written into the clone when
    the first batch is there, as an agent that keeps its configurations in the
    repository would: what the sweep does at the end of the batch it is in;
 3. started again with the file still there;
 4. started again with the file taken away, and its bytes beside those of 1;
 5. the same plan after a commit in the clone.
"""
import json
import os
import shutil
import subprocess
import sys
import time

PLAN = ['--gauss', '20', '30', '40', '50', '60', '70', '--resistivity', '5e-5', '--batch', '2', '--end', '1e-8',
        '--frames', '1', '--h', '6e-3', '--rise-time', '1e-6']


def main():
    clone, work, out = (os.path.abspath(p) for p in sys.argv[1:4])
    if subprocess.run(['git', 'status', '--porcelain'], cwd=clone, capture_output=True, text=True).stdout.strip():
        sys.exit(f'{clone} is not a clean clone')

    def sweep(*a):
        return subprocess.run([sys.executable, '-m', 'apollo.sweep.column', *a], cwd=clone, capture_output=True, text=True)

    def last(done):
        lines = (done.stderr or done.stdout).strip().splitlines()
        return lines[-1].replace(work, 'WORK') if lines else ''

    def there(folder):
        return sorted(f for f in os.listdir(folder) if f.startswith(('batch_', 'dataset')))

    def data(folder):
        with open(os.path.join(folder, 'dataset.jsonl'), 'rb') as fh:
            return fh.read()

    os.makedirs(work, exist_ok=True)
    whole, touched, later = (os.path.join(work, n) for n in ('whole', 'touched', 'later'))
    for folder in (whole, touched, later):
        shutil.rmtree(folder, ignore_errors=True)
    planned = sweep('plan', whole, *PLAN)
    if planned.returncode:
        sys.exit(planned.stderr)
    shutil.copytree(whole, touched)
    shutil.copytree(whole, later)
    said = dict(what='a sweep of the column, six members in three batches, and the tree it runs from')

    one = sweep('run', whole)
    said['1 nobody touches it'] = dict(exit=one.returncode, there=there(whole))

    note = os.path.join(clone, 'a-configuration-an-agent-wrote.json')
    process = subprocess.Popen([sys.executable, '-m', 'apollo.sweep.column', 'run', touched], cwd=clone,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while process.poll() is None and not os.path.exists(os.path.join(touched, 'batch_0000.jsonl')):
        time.sleep(0.001)
    with open(note, 'w') as fh:
        fh.write('{}\n')
    stdout, stderr = process.communicate()
    said['2 a file git does not know is written when the first batch is there'] = dict(
        exit=process.returncode, says=last(subprocess.CompletedProcess([], process.returncode, stdout, stderr)),
        there=there(touched))             # the batch it was in when the file came was computed, and is not there

    again = sweep('run', touched)
    said['3 started again with the file still there'] = dict(exit=again.returncode, says=last(again), there=there(touched))

    os.remove(note)
    third = sweep('run', touched)
    said['4 started again with the file taken away'] = dict(
        exit=third.returncode, says=last(third), there=there(touched),
        the_bytes_of_the_sweep_nobody_touched=bool(third.returncode == 0 and data(touched) == data(whole)))

    subprocess.run(['git', '-c', 'user.name=review', '-c', 'user.email=review@example.invalid', 'commit', '-q',
                    '--allow-empty', '-m', 'a commit while a sweep is planned'], cwd=clone, check=True)
    fifth = sweep('run', later)
    said['5 the same plan after a commit in the clone'] = dict(exit=fifth.returncode, says=last(fifth), there=there(later))
    subprocess.run(['git', 'reset', '-q', '--hard', 'HEAD~1'], cwd=clone, check=True)

    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    print(json.dumps(said, indent=1))


if __name__ == '__main__':
    main()
