"""The frozen solver's own frames of the formation deck, at its step or a fraction of it.

    setsid nohup python3 .../evidence/formation/cpp_frames.py WORK > WORK.log 2>&1 &
    ... cpp_frames.py WORK_HALF --divide-step 2

T305 compares the new core with these. The deck is the shipped one; with
--divide-step its `cfl` is divided, which is what sets the solver's step
(known-issues 16), and nothing else. The run goes on until the solver stops, by
itself or because it is told to. Started again in the same folder it goes on
from the solver's last checkpoint, which reproduces a straight run exactly
(known-issues 6). With --part P it writes P times as many frames, and with
--until N it is stopped once frame N is there: --part 8 --until 2 looks at the
first quarter of the first interval. One rank and one thread. About half an hour a frame at the
deck's step on a 2.3 GHz core. These runs are not timings.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 4)))
from apollo.verify import oracle                 # noqa: E402

PIN = os.path.join(oracle.REPO, 'examples', 'unstructuredDG', 'multifluid', 'rmf_frc', 'phase3',
                   '03-formation', 'formation.pin')
CFL = r'^(\s*)cfl = 1\.0/\(\(2\.\*\(P_ORDER\+1\)-1\)\)$'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('work')
    ap.add_argument('--divide-step', type=int, default=1)
    ap.add_argument('--part', type=int, default=1)
    ap.add_argument('--until', type=int)
    a = ap.parse_args()

    def edit(text):
        if a.part != 1:
            text = oracle.replace_once(text, r'^OUT  = 240$', f'OUT  = {240 * a.part}')
        if a.divide_step == 1:
            return text
        return oracle.replace_once(text, CFL, '\t   cfl = %r/((2.*(P_ORDER+1)-1))' % (1 / a.divide_step))
    deck = oracle.Deck(PIN, a.work, edit=edit)
    name = os.path.splitext(os.path.basename(deck.inp))[0]
    with open(os.path.join(deck.work, 'what.json'), 'w') as fh:
        json.dump({'deck': os.path.relpath(PIN, oracle.REPO), 'divide_step': a.divide_step, 'part': a.part,
                   'cfl': deck.value('cfl')}, fh)
    command = [oracle.binary(), '-i', os.path.basename(deck.inp)]
    if os.path.exists(os.path.join(deck.work, name + '.checkpoint')):
        command += ['-r', name + '.checkpoint']
    print(' '.join(command), 'from', len(glob.glob(os.path.join(deck.work, '*.vtu'))), 'frames',
          flush=True)
    with open(os.path.join(deck.work, 'solver.log'), 'a') as log:
        solver = subprocess.Popen(command, cwd=deck.work, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        meta = os.path.join(deck.work, name + '.checkpoint.meta')
        while a.until and solver.poll() is None:        # the checkpoint comes after the frame
            time.sleep(1)
            if os.path.exists(meta):
                with open(meta) as fh:
                    if f'frame {a.until}\n' in fh.read():
                        solver.terminate()
        status = solver.wait()
    print('the solver ended with status', status, flush=True)


if __name__ == '__main__':
    main()
