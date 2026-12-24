#!/usr/bin/env python3
"""Run a deck to its end with the core's own command, a few times, and write
what each run says of its estimate: the time it took over the time estimated.

    python3 timed_runs.py --root CHECKOUT --out results/<device>-pulse-runs.json

`python3 -m apollo run DECK --out FOLDER` makes the estimate, runs, and prints
both with their ratio; the estimate itself is in FOLDER/estimate.json. This
file only repeats that command and keeps the lines. The default deck is the
Maxwell pulse, which takes seconds on any device; the formation deck takes
hours and is the business of T305.

The last line is `RUNS DONE <file>` or `RUNS FAILED <why>`.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

PULSE = 'examples/unstructuredDG/maxwell/circularPulse/circularPulse.pin'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--root', default=os.path.abspath(os.path.join(here, '..', '..', '..', '..')),
                    help='the checkout whose core runs (default: the one this file is in)')
    ap.add_argument('--deck', default=PULSE, help='relative to the checkout (default: the pulse deck)')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rows = []
    for i in range(a.runs):
        folder = tempfile.mkdtemp(prefix='timed-run-')
        try:
            r = subprocess.run([sys.executable, '-m', 'apollo', 'run', a.deck, '--out', folder],
                               cwd=a.root, capture_output=True, text=True)
            if r.returncode != 0:
                print(f'RUNS FAILED run {i + 1} ended with status {r.returncode}: '
                      f'{(r.stderr or r.stdout)[-400:]}')
                return 1
            said = json.loads(r.stdout)
            with open(os.path.join(folder, 'estimate.json')) as fh:
                estimate = json.load(fh)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        rows.append({'estimate_seconds': estimate['seconds'],
                     'estimate_seconds_per_step': estimate['seconds_per_step'],
                     'estimate_steps': estimate['steps'], 'actual': said['actual'],
                     'score': said['score'], 'frames': said['frames']})
        print(json.dumps(rows[-1]), flush=True)
    commit = subprocess.run(['git', '-C', a.root, 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump({'commit': commit, 'deck': a.deck, 'command': ' '.join(sys.argv), 'runs': rows},
                  fh, indent=1, allow_nan=False)
    print(f'RUNS DONE {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
