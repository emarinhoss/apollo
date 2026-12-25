"""A named case on the accelerator that is present, by the core's own command.

    python3 .../evidence/formation/case.py NAME --out FOLDER [--device gpu|cpu] [--cfl C]

    pulse                  the shipped pulse deck, whole: 1045 steps
    formation-short        the formation deck for 1/50 of its first output interval
    formation-first-frame  its first output interval, a twelfth of an RMF period
    formation-tenth        0.1 of an RMF period, in one frame
    formation              21 output intervals, 1.75 RMF periods: the C++ solver's own
                           run ends at 1.73 (known-issues 19)

A case is the shipped deck with its end brought forward. Its output times are
the deck's, so its frames can be compared with the solver's one by one. This
writes the configuration and runs

    python3 -m apollo run CONFIGURATION --meshes ... --out FOLDER --device ...

and nothing else: the run folder is the result, and each frame in it carries
its provenance. --write only writes the configuration to FOLDER.json. The
default device is a GPU, and without one there is no run (T301).
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
EXAMPLES = os.path.join(REPO, 'examples', 'unstructuredDG')
FORMATION = os.path.join('multifluid', 'rmf_frc', 'phase3', '03-formation', 'formation.json')
PULSE = os.path.join('maxwell', 'circularPulse', 'circularPulse.json')
PERIOD = 1 / 7.95e5                                # s, the deck's `omega` is a frequency
# name: (deck, end as (intervals of the deck) or seconds, frames)
CASES = {'pulse': (PULSE, None, None),
         'formation-short': (FORMATION, 1 / 50, 1),
         'formation-first-frame': (FORMATION, 1, 1),
         'formation-tenth': (FORMATION, 0.1 * PERIOD, None),
         'formation': (FORMATION, 21, 21)}


def configuration(name, cfl=None):
    """(the configuration as a dict, the folder of its mesh)."""
    path, end, frames = CASES[name]
    path = os.path.join(EXAMPLES, path)
    with open(path) as fh:
        c = json.load(fh)
    if name == 'formation-tenth':
        c.update(end=c['start'] + end, frames=1)
    elif end is not None:
        c.update(end=c['start'] + (c['end'] - c['start']) * end / c['frames'], frames=frames)
    if cfl is not None:
        c['cfl'] = cfl
    return c, os.path.dirname(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name', choices=CASES)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--cfl', type=float)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    c, meshes = configuration(a.name, a.cfl)
    out = os.path.abspath(a.out)
    source = out.rstrip('/') + '.json'
    os.makedirs(os.path.dirname(source), exist_ok=True)
    with open(source, 'w') as fh:
        json.dump(c, fh, indent=1)
    if a.write:
        return 0
    return subprocess.run([sys.executable, '-m', 'apollo', 'run', source, '--meshes', meshes, '--out',
                           out, '--device', a.device, '--no-vtu'], cwd=REPO).returncode


if __name__ == '__main__':
    sys.exit(main())
