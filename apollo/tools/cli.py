"""The solver from a shell. Results are JSON on standard output.

    python3 -m apollo validate DECK
    python3 -m apollo estimate DECK [--device cpu|gpu]
    python3 -m apollo run DECK --out FOLDER [--budget SECONDS] [--device cpu|gpu]
    python3 -m apollo resume FOLDER [--budget SECONDS] [--device cpu|gpu]
    python3 -m apollo compare FOLDER FOLDER [--frame N]
    python3 -m apollo diagnose FOLDER

A deck is a .pin, a .inp or a configuration in .json. A refusal is JSON too,
with its code under "refused", and exit status 2. With --device there is a run
on that device or a refusal; without it JAX chooses, and the output says what.
"""

import argparse
import json
import sys

from apollo.tools import runs


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m apollo', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    for name in ('validate', 'estimate', 'run'):
        p = sub.add_parser(name)
        p.add_argument('source')
        p.add_argument('--meshes', help='the folder of the mesh, if not that of the deck')
        if name == 'run':
            p.add_argument('--out', dest='folder', required=True)
            p.add_argument('--budget', dest='budget_seconds', type=float)
            p.add_argument('--no-vtu', dest='vtu', action='store_false')
        if name != 'validate':
            p.add_argument('--device')
    for name in ('resume', 'diagnose'):
        p = sub.add_parser(name)
        p.add_argument('folder')
        if name == 'resume':
            p.add_argument('--budget', dest='budget_seconds', type=float)
            p.add_argument('--device')
    p = sub.add_parser('compare')
    p.add_argument('first')
    p.add_argument('second')
    p.add_argument('--frame', type=int)
    given = vars(ap.parse_args(argv))
    try:
        result, status = getattr(runs, given.pop('what'))(**given), 0
    except runs.Refusal as e:
        result, status = e.as_dict(), 2
    print(json.dumps(result, indent=1, allow_nan=False))
    return status


if __name__ == '__main__':
    sys.exit(main())
