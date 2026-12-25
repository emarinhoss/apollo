"""What the gate says about a timed run, from the run's own folder (T305).

    python3 timed_run.py FOLDER --out run-NAME.json

The hardware, the commit and the versions are the ones the run wrote into its
frames, not ones that are given here.
"""
import argparse
import glob
import json
import os

import numpy as np


def summary(folder):
    with open(os.path.join(folder, 'run.json')) as fh:
        run = json.load(fh)
    with open(os.path.join(folder, 'configuration.json')) as fh:
        c = json.load(fh)
    frames, steps = sorted(glob.glob(os.path.join(folder, 'frame_*.npz'))), {}
    for path in frames:                 # those that are here: not all are brought back
        with np.load(path) as z:
            steps[int(z['index'])] = int(z['steps'])
    last = frames[-1]
    with np.load(last) as z:
        came_from, u = json.loads(str(z['provenance'])), z['u']
        reached, index = float(z['t']), int(z['index'])
    if index != len(run['frame_seconds']) - 1:
        raise SystemExit(f'{last} is not the last of {len(run["frame_seconds"]) - 1} output intervals')
    speed = np.sqrt((u[..., 1:4] ** 2).sum(-1)) / u[..., 0]
    actual = run.get('actual') or {}
    return dict(hardware=came_from['device'], cores=actual.get('cores'), commit=came_from['commit'],
                versions=came_from['versions'], configuration_hash=came_from['configuration_hash'],
                cfl=c['cfl'], frames=c['frames'], end=reached * c['frames'] / index, reached=reached,
                steps=actual.get('steps'), refusals=actual.get('refusals'), limited=run['limited'],
                status=run['status'], resumed=run['resumed'], frame_seconds=run['frame_seconds'],
                frame_steps=steps,
                greatest_electron_speed_at_the_end=float(speed.max()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('folder')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    said = summary(a.folder)
    with open(a.out, 'w') as fh:
        json.dump(said, fh, indent=1)
        fh.write('\n')
    print(json.dumps({k: v for k, v in said.items() if k not in ('frame_seconds', 'frame_steps')}, indent=1))
