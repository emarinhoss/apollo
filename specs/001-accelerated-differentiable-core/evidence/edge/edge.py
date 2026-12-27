"""The plasma edge of known-issues 22: a ramp of 3 mm down to 1e-4 of the column.

    python3 .../evidence/edge/edge.py deck WORK [--background 1e-4] [--no-sources]
    python3 .../evidence/edge/edge.py core WORK NAME [--positivity none] [--device cpu]
    python3 .../evidence/edge/edge.py solver WORK
    python3 .../evidence/edge/edge.py table WORK NAME --out OUT.json

`deck` makes the case in WORK: the shipped vacuum-gap deck with the antenna
off and out of the sources, the end at 3e-8 s in 60 frames, on the mesh of the
section's own recipe (16,809 triangles). The section calls it arm L1; there the
C++ solver dies at 5.3475e-9 s. `core` runs the new core on it, in the folder
WORK/NAME, and `solver` the C++ solver. `table` says, for each frame of a run
of the core, how often the limiter acted, the least density and pressure of
each fluid at the nodes and the greatest speed, and where. It carries the
provenance of the frames it was made from, and is refused where two commits made them.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.config import deck                   # noqa: E402
from apollo.verify import oracle                 # noqa: E402

PIN = os.path.join(REPO, 'examples', 'unstructuredDG', 'multifluid', 'rmf_frc', 'phase3',
                   '04-vacuum-gap', 'frc2d.pin')
MESH = ['--outer', '0.060', '--ring', '0.035', '--h-inner', '9.3e-4', '--h-outer', '1.5e-3']


def make(work, background, sources):
    os.makedirs(work, exist_ok=True)
    subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'mkdiscmesh.py'), '-o',
                    os.path.join(work, 'discAnnulus.msh'), *MESH], check=True,
                   stdout=subprocess.DEVNULL)
    with open(PIN) as fh:
        text = fh.read()
    for pattern, new in ((r'^Bomega = .*$', 'Bomega = 0.0'),
                         (r'^VAC_FRAC = .*$', f'VAC_FRAC = {background!r}'),
                         (r'^TEND = .*$', 'TEND = 3.0e-8'), (r'^OUT  = .*$', 'OUT  = 60'),
                         (r'^\s*Sources = .*$', '' if not sources else
                          '   Sources = [lorentzElc, lorentzIon, ionCurrents, elcCurrents, '
                          'ionCharge, elcCharge, Resistivity]')):
        text = oracle.replace_once(text, pattern, new)
    with open(os.path.join(work, 'edge.pin'), 'w') as fh:
        fh.write(text)
    c = deck.convert(os.path.join(work, 'edge.pin')).configuration
    with open(os.path.join(work, 'edge.json'), 'w') as fh:
        json.dump(c.canonical(), fh, indent=1)


def made_by(blocks):
    """The provenance of a run from that of its frames, in order. One commit and one
    configuration made all of them, or there is no table. A run that was resumed may
    have gone on elsewhere: then `parts` says which frames each machine made."""
    from apollo.io import provenance
    parts = []
    for n, b in enumerate(blocks):
        provenance.require_complete(b)
        for k in ('commit', 'configuration_hash', 'precision'):
            if b[k] != blocks[0][k]:
                raise SystemExit(f'the frames were not all made by one {k}: {blocks[0][k]} and {b[k]}')
        here = {k: b[k] for k in ('device', 'driver', 'versions')}
        if not parts or {k: parts[-1][k] for k in here} != here:
            parts.append(dict(first_frame=n, **here))
        parts[-1]['last_frame'] = n
    one = {k: v for k, v in blocks[0].items() if k != 'date'}
    dates = sorted(b['date'] for b in blocks)
    return dict(one, date=dates[0], last_date=dates[-1], **({'parts': parts} if len(parts) > 1 else {}))


def table(folder, out):
    import numpy as np
    from apollo.io import frames
    from apollo.tools import runs
    r = runs._Run(folder)
    p = r.problem()
    radius, rows = np.hypot(p.disc.x, p.disc.y), []
    blocks = []
    c0 = next(e.c0 for e in p.system.equations if hasattr(e, 'c0'))
    for i in r.indices:
        f = r.frame(i)
        blocks.append(frames.read(os.path.join(folder, f'frame_{i:04d}.npz')).provenance)
        row = dict(frame=i, t=f.t, steps=f.steps, refusals=f.refusals, limited=int(f.limited))
        for name, (eq, part) in zip(('electrons', 'ions'),
                                    [x for x in p.system.slices() if hasattr(x[0], 'pressure')]):
            q = np.asarray(f.u)[..., part]
            pressure, speed = eq.pressure(q), np.sqrt((q[..., 1:4]**2).sum(-1)) / q[..., 0]
            low, fast = pressure.argmin(), speed.argmax()
            row[name] = dict(min_density=float(q[..., 0].min()), min_pressure=float(pressure.min()),
                             at_radius=float(radius.flat[low]), max_speed_over_c0=float(speed.max() / c0),
                             fastest_at_radius=float(radius.flat[fast]))
        rows.append(row)
    said = dict(positivity=p.loop.positivity, c0=float(c0), triangles=int(p.disc.x.shape[0]),
                provenance=made_by(blocks), resumed=r.status['resumed'], score=r.status.get('score'),
                not_scored=r.status.get('not_scored'), status=r.status['status'], reason=r.status.get('reason'), frames=rows,
                limited=sum(x['limited'] for x in rows), steps=sum(x['steps'] for x in rows),
                least_electron_pressure=min(x['electrons']['min_pressure'] for x in rows),
                greatest_electron_speed_over_c0=max(x['electrons']['max_speed_over_c0'] for x in rows))
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    print({k: v for k, v in said.items() if k != 'frames'}, 'last frame', rows[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('deck', 'core', 'solver', 'table'))
    ap.add_argument('work')
    ap.add_argument('name', nargs='?')
    ap.add_argument('--background', type=float, default=1e-4)
    ap.add_argument('--no-sources', action='store_true')
    ap.add_argument('--positivity', default='zhang-shu')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out')
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    if a.what == 'deck':
        return make(work, a.background, not a.no_sources)
    if a.what == 'table':
        return table(os.path.join(work, a.name), a.out)
    if a.what == 'solver':
        inp = os.path.basename(deck.preprocess(os.path.join(work, 'edge.pin'), work))
        with open(os.path.join(work, 'solver.log'), 'w') as log:
            return subprocess.run([oracle.binary(), '-i', inp], cwd=work, stdout=log,
                                  stderr=subprocess.STDOUT, env=dict(
                                      os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
    with open(os.path.join(work, 'edge.json')) as fh:
        c = dict(json.load(fh), positivity=a.positivity)
    source = os.path.join(work, a.name + '.json')
    with open(source, 'w') as fh:
        json.dump(c, fh, indent=1)
    return subprocess.run([sys.executable, '-m', 'apollo', 'run', source, '--meshes', work, '--out',
                           os.path.join(work, a.name), '--device', a.device, '--no-vtu'],
                          cwd=REPO).returncode


if __name__ == '__main__':
    sys.exit(main())
