"""Gate G4 review: the start of T405's runs with the ions held.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py rates OUT.json
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py follow OUT.json
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py pair FREE HELD [--protons 1e9]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py coils FOLDER [--protons 1e9] [--end 20e-6] [--frames 80]
    python3 -m apollo run FOLDER/stx.json --meshes FOLDER --out FOLDER/run --no-vtu
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py read OUT.json FOLDER/run [--waves 40]
    python3 specs/001-accelerated-differentiable-core/gates/G4/review/held_ions.py wall OUT.json FOLDER/run

The milestone closed T405 because the start of its runs is unstable by itself:
evidence/stx/ripple.py finds waves around the column that grow, and the core follows
them. Every case of that program has ions of deuterium. Here the ions are heavier and
nothing else is changed: a million protons, which is what the columns of T404 have, and
a billion. The programs are the milestone's own (ripple.py, setup.py), called from here.

`rates`: the linear problem. The growth of the perturbation that grows fastest, at
the numbers of waves of ripple.py, on 100, 200 and 400 points, for both heavy ions;
at 40 waves with deuterium, where the milestone's figure has to come out again; and
at 40 waves for masses in between. A rate that falls as the points are doubled is of
the grid and not of the equations.

`follow`: the linear problem stepped in time from the ripple of 40 waves that
`ripple.py seed` puts in, as `ripple.py follow` does it, for the three masses.

`pair`: the core. `ripple.py seed` at 40 waves and P2 as it is, in FREE, and the same
with heavy ions, in HELD. Each is then run with `python3 -m apollo run`.

`coils`: the configuration of the milestone's first try (`setup.py coils`) with heavy
ions and a later end. With a billion protons it is what `setup.py coils FOLDER --end
20e-6 --frames 80 ion_mass=1.67262192369e-18` writes.

`read`: runs of the core, frame by frame, by the milestone's readers: setup.py's
table with what RULES.md calls sound, the normal field at the wall over what the edge
holds, and ripple.py's reading of the ring, all waves and the one of --waves.

`wall`: which waves around the wall the normal field of a run is made of: a fit of
harmonics 0 to 40 to its values at the nodes of the wall, by frame.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 5))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'stx'))

import ripple                                                          # noqa: E402
import setup                                                           # noqa: E402

DEUTERON = ripple.MI
MILLION = 1e6 * setup.MP              # kg: the ions of T404's columns (verify/column.py)
BILLION = 1.67262192369e-18           # kg: a billion protons, as it was written into the runs of the core
MASSES = {'deuterium': DEUTERON, 'a million protons': MILLION, 'a billion protons': BILLION}
HEAVY = {1e6: MILLION, 1e9: BILLION}
BETWEEN = (20, 200, 2e3, 2e4, 2e5)    # protons, at 40 waves
# (the ions, points, numbers of waves): every mode of ripple.py at 100 and 200 points, four of them at 400
PLAN = tuple((name, cells, modes) for name in ('a million protons', 'a billion protons')
             for cells, modes in ((100, ripple.MODES), (200, ripple.MODES), (400, (20, 40, 60, 80)))) + tuple(
    ('deuterium', cells, (40,)) for cells in (100, 200, 400))


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def with_ions(mass, f, *a, **k):
    """ripple.py has the ions' mass as a constant of the module: it is replaced while f runs."""
    ripple.MI = mass
    try:
        return f(*a, **k)
    finally:
        ripple.MI = DEUTERON


def rates(out):
    said = dict(kg=MASSES, start=ripple.RUN, rows=[])
    plan = [(name, MASSES[name], cells, modes) for name, cells, modes in PLAN]
    plan += [(f'{n:g} protons', n * setup.MP, cells, (40,)) for n in BETWEEN for cells in (100, 200, 400)]
    for name, mass, cells, modes in plan:
        for m in modes:
            began = time.time()
            g, at = with_ions(mass, ripple.growth, m, cells, **ripple.RUN)
            said['rows'].append(dict(ions=name, kg=mass, points=cells, waves=m, rate=float(g.real),
                                     frequency=float(g.imag), E_theta_peaks_at_mm=float(at * 1e3),
                                     seconds=round(time.time() - began)))
            print('%-18s %3d points %4d waves: %8.4f e6/s, turning %8.2f e6 rad/s' % (
                name, cells, m, g.real / 1e6, g.imag / 1e6), flush=True)
            with open(out, 'w') as fh:
                json.dump(said, fh, indent=1)


def follow(out):
    said = {name: with_ions(mass, quiet, ripple.follow, 40) for name, mass in MASSES.items()}
    for name, rows in said.items():
        print('%-18s V m at %s us: %s' % (name, ', '.join('%.3f' % r['t_us'] for r in rows[::2]),
                                         ' '.join('%.4f' % r['harmonic'] for r in rows[::2])))
    with open(out, 'w') as fh:
        json.dump(dict(waves=40, kg=MASSES, rows=said), fh, indent=1)


def pair(free, held, mass, waves=40):
    """ripple.seed, and its lines again with one more word for the ions."""
    quiet(ripple.seed, free, waves, 2)
    c = setup.with_coils(end=.75e-6, frames=10, order=2, ion_mass=mass).canonical()
    b, i = c['boundaries'][0], c['initial']
    b.update(vacuum=[0.0] * len(b['times']), axial=[b['axial'][0]] * len(b['times']))
    i['statements'].append(f'ripple = 1 + 1e-4*exp(-((sqrt(r2)-0.18)/0.02)^2)*cos({waves}*atan(y/(x+1e-12)))')
    for k in (0, 1, 2, 4, 5, 9):
        i['expressions'][k] = f"({i['expressions'][k]})*ripple"
    setup.write(held, setup.schema.Configuration.model_validate(c), 10e-3)
    with open(os.path.join(free, 'stx.json')) as one, open(os.path.join(held, 'stx.json')) as two:
        print(json.dumps(dict(differ_in=setup.schema.changed(json.load(one), json.load(two)))))


def coils(folder, mass, end, frames):
    print(setup.write(folder, setup.with_coils(end=end, frames=frames, order=2, ion_mass=mass), 10e-3))


def read(out, folders, waves):
    said = {}
    for d in folders:
        rows, f = quiet(setup.rows, d)
        to, fails = setup.sound_to(rows)
        friction = next(s for s in f.configuration.sources if s.kind == 'constantResistivity')
        last = setup.stored_frames.read(os.path.join(d, f'frame_{f.indices[-1]:04d}.npz'))
        ring = list(quiet(ripple.runs, [d]).values())[0]
        one = list(quiet(ripple.runs, [d], waves).values())[0]
        keep = ('t_us', 'steps', 'refusals', 'limited', 'greatest_electron_speed_over_c0', 'density', 'ions_density',
                'gauss_over_ne', 'crossing', 'transverse_field_at_the_wall_G', 'B_z_on_the_axis_G')
        said[d] = dict(
            provenance=last.provenance, status=f.status['status'], ion_mass_kg=friction.mi,
            ion_mass_in_protons=friction.mi / setup.MP, order=f.configuration.order,
            triangles=int(last.frame.u.shape[0]), frames=len(rows) - 1, sound_to_us=to, fails_by=fails,
            scalings=int(sum(r['limited'] for r in rows)), refusals=int(sum(r['refusals'] for r in rows)),
            normal_field_at_the_wall_first_above_0_05_at_us=next(
                (r['t_us'] for r in rows if r['crossing'] is not None and r['crossing'] > 0.05), None),
            rows=[dict({k: r[k] for k in keep}, ring_rms_V_per_m=a['rms'], **{f'waves_{waves}_V_m': b['harmonic']})
                  for r, a, b in zip(rows, ring, one)])
        q = said[d]
        print(f"{d}: ions of {friction.mi / setup.MP:.3g} protons, {q['frames']} frames to "
              f"{rows[-1]['t_us']:.2f} us, sound to {to:.2f} us"
              f" {fails}, scalings {q['scalings']}")
        for r in q['rows'][1:]:
            if abs(r['t_us'] * 2 - round(r['t_us'] * 2)) < 1e-6 or r is q['rows'][-1]:
                print('  %6.2f us  limited %6d  v/c0 %.3f  n %.4f to %.3f  ions from %.4f  Gauss %.3f  normal field %s'
                      '  ring %8.3g V/m  %d waves %8.3g V m' % (
                          r['t_us'], r['limited'], r['greatest_electron_speed_over_c0'], *r['density'],
                          r['ions_density'][0], r['gauss_over_ne'],
                          'none' if r['crossing'] is None else '%.4f' % r['crossing'], r['ring_rms_V_per_m'], waves,
                          r[f'waves_{waves}_V_m']))
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)


def wall(out, d, top=40):
    f = setup.folders.Folder(d)
    p = setup.problems.build(f.configuration, d)
    x, y = np.asarray(p.disc.x), np.asarray(p.disc.y)
    at = np.hypot(x, y) > setup.RADIUS * (1 - 1e-6)
    th = np.arctan2(y, x)[at]
    basis = np.stack([np.ones_like(th)] + [g(j * th) for j in range(1, top + 1) for g in (np.cos, np.sin)], 1)
    bc, rows = f.configuration.boundaries[0], []
    for i in f.indices[1:]:
        frame = f.frame(i)
        u = np.asarray(frame.u)
        normal = ((u[..., 13] * x + u[..., 14] * y) / setup.RADIUS)[at]
        held = 2 * float(np.interp(frame.t, bc.times, bc.vacuum))
        c = np.linalg.lstsq(basis, normal, rcond=None)[0]
        a = np.array([abs(c[0])] + [np.hypot(c[2 * j - 1], c[2 * j]) for j in range(1, top + 1)]) / held
        rows.append(dict(t_us=frame.t * 1e6, held_G=held / setup.GAUSS, greatest=float(np.abs(normal).max() / held),
                         waves_1=float(a[1]), waves_2=float(a[2]), waves_3=float(a[3]), waves_4=float(a[4]),
                         waves_5=float(a[5]), waves_6_to_10=float(np.sqrt((a[6:11] ** 2).sum())),
                         waves_11_to_20=float(np.sqrt((a[11:21] ** 2).sum())),
                         waves_21_to_40=float(np.sqrt((a[21:41] ** 2).sum())),
                         left_over=float(np.abs(normal - basis @ c).max() / held)))
        r = rows[-1]
        if abs(r['t_us'] - round(r['t_us'])) < 1e-6 or i == f.indices[-1]:
            print('%6.2f us  greatest %.4f  1 wave %.4f  3 %.4f  5 %.4f  6-10 %.4f  11-20 %.4f  21-40 %.4f  left %.4f'
                  % (r['t_us'], r['greatest'], r['waves_1'], r['waves_3'], r['waves_5'], r['waves_6_to_10'],
                     r['waves_11_to_20'], r['waves_21_to_40'], r['left_over']))
    with open(out, 'w') as fh:
        json.dump(dict(run=d, nodes_of_the_wall=int(at.sum()), over='what the edge holds, twice the field of the coils',
                       rows=rows), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('rates', 'follow', 'pair', 'coils', 'read', 'wall'))
    ap.add_argument('names', nargs='+')
    ap.add_argument('--end', type=float, default=20e-6)
    ap.add_argument('--frames', type=int, default=80)
    ap.add_argument('--waves', type=int, default=40)
    ap.add_argument('--protons', type=float, default=1e9, choices=sorted(HEAVY))
    a = ap.parse_args()
    if a.what == 'rates':
        rates(a.names[0])
    elif a.what == 'follow':
        follow(a.names[0])
    elif a.what == 'pair':
        pair(a.names[0], a.names[1], HEAVY[a.protons], a.waves)
    elif a.what == 'coils':
        coils(a.names[0], HEAVY[a.protons], a.end, a.frames)
    elif a.what == 'read':
        read(a.names[0], a.names[1:], a.waves)
    else:
        wall(a.names[0], a.names[1])


if __name__ == '__main__':
    main()
