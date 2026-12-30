"""The opening of T405: a model of the STX standard shot at 100 us, with nothing fitted.
The rules its runs are held to, written before them: RULES.md beside this file.

    python3 .../evidence/stx/setup.py write FOLDER --rmf 10 [--h 10e-3] [--end 40e-6] [NAME=VALUE ...]
    python3 .../evidence/stx/setup.py coils FOLDER [--h 10e-3] [--end 5e-6] [NAME=VALUE ...]     # PROPOSAL.md
    python3 -m apollo run FOLDER/stx.json --meshes FOLDER --out FOLDER/run --no-vtu
    python3 .../evidence/stx/setup.py table FOLDER/run [--out FILE]
    python3 .../evidence/stx/setup.py scales

STX is K. E. Miller's thesis (University of Washington, 2001), shot 4957. Every number
below was read from the page's image, whose number is given; what is a choice says so.

What the reading says that a model has to answer. The coils stand at 33.5 cm (p. 15) and
the plasma ends near 19: they are distant coils, whose field at the wall changes with what
the plasma answers (vacuum 25 G, B_theta at the wall some 50, p. 88), where the edge of
T404 holds the flux at the wall fixed. The probe finds no density in the last 2 cm before
the wall (p. 95). The peak density goes from 0.5e18 to 4e18 1/m3 between 110 and 160 us
(p. 92): something makes plasma during the build-up, and no model here has a source.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.config import problem as problems, schema  # noqa: E402
from apollo.io import frames as stored_frames  # noqa: E402
from apollo.verify import column, folders  # noqa: E402
from apollo.verify.column import E, GAUSS, ME, MP, MU0  # noqa: E402

RADIUS = 0.204                  # m, the quartz wall (p. 91)
FREQUENCY = 350e3               # Hz (abstract)
RESISTIVITY = 130e-6            # ohm m, the thesis's upper bound for 100 to 300 us (p. 112)
VACUUM_RMF = 25.0               # G, what the coils make with no plasma (p. 88, Fig. 5.6)
AXIAL = 79.5                    # G, at the wall at 100 us (p. 96, Fig. 5.15)
TEMPERATURE = 55.0              # eV, electrons at 100 us (p. 92, Fig. 5.8)
ION_TEMPERATURE = 3.0           # eV: "at most a few eV" (p. 90)
RISE = 40e-6                    # s, from Fig. 5.6: nothing at 92 us, 23 G at 130 us
# p. 96, Fig. 5.15 at 100 us: B_z in gauss at the probe's radii in cm, by eye from the
# page at 600 dpi, to 1 G or so; the probe is good to 5 G (p. 67)
PROBE = ((1.2, 5.5), (5.5, 29), (7.7, 29), (9.7, 38), (11.9, 47), (14.0, 62.5), (16.2, 65), (18.2, 78), (20.4, 79))
WIDTH, SHAPE = 0.150, 4         # p = p0 exp(-(r/WIDTH)^SHAPE): a choice, held to PROBE by `profile`


def profile():
    """The pressure over its peak that PROBE implies by radial pressure balance, which is how
    the thesis derives its density (p. 100), beside the start's."""
    r, b = np.array(PROBE).T
    return r, 1 - (b / AXIAL) ** 2, np.exp(-(r / 100 / WIDTH) ** SHAPE)


def peak_density(temperature=TEMPERATURE, ion_temperature=ION_TEMPERATURE, axial=AXIAL):
    return (axial * GAUSS) ** 2 / (2 * MU0) / ((temperature + ion_temperature) * E)


SUPPLY = 4.8e17                 # 1/m3, 0.12 of the later peak of 4e18: the most the probe could miss
RAMP = 5e-6                     # s


def shot(end, start=100.0):
    """(times from `start` of the shot in s, the coils' field, the edge's axial field, in T): the
    mean of the two readings of traces.json, the first times a rise over RAMP from nothing."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'traces.json')) as fh:
        read = json.load(fh)
    t = np.unique(np.concatenate([np.linspace(0, RAMP, 21), np.arange(0, end + 2e-6, 2e-6)]).round(9))
    vacuum, axial = (np.interp(start + t * 1e6, read['times_us'], np.mean([read[k]['ink_G'], read[k]['eye_G']], axis=0)) * GAUSS
                     for k in ('vacuum', 'edge'))
    s = np.clip(t / RAMP, 0, 1)
    return t, vacuum * s ** 3 * (10 - 15 * s + 6 * s ** 2), axial


def with_coils(*, end=5e-6, supply=SUPPLY, supply_time=0.1 / FREQUENCY, c0=2e7, temperature=TEMPERATURE,
               ion_temperature=ION_TEMPERATURE, ion_mass=2 * MP, electron_mass=ME, gas_gamma=1.01, **more):
    """The same column in the edge of PROPOSAL.md: distant coils with their measured field, a
    wall that is closed, and pairs put in where the ions are fewer than `supply`, which is
    also the density the column starts with at the wall."""
    t, vacuum, axial = shot(end)
    peak = peak_density(temperature, ion_temperature, axial[0] / GAUSS)
    base = configuration(0.0, end=end, c0=c0, edge=supply / peak, temperature=temperature, ion_temperature=ion_temperature,
                         ion_mass=ion_mass, electron_mass=electron_mass, gas_gamma=gas_gamma, axial=axial[0] / GAUSS, **more).canonical()
    base['boundaries'] = [dict(kind='twoFluidCoilEdgeBC', name='edge', frequency=FREQUENCY, phase=0.0, times=t.tolist(),
                               vacuum=vacuum.tolist(), axial=axial.tolist())]
    base['sources'].append(dict(
        kind='pairSupply', name='supply', density=supply, time=supply_time, me=electron_mass, mi=ion_mass,
        electron_temperature=temperature * E, ion_temperature=ion_temperature * E, gas_gamma=gas_gamma,
        InpRange=[5], OutRange=[0, 4, 5, 9]))
    return schema.Configuration.model_validate(base)


def configuration(rmf, *, end=40e-6, frames=40, order=2, cfl=1.5, c0=1e7, edge=0.05, resistivity=RESISTIVITY, axial=AXIAL,
                  temperature=TEMPERATURE, ion_temperature=ION_TEMPERATURE, ion_mass=2 * MP, electron_mass=ME,
                  gas_gamma=1.01, rise_time=RISE):
    """The column at 100 us: deuterium in pressure balance with the axial field of Fig. 5.15,
    the electrons carrying the current that takes, driven at the wall by the edge of T404
    with the amplitude `rmf`, in gauss. `edge` is the density at the wall over the peak's:
    the probe finds none there and could not tell less than 0.12 from none (5 G in 80)."""
    base = column.configuration(rmf, resistivity, end=end, frames=frames, order=order, cfl=cfl, c0=c0, axial=axial * GAUSS,
                                electron_mass=electron_mass, ion_mass=ion_mass, gas_gamma=gas_gamma, rise_time=rise_time,
                                frequency=FREQUENCY, mesh='stx.msh', name='stx').canonical()
    n0 = peak_density(temperature, ion_temperature, axial)
    outside = edge * n0
    base['boundaries'][0].update(density=outside * electron_mass, pressure=outside * temperature * E)
    base['initial'] = dict(
        constants=dict(n0=n0, f=edge, a=WIDTH, sw=float(np.exp(-(RADIUS / WIDTH) ** SHAPE)), me=electron_mass, mi=ion_mass, Te=temperature * E, Ti=ion_temperature * E,
                       e=E, g=gas_gamma - 1, mu=MU0, Be=axial * GAUSS, nw=outside),
        statements=['r2 = x*x + y*y', 's = (exp(-(r2/(a*a))^2) - sw)/(1 - sw)', 'n = n0*(f + (1-f)*s)',
                    'over = -4*n0*(1-f)*(s + sw/(1-sw))*r2/(a*a*a*a)',  # (dn/dr)/r
                    'Bz = sqrt(Be*Be - 2*mu*(Te+Ti)*(n-nw))',
                    'j = (Te+Ti)*over/Bz',                            # J_theta/r = -(dB_z/dr)/(mu r)
                    'w = -j/(n*e)'],                                  # the electrons' turning
        expressions=['n*me', '-n*me*w*y', 'n*me*w*x', '0', 'n*Te/g + 0.5*n*me*w*w*r2',
                     'n*mi', '0', '0', '0', 'n*Ti/g',
                     'Ti*over*x/(n*e)', 'Ti*over*y/(n*e)', '0', '0', '0', 'Bz', '0', '0'])
    return schema.Configuration.model_validate(base)


def write(folder, c, h):
    os.makedirs(folder, exist_ok=True)
    subprocess.run([sys.executable, os.path.join(REPO, 'scripts', 'mkdiscmesh.py'), '-o', os.path.join(folder, c.mesh),
                    '--outer', repr(RADIUS), '--h-inner', repr(h)], check=True, stdout=subprocess.DEVNULL)
    path = os.path.join(folder, c.name + '.json')
    with open(path, 'w') as fh:
        json.dump(c.canonical(), fh, indent=1)
    return path


NAMES = ('rho_e', 'mx_e', 'my_e', 'mz_e', 'e_e', 'rho_i', 'mx_i', 'my_i', 'mz_i', 'e_i',
         'Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz', 'phi', 'psi')


def rows(folder):
    f = folders.Folder(folder)
    p, c = problems.build(f.configuration, folder), f.configuration
    r = np.hypot(np.asarray(p.disc.x), np.asarray(p.disc.y))
    friction = next(s for s in c.sources if s.kind == 'constantResistivity')
    c0, masses, peak = c.equations[2].c0, (friction.me, friction.mi), c.initial.constants['n0']
    depth, out, bc = column.well(p.disc, p.mesh, 0.0, radius=RADIUS / 100), [], c.boundaries[0]
    wall = r > RADIUS * (1 - 1e-6)
    area = (np.asarray(p.disc.cub_w) * np.asarray(p.disc.V)).sum(axis=0) * np.asarray(p.disc.J).reshape(-1, 1)
    outer = r > RADIUS - 1.5 * float(p.mesh.length.max())
    for i in f.indices:
        frame = f.frame(i)
        u = np.asarray(frame.u)
        speed, n = np.sqrt((u[..., 1:4] ** 2).sum(-1)) / u[..., 0], u[..., 0] / masses[0] / peak
        turning, ions = np.hypot(u[..., 13], u[..., 14]), u[..., 5] / masses[1] / peak
        out.append(dict(
            frame=i, t_us=frame.t * 1e6, steps=frame.steps, refusals=frame.refusals, limited=frame.limited,
            B_z_on_the_axis_G=-float(depth(u)),
            greatest_electron_speed_over_c0=float(speed.max() / c0), fastest_at_mm=float(r.flat[speed.argmax()] * 1e3),
            density=[float(n.min()), float(n.max())], thinnest_at_mm=float(r.flat[n.argmin()] * 1e3),
            ions_density=[float(ions.min()), float(ions.max())], ions_thinnest_at_mm=float(r.flat[ions.argmin()] * 1e3),
            electrons_over_ions=float((n * area).sum() / (ions * area).sum()),
            transverse_field_at_the_wall_G=float(turning[outer].max() / GAUSS),
            transverse_field_on_the_axis_G=float(turning[r < RADIUS / 20].max() / GAUSS),
            cleaning_over_E=column.cleaning(u, 10),
            gauss_over_ne=column.gauss(p.disc, u, 1 / (MU0 * c0 ** 2), masses=masses) * column.DENSITY / peak,
            crossing=None if bc.kind != 'twoFluidCoilEdgeBC' or not frame.t else float(
                np.abs(u[..., 13] * p.disc.x + u[..., 14] * p.disc.y)[wall].max() / RADIUS / (2 * np.interp(frame.t, bc.times, bc.vacuum))),
            peaks_at_mm={k: float(r.flat[np.abs(u[..., j]).argmax()] * 1e3) for j, k in enumerate(NAMES)}))
    return out, f


def sound_to(said):
    """(us, what failed in the frame after) by the rule of RULES.md, in its order."""
    least = 0.5 * said[0]['density'][0]
    for before, r in zip(said, said[1:]):
        bad = [name for name, holds in (
            ('limiter', r['limited'] == 0), ('refusals', r['refusals'] == 0),
            ("the electrons' speed", r['greatest_electron_speed_over_c0'] <= 0.3),
            ("the electrons' density", r['density'][0] > least and r['density'][1] < 1.5),
            ("Gauss's law", r['gauss_over_ne'] < 0.3)) if not holds]
        if bad:
            return before['t_us'], bad
    return said[-1]['t_us'], []


def scales(h, c0=1e7, edge=0.05, resistivity=RESISTIVITY, temperature=TEMPERATURE):
    """The lengths of known-issues 19 in cells of side h, at the peak density and at the wall's."""
    out = {}
    for where, n in (('peak', peak_density(temperature)), ('wall', edge * peak_density(temperature))):
        skin = np.sqrt(ME / (MU0 * n * E ** 2))
        out[where] = dict(density=n, debye_mm=1e3 * skin * np.sqrt(temperature * E / ME) / c0, electron_skin_mm=1e3 * skin,
                          resistive_skin_mm=1e3 * np.sqrt(2 * resistivity / (MU0 * 2 * np.pi * FREQUENCY)))
        out[where]['in_cells'] = {k[:-3]: v / 1e3 / h for k, v in list(out[where].items()) if k.endswith('_mm')}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('write', 'coils', 'table', 'scales'))
    ap.add_argument('folder', nargs='?')
    ap.add_argument('more', nargs='*', help='NAME=VALUE for configuration()')
    ap.add_argument('--rmf', type=float, default=10.0)
    ap.add_argument('--h', type=float, default=10e-3)
    ap.add_argument('--end', type=float, default=40e-6)
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--order', type=int, default=2)
    ap.add_argument('--out')
    a = ap.parse_args()
    more = {k: float(v) for k, _, v in (m.partition('=') for m in a.more)}
    if a.what == 'write':
        print(write(a.folder, configuration(a.rmf, end=a.end, frames=a.frames, order=a.order, **more), a.h))
        return
    if a.what == 'coils':
        print(write(a.folder, with_coils(end=a.end, frames=a.frames, order=a.order, **more), a.h))
        return
    if a.what == 'scales':
        print(json.dumps(scales(a.h), indent=1))
        return
    said, f = rows(a.folder)
    for r in said:
        print(f"{r['t_us']:7.3f} us {r['steps']:6d} steps  limited {r['limited']}  B_z(0) {r['B_z_on_the_axis_G']:6.1f} G  v/c0 "
              f"{r['greatest_electron_speed_over_c0']:.3f} at {r['fastest_at_mm']:.0f} mm  n {r['density'][0]:.4f} to "
              f"{r['density'][1]:.3f}  B_t wall {r['transverse_field_at_the_wall_G']:.1f} axis "
              f"{r['transverse_field_on_the_axis_G']:.1f} G  psi/E {r['cleaning_over_E']:.2f}  Gauss {r['gauss_over_ne']:.2f}")
        print(f"            ions {r['ions_density'][0]:.4f} at {r['ions_thinnest_at_mm']:.0f} mm  electrons over ions in all {r['electrons_over_ions']:.4f}"
              + (f"  normal field at the wall {r['crossing']:.3f} of what is held" if r['crossing'] is not None else ''))
    print('sound to %.2f us; what fails after it: %s' % sound_to(said))
    if a.out:
        last = stored_frames.read(os.path.join(a.folder, f'frame_{f.indices[-1]:04d}.npz'))
        with open(a.out, 'w') as fh:
            json.dump(dict(provenance=last.provenance, status=f.status['status'], order=f.configuration.order,
                           cfl=f.configuration.cfl, triangles=int(last.frame.u.shape[0]), sound_to_us=sound_to(said)[0], fails_by=sound_to(said)[1],
                           frames=said), fh, indent=1)


if __name__ == '__main__':
    main()
