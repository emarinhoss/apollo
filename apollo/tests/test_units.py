"""The units of a configuration with reference values (specs/002-normalized-multifluid)."""

import contextlib
import dataclasses
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

import jax
import numpy as np

from apollo.config import deck, parameters, problem, schema, units
from apollo.core import driver, grad
from apollo.tests.test_config import formation, texts
from apollo.tools import runs
from apollo.verify import column, column_fit, decks, parity, units as comparison

RESULTS = os.path.join(deck.REPO, 'specs', '002-normalized-multifluid', 'evidence', 'results')
LABELS = {'kind', 'name', 'InpRange', 'OutRange'}


def referring(c, **references):
    return c.model_copy(update=dict(references=schema.References(**references)))


def the_column(gauss=30.0, B0=30e-4, **more):
    return referring(column.configuration(gauss, end=15e-6, frames=60, order=2, cfl=1.5, **more),
                     n0=column.DENSITY, B0=B0, L=column.RADIUS)


def with_everything():
    """A valid configuration with each kind of block that a two-fluid system can hold."""
    c = the_column()
    coils = column.under_coils(c, 30.0).boundaries[0]
    supply = schema.SOURCES['pairSupply'].model(
        kind='pairSupply', name='supply', density=1e19, time=1e-7, me=column.ME, mi=1e6 * column.MP,
        electron_temperature=1.6e-18, ion_temperature=3.2e-19, gas_gamma=1.01, InpRange=[5], OutRange=[0, 4, 5, 9])
    antenna = next(s for s in formation().configuration.sources if s.kind == 'maxwellRMFAntenna')
    wall = schema.BOUNDARIES['twoFluidConductingWallBC'].model(kind='twoFluidConductingWallBC', name='wall')
    return c.model_copy(update=dict(boundaries=[c.boundaries[0], coils, wall], sources=[*c.sources, supply, antenna]))


class Table(unittest.TestCase):
    def test_every_key_of_every_kind_of_a_two_fluid_system_has_an_entry(self):
        have = units.table(units.Units(the_column().references))
        models = {}
        for kinds, runs in ((schema.EQUATIONS, set(units.TWO_FLUIDS)),
                            (schema.BOUNDARIES, {k for k, (needs, _) in problem.BOUNDARIES.items()
                                                 if needs == units.TWO_FLUIDS}),
                            (schema.SOURCES, {k for k, (_, needs, _) in problem.SOURCES.items()
                                              if set(needs) <= set(units.TWO_FLUIDS)})):
            models.update({k: kinds[k].model for k in runs})
        self.assertEqual(set(have), set(models))
        self.assertGreaterEqual(len(models), 11)
        for kind, model in models.items():
            with self.subTest(kind):
                self.assertEqual(set(have[kind]), set(model.model_fields) - LABELS)

    def test_every_real_number_beside_the_blocks_is_a_time_or_a_ratio(self):
        real = {k for k, f in schema.Configuration.model_fields.items() if f.annotation is float}
        self.assertEqual(real, {'start', 'end', 'dt', 'cfl', 'safety'})

    def test_a_kind_and_a_key_without_an_entry_are_refused_by_name(self):
        c = the_column()
        wall = schema.BOUNDARIES['twoFluidDielectricBC'].model(
            kind='twoFluidDielectricBC', name='glass', relative_permittivity=1.0, relative_permeability=1.0)
        with self.assertRaisesRegex(problem.Unsupported, "<glass>: .*'twoFluidDielectricBC'.*Supported: .*twoFluidDrivenEdgeBC"):
            units.normalized(c.model_copy(update=dict(boundaries=[wall])))
        flux = schema.INTEGRALS['MagneticFlux'].model(kind='MagneticFlux', name='through', InpRange=[15], OutRange=[0])
        with self.assertRaisesRegex(problem.Unsupported, "<through>: .*'MagneticFlux'"):
            units.normalized(c.model_copy(update=dict(integrals=[flux])))
        whole = units.table

        def without(u):
            t = whole(u)
            del t['maxwellRMFAntenna']['conductor_radius']
            return t
        with mock.patch.object(units, 'table', without), self.assertRaisesRegex(
                problem.Unsupported, "<rmfAntenna>: .*the key 'conductor_radius'.*Supported: .*radius"):
            units.normalized(with_everything())

    def test_other_equations_are_refused(self):
        c = the_column()
        with self.assertRaisesRegex(problem.Unsupported, "<column>: .*'eulerEqn \\+ phMaxwellEqn' is not"):
            units.normalized(c.model_copy(update=dict(equations=c.equations[1:])))


class Normalized(unittest.TestCase):
    def test_numbers_and_what_is_left_alone(self):
        c = with_everything()
        u, n = units.Units(c.references), units.normalized(c)
        self.assertEqual((n.units, n.references, n.initial), ('normalized', c.references, c.initial))
        self.assertEqual((n.start, n.end, n.dt), (c.start / u.tau, c.end / u.tau, c.dt / u.tau))
        for key in ('name', 'mesh', 'order', 'frames', 'cfl', 'safety', 'integrator', 'positivity'):
            self.assertEqual(getattr(n, key), getattr(c, key))
        edge, coils = n.boundaries[:2]
        self.assertAlmostEqual(edge.B_rmf, 1.0, 14)
        self.assertAlmostEqual(coils.vacuum[1], 1.0, 14)
        self.assertEqual(coils.times, [t / u.tau for t in c.boundaries[1].times])
        forces = [s for s in n.sources if s.kind == 'lorentzForces']
        self.assertEqual([s.InpRange for s in forces], [s.InpRange for s in c.sources if s.kind == 'lorentzForces'])
        self.assertAlmostEqual(forces[1].mass, 1e6, 8)
        self.assertAlmostEqual(forces[1].charge / u.k, 1.0, 14)
        supply = next(s for s in n.sources if s.kind == 'pairSupply')
        self.assertAlmostEqual(supply.density, 0.1, 14)

    def test_a_floor_is_in_the_unit_of_what_it_is_a_floor_of(self):
        u = units.Units(the_column().references)
        t = units.table(u)
        for kind, prefixes in (('eulerEqn', ('min',)), ('constantResistivity', ('elcMin', 'ionMin'))):
            for p in prefixes:
                self.assertEqual((t[kind][p + 'Density'], t[kind][p + 'Pressure']), (u.state[0], u.state[4]))

    def test_twice_and_without_references_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'column is in normalized units already'):
            units.normalized(units.normalized(the_column()))
        with self.assertRaisesRegex(ValueError, 'column has no references'):
            units.normalized(the_column().model_copy(update=dict(references=None)))

    def test_the_constants_are_those_of_the_configuration(self):
        """With a deck's own proton mass and charge its ions have A = 1 and Z = 1."""
        c, given = formation().configuration, dict(n0=1e20, B0=50e-4, L=0.03)
        own = units.numbers(referring(c, proton_mass=1.67e-27, elementary_charge=1.6e-19, **given))
        real = units.numbers(referring(c, **given))
        self.assertAlmostEqual(own['A']['eulerIon'], 1.0, 14)
        self.assertAlmostEqual(own['Z']['eulerIon'], 1.0, 14)
        self.assertAlmostEqual(own['Z']['eulerElc'], -1.0, 14)
        self.assertAlmostEqual(real['A']['eulerIon'], 0.99843, 5)
        self.assertAlmostEqual(real['Z']['eulerIon'], 0.9986, 4)


class TheNumbersOfTheAnalysis(unittest.TestCase):
    """evidence/results/numbers.txt, made by evidence/units.py, to the digits written there."""

    def setUp(self):
        with open(os.path.join(RESULTS, 'numbers.txt')) as fh:
            self.text = fh.read()

    def test_of_the_column_and_of_the_formation_deck(self):
        deck_ = formation().configuration
        cases = {'column, B0 the rotating field of 30 G': the_column(),
                 'column, B0 the axial field of 160 G': the_column(B0=160e-4),
                 'formation deck, B0 the rotating field of 50 G, L the column of 30 mm':
                     referring(deck_, n0=1e20, B0=50e-4, L=0.030),
                 'formation deck, B0 the bias of 60 G': referring(deck_, n0=1e20, B0=60e-4, L=0.030)}
        found = dict(re.findall(r'^(\w.*): (n0 = .*\n(?:    .*\n){3})', self.text, re.M))
        self.assertEqual(set(found), set(cases))

        def said(text):
            return re.findall(r'(\S+(?: tau)?) = ([\d.e+-]+)', text)
        for name, c in cases.items():
            written, ours = said(found[name]), said('\n'.join(units.lines(c)).split(': ', 1)[1])
            self.assertEqual(len(written), 16)      # of each case, all that the file says
            electrons = ours[ours.index(next(p for p in ours if p[0] == 'A'))]
            ours.append(('A_e', electrons[1]))
            for pair in written:
                with self.subTest(name, pair=pair):
                    self.assertIn(pair, ours)

    def test_of_the_column_in_these_units(self):
        c = the_column()
        n, edge = units.normalized(c), units.normalized(c).boundaries[0]
        values = {'c0': n.equations[2].c0, 'frequency': edge.frequency, 'B_axial': edge.B_axial, 'rise_time': edge.rise_time,
                  'pressure': edge.pressure, 'end': n.end,
                  'resistivity': next(s.resistivity for s in n.sources if s.kind == 'constantResistivity')}
        line = next(v for v in self.text.split('\n') if v.startswith('column at 30 G in these units'))
        for key, v in values.items():
            self.assertIn(f'{key} = {v:.5g}', line)
        self.assertIn(f'(Lundquist number {units.numbers(c)["lundquist"]:.4g})', line)
        const = c.initial.constants
        state = np.array([const['rhoe'], const['energy'], const['rhoi'], const['energy'], const['Bz']])
        self.assertIn(f'{np.array2string(state / units.Units(c.references).state[[0, 4, 5, 9, 15]], precision=4)}'
                      .replace('[', '').replace(']', ''),
                      next(v for v in self.text.split('\n') if 'note units, mass density' in v))


class Command(unittest.TestCase):
    def run_on(self, c):
        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, 'c.json')
            with open(path, 'w') as fh:
                json.dump(c.canonical(), fh)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    units.main([path])
                except SystemExit as e:
                    return e.code, err.getvalue()
            return 0, out.getvalue()

    def test_prints_the_numbers(self):
        code, said = self.run_on(the_column())
        self.assertEqual(code, 0)
        for want in ('L/delta_p = 1.098', 'V_A/c = 0.002181   omega_p tau = 503.3', 'electrons: A = 0.0005446   Z = -1',
                     'ions: A = 1e+06   Z = 1', 'Lundquist number = 3.953'):
            self.assertIn(want, said)
        self.assertEqual(self.run_on(units.normalized(the_column())), (0, said))

    def test_writes_the_case_normalized(self):
        with tempfile.TemporaryDirectory() as work:
            source, out = (os.path.join(work, f) for f in ('si.json', 'normalized.json'))

            def write(c):
                with open(source, 'w') as fh:
                    json.dump(c.canonical(), fh)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                    try:
                        units.main([source, '--write-normalized', out])
                    except SystemExit:
                        return err.getvalue()
            c = the_column()
            self.assertIsNone(write(c))
            with open(out) as fh:
                got = schema.Configuration.model_validate(json.load(fh))
            self.assertEqual(got, units.written_normalized(c))
            self.assertEqual((got.units, got.initial.constants), ('normalized', {}))
            self.assertIn('File exists', write(c))              # and nothing is written over
            os.remove(out)
            self.assertIn('normalized units already', write(got))
            gap = deck.from_text(texts()['multifluid/rmf_frc/phase3/04-vacuum-gap/frc2d.pin'], 'gap').configuration
            self.assertIn('the initial condition of frc2d reads x and y', write(referring(gap, n0=1e20, B0=5e-3, L=0.03)))
            self.assertFalse(os.path.exists(out))

    def test_says_what_a_configuration_does_not(self):
        c = the_column()
        self.assertIn('no field acts on it', self.run_on(c.model_copy(update=dict(sources=[])))[1])
        code, said = self.run_on(c.model_copy(update=dict(references=None)))
        self.assertEqual(code, 2)
        self.assertIn('has no references', said)


class RightHandSides(unittest.TestCase):
    """`problem.build` with references against without, in the units of the first."""

    def held(self, r):
        self.assertEqual(r.nonzero, 18)
        self.assertLessEqual(r.off, 1e-12)
        self.assertLessEqual(r.wave, 1e-14)
        self.assertLessEqual(r.start, 1e-15)

    def test_the_column_and_every_shipped_two_fluid_deck(self):
        names = []
        for name, compared, _ in comparison.cases():
            names.append(name)
            with self.subTest(name):
                self.held(compared)
        self.assertEqual((len(names), len(set(names))), (27, 27))
        self.assertEqual(names[0], comparison.COLUMN)
        self.assertIn('antenna/vacuum.pin', names)

    def test_what_no_deck_and_not_the_column_has(self):
        """Distant coils, a supply of pairs, cleaning speeds other than 0 and 1, a phase."""
        with tempfile.TemporaryDirectory() as work:
            c = comparison.the_column(work)
            data = column.under_coils(c, 30.0).canonical()
            data['boundaries'][0].update(phase=0.4, times=[0.0, 4e-6, 15e-6], vacuum=[1e-3, 3e-3, 2e-3],
                                         axial=[0.016, 0.01, 0.02])
            data['equations'][2].update(chi=1.5, gamma=2.5)
            for s in data['sources']:
                if s['kind'] == 'charges':
                    s['chi'] = 1.5
            data['sources'].append(dict(
                kind='pairSupply', name='supply', density=3e20, time=1e-10, me=column.ME, mi=1e6 * column.MP,
                electron_temperature=1.6e-16, ion_temperature=3.2e-17, gas_gamma=1.01, InpRange=[5], OutRange=[0, 4, 5, 9]))
            self.held(comparison.compare(schema.Configuration.model_validate(data), work))


class WrittenNormalized(unittest.TestCase):
    """A configuration whose own numbers are in the units (N06)."""

    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.folder = work.name
        cls.c = comparison.the_column(cls.folder).model_copy(update=dict(end=2e-9, frames=2))
        # as it comes back from a file
        cls.n = schema.Configuration.model_validate_json(json.dumps(units.written_normalized(cls.c).canonical()))

    def test_builds_the_same_problem_bit_for_bit(self):
        a, b = (problem.build(c, self.folder, 'numpy') for c in (self.n, self.c))
        np.testing.assert_array_equal(a.u0, b.u0)
        self.assertEqual(a.loop, b.loop)
        self.assertEqual(a.units.state.tolist(), b.units.state.tolist())
        np.testing.assert_array_equal(a.mesh.x, b.mesh.x)
        u = comparison.random_state(self.c, problem.build(problem.in_si(self.c), self.folder, 'numpy').u0) / b.units.state
        for t in (0.0, 0.01, 2.0):
            want = np.asarray(b.disc.rhs(u, t, b.system))
            self.assertEqual((want != 0).any(axis=(0, 1)).sum(), 18)
            np.testing.assert_array_equal(np.asarray(a.disc.rhs(u, t, a.system)), want)

    def test_its_run_is_written_and_read_in_si(self):
        folders = []
        for name, c in (('normalized', self.n), ('si', self.c)):
            source = os.path.join(self.folder, name + '.json')
            with open(source, 'w') as fh:
                json.dump(c.canonical(), fh)
            folders.append(os.path.join(self.folder, name))
            runs.run(source, folders[-1], vtu=False)
        for i in range(3):
            a, b = (runs.frames_.read(os.path.join(f, f'frame_{i:04d}.npz')).frame for f in folders)
            np.testing.assert_array_equal(a.u, b.u)
            self.assertAlmostEqual(a.t * 1e9, i, 12)
        self.assertAlmostEqual(a.u[..., 15].max(), 0.016, 5)                    # tesla
        said, want = (column.rows(f)[0] for f in folders)
        for r, w in zip(said, want):
            self.assertEqual(r.keys(), w.keys())
            for key in w:
                np.testing.assert_allclose(r[key], w[key], rtol=1e-9, atol=1e-9, err_msg=key)

    def test_an_initial_condition_in_x_over_L(self):
        """It is read at the nodes over L and nothing is divided; the reader's words for it
        in SI give the same state in SI."""
        d = self.n.canonical()
        d['initial'] = dict(constants=dict(a=0.5, max_x=2.0), statements=['r2 = x*x + y^2', 'edge = exp(-r2/a^2)*max_x'],
                            expressions=[*self.n.initial.expressions[:15], '5 + edge - x', *self.n.initial.expressions[16:]])
        n = schema.Configuration.model_validate(d)
        p = problem.build(n, self.folder, 'numpy')
        x, y = np.asarray(p.disc.x), np.asarray(p.disc.y)
        np.testing.assert_allclose(p.u0[..., 15], 5 + 2 * np.exp(-(x * x + y * y) / 0.25) - x, rtol=1e-14)
        si = problem.build(problem.in_si(n), self.folder, 'numpy')
        self.assertIsNone(si.units)
        np.testing.assert_allclose(si.u0, p.u0 * p.units.state, rtol=1e-13)

    def test_in_si_is_the_way_back(self):
        back, c = units.in_si(self.n), units.in_si(self.c)
        self.assertEqual((back.units, back.references), (None, None))
        for part in ('equations', 'boundaries', 'sources'):
            for a, b in zip(getattr(back, part), getattr(c, part)):
                for (key, v), (_, w) in zip(a, b):
                    if isinstance(w, float):
                        self.assertAlmostEqual(v / w if w else v, 1.0 if w else 0.0, 14, key)
                    else:
                        self.assertEqual(v, w)


class BesideTheDecks(unittest.TestCase):
    """references.json, and what the converter makes of it (N05)."""
    GOOD = dict(n0=1e20, B0=50e-4, L=0.03, proton_mass=1.67e-27, elementary_charge=1.6e-19)

    @classmethod
    def setUpClass(cls):
        """{name: (deck, its configuration, its preamble's values)} of the shipped decks that run and have references."""
        cls.decks = {}
        for pin in decks.shipped():
            if os.path.exists(os.path.join(os.path.dirname(pin), deck.REFERENCES)) and os.path.exists(decks.beside(pin)):
                with open(pin) as fh:
                    text = fh.read()
                preamble = {}
                exec(text[:text.index('\n<warpx>')], preamble)           # as the solver's own tool does
                cls.decks[os.path.relpath(pin, parity.EXAMPLES)] = pin, deck.convert(pin).configuration, preamble

    def test_every_two_fluid_deck_the_core_runs_has_them(self):
        two = [os.path.relpath(p, parity.EXAMPLES) for p, (path, _) in decks.configurations().items()
               if tuple(e.kind for e in runs.read_configuration(path).equations) == units.TWO_FLUIDS]
        self.assertEqual(sorted(self.decks), sorted(two))
        self.assertEqual(len(two), 26)

    def test_they_are_what_the_preamble_says(self):
        for name, (_, c, said) in self.decks.items():
            with self.subTest(name):
                r = c.references
                # one field for the scan, whose decks each have their own
                self.assertEqual(r.B0, 50e-4 if '02-threshold-scan' in name else said['Bomega'])
                if name.endswith('antenna/vacuum.pin'):
                    self.assertTrue({'n_dens', 'RAD_PLASMA', 'MP', 'Q'}.isdisjoint(said))
                else:
                    self.assertEqual((r.n0, r.L, r.proton_mass, r.elementary_charge),
                                     (said['n_dens'], said['RAD_PLASMA'], said['MP'], said['Q']))

    def test_ions_of_one_mass_and_one_charge_and_a_density_of_one(self):
        checked, off = 0, {}
        for name, (pin, c, _) in self.decks.items():
            n = units.numbers(c)
            if name.endswith('antenna/vacuum.pin'):
                self.assertEqual((n['A'], n['Z'], n['lundquist']), ({}, {}, None))     # it states none
                continue
            with self.subTest(name):
                ion, electron = c.equations[1].name, next(
                    s.mass for s in c.sources if s.kind == 'lorentzForces' and s.InpRange[0] == 0)
                self.assertLessEqual(abs(n['A'][ion] - 1), 1e-12)
                self.assertLessEqual(abs(n['Z'][ion] - 1), 1e-12)
                u0 = problem.build(problem.in_si(c), os.path.dirname(pin), 'numpy').u0
                off[name] = abs(u0[..., 0].max() / electron / c.references.n0 - 1)
                checked += 1
        self.assertEqual(checked, 25)
        gap = off.pop('multifluid/rmf_frc/phase3/04-vacuum-gap/frc2d.pin')
        self.assertLessEqual(max(off.values()), 1e-12)
        # its tanh edge leaves the density on the axis 2.06e-9 below the one declared
        self.assertLessEqual(gap, 1e-8)
        self.assertAlmostEqual(gap * 1e9, 2.06, 2)

    def test_what_a_file_may_not_say(self):
        with open(os.path.join(parity.EXAMPLES, 'multifluid/rmf_frc/antenna/vacuum.pin')) as fh:
            text = fh.read()
        without = {k: v for k, v in self.GOOD.items() if k != 'B0'}
        with tempfile.TemporaryDirectory() as work:
            pin, path = os.path.join(work, 'a.pin'), os.path.join(work, 'references.json')
            with open(pin, 'w') as fh:
                fh.write(text)
            plain = deck.convert(pin).configuration
            self.assertIsNone(plain.references)
            for given, why in ((dict(self.GOOD, T0=1.0), "unknown key 'T0'"),
                               (dict(self.GOOD, proton_mas=1.0), "unknown key 'proton_mas'; did you mean 'proton_mass'"),
                               (without, "the key 'B0' is missing"), (dict(self.GOOD, L=0), "key 'L': .*greater than 0"),
                               (dict(self.GOOD, n0='1e20'), "key 'n0': .*expected a number"), ([1], 'expected one object')):
                with open(path, 'w') as fh:
                    json.dump(given, fh)
                with self.subTest(why), self.assertRaisesRegex(deck.DeckError, 'references.json: ' + why):
                    deck.convert(pin)
            with open(path, 'w') as fh:
                fh.write('{')
            with self.assertRaisesRegex(deck.DeckError, 'references.json: not JSON'):
                deck.convert(pin)
            with open(path, 'w') as fh:
                json.dump({k: self.GOOD[k] for k in ('n0', 'B0', 'L')}, fh)
            c = deck.convert(pin).configuration
            self.assertEqual(c.references, schema.References(n0=1e20, B0=50e-4, L=0.03))
            self.assertEqual(problem.in_si(c), plain)


class Building(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.folder = work.name
        cls.c = comparison.the_column(cls.folder)
        cls.si = problem.build(cls.c.model_copy(update=dict(references=None)), cls.folder, 'numpy')
        cls.p = problem.build(cls.c, cls.folder, 'numpy')

    def test_the_problem_says_its_units_and_keeps_the_configuration(self):
        u = self.p.units
        self.assertIsNone(self.si.units)
        self.assertIs(self.p.configuration, self.c)
        self.assertEqual(self.p.differences, self.si.differences)
        self.assertAlmostEqual(np.hypot(self.p.mesh.x, self.p.mesh.y).max(), 1.0, 12)
        for a, b, unit in ((self.p.loop.times, self.si.loop.times, u.tau), (self.p.disc.x, self.si.disc.x, u.L),
                           (self.p.mesh.area, self.si.mesh.area, u.L ** 2), (self.p.disc.size, self.si.disc.size, u.L)):
            np.testing.assert_allclose(np.asarray(a) * unit, b, rtol=1e-13, atol=1e-13 * np.abs(b).max())

    def test_an_initial_condition_that_jumps_at_a_node(self):
        """Evaluated where the configuration has it: x/L*L is another number at some nodes."""
        x = np.asarray(self.si.disc.x)
        L = self.p.units.L
        moved = x.flat[np.flatnonzero((x / L * L < x) & (x > 0))[0]]
        d = self.c.canonical()
        d['initial']['constants']['at'] = float(moved)
        d['initial']['expressions'][15] = 'Bz*(2*(x >= at) - 1)'
        c = schema.Configuration.model_validate(d)
        a = problem.build(c, self.folder, 'numpy')
        b = problem.build(c.model_copy(update=dict(references=None)), self.folder, 'numpy')
        self.assertTrue((b.u0[..., 15] > 0).any() and (b.u0[..., 15] < 0).any())
        np.testing.assert_array_equal(a.u0, b.u0 / a.units.state)

    def test_what_cannot_be_built_is_refused(self):
        vortex = deck.from_text(texts()['euler/isentropicVortex/isentropicVortex.pin'], 'v.pin').configuration
        with self.assertRaisesRegex(problem.Unsupported, "references with the equations 'eulerEqn'"):
            problem.check(referring(vortex, n0=1.0, B0=1.0, L=1.0))

    def test_a_reader_of_frames_builds_in_si(self):
        c = problem.in_si(self.c)
        self.assertIsNone(c.references)
        p = problem.build(c, self.folder, 'numpy')
        self.assertIsNone(p.units)
        np.testing.assert_array_equal(p.disc.x, self.si.disc.x)
        np.testing.assert_array_equal(self.p.mesh_in_si.x, self.si.mesh.x)

    def test_checked_and_estimated_as_in_si(self):
        said = []
        for name, c in (('with', self.c), ('without', problem.in_si(self.c))):
            path = os.path.join(self.folder, name + '.json')
            with open(path, 'w') as fh:
                json.dump(c.canonical(), fh)
            self.assertEqual(runs.validate(path)['configuration'], c.canonical())
            said.append(runs.estimate(path))
        self.assertEqual(said[0]['steps'], said[1]['steps'])
        self.assertAlmostEqual(said[0]['dt'] / said[1]['dt'], 1.0, 13)

    def test_a_failure_says_what_its_numbers_are_in(self):
        p = problem.build(self.c, self.folder)
        with self.assertRaisesRegex(driver.RunFailure, r'the density of fluid 1 is .*units of the references.* time is 3\.82'):
            next(p.run(p.u0 * -1))


class Derivatives(unittest.TestCase):
    """Parameters are given and taken in SI (N07)."""
    # the last two have no unit, and nothing may be done to them
    NAMES = ('friction.resistivity', 'edge.B_rmf', 'edge.rise_time', 'maxwell.c0', 'edge.phase', 'electrons.gas_gamma')

    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.folder = work.name
        cls.c = comparison.the_column(cls.folder).model_copy(update=dict(end=1.25e-8, frames=1))

    def test_values_are_those_of_the_configuration_in_si(self):
        p = problem.build(self.c, self.folder, 'numpy')
        values, make = parameters.of(p, self.NAMES)
        np.testing.assert_array_equal(values, [column.RESISTIVITY, 30 * column.GAUSS, 1e-7, 3e6, 0.0, 1.01])
        self.assertEqual(parameters.names(p), parameters.names(problem.build(problem.in_si(self.c), self.folder, 'numpy')))
        system, u0 = make(values)
        np.testing.assert_array_equal(u0, p.u0)
        for made, had in ((system.sources[-1], p.system.sources[-1]), (system.boundaries[1], p.system.boundaries[1]),
                          (system.equations[2], p.system.equations[2]), (system.equations[0], p.system.equations[0])):
            self.assertEqual(dataclasses.asdict(jax.tree.map(float, made)), dataclasses.asdict(jax.tree.map(float, had)))
        # a phase of 0 would be 0 after a division too
        system, _ = make(values.at[4].set(0.4).at[5].set(1.4))
        self.assertEqual((float(system.boundaries[1].phase), float(system.equations[0].gas_gamma)), (0.4, 1.4))
        written, _ = parameters.of(problem.build(units.written_normalized(self.c), self.folder, 'numpy'), self.NAMES)
        np.testing.assert_allclose(written, values, rtol=1e-15)

    def test_a_derivative_is_the_one_without_references(self):
        """Over 65 steps, along each of six parameters, each component of the state, in SI, to
        1e-9 of the largest value of its derivative."""
        ends = []
        for c in (problem.in_si(self.c), self.c):
            p = problem.build(c, self.folder)
            values, make = parameters.of(p, self.NAMES)
            record = grad.held(driver.run(p.disc, p.system, p.u0, p.loop))
            self.assertEqual(record.steps, (65,))
            *_, (_, du, _) = grad.Run(p.disc, make, record).forward(values)
            ends.append(np.asarray(du) * (p.units.state if p.units else 1.0))
        want, have = ends
        for k, name in enumerate(self.NAMES):
            size = np.abs(want[k]).max(axis=(0, 1))
            self.assertGreaterEqual((size > 0).sum(), 17, name)          # all but phi, which this column does not have
            off = np.abs(have[k] - want[k]).max(axis=(0, 1)) / np.where(size > 0, size, 1)
            self.assertLessEqual(off.max(), 1e-9, name)

    def test_the_model_of_the_fit(self):
        """The well and its slope along the resistivity, and what is said of the run by frame."""
        said = []
        for references in (False, True):
            with tempfile.TemporaryDirectory() as work, mock.patch.dict(
                    column_fit.CASES, {30.0: ('fig4', 2e-7, 2)}):
                p = column_fit.problem(30.0, work, order=1, h=5e-3, cfl=1.0, rise_time=1e-7, references=references)
                self.assertEqual(p.units is not None, references)
                m = column_fit.model(p)
                seen = m([column.RESISTIVITY])
                said.append((seen.predicted, seen.slope[:, 0], column_fit.by_frame(m.watched[-1][2])))
        (well, slope, frames), (well_, slope_, frames_) = said
        self.assertGreater(np.abs(well).max(), 1e-3)
        np.testing.assert_allclose(well_, well, atol=1e-9)                                  # gauss
        np.testing.assert_allclose(slope_, slope, atol=1e-9 * np.abs(slope).max())
        for key, v in frames.items():
            np.testing.assert_allclose(frames_[key], v, rtol=1e-5, atol=1e-12, err_msg=key)


if __name__ == '__main__':
    unittest.main()
