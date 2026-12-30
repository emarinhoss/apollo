"""Input decks, their configurations, and what is refused on the way."""

import functools
import glob
import json
import os
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from pydantic import ValidationError

from apollo.config import deck, schema
from apollo.io import provenance
from apollo.verify import column

SPECIFICATION = os.path.join(deck.REPO, 'specs', '001-accelerated-differentiable-core')
EXAMPLES = os.path.join(deck.REPO, 'examples')
FORMATION = 'multifluid/rmf_frc/phase3/03-formation/formation.pin'


@functools.cache
def texts():
    """{path below unstructuredDG: preprocessed text} of every shipped deck."""
    pins = sorted(glob.glob(os.path.join(EXAMPLES, '**', '*.pin'), recursive=True))

    def one(pin):
        with tempfile.TemporaryDirectory() as work, open(deck.preprocess(pin, work)) as fh:
            return os.path.relpath(pin, os.path.join(EXAMPLES, 'unstructuredDG')), fh.read()
    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(one, pins))


def formation(*edits):
    text = texts()[FORMATION]
    for old, new in edits:
        if text.count(old) < 1:
            raise RuntimeError(f'{old!r} is not in the deck')
        text = text.replace(old, new, 1)
    return deck.from_text(text, 'my.pin')


def reread(configuration):
    return schema.Configuration.model_validate_json(json.dumps(configuration.canonical()))


def leaves(v):
    if isinstance(v, dict):
        v = v.values()
    elif not isinstance(v, list):
        return [v]
    return [x for w in v for x in leaves(w)]


class Shipped(unittest.TestCase):
    def test_all_fifty_convert_and_round_trip(self):
        self.assertEqual(len(texts()), 50)
        hashes = set()
        for name, text in texts().items():
            with self.subTest(name):
                c = deck.from_text(text, name).configuration
                again = reread(c)
                self.assertEqual(again, c)
                self.assertEqual(again.hash(), c.hash())
                self.assertEqual(c.hash(), provenance.configuration_hash(c.canonical()))
                hashes.add(c.hash())
        self.assertGreater(len(hashes), 40)

    def test_nothing_is_dropped_without_a_note(self):
        """Every number and every string of a deck, read here with a regular
        expression, is in its configuration under its own block and key, or the
        block or key is in a note."""
        known = {'Type', 'Kind', 'Simulation', 'Verbosity', 'Dimensions', 'NumFields',
                 'DataStructure', 'Equations', 'boundaryConditions', 'Sources', 'Limiter',
                 'AreaIntegrals', 'PerStep', 'SubSolvers'}
        seen = 0
        for name, text in texts().items():
            c, notes = deck.from_text(text, name)
            data = c.canonical()
            whole = leaves(data)
            blocks = {b['name']: b for part in ('equations', 'boundaries', 'sources', 'limiters',
                                                'integrals') for b in data.get(part, [])}
            stack, second = [], set()
            for n, line in enumerate(text.split('\n'), 1):
                line = line.strip()
                if line.startswith('</'):
                    stack.pop()
                elif line.startswith('<'):
                    stack.append(line[1:-1])
                    if any(f'second block {line}, line {n} ' in note for note in notes):
                        second.add(len(stack))
                    else:
                        second.discard(len(stack))
                elif line and line.split('=')[0].strip() not in known and not second:
                    key, value = (p.strip() for p in line.split('=', 1))
                    if any(note.startswith(f'<{stack[-1]}> sets {key},') or
                           note.startswith(tuple(f'<{b}> is in' for b in stack)) for note in notes):
                        continue
                    if stack[-1] == 'InitialCondition':
                        have = leaves(data['initial'])
                    elif stack[-1] in blocks:
                        have = leaves([blocks[stack[-1]].get(key)])
                    else:
                        have = whole
                    items = (re.findall(r'"([^"]*)"', value) or
                             [p.strip() for p in value.strip('[]').split(',')])
                    for item in items:
                        try:
                            item = float(item)
                        except ValueError:
                            pass
                        with self.subTest(deck=name, line=line):
                            self.assertTrue(item in have or str(item) in have)
                        seen += 1
        self.assertGreater(seen, 4000)

    def test_what_the_notes_say(self):
        """The keys the C++ solver does not read are these; a key wrongly added to
        them would vanish from the configurations with a note as its excuse."""
        notes = {n for name, text in texts().items() for n in deck.from_text(text, name).notes}
        self.assertEqual({n.split(' sets ')[1].split(',')[0] for n in notes if ' sets ' in n}, {
            'filterOrder', 'filterCutoff', 'relative_permittivity', 'relative_permeability',
            'rise_time', 'gamma', 'plasma_radius', 'numberOfHarmonics', 'coilRadius', 'atom_sym',
            'rad_bool', 'ird_bool', 'intNe_bool', 'fxdNe_bool', 'intTh_bool', 'intTe_bool',
            'print_spectra'})
        self.assertIn('<antA> does not set B_axial, without which the C++ solver stops', notes)
        self.assertTrue(any(n.startswith('<topWall> is in <') for n in notes))
        self.assertTrue(any(n.startswith('<twoFluidLimiter> is in <') for n in notes))

    def test_every_optional_key_off_its_default_survives_writing(self):
        """A key that is dropped comes back as its default, and every shipped deck
        has the defaults."""
        c = formation().configuration
        optional = {n for n, f in schema.Configuration.model_fields.items() if not f.is_required()}
        self.assertEqual(optional, {'version', 'integrator', 'safety', 'positivity', 'sources',
                                    'limiters', 'integrals', 'units', 'references'})
        wall = schema.BOUNDARIES['eulerWallBC'].model(kind='eulerWallBC', name='w')

        def block(table, kind):
            model, values = table[kind].model, {'kind': kind, 'name': 'b' + kind}
            for k, f in model.model_fields.items():
                if k in values:
                    continue
                for v in (1.5, 2, 'text', [3], ['w'], [c.equations[2]]):
                    try:
                        model.__pydantic_validator__.validate_assignment(
                            model.model_construct(**values), k, v)
                    except ValidationError as e:
                        if any(d['loc'][:1] == (k,) for d in e.errors()):
                            continue
                    values[k] = v
                    break
                self.assertIn(k, values, kind)
            return model(**values)
        filled = c.model_copy(update=dict(
            integrator='rks2', safety=0.5, positivity='none', units='normalized',
            references=schema.References(n0=2.0, B0=3.0, L=4.0, proton_mass=5.0, elementary_charge=6.0), boundaries=[wall, *(
                block(schema.BOUNDARIES, k) for k in schema.BOUNDARIES)],
            **{part: [block(table, k) for k in table] for part, table in (
                ('equations', schema.EQUATIONS), ('sources', schema.SOURCES),
                ('limiters', schema.LIMITERS), ('integrals', schema.INTEGRALS))}))
        data = filled.canonical()
        for part in ('equations', 'boundaries', 'sources', 'limiters', 'integrals'):
            for given, written in zip(getattr(filled, part), data[part]):
                self.assertEqual(set(written), set(type(given).model_fields))
        self.assertEqual(set(data['references']), set(schema.References.model_fields))
        again = reread(filled)
        self.assertEqual(again, filled)
        self.assertEqual(again.hash(), filled.hash())

    def test_values_of_the_formation_deck(self):
        c, notes = formation()
        self.assertEqual((c.name, c.mesh, c.order, c.start, c.frames),
                         ('frc2d', 'disc.msh', 1, 0.0, 240))
        self.assertEqual([e.name for e in c.equations], ['eulerElc', 'eulerIon', 'maxwell'])
        self.assertEqual([s.name for s in c.sources][-2:], ['Resistivity', 'rmfAntenna'])
        self.assertEqual(c.equations[2].c0, 3e6)
        self.assertEqual(c.sources[0].InpRange, [0, 1, 2, 3, 10, 11, 12, 13, 14, 15])
        self.assertEqual(c.sources[0].charge, -1.6e-19)
        self.assertEqual(c.initial.constants['num_dens'], 1e20)
        self.assertEqual(c.initial.statements[2], 'energy = p0/gm1')
        self.assertEqual(len(c.initial.expressions), 18)

    def test_the_first_of_two_blocks_counts(self):
        """As in the C++ solver. frc2d.pin names <eulerE> for both fluids of a
        limiter, which it does not use; here it does, and the limiter's own
        equation blocks have to come along."""
        text = texts()['multifluid/rmf_frc/frc2d.pin']
        c, notes = deck.from_text(text, 'frc2d.pin')
        self.assertEqual(sum('second block <eulerE>' in n for n in notes), 1)
        self.assertEqual(c.limiters, [])
        on = text.replace('      Kind = nodalDG2d\n',
                          '      Kind = nodalDG2d\n      Limiter = [twoFluidLimiter]\n')
        limiter, = deck.from_text(on, 'frc2d.pin').configuration.limiters
        self.assertEqual([e.kind for e in limiter.Equations],
                         ['eulerEqn', 'eulerEqn', 'phMaxwellEqn'])
        self.assertEqual(limiter.Equations[0], limiter.Equations[1])
        self.assertEqual(limiter.Equations[0].minDensity, c.equations[0].minDensity)
        self.assertNotEqual(c.equations[0].minDensity, c.equations[1].minDensity)


class Numbers(unittest.TestCase):
    def test_integers_and_reals_stand_for_each_other(self):
        base = formation().configuration
        for edit in (('c0 = 3000000.0', 'c0 = 3000000'), ('polynomialOrder = 1', 'polynomialOrder = 1.0'), ('Output_files = 240', 'Output_files = 240.0'),
                     ('gm1 = 0.6666666666700001', 'gm1 = 6666666666700001e-16')):
            with self.subTest(edit):
                c = formation(edit).configuration
                self.assertEqual(c, base)
                self.assertEqual(c.hash(), base.hash())
        self.assertEqual(formation(('phase = 0.0', 'phase = -0.0')).configuration.hash(), base.hash())

    def test_other_values_are_refused_with_key_and_file(self):
        for key, old, new in (('frames', 'Output_files = 240', 'Output_files = 6.5'),
                              ('c0', 'c0 = 3000000.0', 'c0 = fast'),
                              ('c0', 'c0 = 3000000.0', 'c0 = nan'),
                              ('c0', 'c0 = 3000000.0', 'c0 = 1e999'),
                              ('c0', 'c0 = 3000000.0', 'c0 = [1, 2]'),
                              ('polynomialOrder', 'polynomialOrder = 1', 'polynomialOrder = 0'),
                              ('polynomialOrder', 'polynomialOrder = 1', 'polynomialOrder = 1.5'),
                              ('polynomialOrder', 'polynomialOrder = 1', 'polynomialOrder = [1]'),
                              ('frames', 'Output_files = 240', 'Output_files = -3'),
                              ('dt', 'Dt = ', 'Dt = -'), ('cfl', 'cfl = ', 'cfl = -'),
                              ('NumFields', 'NumFields = 1', 'NumFields = 7'),
                              ('Sources', 'Sources = [', 'Sources = 5\nLimiter = ['),
                              ('Time', 'Time = [', 'Time = [0.0, ')):
            with self.subTest(new), self.assertRaisesRegex(
                    deck.DeckError, rf"my\.pin, block <\w+>.*'{key}'"):
                formation((old, new))
        for value in (True, '3e6', None, float('inf')):
            with self.subTest(value), self.assertRaises(ValidationError):
                schema.EQUATIONS['phMaxwellEqn'].model(kind='phMaxwellEqn', name='m', c0=value)


class Units(unittest.TestCase):
    """`references` and `units` (specs/002-normalized-multifluid, N01)."""
    GIVEN = dict(n0=1e20, B0=50e-4, L=0.03)

    def with_(self, **more):
        return schema.Configuration.model_validate(dict(formation().configuration.canonical(), **more))

    def test_neither_is_what_there_was(self):
        c = formation().configuration
        self.assertEqual((c.units, c.references), (None, None))
        self.assertTrue({'units', 'references'}.isdisjoint(c.canonical()))

    def test_references_with_numbers_in_si(self):
        plain = self.with_()
        for more in ({}, {'units': 'SI'}):
            with self.subTest(more):
                c = self.with_(references=self.GIVEN, **more)
                self.assertEqual(c.units, more.get('units'))
                self.assertEqual('units' in c.canonical(), bool(more))
                # the constants change a result, so an output that leaves them out would not say what made it
                self.assertEqual(c.canonical()['references'], dict(
                    self.GIVEN, proton_mass=1.67262192369e-27, elementary_charge=1.602176634e-19))
                self.assertEqual(reread(c), c)
                self.assertNotEqual(c.hash(), plain.hash())
        c = self.with_(references=dict(self.GIVEN, proton_mass=1.67e-27, elementary_charge=1.6e-19))
        self.assertEqual((c.references.proton_mass, c.references.elementary_charge), (1.67e-27, 1.6e-19))
        self.assertIsNone(self.with_(units='SI').references)

    def test_normalized_with_references(self):
        c = self.with_(units='normalized', references=self.GIVEN)
        self.assertEqual((c.units, c.references.B0), ('normalized', 50e-4))
        self.assertEqual(reread(c), c)

    def test_normalized_without_references_is_refused(self):
        with self.assertRaisesRegex(ValidationError, "'normalized', but there are no references.*written in SI"):
            self.with_(units='normalized')

    def test_what_cannot_be_a_reference_value(self):
        for key in schema.References.model_fields:
            for v in (0.0, -1.0, float('inf'), float('nan'), True, '1'):
                with self.subTest(key=key, v=v), self.assertRaises(ValidationError):
                    schema.References(**dict(self.GIVEN, **{key: v}))
        for wrong in ({'n0': 1e20, 'B0': 1.0}, dict(self.GIVEN, T0=1.0)):
            with self.subTest(wrong), self.assertRaises(ValidationError):
                schema.References(**wrong)
        with self.assertRaises(ValidationError):
            self.with_(units='cgs', references=self.GIVEN)

    def test_every_committed_configuration_hashes_as_before(self):
        """configuration_hashes.json was written before the schema had `references` and `units`."""
        with open(os.path.join(os.path.dirname(__file__), 'configuration_hashes.json')) as fh:
            before = json.load(fh)
        found = {}
        for top in (EXAMPLES, os.path.join(SPECIFICATION, 'evidence')):
            for path in glob.glob(os.path.join(top, '**', '*.json'), recursive=True):
                with open(path) as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and {'initial', 'equations'} <= set(data):
                    found[os.path.relpath(path, deck.REPO)] = schema.Configuration.model_validate(data).hash()
        self.assertEqual(len(before), 29)
        self.assertEqual(found, before)

    def test_the_fit_of_the_column_is_of_the_configuration_it_was(self):
        """T404's configurations are made by a function and kept nowhere but as the hash
        in what the fit and its prediction wrote."""
        for name, gauss, end, frames in (('fit', 30.0, 15e-6, 30), ('predict', 160.0, 4.2e-6, 42)):
            with open(os.path.join(SPECIFICATION, 'gates', 'G4', 'results', 'T404', 'fit-1us', name + '.json')) as fh:
                stored = json.load(fh)
            resistivity = column.RESISTIVITY if name == 'fit' else stored['resistivity']
            c = column.configuration(gauss, resistivity, end=end, frames=frames, order=2, cfl=2.0, rise_time=1e-6)
            with self.subTest(name):
                self.assertEqual(c.hash(), stored['provenance']['configuration_hash'])


class Refusals(unittest.TestCase):
    def test_each_names_the_file_the_place_and_the_fix(self):
        for want, *edits in (
                (r"<Resistivity>: unknown key 'resistivty'; did you mean 'resistivity'\?",
                 ('resistivity =', 'resistivty =')),
                (r"<maxwell>: unknown key 'c_0'", ('c0 =', 'c_0 =')),
                (r"<maxwell>: the key 'c0' is missing", ('c0 = 3000000.0', '')),
                (r"<Resistivity>: the key 'resistivity' is missing",
                 ('resistivity = 5e-06', '')),
                (r"<maxwell>: unknown Kind '\['phMaxwellEqn'\]'",
                 ('Kind = phMaxwellEqn', 'Kind = [phMaxwellEqn]')),
                (r"<frc2d>: Kind is 'soloSolver'", ('comboSolver', 'soloSolver')),
                (r"<hyperbolic>: Kind is 'fvm2d'", ('Kind = nodalDG2d', 'Kind = fvm2d')),
                (r"<InitialCondition>: Kind is 'other'", ('Kind = exprFunc', 'Kind = other')),
                (r'<SolverSequence>: expected one subsolver in all, found',
                 ('SubSolvers = [hyperbolic]', 'SubSolvers = [hyperbolic, hyperbolic]')),
                (r'line \d+ .*a list that cannot be read',
                 ('[eulerElc, eulerIon', '[eulerElc,, eulerIon')),
                (r'line \d+ .*stands outside', ('</warpx>', '</warpx>\nx = 1')),
                (r'line \d+ .*is never closed', ('</warpx>', '')),
                (r'line \d+ .*one outermost block, found 2',
                 ('</warpx>', '</warpx>\n<more>\n</more>')),
                (r"<maxwell>: unknown Kind 'phMaxwelEqn'; did you mean 'phMaxwellEqn'\?",
                 ('phMaxwellEqn', 'phMaxwelEqn')),
                (r"<hyperbolic>: names 'maxwel', but there is no block <maxwel>; did you mean "
                 r"'maxwell'\?", ('eulerIon, maxwell]', 'eulerIon, maxwel]')),
                (r"<wall>: Type is 'WxHyperbolicSrc', expected 'ApSubSolver'",
                 ('<wall>\n      Type = ApSubSolver', '<wall>\n      Type = WxHyperbolicSrc')),
                (r'<maxwell>: holds a block <extra>',
                 ('c0 = 3000000.0', 'c0 = 3000000.0\n<extra>\nq = 1\n</extra>')),
                (r"<frc2d>: key 'Dimensions': only 2", ('Dimensions = 2', 'Dimensions = 3')),
                (r"<hyperbolic>: key 'DataStructure'", ('[0, dg, 54]', '[0, dg, 45]')),
                (r'<frc2d>: the run ends at', ('Time = [0.0,', 'Time = [1.0,')),
                (r'line \d+ .*not a block and not key', ('c0 = 3000000.0', 'c0 3000000.0')),
                (r'line \d+ .*c0 is set twice', ('c0 = 3000000.0', 'c0 = 1.0\nc0 = 2.0')),
                (r'line \d+ .*does not close <maxwell>', ('</maxwell>', '</maxwel>')),
                (r'line \d+ .*a list', ('[eulerElc, eulerIon, maxwell]', '[eulerElc, eulerIon'))):
            with self.subTest(want), self.assertRaisesRegex(deck.DeckError, r'^my\.pin, ' + want
                                                            if want[0] == 'l' else 'my.pin, block '
                                                            + want):
                formation(*edits)

    def test_a_name_in_the_lists_of_the_sequence_is_answered_with_the_nearest(self):
        for old, new, right in (('PerStep = [stepHyper]', 'PerStep = [stepHypr]', 'stepHyper'),
                                ('SubSolvers = [hyperbolic]', 'SubSolvers = [hyprbolic]',
                                 'hyperbolic'),
                                ('Simulation = frc2d', 'Simulation = fr2d', 'frc2d')):
            with self.subTest(new), self.assertRaisesRegex(
                    deck.DeckError, rf"my\.pin, .*there is no such block; did you mean '{right}'\?"):
                formation((old, new))

    def test_a_mistyped_constant_of_an_initial_condition(self):
        self.assertIn('num_dens = ', texts()[FORMATION])
        with self.assertRaisesRegex(deck.DeckError, r"my\.pin, block <InitialCondition>: .*'num_dens'"
                                    r", which nothing defines; did you mean 'num_dns'\?"):
            formation(('num_dens = ', 'num_dns = '))
        # one that takes the name of a variable, or of what a statement assigns
        text = texts()['euler/explosionTest/explosion.pin']
        for right, wrong in (('xo', 'x'), ('r0', 'r')):
            with self.subTest(wrong), self.assertRaisesRegex(
                    deck.DeckError, f"'{right}', which nothing defines; did you mean '{wrong}'"):
                self.assertRegex(text, rf'(?m)^\s*{right} = ')
                deck.from_text(re.sub(rf'(?m)^(\s*){right} = ', rf'\1{wrong} = ', text), 'd')
        # a constant nobody reads is no mistake, and two that are not alike are a note
        self.assertEqual(formation(('num_dens = ', 'spare = 1.0\nnum_dens = ')).notes,
                         formation().notes)
        said, = (n for n in deck.from_text(
            texts()['multifluid/collisionalRadiative/collisonalRadiative.pin'], 'd').notes
            if 'nothing defines' in n)
        self.assertIn("reads 'pn', which nothing defines", said)
        self.assertIn('p2', said)

    def test_an_unused_block_and_an_unread_key_are_noted(self):
        c, notes = formation((', rmfAntenna]', ']'))
        self.assertEqual([s.name for s in c.sources][-1], 'Resistivity')
        self.assertIn('<rmfAntenna> is in <hyperbolic>, but nothing names it', notes)
        self.assertIn('<ionCharge> sets gamma, which the C++ solver does not read', notes)

    def test_blocks_are_looked_for_where_the_solver_looks(self):
        """Equations and sources in the scheme, walls and limiters beside it."""
        wall = '<wall>\nType = ApSubSolver\nKind = eulerWallBC\n</wall>\n'
        c, notes = formation(('<InitialCondition>', wall + '<InitialCondition>'))
        self.assertEqual(c.boundaries[0].kind, 'twoFluidConductingWallBC')
        self.assertIn('<wall> is in <hyperbolic>, but nothing names it', notes)
        with self.assertRaisesRegex(deck.DeckError, "names 'maxwell', but there is no block"):
            formation(('<maxwell>', '<light>'), ('</maxwell>', '</light>'),
                      ('<wall>', '<maxwell>\nType = WxHyperbolicEqn\nKind = phMaxwellEqn\n'
                       'c0 = 1.0\n</maxwell>\n<wall>'))

    def test_a_block_nobody_reads_is_noted_wherever_it_is(self):
        for outer, at in (('warpx', '</warpx>'), ('InitialCondition', '</InitialCondition>'),
                          ('SolverSequence', '</SolverSequence>'), ('frc2d', '</frc2d>'),
                          ('hyperbolic', '</hyperbolic>')):
            c, notes = formation((at, '<foo>\nBogus = 1\n</foo>\n' + at))
            self.assertIn(f'<foo> is in <{outer}>, but nothing names it', notes)

    def test_the_walls_of_a_limiter_have_to_exist(self):
        text = texts()['multifluid/rmf_frc/frc2d.pin'].replace(
            '      Kind = nodalDG2d\n', '      Kind = nodalDG2d\n      Limiter = [twoFluidLimiter]\n')
        i = text.index('<twoFluidLimiter>')
        j = text.index('boundaryConditions = [', i)
        with self.assertRaisesRegex(deck.DeckError, "<twoFluidLimiter>: names 'nosuch"):
            deck.from_text(text[:j] + 'boundaryConditions = [nosuch' + text[j + 22:], 'd')

    def test_lines_the_preprocessor_would_drop(self):
        with open(os.path.join(EXAMPLES, 'unstructuredDG', FORMATION)) as fh:
            text = fh.read()
        with tempfile.TemporaryDirectory() as work:
            def convert(name, *edit):
                self.assertIn(edit[0], text)
                pin = os.path.join(work, name)
                with open(pin, 'w') as fh:
                    fh.write(text.replace(*edit, 1))
                return deck.convert(pin)
            for new in ('chi : DIVE_SPEED', 'chi DIVE_SPEED'):
                with self.assertRaisesRegex(deck.DeckError, r"a\.pin, line \d+: .*'chi"):
                    convert('a.pin', 'chi = DIVE_SPEED', new)
            same = convert('run_c0.5.pin', 'chi = DIVE_SPEED', 'chi = \\\n DIVE_SPEED  # so')
            self.assertEqual(same.configuration, formation().configuration)
            for name in ('latin.pin', 'latin.inp'):
                with open(os.path.join(work, name), 'wb') as fh:
                    fh.write('<warpx>\n \u00e9 = 1\n</warpx>'.encode('latin1'))
                with self.assertRaisesRegex(deck.DeckError, 'not UTF-8'):
                    deck.convert(os.path.join(work, name))

    def test_a_configuration_with_an_unknown_key_is_refused(self):
        data = formation().configuration.canonical()
        for change in (lambda d: d.update(colour='red'), lambda d: d['equations'][0].update(c=1.0),
                       lambda d: d.update(version=2), lambda d: d.update(safety=1.5),
                       lambda d: d.update(mesh='run.json'), lambda d: d.update(mesh='a/b.msh'),
                       lambda d: d['equations'][1].update(name='eulerElc')):
            d = json.loads(json.dumps(data))
            change(d)
            with self.subTest(set(map(str, leaves(d))) - set(map(str, leaves(data)))), \
                    self.assertRaises(ValidationError):
                schema.Configuration.model_validate(d)

    def test_a_deck_that_does_not_preprocess(self):
        with tempfile.TemporaryDirectory() as work:
            pin = os.path.join(work, 'bad.pin')
            with open(pin, 'w') as fh:
                fh.write('X = 1/0\n<warpx>\n</warpx>\n')
            with self.assertRaisesRegex(deck.DeckError, r'bad\.pin.*(?s:.*)ZeroDivisionError'):
                deck.convert(pin)

    def test_a_key_lost_in_writing_is_noticed(self):
        """The round trip that test_all_fifty relies on can fail."""
        whole = schema.Configuration.canonical

        def forgetful(self):
            d = whole(self)
            d['equations'][2].pop('chi')
            return d
        c = formation().configuration
        with mock.patch.object(schema.Configuration, 'canonical', forgetful):
            self.assertNotEqual(reread(c), c)


if __name__ == '__main__':
    unittest.main()
