"""Configurations made into problems, and those the core refuses."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from apollo.config import deck, expressions, problem, schema
from apollo.core.physics import phmaxwell, twofluid
from apollo.tests.test_config import EXAMPLES, formation, texts
from apollo.tools import runs
from apollo.verify import decks, oracle

ROOT = os.path.join(EXAMPLES, 'unstructuredDG')
RUNS = 29


def configuration(name, *edits):
    text = texts()[name]
    for old, new in edits:
        if old not in text:
            raise RuntimeError(f'{old!r} is not in {name}')
        text = text.replace(old, new, 1)
    return deck.from_text(text, name).configuration


def value(text, x=2.0, **constants):
    return float(expressions.evaluate(
        schema.Initial(constants=constants, expressions=[text]), np.array([x]), np.zeros(1))[0, 0])


class Shipped(unittest.TestCase):
    def test_each_deck_builds_or_says_what_is_missing(self):
        built = []
        for name in texts():
            c = configuration(name)
            with self.subTest(name):
                try:
                    problem.check(c)
                except problem.Unsupported as e:
                    self.assertIn(e.key, ('Kind', 'Numerical_Flux'))
                    self.assertNotIn(e.value, e.supported)
                    self.assertRegex(str(e), rf"<{e.block}>: {e.key} '{e.value}' .*Supported: \w")
                else:
                    p = problem.build(c, os.path.dirname(os.path.join(ROOT, name)), 'numpy')
                    self.assertEqual(p.u0.shape, (len(p.mesh.area), (c.order + 1) *
                                                  (c.order + 2) // 2, p.system.neq))
                    self.assertGreater(p.disc.fastest_wave(p.u0, c.start, p.system), 0)
                    self.assertEqual((p.loop.times[0], p.loop.times[-1], len(p.loop.times)),
                                     (c.start, c.end, c.frames + 1))
                    built.append(name)
        self.assertEqual(len(built), RUNS)

    def test_the_configurations_beside_the_decks(self):
        """python3 -m apollo.verify.decks --write"""
        kept = {p for f, _, names in os.walk(ROOT) for n in names
                if (p := os.path.join(f, n)).endswith('.json')}
        self.assertEqual(kept, {path for path, _ in decks.configurations().values()})
        self.assertEqual(len(kept), RUNS)
        for pin, (path, text) in decks.configurations().items():
            with self.subTest(pin):
                self.assertEqual(runs.read_configuration(path).hash(),
                                 deck.convert(pin).configuration.hash())
                with open(path) as fh:
                    self.assertEqual(fh.read(), text)

    def test_a_built_problem_runs(self):
        c = configuration('maxwell/circularPulse/circularPulse.pin')
        c = c.model_copy(update=dict(mesh='grid.msh', end=0.05, frames=2))
        p = problem.build(c, os.path.join(ROOT, 'maxwell', 'circularPulse'))
        frames = list(p.run())
        self.assertEqual([f.t for f in frames], [0, 0.025, 0.05])
        self.assertTrue(all(f.integrator == 'ssprk104' and f.cfl == c.cfl for f in frames))
        self.assertTrue(np.isfinite(frames[-1].u).all())


class Refusals(unittest.TestCase):
    def refused(self, want, name, *edits, error=ValueError):
        with self.subTest(want), self.assertRaisesRegex(error, want):
            problem.check(configuration(name, *edits))

    def test_what_does_not_fit_together(self):
        f = 'multifluid/rmf_frc/phase3/03-formation/formation.pin'
        self.refused("'eulerWallBC' is for eulerEqn, not for eulerEqn . eulerEqn", f,
                     ('twoFluidConductingWallBC', 'eulerWallBC'))
        self.refused('<lorentzElc>: its InpRange', f, ('[0, 1, 2, 3, 10,', '[0, 2, 1, 3, 10,'))
        self.refused('<lorentzElc>: its InpRange', f, ('[0, 1, 2, 3, 10, 11, 12, 13, 14, 15]',
                                                       '[1, 2, 3, 4, 10, 11, 12, 13, 14, 15]'))
        self.refused('<lorentzElc>: its InpRange', f, ('[0, 1, 2, 3, 10, 11, 12, 13, 14, 15]', '[0]'))
        self.refused('<rmfAntenna>: its InpRange', f, ('[12]', '[11]'))
        self.refused('<lorentzElc>: its InpRange', f, ('OutRange = [1, 2, 3, 4]', 'OutRange = [1, 2, 4, 3]'))
        self.refused('components', f, ('[eulerElc, eulerIon, maxwell]', '[eulerElc, maxwell]'))
        self.refused("MagneticFlux", f, ('Sources =', 'AreaIntegrals = [flux]\nSources ='),
                     ('<maxwell>', '<flux>\nType = ApAreaIntegral\nKind = MagneticFlux\n'
                      'InpRange = [15]\nOutRange = [0]\n</flux>\n<maxwell>'),
                     error=problem.Unsupported)

    def test_the_mesh(self):
        c = configuration('advection/advection.pin')
        with self.assertRaisesRegex(FileNotFoundError, 'square.msh'):
            problem.build(c, ROOT)
        with self.assertRaisesRegex(ValueError, 'the mesh has tag 0, and the 4 boundary'):
            problem.system(c, (0, 1))
        with self.assertRaisesRegex(ValueError, 'edges without a tag'):
            problem.system(c, (-2, 1))
        with self.assertRaisesRegex(ValueError, 'no boundary condition'):
            problem.system(c.model_copy(update=dict(boundaries=[])), (1,))

    def test_which_edge_gets_which_condition(self):
        c = configuration('advection/advection.pin')
        c = c.model_copy(update=dict(boundaries=[
            b.model_copy(update=dict(name=f'b{k}', value=float(k)))
            for k, b in enumerate(c.boundaries, 1)]))
        self.assertEqual({t: b.value for t, b in problem.system(c, (1, 2, 4)).boundaries.items()},
                         {1: 1.0, 2: 2.0, 4: 4.0})
        as_solver = problem.system(c, (1, 2, 4), first_everywhere=True)
        self.assertEqual({b.value for b in as_solver.boundaries.values()}, {1.0})
        one = c.model_copy(update=dict(boundaries=c.boundaries[:1]))
        self.assertEqual(set(problem.system(one, (-2, 0, 7)).boundaries), {-2, 0, 7})

    def test_every_number_goes_where_it_is_named(self):
        """The decks have equal values for some keys; here all are different."""
        names = {'me': 'electron_mass', 'mi': 'ion_mass'}
        seen = set()
        for table, parts in ((schema.EQUATIONS, problem.EQUATIONS),
                             (schema.BOUNDARIES, problem.BOUNDARIES),
                             (schema.SOURCES, problem.SOURCES)):
            for kind, make in parts.items():
                fields = table[kind].model.model_fields
                keys = [k for k in fields if k not in ('kind', 'name', 'InpRange', 'OutRange',
                                                       'Numerical_Flux', 'entropyFix')]
                block = table[kind].model(
                    kind=kind, name='b', **{k: 1.5 + n for n, k in enumerate(keys)},
                    **{k: [0] for k in ('InpRange', 'OutRange') if k in fields})
                if table is schema.SOURCES:
                    made = make[2](block, *(0,) * len(make[1]))
                else:
                    made = make(block) if callable(make) else make[1](block)
                for k in keys:
                    if hasattr(made, names.get(k, k)):
                        self.assertEqual(getattr(made, names.get(k, k)), getattr(block, k), (kind, k))
                    else:
                        seen.add(k)
        # floors (a stated difference), uz in the plane, and boltz, which cancels
        self.assertEqual(seen, {'uz', 'boltz', 'minPressure', 'minDensity', 'elcMinPressure',
                                'ionMinPressure', 'elcMinDensity', 'ionMinDensity'})

    def test_the_antenna(self):
        """The rules of aprmfantennasrc.h: free space at 0, and what it refuses."""
        f = 'multifluid/rmf_frc/phase3/03-formation/formation.pin'
        c = configuration(f)
        antenna = c.sources[-1]

        def made(**k):
            return problem.system(c.model_copy(update=dict(sources=[
                antenna.model_copy(update=k)])), (1,)).sources[0]
        self.assertEqual(made().conductor_radius, antenna.conductor_radius)
        for free in (None, 0.0, -1.0):
            self.assertEqual(made(conductor_radius=free).conductor_radius, np.inf)
        for bad in (dict(radius=0.0), dict(width=0.0), dict(rise_time=0.0),
                    dict(width=2 * antenna.radius, conductor_radius=None),
                        dict(conductor_radius=antenna.radius)):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, '<rmfAntenna>'):
                made(**bad)

    def test_what_is_left_out_is_the_solvers_default(self):
        light = schema.EQUATIONS['phMaxwellEqn'].model(kind='phMaxwellEqn', name='m', c0=2.0)
        made = problem.EQUATIONS['phMaxwellEqn'](light)
        self.assertEqual((made.chi, made.gamma), (0, 0))
        still = schema.EQUATIONS['advectionEqn'].model(kind='advectionEqn', name='a', ux=0.0)
        made = problem.EQUATIONS['advectionEqn'](still)
        self.assertEqual((made.ux, made.uy), (0, 0))

    def test_a_limiter_is_refused(self):
        """Without one the run would go on unlimited."""
        c = configuration('euler/isentropicVortex/isentropicVortex.pin')
        limiter = schema.LIMITERS['eulerLimiterHW'].model(
            kind='eulerLimiterHW', name='l', gas_gamma=1.4, min_pressure=0.1, min_density=0.1,
            boundaryConditions=[c.boundaries[0].name])
        with self.assertRaisesRegex(problem.Unsupported, 'eulerLimiterHW'):
            problem.check(c.model_copy(update=dict(limiters=[limiter])))

    def test_time(self):
        folder = os.path.join(ROOT, 'maxwell', 'circularPulse')
        c = configuration('maxwell/circularPulse/circularPulse.pin').model_copy(
            update=dict(mesh='grid.msh', start=3.0, end=4.0, safety=0.5))
        on_t = c.initial.model_copy(update=dict(expressions=['x + t', *c.initial.expressions[1:]]))
        p = problem.build(c.model_copy(update=dict(initial=on_t)), folder, 'numpy')
        self.assertEqual(p.loop.safety, 0.5)
        np.testing.assert_array_equal(p.u0[..., 0], p.disc.x)       # t = 0, as the C++ has it
        with self.assertRaisesRegex(ValueError, 'coincide'):
            problem.build(c.model_copy(update=dict(end=float(np.nextafter(3, 4)), frames=9)),
                          folder, 'numpy')

    def test_the_differences_from_the_solver_are_said(self):
        c, _ = formation()
        said = ' '.join(problem._differences(c))
        for word in ('eulerElc.minPressure', 'eulerIon.minDensity', 'Resistivity.elcMinPressure',
                     'rks2'):
            self.assertIn(word, said)
        said = ' '.join(problem._differences(configuration('advection/advection.pin')))
        self.assertIn('max(|ux|, |uy|)', said)
        self.assertIn('first on every edge', said)
        c = configuration('advection/advection.pin')
        c = c.model_copy(update=dict(integrator='rks2', equations=[
            c.equations[0].model_copy(update=dict(uy=0.0))]))
        said = ' '.join(problem._differences(c))
        self.assertNotIn('max(|ux|', said)
        self.assertNotIn('rks2', said)
        c = configuration('euler/isentropicVortex/isentropicVortex.pin')
        self.assertNotIn('slip wall', ' '.join(problem._differences(c)))
        wall = schema.BOUNDARIES['eulerWallBC'].model(kind='eulerWallBC', name='w')
        self.assertIn('slip wall', ' '.join(problem._differences(
            c.model_copy(update=dict(boundaries=[wall])))))


class Expressions(unittest.TestCase):
    def test_muparsers_rules(self):
        for text, want in (('2^3^2', 64), ('-x^2', -4), ('2^-1', 0.5), ('2^-x^2', 2 ** -4),
                           ('8/2/2', 2), ('8/2*x', 8), ('1-2-3', -4), ('3*-x', -6), ('- _pi', -np.pi),
                           ('-x*3+1', -5), ('log(100)', 2), ('ln(_e)', 1), ('1+x>2', 1),
                           ('if(x>2, 5, 7)', 7), ('if(x>=2, 5, 7)', 5),
                           ('if(x, 5, 7)', 7), ('if(x-1, 5, 7)', 5), ('x<2', 0), ('x<=2', 1),
                           ('x==2', 1), ('x!=2', 0), ('sinh(asinh(x))', 2), ('t+x', 2),
                           ('cosh(acosh(x))', 2), ('min(3,x,4)', 2),
                           ('max(3, x)', 3), ('1.5e-1*x', 0.3), ('.5', 0.5), ('abs(-x)', 2),
                           ('if(x>1, x, 1/0)', 2), ('sqrt(k)', 3)):
            with self.subTest(text):
                self.assertAlmostEqual(value(text, k=9.0), want, delta=1e-15 * 64)

    def test_statements_run_in_order(self):
        i = schema.Initial(constants={'k': 2.0}, statements=['a = k*x', 'a = a + 1', 'b = a*a'],
                           expressions=['b', 'y'])
        np.testing.assert_array_equal(
            expressions.evaluate(i, np.array([1.0, 2.0]), np.array([5.0, 6.0])), [[9, 5], [25, 6]])

    def test_the_time_is_a_name(self):
        i = schema.Initial(constants={}, expressions=['x + t'])
        np.testing.assert_array_equal(expressions.evaluate(i, np.ones(2), np.ones(2), 3.0)[..., 0],
                                      [4, 4])

    def test_what_cannot_be_evaluated(self):
        for text, want in (('1/(x-2)', 'not finite'), ('bta*x', "nothing defines 'bta'"),
                           ('X', "nothing defines 'X'"), ('sinn(x)', "no function 'sinn'"),
                           ('sin(x, x)', '2 argument'), ('(x', r'expected \)'), ('x x', "unexpected 'x'"),
                           ('x*', 'expected a value'), ('x $ 2', 'cannot read'), ('+x', "unexpected"), ('--x', 'two minus'), ('-_pi', 'a space'),
                           ('__import__("os")', 'cannot read'), ('x**2', "unexpected")):
            with self.subTest(text), self.assertRaisesRegex(expressions.ExpressionError, want):
                value(text)
        with self.assertRaisesRegex(expressions.ExpressionError, "'x' has the name"):
            expressions.evaluate(schema.Initial(constants={'x': 1.0}, expressions=['x']),
                                 np.ones(1), np.ones(1))
        with self.assertRaisesRegex(expressions.ExpressionError, 'name = expression'):
            expressions.evaluate(schema.Initial(statements=['x == 2'], expressions=['x']),
                                 np.ones(1), np.ones(1))


@unittest.skipIf(oracle.unavailable(), oracle.unavailable())
class AgainstTheSolver(unittest.TestCase):
    """The rest of the 29 decks: python3 -m apollo.verify.decks."""

    def test_decks_with_different_physics(self):
        for name in ('advection/advection.pin', 'euler/isentropicVortex/isentropicVortex.pin',
                     'maxwell/circularPulse/circularPulse.pin',
                     'multifluid/rmf_frc/antenna/vacuum.pin',
                     'multifluid/rmf_frc/phase3/04-vacuum-gap/frc2d.pin'):
            with self.subTest(name), tempfile.TemporaryDirectory() as work:
                state, residual = decks.compare(os.path.join(ROOT, name), work)
                self.assertLess(state, 1e-14)
                self.assertLess(residual, 1e-14)

    def test_the_comparison_sees_the_antenna_and_a_random_state(self):
        """An antenna that is off, and a flux of Ez, which every deck starts without."""
        pulse = os.path.join(ROOT, 'maxwell/circularPulse/circularPulse.pin')
        vacuum = os.path.join(ROOT, 'multifluid/rmf_frc/antenna/vacuum.pin')
        flux = phmaxwell.PHMaxwell.flux

        def more(self, q, xp):
            q = q.copy()
            q[..., 2] *= 1.01
            return flux(self, q, xp)
        for pin, part, name, wrong in (
                (vacuum, twofluid.RMFAntenna, 'source', lambda s, q, x, y, t, xp: 0 * q),
                (pulse, phmaxwell.PHMaxwell, 'flux', more)):
            with self.subTest(name), tempfile.TemporaryDirectory() as work, \
                    mock.patch.object(part, name, wrong):
                self.assertGreater(decks.compare(pin, work)[1], 1e-6)


if __name__ == '__main__':
    unittest.main()
