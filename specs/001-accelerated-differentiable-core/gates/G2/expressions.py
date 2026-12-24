#!/usr/bin/env python3
"""Gate G2 review: apollo.config.expressions against the parser it re-implements.

    python3 specs/001-accelerated-differentiable-core/gates/G2/expressions.py OUT.json [--cases N] [--seed S]

(about three minutes for the 20000 cases it makes when not told otherwise)

The initial condition of a deck is a list of expressions that the frozen solver
gives to muParser (src/lib/mup) through WxExprParser. The new core evaluates
them itself, without the C++, by rules its tests state in a table. This program
compiles a driver around the solver's own parser (muparser_driver.cc, built
outside src/), generates expressions at random, without the brackets that would
hide the order of evaluation, and compares the two at five points.

A case is one of:
  same        both give numbers, equal to 1e-12 of their size
  DIFFERENT   both give numbers and they are not equal: the core would start a
              run from another state than the solver, without a word
  hidden NaN  DIFFERENT, and in the core a NaN went into min, max, sign, a
              comparison or the condition of an if, which make a number of it
  formulas    DIFFERENT, no NaN was hidden, and the same once the core is given
              the solver's formulas for asinh, acosh and atanh
              (src/lib/mup/muParser.cpp:54-56). The core has the accurate
              functions and is to keep them and say so (docs/known-issues.md
              section 29), so this kind is counted and is not a failure
  not finite  the solver gives inf or nan somewhere, the core refuses
  stricter    the solver gives numbers, the core refuses
  LENIENT     the solver refuses, the core gives numbers
  both refuse

The exit status is 0 when no case, at random or by hand, is DIFFERENT, LENIENT
or a hidden NaN, every row of the table and every function is what the solver
gives, no runnable deck hides a NaN, and the cases of ALIKE are still read
alike. That is the
acceptance of the refusals in action 2 of gates/G2.md; at dcf72f4 it is 1.

Before the random cases it does three smaller things:

  the table   the expressions of test_muparsers_rules in
              apollo/tests/test_problem.py (as of dcf72f4), which states the
              rules the core follows, with the values that test wants: the
              solver's parser has to give each of them at x = 2
  each function   every function the core has, at one argument, with the value
              the solver's parser gives, to 17 digits: what a row of the test's
              table for that function should want. min and max with three
              arguments, the least and the greatest in each place
  by hand     cases the random ones cannot reach: arguments near 0 of the
              inverse hyperbolic functions, statements that give a new value to
              a constant, a NaN that min or max drops
  alike       a NaN or an infinity in a comparison, as the condition of an if,
              or in the branch of an if that is not taken: the two codes read
              these alike, and the core is to go on reading them
  the decks   what the 50 shipped decks use of all this, and whether any of the
              29 the core runs gives a NaN to something that hides it
"""

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from apollo.config import expressions, schema      # noqa: E402

POINTS = np.array([[0.0, 0.5, 1.25, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 2.0, 0.75, 0.0],
                   [0.0, 1.5, 3.0, 0.0], [0.0, 3.0, 2.0, 0.0]])      # t, x, y, z
CONSTANTS = {'a': 1.5, 'b': 0.25, 'c': 3.0, 'k': 2.0}
NUMBERS = ['2', '3', '0.5', '1.5', '4', '1', '0', '.25', '1e1', '2.', '1.5e-1', '7']
NAMES = ['x', 'y', 'a', 'b', 'c', 'k', '_pi', '_e', 't']
OPERATORS = ['+', '-', '*', '/', '^', '^', '<', '>', '<=', '>=', '==', '!=']
FUNCTIONS = sorted(expressions._UNARY)
AT = 2                      # the point with x = 2, where the test's table is evaluated
RULES = (('2^3^2', 64), ('-x^2', -4), ('2^-1', 0.5), ('2^-x^2', 2 ** -4), ('8/2/2', 2),
         ('8/2*x', 8), ('1-2-3', -4), ('3*-x', -6), ('- _pi', -np.pi), ('-x*3+1', -5),
         ('log(100)', 2), ('ln(_e)', 1), ('1+x>2', 1), ('if(x>2, 5, 7)', 7),
         ('if(x>=2, 5, 7)', 5), ('if(x, 5, 7)', 7), ('if(x-1, 5, 7)', 5), ('x<2', 0),
         ('x<=2', 1), ('x==2', 1), ('x!=2', 0), ('sinh(asinh(x))', 2), ('t+x', 2),
         ('cosh(acosh(x))', 2), ('min(3,x,4)', 2), ('max(3, x)', 3), ('1.5e-1*x', 0.3),
         ('.5', 0.5), ('abs(-x)', 2), ('if(x>1, x, 1/0)', 2),
         ('sqrt(k)', CONSTANTS['k'] ** 0.5))        # the test has k = 9 and wants 3
# Every function at an argument where no two of them agree: b = 0.25, and c = 3
# for acosh, which wants 1 or more.
EACH = (*(f"{f}({'c' if f == 'acosh' else 'b'})" for f in FUNCTIONS),
        'sign(-b)', 'sign(0)', 'abs(-b)', 'min(b, c, a)', 'min(c, b, a)', 'min(c, a, b)',
        'max(c, a, b)', 'max(a, c, b)', 'max(b, a, c)', 'if(1, a, c)', 'if(b, a, c)')
BY_HAND = (
    ('', 'asinh(b*1e-9)', 'the solver has log(v + sqrt(v*v + 1)) for asinh'),
    ('', 'asinh(x*1e-4)', ''),
    ('', 'atanh(b*1e-9)', 'and 0.5*log((1 + v)/(1 - v)) for atanh'),
    ('', 'acosh(1 + b*1e-9)', 'and log(v + sqrt(v*v - 1)) for acosh'),
    ('', 'asinh(x) + acosh(c*x) + atanh(b*x)', 'the same three where they are of size 1'),
    ('a = a + 1', 'a', 'a statement that gives a constant a new value'),
    ('_pi = 3', '_pi', 'and one that gives it to _pi'),
    ('x = 2*x', 'x', 'and to a coordinate'),
    ('q = k*x;q = q + 1', 'q*q', 'a name of a statement given a new value'),
    ('q = q + 1', 'q', 'a name read before anything gave it a value'),
    ('r = q;q = x', 'r', ''),
    ('en = pn/c', 'en', 'a name nothing gives a value: collisonalRadiative.pin has pn for its p2'),
    ('', 'max(0, sqrt(1 - x^2))', 'a NaN that max drops, in this order of its arguments'),
    ('', 'max(sqrt(1 - x^2), 0)', 'and does not drop in this one'),
    ('', 'max(1, sqrt(-1))', 'the same of numbers alone, where the solver has it the other way round'),
    ('', 'max(sqrt(-1), 1)', ''),
    ('', 'if(max(sqrt(1 - x^2), 0.5) > 0.25, 1, 2)', 'such a NaN, compared'),
    ('', 'if(min(0.5, sqrt(1 - x^2)) < 0.75, 1, 2)', ''),
    ('', 'sign(sqrt(1 - x^2)) + 1', 'the solver\'s sign of a NaN is 0'),
    ('', 'a-_pi', 'a minus and a name that begins with _'),
    ('', 'x + z', 'the third coordinate'),
    ('', 'rint(x) + sum(x, y) + avg(x, y)', 'functions the core does not have'),
    ('', 'x and y', 'and operators it does not have'))


# What both codes read alike although a NaN or an infinity is in it. Refusing a
# NaN where it goes into min, max or sign is enough to end the hidden ones;
# these are to stay as they are, and a deck may rely on the third group.
ALIKE = (
    # a NaN compared, of a coordinate and of numbers alone
    'sqrt(1 - x^2) > 0.5', 'sqrt(1 - x^2) < 0.5', 'sqrt(1 - x^2) >= 0.5', 'sqrt(1 - x^2) <= 0.5',
    'sqrt(1 - x^2) == sqrt(1 - x^2)', 'sqrt(1 - x^2) != 0.5', '0.5 > sqrt(1 - x^2)',
    '0.5 != sqrt(1 - x^2)', 'sqrt(-1) > 1', 'sqrt(-1) < 1', 'sqrt(-1) == sqrt(-1)',
    'sqrt(-1) != 1', '1 != sqrt(-1)', '1 > sqrt(-1)',
    # a NaN as the condition of an if
    'if(sqrt(1 - x^2), 1, 2)', 'if(sqrt(-1), 1, 2)', 'if(sqrt(1 - x^2) > 0.5, 1, 2)',
    # a NaN in the branch of an if that is not taken
    'if(x <= 1, sqrt(1 - x^2), 0)', 'if(x > 1, 0, sqrt(1 - x^2))',
    # an infinity compared
    '1/0 > 3', '-1/0 > 3', '1/(x - 2) > 3', 'x/0 >= y/0')
FAILING = ('DIFFERENT', 'LENIENT', 'hidden NaN')
SOLVERS = {'asinh': lambda v: np.log(v + np.sqrt(v * v + 1)),
           'acosh': lambda v: np.log(v + np.sqrt(v * v - 1)),
           'atanh': lambda v: 0.5 * np.log((1 + v) / (1 - v))}


class HiddenNaN(Exception):
    pass


class _Watching:
    """numpy for apollo.config.expressions, except that a NaN which is about to
    be made into a number stops the evaluation."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def _seen(*values):
        if any(np.isnan(np.asarray(v, dtype=np.float64)).any() for v in values):
            raise HiddenNaN

    def minimum(self, a, b):
        self._seen(a, b)
        return np.minimum(a, b)

    def maximum(self, a, b):
        self._seen(a, b)
        return np.maximum(a, b)

    def asarray(self, v, *args, **kwargs):      # the condition of an if
        self._seen(v)
        return np.asarray(v, *args, **kwargs)


def _watched(f):
    def g(*values):
        _Watching._seen(*values)
        return f(*values)
    return g


def hides_a_nan(evaluate):
    """Whether the core, in evaluate(), gives a NaN to something that hides it."""
    kept = expressions.np, expressions._UNARY['sign'], dict(expressions._BINARY[0])
    expressions.np = _Watching()
    expressions._UNARY['sign'] = _watched(np.sign)
    for k, f in kept[2].items():
        expressions._BINARY[0][k] = _watched(f)
    try:
        evaluate()
        return False
    except HiddenNaN:
        return True
    finally:
        expressions.np, expressions._UNARY['sign'] = kept[0], kept[1]
        expressions._BINARY[0].update(kept[2])


def with_the_solvers_formulas(evaluate):
    """evaluate(), with asinh, acosh and atanh in the core as muParser has them."""
    kept = {k: expressions._UNARY[k] for k in SOLVERS}
    expressions._UNARY.update(SOLVERS)
    try:
        return evaluate()
    finally:
        expressions._UNARY.update(kept)


def named(theirs, statements, text):
    """The kind of a case, with DIFFERENT told apart by its cause where there is one."""
    ours = core(statements, text)
    k = kind(theirs, ours)
    if k == 'DIFFERENT':
        if hides_a_nan(lambda: core(statements, text)):
            k = 'hidden NaN'
        elif kind(theirs, with_the_solvers_formulas(lambda: core(statements, text))) == 'same':
            k = 'formulas'
    return k, ours


def build_driver(folder):
    lib = os.path.join(REPO, 'src', 'lib')
    mup = [os.path.join(lib, 'mup', f) for f in sorted(os.listdir(os.path.join(lib, 'mup')))
           if f.endswith('.cpp')]
    out = os.path.join(folder, 'muparser_driver')
    subprocess.run(['g++', '-O1', '-w', f'-I{lib}', '-o', out,
                    os.path.join(HERE, 'muparser_driver.cc'), os.path.join(lib, 'wxexprparser.cc'),
                    os.path.join(lib, 'wxexcept.cc'), *mup], check=True)
    return out


def atom(rng, depth, names):
    r = rng.random()
    if depth <= 0 or r < 0.40:
        return rng.choice(NUMBERS + names + names)
    if r < 0.52:
        return '(' + expression(rng, depth - 1, names) + ')'
    if r < 0.66:
        return '-' + rng.choice(['', ' ']) + atom(rng, depth - 1, names)
    if r < 0.86:
        return rng.choice(FUNCTIONS) + '(' + expression(rng, depth - 1, names) + ')'
    if r < 0.93:
        return rng.choice(['min', 'max']) + '(' + ', '.join(
            expression(rng, depth - 1, names) for _ in range(rng.randint(2, 3))) + ')'
    return 'if(' + ', '.join(expression(rng, depth - 1, names) for _ in range(3)) + ')'


def expression(rng, depth, names=NAMES):
    parts = [atom(rng, depth, names)]
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3])):
        gap = rng.choice(['', ' '])
        parts += [gap + rng.choice(OPERATORS) + gap, atom(rng, depth, names)]
    return ''.join(parts)


def cases(rng, n):
    """[(statements, expression)]; one case in eight has statements before it."""
    made = []
    while len(made) < n:
        if rng.random() < 0.125:
            first, second = expression(rng, 1), expression(rng, 1, NAMES + ['q'])
            made.append((f'q = {first};r = {second}', expression(rng, 2, NAMES + ['q', 'r'])))
        else:
            made.append(('', expression(rng, rng.choice([1, 2, 2, 3]))))
    return made


def solver(driver, batch):
    text = ''.join(f'{s}\t{e}\n' for s, e in batch)
    lines = subprocess.run([driver], input=text, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    if len(lines) != len(batch):
        raise SystemExit(f'the driver answered {len(lines)} of {len(batch)} cases')
    return [ln[4:] if ln.startswith('ERR ') else np.array([float(v) for v in ln.split()])
            for ln in lines]


def core(statements, text, points=POINTS):
    initial = schema.Initial(constants=CONSTANTS, statements=[s for s in statements.split(';') if s],
                             expressions=[text])
    try:
        return expressions.evaluate(initial, points[:, 1], points[:, 2], 0.0)[:, 0]
    except expressions.ExpressionError as e:
        return str(e).split(' in the expression')[0].split(': "')[0]


def the_table(driver):
    """{expression: 'same', or what is wrong} for the table of the core's test."""
    cases = [('', text) for text, _ in RULES]
    found = {}
    for (text, want), theirs in zip(RULES, solver(driver, cases)):
        ours = core('', text, POINTS[AT:AT + 1])
        wrong = []
        if isinstance(theirs, str) or abs(theirs[AT] - want) > 64e-15:
            wrong.append(f'the solver has {theirs if isinstance(theirs, str) else theirs[AT]!r}')
        if isinstance(ours, str) or abs(ours[0] - want) > 64e-15:
            wrong.append(f'the core has {ours if isinstance(ours, str) else ours[0]!r}')
        found[text] = '; '.join(wrong) or 'same'
    return found


def by_hand(driver):
    cases = [(statements, text) for statements, text, _ in BY_HAND]
    found = []
    for (statements, text, note), theirs in zip(BY_HAND, solver(driver, cases)):
        k, ours = named(theirs, statements, text)
        worst = None
        if k in ('same', 'DIFFERENT', 'formulas'):
            size = np.maximum(np.abs(theirs), np.abs(ours))
            with np.errstate(all='ignore'):
                worst = float(np.nanmax(np.where(size > 0, np.abs(theirs - ours) / size, 0.0)))
        found.append({'statements': statements, 'expression': text, 'note': note, 'kind': k,
                      'relative_difference': worst,
                      'solver': theirs if isinstance(theirs, str) else [repr(float(v)) for v in theirs],
                      'core': ours if isinstance(ours, str) else [repr(float(v)) for v in ours]})
    return found


def each_function(driver):
    """[{expression, solver, core, kind}] for EACH, the values as repr gives them."""
    found = []
    for text, theirs in zip(EACH, solver(driver, [('', text) for text in EACH])):
        k, ours = named(theirs, '', text)
        found.append({'expression': text, 'kind': k,
                      'solver': theirs if isinstance(theirs, str) else repr(float(theirs[0])),
                      'core': ours if isinstance(ours, str) else repr(float(ours[0]))})
    return found


def alike(driver):
    """{expression: kind} for ALIKE; each should be 'same'."""
    answers = solver(driver, [('', text) for text in ALIKE])
    return {text: named(theirs, '', text)[0] for text, theirs in zip(ALIKE, answers)}


def the_decks():
    """What the shipped decks use: {what: [decks]}, the number of decks, and
    those of the runnable ones that give a NaN to something that hides it."""
    from apollo.config import deck, problem
    from apollo.verify import decks
    uses, hidden, runnable = collections.defaultdict(list), [], 0
    pins = decks.shipped()
    for pin in pins:
        name = os.path.relpath(pin, os.path.join(REPO, 'examples', 'unstructuredDG'))
        c = deck.convert(pin).configuration
        i = c.initial
        found = set()
        for text in [*i.expressions, *(s.partition('=')[2] for s in i.statements)]:
            tokens = expressions._Evaluation(text.replace('-_', '- _'), {}).tokens
            found.update(f'{t}()' for t, after in zip(tokens, tokens[1:]) if after == '('
                         and t[0].isalpha())
            found.update(t for t in tokens if t in ('<', '>', '<=', '>=', '==', '!=', '^', 't'))
            if any(tokens[k] == '^' and '^' in (tokens[k + 2:k + 3] if tokens[k + 1] != '-'
                                               else tokens[k + 3:k + 4])
                   for k in range(len(tokens) - 2)):
                found.add('a ^ b ^ c without brackets')
            if '-_' in text:
                found.add('a minus directly before a name that begins with _')
        defined = {'x', 'y', 't', '_pi', '_e', *i.constants}
        given = set(defined)
        for s in i.statements:
            left, _, right = s.partition('=')
            if left.strip() in defined:
                found.add('a statement that gives a new value to a constant or a coordinate')
            tokens = expressions._Evaluation(right.replace('-_', '- _'), {}).tokens
            names = {t for t, after in zip(tokens, tokens[1:] + [''])
                     if (t[0].isalpha() or t[0] == '_') and after != '('}
            if names - given:
                found.add('a statement that reads a name before anything gave it a value')
            given.add(left.strip())
        for what in found:
            uses[what].append(name)
        try:
            problem.check(c)
        except problem.Unsupported:
            continue
        runnable += 1
        if hides_a_nan(lambda: problem.build(c, os.path.dirname(pin), 'numpy')):
            hidden.append(name)
    return uses, len(pins), runnable, hidden


def kind(theirs, ours):
    if isinstance(theirs, str):
        return 'both refuse' if isinstance(ours, str) else 'LENIENT'
    if isinstance(ours, str):
        if not np.isfinite(theirs).all():
            return 'not finite'
        return 'stricter'
    if not np.isfinite(theirs).all():
        return 'DIFFERENT'          # the core gave numbers where the solver has inf or nan
    size = np.maximum(np.abs(theirs), np.abs(ours))
    return 'same' if (np.abs(theirs - ours) <= 1e-12 * size).all() else 'DIFFERENT'


def reason(text):
    """A message without what is particular to one case."""
    text = re.sub(r'"[^"]*"|\'[^\']*\'', '...', text)
    return re.sub(r'position -?\d+', 'position N', text)[:70]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--cases', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    made = cases(rng, a.cases)
    counts, examples, why = collections.Counter(), collections.defaultdict(list), {}
    with tempfile.TemporaryDirectory() as work:
        driver = build_driver(work)
        rules, hand, both = the_table(driver), by_hand(driver), alike(driver)
        each = each_function(driver)
        for at in range(0, len(made), 500):         # the solver's parser has 5000 variables a process
            batch = made[at:at + 500]
            for (statements, text), theirs in zip(batch, solver(driver, batch)):
                k, ours = named(theirs, statements, text)
                counts[k] += 1
                if k in ('stricter', 'LENIENT', 'DIFFERENT', 'hidden NaN', 'formulas'):
                    said = reason(ours if k == 'stricter' else theirs if k == 'LENIENT' else '')
                    why.setdefault(k, collections.Counter())[said] += 1
                    if len(examples[k, said]) < 6:
                        examples[k, said].append({
                            'statements': statements, 'expression': text,
                            'solver': theirs if isinstance(theirs, str) else theirs.tolist(),
                            'core': ours if isinstance(ours, str) else ours.tolist()})
    uses, decks, runnable, hidden = the_decks()
    result = {'the_table': rules, 'each_function': each, 'by_hand': hand, 'alike': both,
              'the_decks': {'decks': decks, 'use': {k: sorted(v) for k, v in sorted(uses.items())},
                            'runnable': runnable, 'runnable_that_hide_a_nan': hidden},
              'cases': len(made), 'seed': a.seed, 'counts': dict(counts),
              'reasons': {k: dict(v.most_common()) for k, v in why.items()},
              'examples': [{'kind': k, 'reason': r, 'cases': v} for (k, r), v in examples.items()]}
    with open(a.out, 'w') as fh:
        json.dump(result, fh, indent=1)
    wrong = sorted(f'{text}: {k}' for text, k in rules.items() if k != 'same')
    print(f"the test's table: {len(rules) - len(wrong)} of {len(rules)} rows are what the solver's "
          f"parser gives at x = 2{'; not ' + ' | '.join(wrong) if wrong else ''}")
    print(f"each function, at a = {CONSTANTS['a']}, b = {CONSTANTS['b']}, c = {CONSTANTS['c']}: "
          "what the solver's parser gives, and the core")
    for e in each:
        print(f"  {e['kind']:12s} {e['expression']:14s} {e['solver']:24s} {e['core']}")
    print('by hand:')
    for h in hand:
        size = '' if h['relative_difference'] is None else f" (largest relative difference {h['relative_difference']:.1e})"
        print(f"  {h['kind']:12s} {h['statements'] + ' | ' if h['statements'] else ''}"
              f"{h['expression']}{size}")
    unlike = sorted(f'{text}: {k}' for text, k in both.items() if k != 'same')
    print(f"a NaN or an infinity in a comparison or in an if: {len(both) - len(unlike)} of "
          f"{len(both)} are read alike{'; not ' + ' | '.join(unlike) if unlike else ''}")
    print(f'the {decks} decks use:')
    for what, names in sorted(uses.items()):
        print(f'  {len(names):3d}  {what}')
    print(f'  of the {runnable} the core runs, {len(hidden)} give a NaN to something that hides it'
          f"{': ' + ', '.join(hidden) if hidden else ''}")
    print(f'{len(made)} cases at random, seed {a.seed}')
    for k in ('same', 'not finite', 'both refuse', 'stricter', 'formulas', 'LENIENT', 'hidden NaN',
              'DIFFERENT'):
        print(f'  {k:12s} {counts[k]}')
        for said, n in why.get(k, collections.Counter()).most_common():
            if said:
                print(f'      {n:6d}  {said}')
    failing = sorted(f"{h['statements'] + ' | ' if h['statements'] else ''}{h['expression']}: {h['kind']}"
                     for h in hand if h['kind'] in FAILING)
    print(f"by hand, {len(failing)} that should not be: {'; '.join(failing) or 'none'}")
    unequal = [e['expression'] for e in each if e['kind'] not in ('same', 'formulas')]
    if unequal:
        print(f"functions the core has otherwise than the solver: {', '.join(unequal)}")
    return 1 if (any(counts[k] for k in FAILING) or wrong or hidden or failing or unlike
                 or unequal) else 0


if __name__ == '__main__':
    sys.exit(main())
