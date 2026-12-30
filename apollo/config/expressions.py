"""The initial-condition expressions of a deck, evaluated as the C++ solver's
parser (muParser, src/lib/mup) evaluates them.

It is not Python's arithmetic. From weakest to strongest binding: comparisons;
+ and -; * and /; the leading minus; ^. Operators of one strength go from left
to right, ^ too: 2^3^2 is 64. `log` is the logarithm to base 10, `ln` the
natural one. `if(c, a, b)` is a only where c is 1, as comparisons are, and b for
any other number. Names are case sensitive.

What the parser does by a rule of its own that no author of a deck would expect
is refused, not imitated (docs/known-issues.md, section 29): a statement that
assigns to a constant, and a NaN that goes into min, max or sign. A NaN in a
comparison or in an `if` is read alike by both, so a deck may guard a root.
"""

import re

import numpy as np


class ExpressionError(ValueError):
    """An expression that cannot be evaluated; the message quotes it."""


_UNARY = {'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'asin': np.arcsin, 'acos': np.arccos,
          'atan': np.arctan, 'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
          'asinh': np.arcsinh, 'acosh': np.arccosh, 'atanh': np.arctanh, 'log2': np.log2,
          'log10': np.log10, 'log': np.log10, 'ln': np.log, 'exp': np.exp, 'sqrt': np.sqrt,
          'sign': np.sign, 'abs': np.abs}
_BINARY = ({'<': np.less, '>': np.greater, '<=': np.less_equal, '>=': np.greater_equal,
            '==': np.equal, '!=': np.not_equal}, {'+': np.add, '-': np.subtract},
           {'*': np.multiply, '/': np.divide})
_CONSTANTS = {'_pi': np.pi, '_e': np.e}
_TOKEN = re.compile(r'\s*((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|[<>=!]=|[-+*/^()<>,=])')


class _Evaluation:
    def __init__(self, text, values):
        self.text, self.values, self.at, self.tokens = text, values, 0, []
        pos, end = 0, len(text.rstrip())
        if '-_' in text:                    # muParser takes it for one operator
            self.fail("put a space between '-' and '_'")
        while pos < end:
            m = _TOKEN.match(text, pos)
            if not m:
                self.fail(f'cannot read {text[pos:].strip()[:10]!r}')
            self.tokens.append(m[1])
            pos = m.end()

    def fail(self, why):
        raise ExpressionError(f'{why} in the expression "{self.text}"')

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def next(self, want=None):
        token = self.peek()
        if token is None or (want and token != want):
            self.fail(f'expected {want or "a value"}, found {token or "the end"}')
        self.at += 1
        return token

    def whole(self):
        v = self.binary(0)
        if self.peek() is not None:
            self.fail(f'unexpected {self.peek()!r}')
        return v

    def binary(self, level):
        if level == len(_BINARY):
            return self.signed()
        v = self.binary(level + 1)
        while self.peek() in _BINARY[level]:
            op = _BINARY[level][self.next()]
            v = op(v, self.binary(level + 1)) * 1.0
        return v

    def signed(self):
        if self.peek() == '-':
            self.next()
            if self.peek() == '-':
                self.fail('two minus signs in a row')
            return -self.signed()
        v = self.atom()
        while self.peek() == '^':
            self.next()
            v = np.power(v, self.signed() if self.peek() == '-' else self.atom())
        return v

    def atom(self):
        token = self.next()
        if token == '(':
            v = self.binary(0)
            self.next(')')
            return v
        if token[0].isdigit() or token[0] == '.':
            return np.float64(token)
        if not (token[0].isalpha() or token[0] == '_'):
            self.fail(f'unexpected {token!r}')
        if self.peek() != '(':
            if token not in self.values:
                self.fail(f"nothing defines '{token}'")
            return self.values[token]
        self.next('(')
        args = [self.binary(0)]
        while self.peek() == ',':
            self.next()
            args.append(self.binary(0))
        self.next(')')
        if token in ('min', 'max', 'sign') and any(np.isnan(a).any() for a in args):
            self.fail(f"a NaN goes into {token}(), and the C++ solver makes a number of it; "
                      'guard it with if(condition, a, b)')
        if token in _UNARY and len(args) == 1:
            return _UNARY[token](args[0])
        if token == 'if' and len(args) == 3:
            return np.where(np.asarray(args[0]) == 1, args[1], args[2])
        if token in ('min', 'max'):
            f = np.minimum if token == 'min' else np.maximum
            v = args[0]
            for a in args[1:]:
                v = f(v, a)
            return v
        self.fail(f"no function '{token}' of {len(args)} argument(s)")


def _texts(initial):
    return [*initial.expressions, *(s.partition('=')[2] for s in initial.statements)]


def functions(initial):
    """The names that `initial` calls as functions."""
    return {n for e in _texts(initial) for n in re.findall(r'([A-Za-z_]\w*)\s*\(', e)}


def read(initial):
    """The names that `initial` reads."""
    return {n for e in _texts(initial) for n in re.findall(r'(?<![\w.])([A-Za-z_]\w*)\b(?!\s*\()', e)}


def loose_ends(initial):
    """(names that are read and nothing defines, constants that nothing can be
    reading: no expression does, or the name is that of a variable or of what a
    statement assigns)."""
    names = read(initial)
    given = {s.partition('=')[0].strip() for s in initial.statements}
    taken = given | {'x', 'y', 't'}
    return (sorted(names - taken - set(initial.constants) - set(_CONSTANTS)),
            sorted(set(initial.constants) - (names - taken)))


def evaluate(initial, x, y, t=0.0):
    """The state [..., Neq] that `initial` (schema.Initial) describes at x, y."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    values = {**_CONSTANTS, 't': np.float64(t), 'x': x, 'y': y}
    for name, v in initial.constants.items():
        if name in values:
            raise ExpressionError(f"the constant '{name}' has the name of a variable")
        values[name] = np.float64(v)
    with np.errstate(all='ignore'):     # what counts is whether the result is finite
        for s in initial.statements:
            name, equals, right = s.partition('=')
            if not equals or right.startswith('=') or not re.fullmatch(r'\s*[A-Za-z_]\w*\s*', name):
                raise ExpressionError(f'not of the form name = expression: "{s}"')
            name = name.strip()
            if name in _CONSTANTS or name in initial.constants:
                raise ExpressionError(f"the statement \"{s}\" assigns to the constant '{name}'; "
                                      'give the result a name of its own')
            values[name] = _Evaluation(right, values).whole()
        parts = [_Evaluation(e, values).whole() for e in initial.expressions]
    for k, (e, v) in enumerate(zip(initial.expressions, parts)):
        if not np.isfinite(v).all():
            raise ExpressionError(f'component {k} is not finite everywhere: "{e}"')
    return np.stack([np.broadcast_to(v, x.shape) for v in parts], axis=-1).astype(np.float64)
