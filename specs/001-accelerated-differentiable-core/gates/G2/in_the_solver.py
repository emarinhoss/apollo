#!/usr/bin/env python3
"""Gate G2 review: three things the deck expression parser does, in the frozen
solver itself.

    APOLLO_BIN=src/build-opt/apollo python3 specs/001-accelerated-differentiable-core/gates/G2/in_the_solver.py

expressions.py compares the new core with the solver's parser in a driver of its
own. What is written into docs/known-issues.md about the frozen solver has to be
seen in the solver: this runs the shipped advection deck with its initial
condition replaced and reads the state the solver starts from, through the
hook of apollo.verify.oracle. Nothing under src/ is changed.
"""

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from apollo.verify.oracle import Oracle, OracleError, replace_once      # noqa: E402

PIN = os.path.join(REPO, 'examples', 'unstructuredDG', 'advection', 'advection.pin')


def initial(statements, expression):
    """The solver's initial state [cell][node] with this initial condition. After
    the triangles the solver's vector holds the line cells of the boundary."""
    def edit(text):
        text = replace_once(text, r'^ *progn = \["pulse = exp.*$',
                            'progn = [%s]' % ', '.join(f'"{s}"' for s in statements))
        return replace_once(text, r'^ *exprList = \["pulse"\]$', f'exprList = ["{expression}"]')
    with tempfile.TemporaryDirectory() as work:
        return Oracle(PIN, work, edit=edit).evaluate()[0][..., 0]


def main():
    x = initial(['unused = 0.0'], 'x')
    y = initial(['unused = 0.0'], 'y')
    triangles = int((np.ptp(x, axis=1) + np.ptp(y, axis=1) > 0).sum())      # as oracle.layout
    whole = initial
    globals()['initial'] = lambda statements, expression: whole(statements, expression)[:triangles]
    x, y = x[:triangles], y[:triangles]
    nodes = x.size
    print(f'the advection deck: {triangles} triangles, {nodes} nodes; x from {x.min():g} to '
          f'{x.max():g}, y from {y.min():g} to {y.max():g}')
    print()
    print('1. a statement that gives a declared constant a new value (XC is 0.0 in the deck)')
    u = initial(['XC = XC + 1'], 'XC').ravel()
    print(f'   progn = ["XC = XC + 1"], exprList = ["XC"]: {np.unique(u).size} different values '
          f'at {nodes} nodes, from {u.min():g} to {u.max():g}; in the order of the nodes the '
          f'first five are {u[:5].tolist()}')
    u = initial(['n = n + 1'], 'n').ravel()
    print(f'   progn = ["n = n + 1"], exprList = ["n"], a name nothing declares: '
          f'{np.unique(u).size} different values, from {u.min():g} to {u.max():g}')
    u = initial(['r = q', 'q = x'], 'r')
    lag = u.ravel()[1:] == x.ravel()[:-1]
    print(f'   progn = ["r = q", "q = x"], exprList = ["r"]: at {int(lag.sum())} of {nodes - 1} '
          'nodes after the first the value is the x of the node before')
    print()
    print('2. a NaN in max: the order of the arguments decides')
    outside = (x * x + y * y > 1)
    for text in ('max(0.0, sqrt(1 - x*x - y*y))', 'max(sqrt(1 - x*x - y*y), 0.0)'):
        try:
            u = initial(['unused = 0.0'], text)
        except OracleError as e:
            print(f'   exprList = ["{text}"]: the solver stops; its last line is '
                  f'"{str(e).strip().splitlines()[-1]}"')
            continue
        print(f'   exprList = ["{text}"]: {int(np.isnan(u).sum())} NaN at the '
              f'{int(outside.sum())} nodes outside the unit circle, '
              f'{int((u[outside] == 0).sum())} zeros there')
    print()
    print('3. asinh, atanh and acosh by formula')
    for text, exact in (('asinh(1e-9*(x + 20))', lambda: np.arcsinh(1e-9 * (x + 20))),
                        ('atanh(1e-9*(x + 20))', lambda: np.arctanh(1e-9 * (x + 20))),
                        ('acosh(1 + 1e-9*(x + 20))', lambda: np.arccosh(1 + 1e-9 * (x + 20))),
                        ('asinh(x + 20)', lambda: np.arcsinh(x + 20))):
        u, want = initial(['unused = 0.0'], text), exact()
        print(f'   exprList = ["{text}"]: largest relative difference from the function '
              f'itself {np.abs(u / want - 1).max():.1e}')


if __name__ == '__main__':
    main()
