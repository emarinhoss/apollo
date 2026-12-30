"""Every shipped deck the core can run, against the frozen C++ solver.

    python3 -m apollo.verify.decks [--only TEXT] [--jobs 4] [--work DIR]
    python3 -m apollo.verify.decks --write      # their configurations, beside them

For each deck: the initial state, and the residual at that state and at a random
one, at a time when the antenna is on, on the deck's own mesh and at its own
order. The first boundary condition is on every edge and advection has the
solver's dissipation speed, as `Problem.differences` says. A deck the core
refuses is listed with the reason.
"""

import argparse
import concurrent.futures
import glob
import json
import os
import tempfile

import numpy as np

from apollo.config import deck, problem
from apollo.core import mesh as meshes
from apollo.verify import parity
from apollo.verify.oracle import Oracle


def shipped():
    return sorted(glob.glob(os.path.join(parity.EXAMPLES, '**', '*.pin'), recursive=True))


def random_state(rng, u0):
    return {1: lambda: rng.standard_normal(u0.shape), 8: lambda: rng.standard_normal(u0.shape),
            5: lambda: parity.scaled(rng, u0),
            18: lambda: parity.two_fluid_state(rng, u0)}[u0.shape[-1]]()


def compare(pin, work):
    """(largest relative difference of the initial state in any component,
    largest difference of the residual over the size of its terms)."""
    c = problem.in_si(deck.convert(pin).configuration)         # as the solver is
    p = problem.build(c, os.path.dirname(pin), 'numpy')
    tags = set(np.unique(p.mesh.tag).tolist()) - {meshes.INTERIOR}
    system = parity.as_solver(problem.system(c, tags, first_everywhere=True))
    o, k = Oracle(pin, work), len(p.mesh.area)
    u0, f0, meta = o.evaluate()
    size = np.abs(u0[:k]).max(axis=(0, 1))
    d = np.abs(p.u0 - u0[:k]).max(axis=(0, 1))
    state = np.where(size > 0, d / np.where(size > 0, size, 1), np.where(d > 0, np.inf, 0)).max()
    late = c.start + 0.37 * (c.end - c.start)
    v = np.ones_like(u0)            # boundary line cells: never read
    v[:k] = random_state(np.random.default_rng(1), p.u0)
    _, f1, _ = o.evaluate(state=v, time=late)
    worst = 0
    for u, f, t in ((u0[:k], f0[:k], meta['time']), (v[:k], f1[:k], late)):
        ours = np.asarray(p.disc.rhs(u, t, system))
        worst = max(worst, parity.over_terms(ours, f, parity.term_size(p.disc, u, t, system)))
    return state, worst


def _line(pin, parent):
    """(text to print, initial state, residual), the last two None if refused."""
    name = os.path.relpath(pin, parity.EXAMPLES)
    try:
        problem.check(deck.convert(pin).configuration)
    except problem.Unsupported as e:
        return f'refused  {name}: {e.key} {e.value}', None, None
    with tempfile.TemporaryDirectory(dir=parent) as work:
        state, residual = compare(pin, work)
    return f'runs     {name}: initial state {state:.1e}, residual {residual:.1e}', state, residual


def beside(pin):
    """Where the converted configuration of a deck is kept: in SI, without the references of
    its folder. Specification 001's evidence reads these files and records their hashes."""
    return os.path.splitext(pin)[0] + '.json'


def configurations():
    """{deck: (path of its configuration, the text that belongs there)}."""
    found = {}
    for pin in shipped():
        c = deck.convert(pin).configuration
        try:
            problem.check(c)
        except problem.Unsupported:
            continue
        found[pin] = beside(pin), json.dumps(problem.in_si(c).canonical(), indent=1) + '\n'
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--only', default='', help='decks whose path contains this')
    ap.add_argument('--write', action='store_true',
                    help='write the configurations and compare nothing')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--work')
    a = ap.parse_args()
    if a.write:
        for path, text in configurations().values():
            with open(path, 'w') as fh:
                fh.write(text)
            print(os.path.relpath(path, parity.EXAMPLES))
        return
    pins = [p for p in shipped() if a.only in os.path.relpath(p, parity.EXAMPLES)]
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        lines = []
        for line in pool.map(_line, pins, [a.work] * len(pins)):
            print(line[0], flush=True)
            lines.append(line)
    ran = [r for r in lines if r[1] is not None]
    print(f'{len(ran)} decks run, {len(lines) - len(ran)} are refused; worst initial state '
          f'{max((r[1] for r in ran), default=0):.1e}, worst residual over its terms '
          f'{max((r[2] for r in ran), default=0):.1e}')


if __name__ == '__main__':
    main()
