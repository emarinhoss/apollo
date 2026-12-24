#!/usr/bin/env python3
"""Gate G2 review: everything each refused deck needs, not only the first thing.

    python3 specs/001-accelerated-differentiable-core/gates/G2/refusals.py

The milestone's evidence counts the decks the core refuses by the reason it
gives, and it gives the first it meets. A deck refused for its flux may need a
limiter and two boundary conditions as well. This lists all of it per deck, and
the runnable decks that have more than one boundary condition, which are the
ones where the core, giving each tag its own condition, knowingly differs from
the C++ solver (docs/known-issues.md §24).
"""

import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from apollo.config import deck, problem      # noqa: E402
from apollo.verify import decks              # noqa: E402

ROOT = os.path.join(REPO, 'examples', 'unstructuredDG')


def needs(c):
    """What configuration `c` has that the core has no part for."""
    found = []
    for b in c.equations:
        if b.kind not in problem.EQUATIONS:
            found.append(f'equation {b.kind}')
        flux = getattr(b, 'Numerical_Flux', None)
        if flux not in problem.FLUXES:
            found.append(f'flux {flux}')
    found += [f'boundary {b.kind}' for b in c.boundaries if b.kind not in problem.BOUNDARIES]
    found += [f'source {b.kind}' for b in c.sources if b.kind not in problem.SOURCES]
    found += [f'limiter {b.kind}' for b in c.limiters]
    found += [f'integral {b.kind}' for b in c.integrals]
    return sorted(set(found))


def main():
    refused, several, wrong, total = [], [], [], collections.Counter()
    pins = decks.shipped()
    for pin in pins:
        name = os.path.relpath(pin, ROOT)
        c = deck.convert(pin).configuration
        try:
            problem.check(c)
        except problem.Unsupported as e:
            refused.append((name, f'{e.key} {e.value}', needs(c)))
            total.update(needs(c))
            if not needs(c):
                wrong.append(name)
            continue
        if needs(c):
            wrong.append(name)
        if len(c.boundaries) > 1:
            several.append(f'{name}: {len(c.boundaries)} conditions, '
                           f'{len({b.kind for b in c.boundaries})} kind(s)')
    print(f'{len(pins)} decks, {len(pins) - len(refused)} the core runs, {len(refused)} it refuses')
    print()
    print('| deck | the reason given | everything it needs |')
    print('| --- | --- | --- |')
    for name, first, all_ in refused:
        print(f'| {name} | {first} | {", ".join(all_)} |')
    print()
    print('| what is needed | decks |')
    print('| --- | --- |')
    for what, n in sorted(total.items(), key=lambda i: (-i[1], i[0])):
        print(f'| {what} | {n} |')
    print()
    print('runnable decks with more than one boundary condition: ' + ('; '.join(several) or 'none'))
    if wrong:
        print('THIS LIST AND problem.check DISAGREE ON: ' + ', '.join(wrong))
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
