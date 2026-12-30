"""Estimate, run and score: how good apollo.config.estimate is on this machine.

    python3 -m apollo.verify.costs [deck ...] [--out file.json]

The decks are shortened to about a minute's work in all; physics, mesh, order
and timestep are theirs.
"""

import argparse
import dataclasses
import json
import os
import time

import jax

from apollo.config import deck, estimate, problem
from apollo.verify.parity import EXAMPLES

# deck: (the fraction of its duration that is run, frames)
DECKS = {'pulse': ('maxwell/circularPulse/circularPulse.pin', 0.1, 2),
         'advection': ('advection/advection.pin', 1.0, 2),
         'vortex': ('euler/isentropicVortex/isentropicVortex.pin', 1.0, 1),
         'formation': ('multifluid/rmf_frc/phase3/03-formation/formation.pin', 1 / 240 / 400, 1)}


def shortened(name):
    pin, fraction, frames = DECKS[name]
    pin = os.path.join(EXAMPLES, pin)
    c = problem.in_si(deck.convert(pin).configuration)         # what was scored for specification 001
    c = c.model_copy(update=dict(end=c.start + fraction * (c.end - c.start), frames=frames))
    return problem.build(c, os.path.dirname(pin))


def measure(p):
    """(estimate, actual) of a problem. The run compiles for itself, as it would
    in a process of its own."""
    e = estimate.estimate(p)
    jax.clear_caches()
    start = time.perf_counter()
    frames = list(p.run())
    seconds = time.perf_counter() - start
    device, cores = estimate.here(frames[-1].u)
    return e, estimate.Actual(p.configuration.hash(), device, cores, sum(f.steps for f in frames),
                              sum(f.refusals for f in frames), seconds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('decks', nargs='*', default=sorted(DECKS))
    ap.add_argument('--out')
    a = ap.parse_args()
    results = {}
    for name in a.decks:
        e, actual = measure(shortened(name))
        s = estimate.score(e, actual)
        results[name] = dict(estimate=dataclasses.asdict(e), actual=dataclasses.asdict(actual),
                             score=s)
        print(f'{name:10s} steps {e.steps} / {actual.steps}{"" if e.steps_exact else " (varies)"}, '
              f'refusals {actual.refusals}; {e.seconds:.1f} s estimated, {actual.seconds:.1f} s '
              f'taken, ratio {s["seconds"]:.2f}; {e.memory_bytes / 1e6:.0f} MB; '
              f'{e.device}, {e.cores} cores', flush=True)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
