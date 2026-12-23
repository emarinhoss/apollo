"""The comparison every parity test makes, at the tolerances of SC-001."""

import os
import tempfile

from apollo.verify import parity

RANDOM, REACHED, BACKENDS, DEFECT = 1e-11, 1e-9, 1e-13, 1e-6


class ParityChecks:
    """Mixin for unittest.TestCase."""

    def check_parity(self, name, order, frames=(0, 1), times=(), defects=None, scale=0):
        """Compare on the deck's states after `frames` outputs, on the last of
        them again at each of `times`, and on three random states; then apply
        `defects(case)`, {label: (discretization, system)}, to the last random
        state. `scale` 0 divides by the largest residual, 1 by each component's."""
        with tempfile.TemporaryDirectory() as work:
            c = parity.Parity(name, order, work)
            cases = [(f'frame {n}', REACHED, c.reference(at=n)) for n in frames]
            u0, last = cases[0][2][0], cases[-1][2][0]
            cases += [(f'time {t}', REACHED, c.reference(state=last, time=t)) for t in times]
            cases += [(f'random {s}', RANDOM, c.reference(state=c.random_state(s, u0)))
                      for s in range(3)]
            for label, tolerance, (u, f, meta) in cases:
                ours = {b: c.rhs(b, u, meta['time']) for b in ('numpy', 'jax')}
                for b, r in ours.items():
                    with self.subTest(label, case=name, order=order, backend=b):
                        self.assert_close(r, f, tolerance, scale)
                with self.subTest(label, case=name, order=order, between='numpy and jax'):
                    self.assert_close(ours['jax'], ours['numpy'], BACKENDS, scale)
            for label, (disc, system) in (defects(c) if defects else {}).items():
                with self.subTest(label, case=name, order=order):
                    r = c.rhs('numpy', u, meta['time'], disc, system)
                    seen = parity.worst(r, f)
                    self.assertGreater(seen, DEFECT)
                    if os.environ.get('APOLLO_SHOW'):
                        print(f'P{order} {label}: {seen:.1e}')

    def assert_close(self, ours, theirs, tolerance, scale=0):
        self.assertLessEqual(parity.worst(ours, theirs, scale), tolerance)
