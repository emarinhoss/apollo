"""The time steps: order, stability, and equality with the measured limits."""

import importlib.util
import json
import os
import unittest

import numpy as np

from apollo.core import integrate
from apollo.verify.oracle import REPO

PROBE = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'evidence', 'probe')
ORDER = {'ssprk104': 4, 'ssprk33': 3, 'rks2': 2}


def probe():
    spec = importlib.util.spec_from_file_location('probe_stability',
                                                  os.path.join(PROBE, 'stability.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Integrators(unittest.TestCase):
    def test_order(self):
        """u' = -u^2 cos t, u(0) = 1, whose solution is 1/(1 + sin t): it is
        nonlinear and depends on t, so a wrong stage time costs the order."""
        def error(step, n):
            u, dt = np.array(1.0), 1.0 / n
            for i in range(n):
                u = step(lambda v, t: -v * v * np.cos(t), u, i * dt, dt)
            return abs(u - 1 / (1 + np.sin(1.0)))
        for name, order in ORDER.items():
            with self.subTest(name):
                e = [error(integrate.get(name), n) for n in (20, 40, 80)]
                for seen in np.log2(np.divide(e[:-1], e[1:])):
                    self.assertAlmostEqual(seen, order, delta=0.1)

    def test_stability_limits_are_the_measured_ones(self):
        p = probe()
        with open(os.path.join(PROBE, 'results', 'stability.json')) as fh:
            rows = {r['scheme'].split()[0]: r for r in json.load(fh)['schemes']}
        self.assertEqual(set(rows), set(integrate.STEPS))
        for name, row in rows.items():
            step = integrate.get(name)

            def as_probe(f, u, dt):
                return step(lambda v, t: f(v), u, 0.0, dt)
            with self.subTest(name):
                self.assertEqual(p.last_stable(as_probe, 1j, 20.0), row['imaginary_axis_limit'])
                self.assertEqual(p.last_stable(as_probe, -1.0, 60.0), row['real_axis_limit'])

    def test_default_is_stable_on_the_imaginary_axis(self):
        y = np.linspace(0.05, 4.9, 1000)
        step = integrate.get(integrate.DEFAULT)
        r = step(lambda v, t: 1j * y * v, np.ones_like(y, dtype=complex), 0.0, 1.0)
        self.assertLessEqual(np.abs(r).max(), 1.0)

    def test_unknown_name_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'rk4'):
            integrate.get('rk4')


if __name__ == '__main__':
    unittest.main()
