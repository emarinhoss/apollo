import unittest

import numpy as np

from apollo.core import backend


class Float64(unittest.TestCase):
    def test_float64_passes_through_unchanged(self):
        x = np.zeros(3)
        self.assertIs(backend.require_float64(x), x)

    def test_other_dtypes_are_refused_by_name(self):
        for bad in (np.zeros(3, np.float32), np.zeros(3, np.int64), 1.0, [1.0]):
            with self.assertRaisesRegex(backend.PrecisionError, 'state must be a float64'):
                backend.require_float64(bad, 'state')

    def test_jax_makes_float64(self):
        jnp = backend.get('jax')
        backend.require_float64(jnp.asarray(np.ones(2)))
        backend.require_float64(jnp.zeros(2))

    def test_unknown_backend_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'torch'):
            backend.get('torch')


if __name__ == '__main__':
    unittest.main()
