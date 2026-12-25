import unittest
from unittest import mock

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


class Devices(unittest.TestCase):
    def test_a_device_that_is_not_there_is_refused(self):
        self.assertEqual(backend.device('cpu').platform, 'cpu')
        with self.assertRaisesRegex(backend.DeviceError, 'unknown device .tpu.: ask for one of cpu'):
            backend.device('tpu')
        def only_a_cpu(platform=None):
            if platform == 'gpu':
                raise RuntimeError("Unknown backend: 'gpu' requested")
            return ['TheCpu']
        with mock.patch('jax.devices', only_a_cpu), self.assertRaisesRegex(
                backend.DeviceError, 'no gpu is visible to JAX, which has TheCpu: Unknown'):
            backend.device('gpu')

    def test_every_real_array_of_a_tree_has_to_be_double(self):
        good = {'a': np.ones(2), 'b': (np.arange(3), 1.5, True)}
        backend.require_double(good, 'tree')
        with self.assertRaisesRegex(backend.PrecisionError, r"tree\['b'\]\[0\] must be a float64"):
            backend.require_double({**good, 'b': (np.ones(3, np.float32),)}, 'tree')
        with self.assertRaises(backend.PrecisionError):
            backend.require_double(np.ones(3, np.complex64), 'tree')


if __name__ == '__main__':
    unittest.main()
