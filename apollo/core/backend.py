"""Array backends and the double-precision rule.

The operator is written against an array namespace, `numpy` or `jax.numpy`.
`get()` is the only place that hands out the JAX one, and therefore the only
place that sets `jax_enable_x64`. Without that flag JAX truncates float64 to
float32 and only warns.
"""

import numpy as np


class PrecisionError(TypeError):
    """An array that is not IEEE double precision reached the core."""


class DeviceError(RuntimeError):
    """The device asked for is not there."""


PLATFORMS = ('cpu', 'gpu')


def get(name):
    """The array namespace called `name`: 'numpy' or 'jax'. No fallback."""
    if name == 'numpy':
        return np
    if name == 'jax':
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        return jnp
    raise ValueError(f"unknown backend {name!r}: expected 'numpy' or 'jax'")


def device(platform):
    """The first device of a platform. JAX itself goes on with the CPU when a GPU
    cannot be used, and only warns; whoever needs one asks for it here."""
    if platform not in PLATFORMS:
        raise DeviceError(f'unknown device {platform!r}: ask for one of {", ".join(PLATFORMS)}')
    get('jax')
    import jax
    try:
        return jax.devices(platform)[0]
    except RuntimeError as e:
        raise DeviceError(f"no {platform} is visible to JAX, which has "
                          f"{', '.join(map(str, jax.devices()))}: {e}") from None


def require_double(tree, name):
    """Refuse `tree` if any array of real or complex numbers in it is not float64."""
    import jax
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        dtype = getattr(leaf, 'dtype', None)
        if dtype is not None and np.issubdtype(dtype, np.inexact):
            require_float64(leaf, name + jax.tree_util.keystr(path))


def root(a, xp):
    """sqrt(a) with the derivative 0 at a = 0, where sqrt's own is infinite and
    turns every gradient through it into NaN. For a >= 0, such as a speed
    squared; a NaN stays one."""
    return xp.where(a == 0, 0.0, xp.sqrt(xp.where(a == 0, 1.0, a)))


def require_float64(x, name='array'):
    """Return `x` unchanged, or refuse it if its dtype is not float64."""
    dtype = getattr(x, 'dtype', None)
    if dtype != np.float64:
        found = type(x).__name__ if dtype is None else dtype
        raise PrecisionError(
            f'{name} must be a float64 array, got {found}. The core does not '
            'convert: make the array in double precision, and get jax.numpy '
            "from apollo.core.backend.get('jax'), which enables it.")
    return x
