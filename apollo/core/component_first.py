"""Arrays that mean [..., Neq] and are held with the component first.

The operator (dg.py) and the physics are written for states whose last index is
the component. On a GPU, putting such an array together from its components is
what costs: more than the arithmetic (specs/001-.../research.md, section 6). So
for a system of several equation sets the JAX operator hands its own lines and
the physics a `Held` and the namespace `Namespace` in place of an array and of
jax.numpy. `q[..., i]` is then a whole array that is already there, and a
`stack` or `concatenate` over the components puts them first. No line of the
physics is different, and none has to know.

A `Held` stands for the array [..., Neq] in every operation. Those below are
done as it is held; for any other it gives the array it stands for, so that
physics which does something else with a state gets the right answer, slowly.

With `apart=True` a `stack` over the components is not even made: its parts are
kept, and two of them are added part by part. That is for the sources, each of
which adds to a few components and nothing to the others.
"""

import operator

import jax.numpy as jnp


class Held:
    """An array [..., Neq], held as [Neq, ...] or as its parts, one per component."""

    __slots__ = ('_first', '_parts')

    def __init__(self, first=None, parts=None):
        self._first, self._parts = first, parts

    # what it is ---------------------------------------------------------------

    @property
    def first(self):
        """[Neq, ...]"""
        if self._first is None:
            self._first = jnp.stack(self._parts, axis=0)
        return self._first

    @property
    def last(self):
        """[..., Neq], the array it stands for"""
        return jnp.moveaxis(self.first, 0, -1)

    __jax_array__ = property(lambda self: lambda: self.last)

    @property
    def shape(self):
        if self._first is None:
            return self._parts[0].shape + (len(self._parts),)
        return self._first.shape[1:] + self._first.shape[:1]

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return (self._parts[0] if self._first is None else self._first).dtype

    # what the operator and the physics do with it -------------------------------

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis:
            if isinstance(key[1], int):
                return self._parts[key[1]] if self._first is None else self._first[key[1]]
            if isinstance(key[1], slice):
                if self._first is None:
                    return Held(parts=self._parts[key[1]])
                return Held(self._first[key[1]])
        if not isinstance(key, tuple) and self.ndim == 2 and hasattr(key, 'dtype'):
            return Held(self.first[:, key])             # points of a flat list of them
        return self.last[key]

    def reshape(self, *shape):
        if len(shape) > 1 and shape[-1] == self.shape[-1]:
            return Held(self.first.reshape(shape[-1:] + shape[:-1]))
        return self.last.reshape(*shape)

    def _with(self, other, op):
        """op(first of self, other as it has to be to fit), or None if it is not of a
        kind that can be done as it is held."""
        if isinstance(other, Held):
            if other.shape != self.shape:
                return None
            if op is operator.add and self._first is None and other._first is None:
                return Held(parts=[a + b for a, b in zip(self._parts, other._parts)])
            return Held(op(self.first, other.first))
        shape = getattr(other, 'shape', ())
        if shape == ():
            return Held(op(self.first, other))
        if shape[-1] == 1 and len(shape) <= self.ndim:  # one number for all components
            return Held(op(self.first, other[..., 0]))
        return None

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.last, name)


def _binary(name, op):
    def forward(self, other):
        done = self._with(other, op)
        return op(self.last, other) if done is None else done

    def backward(self, other):
        if op is operator.add and isinstance(other, int) and other == 0:
            return self                                 # where sum() starts
        done = self._with(other, lambda a, b: op(b, a))
        return op(other, self.last) if done is None else done
    setattr(Held, f'__{name}__', forward)
    setattr(Held, f'__r{name}__', backward)


for _name, _op in (('add', operator.add), ('sub', operator.sub), ('mul', operator.mul),
                   ('truediv', operator.truediv), ('pow', operator.pow)):
    _binary(_name, _op)
Held.__neg__ = lambda self: Held(-self.first)
for _name in ('lt', 'le', 'gt', 'ge', 'eq', 'ne', 'mod', 'floordiv', 'matmul', 'abs'):
    setattr(Held, f'__{_name}__', lambda self, *a, _f=getattr(operator, _name): _f(self.last, *(
        v.last if isinstance(v, Held) else v for v in a)))
Held.__hash__ = None


class Namespace:
    """jax.numpy for `Held` arrays."""

    def __init__(self, apart=False):
        self._apart = apart

    def __getattr__(self, name):
        f = getattr(jnp, name)
        if not callable(f) or isinstance(f, type):
            return f

        def with_arrays(*a, **k):
            return f(*(v.last if isinstance(v, Held) else v for v in a), **k)
        return with_arrays

    def stack(self, arrays, axis=0):
        if axis != -1:
            return jnp.stack([a.last if isinstance(a, Held) else a for a in arrays], axis=axis)
        return Held(parts=list(arrays)) if self._apart else Held(jnp.stack(arrays, axis=0))

    def concatenate(self, arrays, axis=0):
        if all(isinstance(a, Held) for a in arrays):
            if axis == -1:
                return Held(jnp.concatenate([a.first for a in arrays], axis=0))
            if axis == 0:
                return Held(jnp.concatenate([a.first for a in arrays], axis=1))
        return jnp.concatenate([a.last if isinstance(a, Held) else a for a in arrays], axis=axis)

    def matmul(self, m, a):
        """m [A, B] with a [..., B, Neq] is, as `a` is held, [Neq, ..., B] with m's transpose."""
        if isinstance(a, Held) and getattr(m, 'ndim', 0) == 2:
            return Held(jnp.matmul(a.first, m.T))
        return jnp.matmul(m.last if isinstance(m, Held) else m, a.last if isinstance(a, Held) else a)


def take(u):
    """A state [..., Neq] as it is held here."""
    return Held(jnp.moveaxis(u, -1, 0))


def give(a):
    """The array back, whatever the operator made of it."""
    return a.last if isinstance(a, Held) else a
