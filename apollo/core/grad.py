"""Derivatives of a run with respect to its parameters.

What is differentiated is the run with its steps held. A run chooses its steps from
its state and throws attempts away; `held(frames)` takes from the frames it kept how
many steps each interval had and of what size, and everything here is a derivative
of that computation. The step is a constant of it, a refused attempt is no part of
it, and a difference that a derivative is checked against is taken between two runs
with the same record (`Run.states`), never between two that choose their own.

    record = held(driver.run(disc, system, u0, loop))
    r = Run(disc, make, record)                 # make(values) -> (system, u0)
    for u, du, limited in r.forward(values): ...        # du[k]: along the k-th value
    value, slope = r.reverse(values, loss)              # loss(index, u) -> a number

`values` is a vector of numbers for `forward`, which needs one pass a value and no
tape. For `reverse` it is any tree of arrays, a field as well as a number, and
`make` and `loss` are written with jax.numpy.

Reverse mode keeps states at three levels and nothing else. The state before every
CHUNK steps, and so at the start of every frame, is kept in the memory of the host;
going back through one chunk, the state before each of its steps on the device; going
back through one step, the state given to each of its stages. What a right-hand side
leaves behind to be differentiated exists for one stage at a time. `memory` says
beforehand what that comes to.

Every loop here is compiled once for a run, whatever the number of steps in a frame.
Where the limiter acts, a run is smooth in its parameters only piece by piece, and
the derivative is that of the piece the run is on (gates/G3.md, 3.10): `forward`
gives the count with every frame.
"""

import dataclasses
import functools

import numpy as np

from apollo.core import backend, driver, limiter

CHUNK = 32
# States that `reverse` has on the device beside its program. On a GPU a call returns before
# it is done, so that the next chunk's state is there before the last one's is given up. An
# L4 had 4.1 and 5.1 beyond the caller's own (notes/T401.md); this is that and one more.
HELD = 6


@dataclasses.dataclass(frozen=True)
class Held:
    """The steps of a run: for every frame its start, the number of steps, their size and that
    of the last one."""
    starts: tuple
    steps: tuple
    dt: tuple
    last_dt: tuple
    integrator: str
    positivity: str

    def intervals(self):
        return list(zip(self.starts, self.dt, self.last_dt, self.steps))


def held(frames):
    """The record of a run, from its frames in order, the start among them."""
    frames = [dataclasses.replace(f, u=None) for f in frames]
    if len(frames) < 2 or [f.index for f in frames] != list(range(frames[0].index, frames[-1].index + 1)):
        raise ValueError('the record of a run needs its frames in order, from its start on and none left out')
    ways = {(f.integrator, f.positivity) for f in frames}
    if len(ways) > 1:
        raise ValueError(f'these are frames of more than one run: {sorted(ways)}')
    kept = frames[1:]
    return Held(starts=tuple(f.t for f in frames[:-1]), steps=tuple(f.steps for f in kept),
                dt=tuple(f.dt for f in kept), last_dt=tuple(f.last_dt for f in kept),
                integrator=frames[0].integrator, positivity=frames[0].positivity)


@dataclasses.dataclass(frozen=True)
class Memory:
    """What a reverse pass needs, in bytes: by the compiled program's own account, and what
    is on the device beside it."""
    device: int         # both of these together
    program: int        # going back through one chunk: arguments, results and temporaries
    beside: int         # what was there when it was asked, and the states that `reverse` holds
    host: int           # the states before every chunk, and what the loss asks at every frame
    chunks: int

    @property
    def total(self):
        return self.device + self.host


class Run:
    """One discretization, one way of making a system and a start from values, one record."""

    def __init__(self, disc, make, record, chunk=CHUNK):
        if disc.xp_name != 'jax':
            raise ValueError(f'a derivative needs a jax discretization, got {disc.xp_name!r}')
        if chunk < 1:
            raise ValueError(f'a chunk has at least one step, got {chunk}')
        self.disc, self.make, self.record, self.chunk = disc, make, record, chunk
        self.jnp = backend.get('jax')

    def _limited(self, system):
        return limiter.acts(system, self.record.positivity)

    def _start(self, values):
        system, u = self._made(values)
        backend.require_float64(u, 'the state that make() gives')
        return system, u

    @functools.cached_property
    def _made(self):
        import jax
        return jax.jit(self.make)

    @functools.cached_property
    def _start_pushed(self):
        import jax
        return jax.jit(lambda values, seeds: jax.vmap(
            lambda s: jax.jvp(lambda p: self.make(p)[1], (values,), (s,))[1])(seeds))

    # --- the run itself, and forward mode ----------------------------------------------------

    @functools.cached_property
    def _primal(self):
        import jax

        def advance(disc, values, u, *interval):
            system, _ = self.make(values)
            limited = self._limited(system)
            out = driver._advance(self.record.integrator, limited)(disc, system, u, *interval)
            return out if limited else (out, self.jnp.zeros((), int))
        return jax.jit(advance)

    def states(self, values):
        """(u, how often the limiter acted) at the start and at every frame, with
        the steps of the record whatever the values are."""
        values = self._vector(values)
        _, u = self._start(values)
        yield u, 0
        for interval in self.record.intervals():
            u, n = self._primal(self.disc, values, u, *interval)
            yield u, int(n)

    def _vector(self, values):
        values = backend.require_float64(self.jnp.asarray(values), 'values')
        if values.ndim != 1:
            raise ValueError(f'values has to be a vector of numbers, got the shape {values.shape}')
        return values

    @functools.cached_property
    def _pushed(self):
        import jax

        def advance(disc, values, u, seeds, du, *interval):
            def along(seed, d):
                (w, n), (dw, _) = jax.jvp(lambda p, v: self._primal(disc, p, v, *interval),
                                          (values, u), (seed, d))
                return w, n, dw
            if len(seeds) == 1:             # a batch of one costs a third more than none
                u, n, one = along(seeds[0], du[0])
                return u, n, one[None]
            return jax.vmap(along, out_axes=(None, None, 0))(seeds, du)
        return jax.jit(advance)

    def forward(self, values):
        """(u, du, how often the limiter acted) at the start and at every frame;
        du[k] is the derivative of u with respect to the k-th value."""
        values = self._vector(values)
        seeds = self.jnp.eye(len(values))
        u = self._start(values)[1]
        du = self._start_pushed(values, seeds)
        yield u, du, 0
        for interval in self.record.intervals():
            u, n, du = self._pushed(self.disc, values, u, seeds, du, *interval)
            yield u, du, int(n)

    # --- reverse mode ------------------------------------------------------------------------

    def _through(self, disc, values, u, t0, dt, last_dt, steps, first):
        """The state `chunk` steps on, from the step `first` of a frame; those beyond its
        last are passed over. A loop of known length, as reverse mode needs."""
        import jax
        system, _ = self.make(values)
        one = driver.one_step(self.record.integrator, self._limited(system), stage=jax.checkpoint)

        @jax.checkpoint
        def body(v, i):
            h = self.jnp.where(i == steps - 1, last_dt, dt)
            return jax.lax.cond(i < steps, lambda w: one(disc, system, w, t0 + i * dt, h)[0],
                                lambda w: w, v), None
        return jax.lax.scan(body, u, first + self.jnp.arange(self.chunk))[0]

    @functools.cached_property
    def _onward(self):
        import jax
        return jax.jit(self._through)

    @functools.cached_property
    def _back(self):
        """(disc, values, u before the chunk, the slope at its end, ...) -> the slopes
        with respect to the values and to u."""
        import jax

        def back(disc, values, u, slope, *where):
            _, pull = jax.vjp(lambda p, v: self._through(disc, p, v, *where), values, u)
            return pull(slope)
        return jax.jit(back)

    def _chunks(self):
        return sum(-(-n // self.chunk) for n in self.record.steps)

    def memory(self, values):
        """`Memory` of a reverse pass, said before it is run."""
        import jax
        there = {id(v) for v in jax.tree.leaves((self.disc, values)) if isinstance(v, jax.Array)}
        others = sum(v.nbytes for v in jax.live_arrays() if id(v) not in there)
        u = self._start(values)[1]
        m = self._back.lower(self.disc, values, u, u, *self.record.intervals()[0], 0).compile().memory_analysis()
        if m is None:
            raise RuntimeError('this device does not say what memory a compiled program needs')
        program = int(m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes)
        beside = int(others + HELD * u.nbytes)
        return Memory(device=program + beside, program=program, beside=beside,
                      host=(self._chunks() + len(self.record.steps) + 1) * int(u.nbytes), chunks=self._chunks())

    def reverse(self, values, loss):
        """(the sum of loss(index, u) over the frames, its slope with respect to
        `values`). Index 0 is the start."""
        import jax
        jnp = self.jnp
        u, starts = self._start(values)[1], []
        pulls, total = [], 0.0

        def ask(index, u):
            nonlocal total
            said, pull = jax.vjp(functools.partial(loss, index), u)
            total = total + said
            pulls.append(np.asarray(pull(jnp.ones_like(said))[0]))
        ask(0, u)
        for index, interval in enumerate(self.record.intervals(), 1):
            for first in range(0, interval[3], self.chunk):
                starts.append((np.asarray(u), interval, first, index))
                u = self._onward(self.disc, values, u, *interval, first)
            ask(index, u)
        slope, gathered, at = jnp.zeros_like(u), None, len(pulls)
        for kept, interval, first, index in reversed(starts):
            if index != at:                     # the end of this frame: what the loss asks there
                slope, at = slope + pulls[index], index
            more, slope = self._back(self.disc, values, jnp.asarray(kept), slope, *interval, first)
            gathered = more if gathered is None else jax.tree.map(jnp.add, gathered, more)
        slope = slope + pulls[0]
        _, pull = jax.vjp(lambda p: self.make(p)[1], values)
        return total, jax.tree.map(jnp.add, gathered, pull(slope)[0])
