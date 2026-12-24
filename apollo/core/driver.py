"""The time loop: one compiled scan per output frame, with a fixed step in it.

    for frame in driver.run(disc, system, u0, driver.TimeLoop(times=(0, 0.2, 0.4))):
        ...                                   # frame.u, frame.t, frame.steps, ...

dt is chosen at the start of a frame, `safety` below the bound of timestep.py,
and rounded down so that whole steps end exactly on the frame. The bound is
evaluated again at the end. If the state outran it, or is not finite, the frame
is refused: it is done again from its start with a smaller step, and the refusal
is counted in the frame it finally produces. After `max_refusals` the run stops
with a RunFailure that says where. Nothing is clamped.

The step sequence is a constant of the compiled function, so the gradient of a
run is that of the discrete scheme with its steps held fixed.
"""

import dataclasses
import functools
import math

import numpy as np

from apollo.core import backend, integrate, timestep


class RunFailure(RuntimeError):
    """The run cannot continue; the message says at what time and why."""


@dataclasses.dataclass(frozen=True)
class TimeLoop:
    times: tuple                         # the start, then the end of every frame
    integrator: str = integrate.DEFAULT
    cfl: float = None                    # None: timestep.default_cfl(order)
    safety: float = 0.9
    fixed_dt: float = None               # overrides the bound; see `run`
    max_refusals: int = 5


@dataclasses.dataclass(frozen=True)
class Frame:
    """The state at time t and how it was reached; frame 0 is the start."""
    u: object
    t: float
    index: int
    steps: int           # steps taken in this frame
    dt: float            # their size
    last_dt: float       # the size of the last one: less than dt only with fixed_dt
    refusals: int        # attempts at this frame that were thrown away
    bound: float         # the timestep bound at (u, t)
    within_bound: bool   # False only with fixed_dt: dt is above a bound
    integrator: str
    cfl: float
    safety: float
    fixed_dt: float


@functools.cache
def _compiled(integrator, steps):
    """(disc, system, u, t0, dt, last_dt) -> u after `steps` steps, of which the
    last has size last_dt."""
    import jax
    step = integrate.get(integrator)

    def advance(disc, system, u, t0, dt, last_dt):
        def f(v, t):
            return disc.rhs(v, t, system)

        def body(v, i):
            return step(f, v, t0 + i * dt, dt), None
        u, _ = jax.lax.scan(body, u, jax.numpy.arange(steps - 1))
        return step(f, u, t0 + (steps - 1) * dt, last_dt)
    return jax.jit(advance)


@functools.cache
def _bound():
    import jax
    return jax.jit(timestep.bound)


def _fixed_steps(t0, t1, dt):
    """(number, size of the last) for steps of dt that end on the frame. A
    remainder below 1e-9 dt, or the round-off of the times themselves, is not a
    step."""
    length, slack = t1 - t0, 1e-9 * dt + 4 * np.spacing(max(abs(t0), abs(t1)))
    n = max(1, math.ceil((length - slack) / dt))
    return n, length - (n - 1) * dt


def steps_for(length, target):
    """The number of equal steps for a frame of this length, none above `target`."""
    return max(1, math.ceil(length / target))


def _check(disc, u, loop):
    if disc.xp_name != 'jax':
        raise ValueError(f'the driver needs a jax discretization, got {disc.xp_name!r}')
    backend.require_float64(u, 'state')
    integrate.get(loop.integrator)
    t = np.asarray(loop.times, dtype=np.float64)
    if len(t) < 2 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError('times must hold a start and at least one later time, finite and '
                         'increasing')
    if not 0 < loop.safety <= 1:
        raise ValueError(f'safety must be in (0, 1], got {loop.safety}')
    for name in ('cfl', 'fixed_dt'):
        v = getattr(loop, name)
        if v is not None and not (v > 0 and math.isfinite(v)):
            raise ValueError(f'{name} must be positive and finite, got {v}')


def run(disc, system, u0, loop, first=0):
    """Yield the start and then every frame. `u0` is the state at
    `loop.times[first]`; a run that starts later than 0 continues the numbering
    of its frames (see apollo.io.frames.resume).

    With `loop.fixed_dt` the steps have that size, the last of a frame being
    shorter where the frame is not a multiple of it, and are taken whatever the
    bound says; `within_bound` records what it said. A state that is not finite
    then ends the run at once, since there is no other step to try."""
    _check(disc, u0, loop)
    if not 0 <= first < len(loop.times):
        raise ValueError(f'first must be an index into times, got {first}')
    jnp = backend.get('jax')
    cfl = timestep.default_cfl(disc.order) if loop.cfl is None else loop.cfl

    def limit(u, t):
        return float(_bound()(disc, u, t, system, cfl))

    def finite(u):
        return bool(jnp.isfinite(u).all())

    def frame(**k):
        return Frame(integrator=loop.integrator, cfl=cfl, safety=loop.safety,
                     fixed_dt=loop.fixed_dt, **k)

    u, times = jnp.asarray(u0), [float(t) for t in loop.times]
    allowed = limit(u, times[first])
    if not (finite(u) and allowed > 0):
        raise RunFailure(f'the state at the start, t = {times[first]:g}, is not admissible: '
                         f'timestep bound {allowed}')
    yield frame(u=u, t=times[first], index=first, steps=0, dt=0.0, last_dt=0.0, refusals=0,
                bound=allowed, within_bound=True)

    for index, (t0, t1) in enumerate(zip(times[first:], times[first + 1:]), first + 1):
        target, refusals = loop.safety * allowed, 0
        while True:
            if loop.fixed_dt is None:
                steps = steps_for(t1 - t0, target)
                dt = last = (t1 - t0) / steps
            else:
                steps, last = _fixed_steps(t0, t1, loop.fixed_dt)
                dt = last if steps == 1 else loop.fixed_dt
            new = _compiled(loop.integrator, steps)(disc, system, u, t0, dt, last)
            after = limit(new, t1)
            sound = finite(new) and after > 0
            within = sound and dt <= min(allowed, after) * (1 + 1e-12)
            if within or (sound and loop.fixed_dt is not None):
                break
            refusals += 1
            why = (f'dt = {dt:g} exceeds the bound {after:g} reached at its end' if sound
                   else f'the state is not finite or not admissible after steps of {dt:g}')
            if loop.fixed_dt is not None or refusals > loop.max_refusals:
                raise RunFailure(f'frame {index}, t = {t0:g} to {t1:g}, refused '
                                 f'{refusals} time(s); the last time {why}')
            target = min(loop.safety * after, dt / 1.1) if sound else dt / 2
        u, allowed = new, after
        yield frame(u=u, t=t1, index=index, steps=steps, dt=dt, last_dt=last,
                    refusals=refusals, bound=allowed, within_bound=within)
