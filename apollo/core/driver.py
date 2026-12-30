"""The time loop: one compiled loop for every output frame, with a fixed step in it.

    for frame in driver.run(disc, system, u0, driver.TimeLoop(times=(0, 0.2, 0.4))):
        ...                                   # frame.u, frame.t, frame.steps, ...

dt is chosen at the start of a frame, `safety` below the bound of timestep.py,
and rounded down so that whole steps end exactly on the frame. The bound is
evaluated again at the end. If the state outran it, or is not finite, the frame
is refused: it is done again from its start with a smaller step, and the refusal
is counted in the frame it finally produces. After `max_refusals` the run stops
with a RunFailure that says at what time and in which element. Nothing is
clamped. Where `positivity` acts (limiter.py), the frame counts how often.

The compiled loop is given the number of steps and their size when it is called,
so it is compiled once for a run. A derivative of a run is that of the discrete
scheme with this step sequence held fixed (grad.py).
"""

import dataclasses
import functools
import math

import numpy as np

from apollo.core import backend, integrate, limiter, timestep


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
    positivity: str = limiter.DEFAULT    # 'none': an element that goes negative stops the run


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
    positivity: str
    limited: int         # how often an element was scaled in this frame: a fluid in an
                         # element counts once for each stage and each end of a step


def one_step(integrator, limited, stage=lambda f: f):
    """(disc, system, u, t, h) -> (u one step of size h later, how many times an
    element was scaled). With the limiter it is on every state the right-hand side
    is given and on the step's end. `stage` wraps the evaluation of one stage, for a
    derivative that does not keep what is inside it (grad.py)."""
    step = integrate.get(integrator)

    def one(disc, system, u, t, h):
        def rate(w, s):
            w, n = limiter.limit(disc, system, w) if limited else (w, 0)
            return disc.rhs(w, s, system), n
        kept, counts = stage(rate), []

        def f(w, s):                    # `step` is traced once and calls it in sequence
            r, n = kept(w, s)
            counts.append(n)
            return r
        u = step(f, u, t, h)
        u, n = limiter.limit(disc, system, u) if limited else (u, 0)
        return u, n + sum(counts)
    return one


def _advance(integrator, limited):
    """(disc, system, u, t0, dt, last_dt, steps) -> u after `steps` steps, of which
    the last has size last_dt; with the limiter, (u, how many times an element was
    scaled). One set of lines for both loops of `_compiled`: `fori_loop` is a while
    loop where the number of steps is traced, and a scan where it is an integer."""
    import jax
    jnp, one = jax.numpy, one_step(integrator, limited)

    def advance(disc, system, u, t0, dt, last_dt, steps):
        def body(i, carry):
            v, n = one(disc, system, carry[0], t0 + i * dt, jnp.where(i == steps - 1, last_dt, dt))
            return v, carry[1] + n
        u, total = jax.lax.fori_loop(0, steps, body, (u, jnp.zeros((), int)))
        return (u, total) if limited else u
    return advance


@functools.cache
def _compiled(integrator, steps=None, limited=False):
    """`_advance`, compiled. Without `steps` one program for any number of them, which
    the call gives last; it can be differentiated in forward mode. With `steps` a
    program for that number alone, called without it: reverse mode goes through
    only a loop of known length."""
    import jax
    advance = _advance(integrator, limited)
    return jax.jit(advance if steps is None else functools.partial(advance, steps=steps))


def frame_loop(system, loop, steps=None):
    """The compiled loop that `run` uses for every frame, whatever its number of
    steps; with `steps`, the same lines as a loop of that length alone."""
    return _compiled(loop.integrator, steps, limiter.acts(system, loop.positivity))


@functools.cache
def _last_sound(integrator, limited):
    """(disc, system, u, t0, dt, steps, cfl) -> (steps taken, the state after them):
    as many as leave a state with a timestep bound."""
    import jax
    jnp = jax.numpy
    step = integrate.get(integrator)

    def search(disc, system, u, t0, dt, steps, cfl):
        def kept(w):
            return limiter.limit(disc, system, w)[0] if limited else w

        def after(u, i):
            return kept(step(lambda w, t: disc.rhs(kept(w), t, system), u, t0 + i * dt, dt))

        def sound(u, i):
            return jnp.isfinite(u).all() & (timestep.bound(disc, u, t0 + i * dt, system, cfl) > 0)

        def more(carry):
            return (carry[0] < steps) & carry[2]

        def body(carry):
            i, u, _ = carry
            new = after(u, i)
            good = sound(new, i + 1)
            return i + good, jnp.where(good, new, u), good
        return jax.lax.while_loop(more, body, (jnp.zeros((), int), u, jnp.ones((), bool)))[:2]
    return jax.jit(search)


def _where(disc, system, loop, u, t0, dt, steps, cfl):
    """Where and when a frame went wrong: it is walked again step by step, and the
    first step that leaves no admissible state again stage by stage."""
    import jax
    acts = limiter.acts(system, loop.positivity)
    n, good = _last_sound(loop.integrator, acts)(disc, system, u, t0, dt, steps, cfl)
    n = int(n)
    if n >= steps:
        return 'walked again step by step, it did not go wrong'
    t, stages, found = t0 + n * dt, [], []
    rhs = jax.jit(type(disc).rhs)

    def look(w, s, what):
        w = limiter.limit(disc, system, w)[0] if acts else w
        why = None if found else limiter.inadmissible(disc, system, w)
        if why:
            found.append(f'{what} of step {n + 1} of {steps}, t = {float(s):.9g}: {why}')
        return w

    def f(w, s):
        stages.append(s)
        return rhs(disc, look(w, s, f'stage {len(stages)}'), s, system)
    look(integrate.get(loop.integrator)(f, good, t, dt), t + dt, 'the end')
    return found[0] if found else f'step {n + 1} of {steps} leaves no timestep bound'


@functools.cache
def _bound():
    import jax
    return jax.jit(timestep.bound)


@functools.cache
def _positive():
    import jax
    return jax.jit(limiter.limit)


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
    if loop.positivity not in limiter.NAMES:
        raise ValueError(f'unknown positivity {loop.positivity!r}: use one of {list(limiter.NAMES)}')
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


# What `run` decides about one frame. A batch of runs (apollo/sweep/batch.py) asks the same
# functions for each of its members, so that a member follows these rules and no copy of them.

def allowed_step(disc, system, loop, cfl, u, t):
    """The bound on the step at u and t, u as the right-hand side will see it."""
    if limiter.acts(system, loop.positivity):
        u = _positive()(disc, system, u)[0]
    return float(_bound()(disc, u, t, system, cfl))


def finite(u):
    return bool(backend.get('jax').isfinite(u).all())


def planned(loop, t0, t1, target):
    """(number of steps, their size, that of the last) for one attempt at the frame."""
    if loop.fixed_dt is None:
        steps = steps_for(t1 - t0, target)
        dt = last = (t1 - t0) / steps
    else:
        steps, last = _fixed_steps(t0, t1, loop.fixed_dt)
        dt = last if steps == 1 else loop.fixed_dt
    return steps, dt, last


def judged(loop, sound, allowed, after, dt):
    """(whether dt kept to the bounds at both ends, whether the attempt is accepted)."""
    within = sound and dt <= min(allowed, after) * (1 + 1e-12)
    return within, within or (sound and loop.fixed_dt is not None)


def refused_why(sound, after, dt):
    return (f'dt = {dt:g} exceeds the bound {after:g} reached at its end' if sound
            else f'the state is not finite or not admissible after steps of {dt:g}')


def gives_up(loop, refusals):
    return loop.fixed_dt is not None or refusals > loop.max_refusals


def target_again(loop, sound, after, dt):
    """The step to aim at after a refusal."""
    return min(loop.safety * after, dt / 1.1) if sound else dt / 2


def failure(disc, system, loop, cfl, u, index, t0, t1, dt, steps, refusals, sound, after):
    """What a run that gives up at a frame says."""
    return (f'frame {index}, t = {t0:g} to {t1:g}, refused {refusals} time(s); the last time '
            f'{refused_why(sound, after, dt)}'
            + ('' if sound else ': ' + _where(disc, system, loop, u, t0, dt, steps, cfl)))


def start_failure(disc, system, t, allowed, u):
    return (f'the state at the start, t = {t:g}, is not admissible: timestep bound {allowed}; '
            f'{limiter.inadmissible(disc, system, u) or "nothing is negative"}')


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

    def frame(**k):
        return Frame(integrator=loop.integrator, cfl=cfl, safety=loop.safety,
                     fixed_dt=loop.fixed_dt, positivity=loop.positivity, **k)

    u, times = jnp.asarray(u0), [float(t) for t in loop.times]
    allowed = allowed_step(disc, system, loop, cfl, u, times[first])
    if not (finite(u) and allowed > 0):
        raise RunFailure(start_failure(disc, system, times[first], allowed, u))
    yield frame(u=u, t=times[first], index=first, steps=0, dt=0.0, last_dt=0.0, refusals=0,
                bound=allowed, within_bound=True, limited=0)

    for index, (t0, t1) in enumerate(zip(times[first:], times[first + 1:]), first + 1):
        target, refusals = loop.safety * allowed, 0
        while True:
            steps, dt, last = planned(loop, t0, t1, target)
            new, limited = frame_loop(system, loop)(disc, system, u, t0, dt, last, steps), 0
            if isinstance(new, tuple):
                new, limited = new[0], int(new[1])
            after = allowed_step(disc, system, loop, cfl, new, t1)
            sound = finite(new) and after > 0
            within, accepted = judged(loop, sound, allowed, after, dt)
            if accepted:
                break
            refusals += 1
            if gives_up(loop, refusals):
                raise RunFailure(failure(disc, system, loop, cfl, u, index, t0, t1, dt, steps,
                                         refusals, sound, after))
            target = target_again(loop, sound, after, dt)
        u, allowed = new, after
        yield frame(u=u, t=t1, index=index, steps=steps, dt=dt, last_dt=last,
                    refusals=refusals, bound=allowed, within_bound=within, limited=limited)
