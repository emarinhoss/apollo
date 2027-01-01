"""The driver's own frame, mapped over members that differ in numbers. PROTOTYPE.

    values, make = parameters.of(problem, ['edge.B_rmf', 'friction.resistivity'])
    for frame in batch.run(problem.disc, make, members, problem.loop):
        frame[k]        # member k at this output time: a driver.Frame, a Failure, or None

A caller that has a rule for its members (apollo/sweep/dataset.py) gives it as
`ends(k, frame)`, asked once of every frame a member makes after its start, and
`most_refusals`. A frame it answers True to is the member's last. A member that is
refused more often than `most_refusals` is a Failure without another try.

`members` is [M, P]: for each member the values that `make` takes. Every member has
its own number of steps and size of step, its own refusals and its own count of
the limiter, by the functions that driver.run itself calls (driver.planned,
driver.judged, ...); only the compiled loop is one, mapped over the members (vmap).

A member that is refused more often than the loop allows, or whose start is not
admissible, gives a `Failure` at the frame where it happened and None from then on;
the others go on. It stays in the batch with no steps, so that the batch keeps its
size: a member's last digits depend on running in a batch (gates/G3.md, 3.5), and
a batch is what a sweep is resumed by. So does a member that `ends` stopped.

What a batch costs: in every frame, each attempt at it runs the steps of the member
that plans the most among those still being tried, once for every place in the
batch. After a refusal the batch runs the frame again, so a refused member costs
every place its steps: 2.6 to 8 times the members' own (gates/G5.md 3.5). With a
rule that allows no refusal and ends a member at its first frame outside it, a
batch costs the steps its members plan while they are inside the rule, each frame
once.
"""

import dataclasses
import functools

import numpy as np

from apollo.core import backend, driver, limiter, timestep


@dataclasses.dataclass(frozen=True)
class Failure:
    """A member's run that could not go on. `reason` is what driver.run would have
    said of it, and `index` the frame it did not produce (0: the start)."""
    index: int
    t: float
    refusals: int
    reason: str


@functools.lru_cache(maxsize=4)
def _mapped(integrator, limited, make):
    """(disc, members, u, t0, dt, last_dt, steps) -> (u, limiter counts), each with
    the members first; steps[k] = 0 leaves member k as it is."""
    import jax
    jnp = jax.numpy
    advance = driver._advance(integrator, limited)

    def one(disc, values, u, t0, dt, last, steps):
        system, _ = make(values)
        out = advance(disc, system, u, t0, dt, last, steps)
        return out if limited else (out, jnp.zeros((), int))
    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, None, 0, 0, 0)))


def run(disc, make, members, loop, ends=None, most_refusals=None):
    """Yield, for the start and then every output time, a list with one entry for
    each member (see the module)."""
    import jax
    jnp = backend.get('jax')
    values = jnp.asarray(backend.require_float64(jnp.asarray(members), 'members'))
    if values.ndim != 2 or not len(values):
        raise ValueError(f'members has to be [M, P], at least one of them, got the shape {values.shape}')
    if not bool(jnp.isfinite(values).all()):
        raise ValueError('a member has a value that is not finite')
    size = len(values)
    cfl = timestep.default_cfl(disc.order) if loop.cfl is None else loop.cfl
    built = jax.jit(make)
    systems, starts = zip(*(built(v) for v in values))
    u = jnp.stack(starts)
    driver._check(disc, u, loop)
    mapped = _mapped(loop.integrator, limiter.acts(systems[0], loop.positivity), make)
    times = [float(t) for t in loop.times]

    def frame(**k):
        return driver.Frame(integrator=loop.integrator, cfl=cfl, safety=loop.safety,
                            fixed_dt=loop.fixed_dt, positivity=loop.positivity, **k)

    allowed, failed, first = [0.0] * size, [False] * size, []
    stopped = [False] * size                        # by `ends`: no more steps, and None
    for k in range(size):
        allowed[k] = driver.allowed_step(disc, systems[k], loop, cfl, u[k], times[0])
        if driver.finite(u[k]) and allowed[k] > 0:
            first.append(frame(u=u[k], t=times[0], index=0, steps=0, dt=0.0, last_dt=0.0, refusals=0,
                               bound=allowed[k], within_bound=True, limited=0))
        else:
            failed[k] = True
            first.append(Failure(0, times[0], 0, driver.start_failure(disc, systems[k], times[0], allowed[k], u[k])))
    yield first

    for index, (t0, t1) in enumerate(zip(times, times[1:]), 1):
        out = [None] * size
        target = [loop.safety * a for a in allowed]
        refusals = [0] * size
        pending = [k for k in range(size) if not (failed[k] or stopped[k])]
        reached = u
        while pending:
            steps, dt, last = [0] * size, [1.0] * size, [1.0] * size
            for k in pending:
                steps[k], dt[k], last[k] = driver.planned(loop, t0, t1, target[k])
            new, counts = mapped(disc, values, u, t0, jnp.asarray(dt), jnp.asarray(last), jnp.asarray(steps))
            counts = np.asarray(counts)
            again = []
            for k in pending:
                after = driver.allowed_step(disc, systems[k], loop, cfl, new[k], t1)
                sound = driver.finite(new[k]) and after > 0
                within, accepted = driver.judged(loop, sound, allowed[k], after, dt[k])
                if accepted:
                    reached = reached.at[k].set(new[k])
                    allowed[k] = after
                    out[k] = frame(u=new[k], t=t1, index=index, steps=steps[k], dt=dt[k], last_dt=last[k],
                                   refusals=refusals[k], bound=after, within_bound=within,
                                   limited=int(counts[k]))
                    if ends is not None and ends(k, out[k]):
                        stopped[k] = True
                    continue
                refusals[k] += 1
                ruled_out = most_refusals is not None and refusals[k] > most_refusals
                if ruled_out or driver.gives_up(loop, refusals[k]):
                    failed[k] = True
                    out[k] = Failure(index, t1, refusals[k], driver.failure(
                        disc, systems[k], loop, cfl, u[k], index, t0, t1, dt[k], steps[k], refusals[k], sound, after))
                    if ruled_out:
                        out[k] = dataclasses.replace(out[k], reason=out[k].reason +
                                                     f' (the rule allows {most_refusals} refusal(s) of a frame)')
                else:
                    target[k] = driver.target_again(loop, sound, after, dt[k])
                    again.append(k)
            pending = again
        u = reached
        yield out
