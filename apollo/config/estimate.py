"""What a run will cost, before it is started, and how good that was.

    e = estimate(problem)               # steps, memory, wall time, on this device
    score(e, actual)                    # refuses for another device or configuration

The number of steps follows from the timestep bound at the initial state; it is
exact while the fastest wave keeps its speed. The time per step is measured, by
taking a few steps of this very problem on this device, so the estimate itself
costs a compilation and at least two times those steps.

Two times are meant by "what a run takes". `seconds` is what a run costs that
starts from nothing, its compilations included; a budget is held against it. A
run in the process that made the estimate finds the loop of its first interval
compiled, since the estimate had to compile it to read its memory, and pays
`first_loop_seconds` less. `score` takes the one that belongs to the run.
"""

import dataclasses
import math
import os
import time

import jax
import numpy as np

from apollo.core import backend, driver, timestep
from apollo.io import provenance

VERSION = 1


class EstimateError(ValueError):
    """No estimate, or one that cannot be compared with what was run."""


@dataclasses.dataclass(frozen=True)
class Estimate:
    configuration_hash: str
    device: str
    cores: int                  # that this process may use
    steps: int
    steps_exact: bool           # the fastest wave has a constant speed, at the start more
                                # than twice that of any set whose speed can change
    fastest: str                # the equation set it belongs to
    dt: float                   # the largest step the initial state allows, with safety
    memory_bytes: int           # arrays the compiled run needs on the device
    seconds_per_step: float
    seconds: float              # of the whole run, compilation included
    version: int = VERSION
    first_loop_seconds: float = 0.0     # the share of `seconds` that compiles the first interval


def here(array):
    """(device, cores) that `array` lives on."""
    return provenance.device_of(array), len(os.sched_getaffinity(0))


def _fastest(problem):
    """(name of the fastest equation set, whether another speed than its present
    one may come to set the timestep)."""
    speeds = [np.asarray(e.max_speed(problem.u0[..., s], np)) for e, s in problem.system.slices()]
    k = int(np.argmax([v.max() for v in speeds]))
    most = speeds[k].max()
    return problem.configuration.equations[k].name, any(
        v.ndim > 0 and 2 * v.max() >= most for v in speeds)


def _memory(compiled):
    m = compiled.memory_analysis()
    if m is None:
        raise EstimateError('this device does not say what memory a compiled program needs')
    return int(m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes)


def estimate(problem, probe_seconds=1.0):
    """The cost of `problem.run()` on the default device of this process."""
    jnp = backend.get('jax')
    loop, p = problem.loop, problem
    u, t0 = jnp.asarray(p.u0), loop.times[0]
    bound = float(timestep.bound(p.disc, u, t0, p.system, loop.cfl))
    if bound == math.inf and np.isfinite(p.u0).all():
        raise EstimateError('nothing moves: no wave has a speed, so there is no timestep bound')
    if not (np.isfinite(p.u0).all() and bound > 0 and math.isfinite(bound)):
        raise EstimateError(f'the initial state is not admissible: timestep bound {bound}')
    target = loop.safety * bound
    counts = [driver.steps_for(b - a, target) for a, b in zip(loop.times, loop.times[1:])]
    if max(counts) >= 2 ** 31:
        raise EstimateError(f'the run would take {sum(counts):.3g} steps')
    dt = (loop.times[1] - t0) / counts[0]

    start = time.perf_counter()
    compiled = driver.frame_loop(p.system, loop, counts[0]).lower(
        p.disc, p.system, u, t0, dt, dt).compile()
    compile_seconds = time.perf_counter() - start

    # the compiler's time apart, a step costs the same in a scan of any length
    n = 2
    while True:
        advance = driver.frame_loop(p.system, loop, n)
        jax.block_until_ready(advance(p.disc, p.system, u, t0, dt, dt))
        times = []
        for _ in range(2):
            start = time.perf_counter()
            jax.block_until_ready(advance(p.disc, p.system, u, t0, dt, dt))
            times.append(time.perf_counter() - start)
        if min(times) >= probe_seconds / 2 or n >= sum(counts):
            break
        n = min(max(2 * n, math.ceil(0.6 * n * probe_seconds / min(times))), max(sum(counts), 2))
    per_step = min(times) / n
    device, cores = here(u)
    name, varies = _fastest(p)
    return Estimate(
        configuration_hash=p.configuration.hash(), device=device, cores=cores, steps=sum(counts),
        steps_exact=not varies, fastest=name, dt=target, memory_bytes=_memory(compiled),
        seconds_per_step=per_step,
        seconds=per_step * sum(counts) + compile_seconds * len(set(counts)),
        first_loop_seconds=compile_seconds)


@dataclasses.dataclass(frozen=True)
class Actual:
    """What a run took; `seconds` from the first step's compilation to the last frame."""
    configuration_hash: str
    device: str
    cores: int
    steps: int
    refusals: int
    seconds: float
    after_estimate: bool = False        # in the process that made the estimate


def score(e, actual):
    """{quantity: actual / estimated}. Refused if the two are not about the
    same thing: a time on another device says nothing about the estimate."""
    for name in ('configuration_hash', 'device', 'cores'):
        a, b = getattr(e, name), getattr(actual, name)
        if a != b:
            raise EstimateError(f'the estimate is for {name} {a!r}, the run was on {b!r}')
    seconds = e.seconds - (e.first_loop_seconds if actual.after_estimate else 0.0)
    return {'steps': actual.steps / e.steps, 'seconds': actual.seconds / seconds}


def peak_memory(array):
    """The most bytes the device of `array` had in use since this process began,
    by its own account; None where it keeps none, as a CPU."""
    stats = next(iter(array.devices())).memory_stats()
    return int(stats['peak_bytes_in_use']) if stats and 'peak_bytes_in_use' in stats else None
