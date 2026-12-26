"""Gate G3 review: what Milestone 4 will meet when it differentiates the loop of Milestone 3.

    python3 specs/001-accelerated-differentiable-core/gates/G3/review/gradient.py derivative OUT.json
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/gradient.py count OUT.json
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/gradient.py tape OUT.json [STEPS ...]
    python3 specs/001-accelerated-differentiable-core/gates/G3/review/gradient.py forward OUT.json [STEPS]

Nothing here is Milestone 4's work. It asks four questions of the driver as it
stands, so that the tasks of that milestone can be written against measurements.

`derivative`: the gas of vacuum.py, torn apart at a speed that is the parameter.
The loop is the driver's own compiled one (`driver.frame_loop`), with a fixed
number of steps, and what is differentiated is the sum over the box of the
square of the density at the end. The derivative with respect to the speed is
taken three ways: forward mode, reverse mode, and central differences at five
step sizes. Once at a speed so small that the limiter never acts, and once at
the speed of vacuum.py, where it acts in every step; and there with the limiter
as it is and with a continuous one (threshold.py). It reports the three and how
far they are apart.

`count`: the same gas and the same number, with the frame cut into 40 steps,
into 41 and into 80. The driver chooses the number of steps of a frame from the
state, so a parameter can change it by one, and then the number at the end
changes by the first of these differences without the parameter having done
anything else. Divided by twice a step in the parameter, that is what a central
difference across such a change is wrong by.

`tape`: the formation deck. The reverse-mode derivative of a number at the end
of n steps of the driver's loop with respect to the whole state at their start
is compiled, not run, for several n, and XLA is asked what memory the compiled
program needs, as `apollo estimate` asks of the forward loop. The slope over n
is what one step adds to the tape.

`forward`: the formation deck again. A forward-mode derivative of the state
after n steps, along one direction of the state at their start, is compiled and
run beside the loop alone: what memory XLA names for each, and the time of
each, the least of three runs taken in turn. On a machine that is doing other
things the two times are not timings, and their ratio is still worth having.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))
sys.path.insert(0, HERE)

import jax                                                             # noqa: E402

from apollo.config import problem as problems                         # noqa: E402
from apollo.core import backend, driver, limiter                      # noqa: E402
from apollo.verify import independence                                # noqa: E402
import threshold                                                      # noqa: E402
import vacuum                                                         # noqa: E402

jnp = backend.get('jax')


def derivative(out):
    d, _ = vacuum.problem(1)
    x = jnp.asarray(np.asarray(d.x))
    weight = jnp.asarray(np.asarray(d.cub_w * d.J))
    V = jnp.asarray(np.asarray(d.V))
    rows = []
    for label, speed, steps, factor in (('the limiter never acts', 0.2, 40, threshold.AS_IT_IS),
                                        ('the limiter as it is', 4.0, 40, threshold.AS_IT_IS),
                                        ('a continuous limiter', 4.0, 40, threshold.continuous)):
        limiter._factor = factor
        for cached in (driver._limited, driver._last_sound, driver._positive):
            cached.cache_clear()
        loop = driver.TimeLoop(times=(0.0, vacuum.END))
        advance = driver.frame_loop(vacuum.GAS, loop, steps)
        dt = vacuum.END / steps

        def start(a):
            v = a * jnp.tanh((x - 5) / vacuum.WIDTH)
            return jnp.stack([jnp.ones_like(x), v, jnp.zeros_like(x), jnp.zeros_like(x),
                              0.4 / 0.4 + 0.5 * v ** 2], axis=-1)

        def end(a):
            return advance(d, vacuum.GAS, start(a), 0.0, dt, dt)

        def number(a):
            u, _ = end(a)
            return (weight * (V @ u[..., :1]) ** 2).sum()

        a = jnp.asarray(speed)
        u, count = end(a)
        forward = float(jax.jvp(number, (a,), (jnp.ones_like(a),))[1])
        reverse = float(jax.grad(number)(a))
        differences = {}
        for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            up, down = float(number(a * (1 + h))), float(number(a * (1 - h)))
            differences[f'{h:g}'] = (up - down) / (2 * h * speed)
        row = {'case': label, 'speed': speed, 'steps': steps, 'limited': int(count),
               'finite': bool(np.isfinite(np.asarray(u)).all()),
               'least_density': float(np.asarray(u)[..., 0].min()), 'number': float(number(a)),
               'forward': forward, 'reverse': reverse,
               'reverse_against_forward': abs(reverse / forward - 1),
               'central_differences': differences,
               'differences_against_forward': {k: abs(v / forward - 1) for k, v in differences.items()}}
        rows.append(row)
        print(json.dumps(row), flush=True)
        with open(out, 'w') as fh:
            json.dump({'jax': jax.__version__, 'rows': rows}, fh, indent=1)
    limiter._factor = threshold.AS_IT_IS


def count(out):
    d, _ = vacuum.problem(1)
    x = jnp.asarray(np.asarray(d.x))
    weight = jnp.asarray(np.asarray(d.cub_w * d.J))
    V = jnp.asarray(np.asarray(d.V))
    rows = []
    for label, speed in (('the limiter never acts', 0.2), ('the limiter as it is', 4.0)):
        loop = driver.TimeLoop(times=(0.0, vacuum.END))
        v = speed * jnp.tanh((x - 5) / vacuum.WIDTH)
        u0 = jnp.stack([jnp.ones_like(x), v, jnp.zeros_like(x), jnp.zeros_like(x), 1.0 + 0.5 * v ** 2], axis=-1)
        numbers = {}
        for steps in (40, 41, 80):
            dt = vacuum.END / steps
            u, _ = driver.frame_loop(vacuum.GAS, loop, steps)(d, vacuum.GAS, u0, 0.0, dt, dt)
            numbers[steps] = float((weight * (V @ u[..., :1]) ** 2).sum())
        row = {'case': label, 'speed': speed, 'number': {str(k): v for k, v in numbers.items()},
               'one_step_more_changes_it_by': abs(numbers[41] / numbers[40] - 1),
               'twice_the_steps_change_it_by': abs(numbers[80] / numbers[40] - 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(out, 'w') as fh:
        json.dump({'jax': jax.__version__, 'rows': rows}, fh, indent=1)


def forward(out, steps):
    import time
    c, meshes = independence.configuration('formation')
    p = problems.build(c, meshes)
    t0 = p.loop.times[0]
    u = jnp.asarray(p.u0)
    dt = 1e-12
    direction = jnp.asarray(np.random.default_rng(0).standard_normal(u.shape)) * jnp.abs(u).max(axis=(0, 1))
    advance = driver.frame_loop(p.system, p.loop, steps)

    def end(v):
        w = advance(p.disc, p.system, v, t0, dt, dt)
        return w[0] if isinstance(w, tuple) else w
    programs = {'the loop alone': jax.jit(end),
                'with one forward-mode derivative': jax.jit(lambda v: jax.jvp(end, (v,), (direction,)))}
    said = {'jax': jax.__version__, 'deck': 'formation', 'triangles': int(u.shape[0]), 'steps': steps,
            'device': str(next(iter(u.devices()))), 'state_bytes': int(np.asarray(u).nbytes), 'rows': {}}
    for name, f in programs.items():
        m = f.lower(u).compile().memory_analysis()
        said['rows'][name] = {'temporaries_bytes': int(m.temp_size_in_bytes), 'seconds': []}
        jax.block_until_ready(f(u))
    for _ in range(3):
        for name, f in programs.items():
            start = time.perf_counter()
            jax.block_until_ready(f(u))
            said['rows'][name]['seconds'].append(time.perf_counter() - start)
    a, b = (said['rows'][n] for n in programs)
    said['time_ratio'] = min(b['seconds']) / min(a['seconds'])
    said['memory_ratio'] = b['temporaries_bytes'] / a['temporaries_bytes']
    print(json.dumps(said), flush=True)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)


def tape(out, counts):
    c, meshes = independence.configuration('formation')
    p = problems.build(c, meshes)
    t0 = p.loop.times[0]
    u = jnp.asarray(p.u0)
    dt = 1e-12
    state = int(np.asarray(u).nbytes)
    rows = []
    for n in counts:
        advance = driver.frame_loop(p.system, p.loop, n)

        def number(v):
            w = advance(p.disc, p.system, v, t0, dt, dt)
            w = w[0] if isinstance(w, tuple) else w
            return (w[..., 15] ** 2).sum()
        said = {'steps': n, 'state_bytes': state}
        for name, f in (('forward', jax.jit(number)), ('reverse', jax.jit(jax.grad(number)))):
            m = f.lower(u).compile().memory_analysis()
            said[name] = {'temporaries_bytes': int(m.temp_size_in_bytes),
                          'arguments_bytes': int(m.argument_size_in_bytes),
                          'output_bytes': int(m.output_size_in_bytes)}
        rows.append(said)
        print(json.dumps(said), flush=True)
        with open(out, 'w') as fh:
            json.dump({'jax': jax.__version__, 'deck': 'formation', 'triangles': int(u.shape[0]),
                       'device': str(next(iter(u.devices()))), 'rows': rows}, fh, indent=1)
    if len(rows) > 1:
        a, b = rows[0], rows[-1]
        each = (b['reverse']['temporaries_bytes'] - a['reverse']['temporaries_bytes']) / (b['steps'] - a['steps'])
        print(f'one step adds {each / 1e6:.1f} MB to the tape: {each / state:.1f} states')


if __name__ == '__main__':
    what, out, *rest = sys.argv[1:]
    if what == 'derivative':
        derivative(out)
    elif what == 'count':
        count(out)
    elif what == 'forward':
        forward(out, int(rest[0]) if rest else 3)
    else:
        tape(out, [int(s) for s in rest] or [1, 2, 4])
