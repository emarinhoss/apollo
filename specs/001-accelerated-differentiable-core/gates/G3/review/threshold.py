"""Gate G3 review: the limiter's step at its threshold, and what it does to a run.

    python3 specs/001-accelerated-differentiable-core/gates/G3/review/threshold.py OUT.json [STEPS ...]

`limiter._factor` acts where the least value of an element is below FRACTION of
its mean, and then scales it up to 1.01 FRACTION of the mean: "a little beyond,
so that its own round-off does not make it act again". So the limited state is
not a continuous function of the state. An element whose least value is one
rounding unit above the threshold is left as it is, and one a rounding unit
below is moved by 1e-5 of its distance from the mean.

Part 1 shows that step on one element, by the limiter's own function.

Part 2 asks what it is worth in a run. The milestone measured what one rounding
unit at the start does to the steep-edge case `gap` (apollo/verify/
independence.py, `rounding`): 1.7e-9 of a component's size after 33 steps, and
it reads the differences between two devices against that. Here the same
measurement is made twice, with the limiter as it is and with the same limiter
scaling to FRACTION itself, which is continuous. Nothing else differs: the
second form is put in place of `limiter._factor` in this process, and no file
of the core is changed. The count of scalings is reported for both, since the
margin was put there for the count.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *['..'] * 5)))

from apollo.config import problem as problems                         # noqa: E402
from apollo.core import backend, driver, limiter, timestep            # noqa: E402
from apollo.verify import independence                                # noqa: E402

AS_IT_IS = limiter._factor


def continuous(least, mean, sound, xp):
    """As limiter._factor, scaling to FRACTION of the mean and not beyond."""
    low = sound & (least < limiter.FRACTION * mean)
    gap = xp.where(low, mean - least, 1.0)
    return xp.where(low, (1 - limiter.FRACTION) * xp.where(low, mean, 0.0) / gap, 1.0)


def step_on_one_element():
    """The factor either side of the threshold, by the limiter's own function."""
    mean = np.array([[1.0]])
    at = limiter.FRACTION * mean
    rows = []
    for name, f in (('as it is', AS_IT_IS), ('continuous', continuous)):
        above, below = (float(f(v, mean, np.array([[True]]), np)[0, 0])
                        for v in (at, np.nextafter(at, 0.0)))
        rows.append({'limiter': name, 'factor_at_the_threshold': above,
                     'factor_one_rounding_unit_below': below, 'step': above - below})
    return rows


def run(name, steps, factor, perturbed):
    """The end of `steps` steps of one compiled loop, and how often it scaled."""
    limiter._factor = factor
    for cached in (driver._limited, driver._last_sound, driver._positive):
        cached.cache_clear()
    jnp = backend.get('jax')
    c, meshes = independence.configuration(name)
    p = problems.build(c, meshes)
    t0 = p.loop.times[0]
    u = jnp.asarray(independence.members(p, 2)[1])
    dt = p.loop.safety * float(timestep.bound(p.disc, u, t0, p.system, p.loop.cfl))
    if perturbed:
        u = u * (1 + 2e-16 * np.random.default_rng(9).choice([-1, 1], u.shape))
    out = driver.frame_loop(p.system, p.loop, steps)(p.disc, p.system, u, t0, dt, dt)
    return p, np.asarray(out[0]), int(out[1])


def main():
    out = sys.argv[1]
    counts = [int(s) for s in sys.argv[2:]] or [8, 33]
    said = {'one_element': step_on_one_element(), 'runs': []}
    for r in said['one_element']:
        print(json.dumps(r), flush=True)
    for name in ('gap',):
        for steps in counts:
            for label, factor in (('as it is', AS_IT_IS), ('continuous', continuous)):
                p, a, n = run(name, steps, factor, False)
                _, b, m = run(name, steps, factor, True)
                row = {'case': name, 'steps': steps, 'limiter': label, 'limited': [n, m],
                       'over_the_size': independence.difference(p.system, b, a)[1],
                       'finite': bool(np.isfinite(a).all() and np.isfinite(b).all())}
                said['runs'].append(row)
                print(json.dumps(row), flush=True)
                import jax
                said['jax'] = jax.__version__
                with open(out, 'w') as fh:
                    json.dump(said, fh, indent=1)
    limiter._factor = AS_IT_IS


if __name__ == '__main__':
    main()
