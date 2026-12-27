"""Where the limiter acts in every step: a derivative against differences (T401).

    python3 .../evidence/derivative/limited_gas.py OUT.json

The gas of gates/G3/review/vacuum.py, pulled apart at a speed that is the parameter,
as gates/G3/review/gradient.py has it, but by core/grad.py: the run chooses its steps
and every difference takes them from its record. Once at a speed at which the limiter
never acts and once where it acts in every step. The number is the sum over the box
of the square of the density at the end.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 4))
sys.path[:0] = [REPO, os.path.join(HERE, '..', '..', 'gates', 'G3', 'review')]

import jax                                                             # noqa: E402

from apollo.core import backend, driver, grad                          # noqa: E402
from apollo.io import provenance                                       # noqa: E402
import vacuum                                                          # noqa: E402

jnp = backend.get('jax')


def main():
    d, _ = vacuum.problem(1)
    x = jnp.asarray(np.asarray(d.x))
    weight, V = jnp.asarray(np.asarray(d.cub_w * d.J)), jnp.asarray(np.asarray(d.V))

    def make(p):
        v = p[0] * jnp.tanh((x - 5) / vacuum.WIDTH)
        return vacuum.GAS, jnp.stack([jnp.ones_like(x), v, 0 * x, 0 * x, 1 + 0.5 * v ** 2], axis=-1)

    def number(u):
        return (weight * (V @ u[..., :1]) ** 2).sum()
    rows = []
    for speed in (0.2, 4.0):
        p = np.array([speed])
        frames = list(driver.run(d, *jax.jit(make)(p), driver.TimeLoop(times=(0.0, vacuum.END))))
        run = grad.Run(d, make, grad.held(frames), chunk=8)
        for u, du, limited in run.forward(p):
            pass
        forward = float(jax.jvp(number, (u,), (du[0],))[1])
        _, back = run.reverse(p, lambda i, u: number(u) if i else 0.0)
        apart = {}
        for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            up, down = (float(number(list(run.states(p * (1 + s * h)))[-1][0])) for s in (1, -1))
            apart[f'{h:g}'] = abs((up - down) / (2 * h * speed) / forward - 1)
        rows.append(dict(speed=speed, steps=list(run.record.steps), limited=limited, forward=forward,
                         reverse_against_forward=abs(float(back[0]) / forward - 1),
                         differences_against_forward=apart))
        print(json.dumps(rows[-1]), flush=True)
    block = provenance.gather({'case': 'the gas of gates/G3/review/vacuum.py'}, u)
    with open(sys.argv[1], 'w') as fh:
        json.dump(dict(provenance=block, rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
