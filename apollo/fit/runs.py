"""A run as a function of its parameters: what it predicts, and the slope of that.

    model = Model(disc, make, loop, observe)        # make(values) -> (system, u0)
    seen = model(values)                            # seen.predicted, seen.slope, seen.limited

`observe(index, u)` gives the numbers that are compared with data at frame `index`,
0 being the start, as a vector that may be empty. One forward pass gives the
prediction and its slope together (core/grad.py).

The steps are held over a whole fit, so that what is minimised is one smooth
function: those of a run at the first values asked for. Where the state at a frame
no longer allows its step the run is made again at the values at hand, and its
steps are held from there on; `model.runs` and `model.passes` count both. How much
a prediction depends on the number of steps is `model.one_step_more(values)`: no
fit is to be carried further than that.
"""

import dataclasses
from typing import Any, NamedTuple

import numpy as np

from apollo.core import backend, driver, grad, timestep


# measured on the formation deck (gates/G3.md, 3.10; notes/T401.md): a forward pass takes
# this many times the run for each parameter, and gives the prediction with the slope
PASS = 1.9


def cost(run_seconds, parameters, evaluations):
    """The seconds of a fit, named before it: the run whose steps are held, a run with
    one step more for the resolution, and the forward passes."""
    return run_seconds * (3 + PASS * parameters * evaluations)


class Seen(NamedTuple):
    predicted: Any      # [number of data]
    slope: Any          # [number of data, number of values]
    limited: int        # how often the limiter acted


class Model:
    """`watch(index, u, limited)`, if given, is asked at every frame of every run made here,
    forward passes included, and `watched` keeps what it said: one (what the run was for,
    its values, [answer per frame]) for each run, in order."""

    def __init__(self, disc, make, loop, observe, watch=None):
        self.watch, self.watched = watch, []
        self.disc, self.make, self.loop, self.observe = disc, make, loop, observe
        self.runs = self.passes = self.refusals = 0       # refusals: in the runs whose steps were held
        self._run = grad.Run(disc, make, None)
        self.jnp = backend.get('jax')
        self._looks = {}

    def _look(self, index):
        """(u, du) -> (what is seen at a frame, its slope), compiled."""
        import jax

        def look(u, du):
            def at(v):
                return self.jnp.ravel(self.observe(index, v))
            return at(u), jax.vmap(lambda d: jax.jvp(at, (u,), (d,))[1], out_axes=-1)(du)
        return self._looks.setdefault(index, jax.jit(look))

    def hold(self, values):
        """Make the run at these values and keep its steps."""
        system, u = self.make(self.jnp.asarray(values))
        frames = list(driver.run(self.disc, system, u, self.loop))
        self._run.record = grad.held(frames)
        self.runs += 1
        self.refusals += sum(f.refusals for f in frames)
        self._say('the run whose steps are held', values, [(f.u, f.limited) for f in frames])

    def _say(self, what, values, states):
        if self.watch:
            self.watched.append((what, np.asarray(values).tolist(),
                                 [self.watch(i, u, n) for i, (u, n) in enumerate(states)]))

    @property
    def record(self):
        return self._run.record

    def _allowed(self, values, states):
        """Whether every frame's state is finite and allows the steps on both sides of it."""
        system, _ = self._run._start(self.jnp.asarray(values))
        cfl = timestep.default_cfl(self.disc.order) if self.loop.cfl is None else self.loop.cfl
        dt = self.record.dt
        for i, u in enumerate(states):
            t = self.loop.times[i]
            bound = float(driver._bound()(self.disc, u, t, system, cfl))
            if not bound >= max(dt[max(i - 1, 0)], dt[min(i, len(dt) - 1)]) * (1 - 1e-12):
                return False                                    # a NaN is not a bound either
        return self.loop.fixed_dt is None or bool(self.jnp.isfinite(u).all())

    def __call__(self, values):
        values = np.asarray(values, dtype=np.float64)
        fresh = self.record is None
        while True:
            if fresh:
                self.hold(values)
            states, predicted, slope, limited, counts = [], [], [], 0, []
            self.passes += 1
            for i, (u, du, n) in enumerate(self._run.forward(values)):
                states.append(u)
                limited += n
                counts.append(n)
                said, along = self._look(i)(u, du)
                predicted.append(np.asarray(said))
                slope.append(np.asarray(along))
            self._say('a forward pass', values, zip(states, counts))
            if fresh or self._allowed(values, states):
                return Seen(np.concatenate(predicted), np.concatenate(slope), limited)
            fresh = True

    def predict(self, values, record=None, what='a run with the held steps'):
        """The prediction alone, with the held steps or those of `record`."""
        if self.record is None:
            self.hold(values)
        run = self._run if record is None else grad.Run(self.disc, self.make, record)
        states = list(run.states(np.asarray(values, dtype=np.float64)))
        self._say(what, values, states)
        return np.concatenate([np.ravel(np.asarray(self.observe(i, u))) for i, (u, _) in enumerate(states)])

    def one_step_more(self, values):
        """The change of each prediction when every frame takes one step more."""
        here = self.predict(values)
        r = self.record
        dt = tuple(d * (n - 1) + e for d, e, n in zip(r.dt, r.last_dt, r.steps))     # of the frame
        dt = tuple(d / (n + 1) for d, n in zip(dt, r.steps))
        return self.predict(values, dataclasses.replace(
            r, steps=tuple(n + 1 for n in r.steps), dt=dt, last_dt=dt),
            what='a run with one step more in every frame') - here
