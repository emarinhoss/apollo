"""Least squares with an honest uncertainty.

    found = fit(model, start, data, sigma, resolution=...)

minimises the sum of ((model - data) / sigma)^2 by the method of Levenberg and
Marquardt. `model(values)` gives `.predicted` and `.slope` (runs.Model does), and may
raise driver.RunFailure at values it cannot run.

It ends when the step that the linear problem still asks for would move the answer by
less than `within` of a standard deviation, or change the predictions by less than
`resolution`, a vector in the units of the data or one number: what one step more or
fewer in the run does to them (Model.one_step_more) is the least that means anything.
A fit that ends for any other reason says so in `reason` and has `converged` False.

The covariance is that of the linear problem at the minimum, (J^T J)^-1 with J over
sigma. It is as good as `sigma`, one standard deviation of each datum, errors taken
as independent. With `sigma=None` the data have one unknown sigma, which is taken
from the residuals; `chi2` is then their sum of squares.

What the data do not say is not reported. `scale` is, for each parameter, how far off
the value could plausibly be: with no other guide, its starting value. A parameter
whose standard deviation, whatever the others are, is more than `most` of its scale is
not identified, and neither is one that has a share of a direction the predictions do
not depend on at all. It gets no value, NaN, and `identified` False; what is reported
of the others allows for not knowing it.
"""

import dataclasses

import numpy as np

from apollo.core import driver

SHARE = 1e-6        # of a direction nothing depends on, that makes a parameter part of it


@dataclasses.dataclass(frozen=True)
class Fit:
    names: tuple
    values: np.ndarray          # NaN where not identified
    sigma: np.ndarray           # one standard deviation; NaN where not identified
    covariance: np.ndarray      # NaN in the rows and columns of what is not identified
    identified: tuple
    chi2: float
    freedom: int                # the number of data less that of the directions they were moved along
    converged: bool
    reason: str
    path: tuple                 # the values accepted, the start among them
    evaluations: int
    limited: int                # by the limiter, over every evaluation of the fit
    limited_at_the_end: int
    residuals: np.ndarray       # model less data, in the units of the data
    slope: np.ndarray           # of the model at the end, [data, parameters]
    at: np.ndarray              # where the search ended, whatever is identified: not a result

    def __str__(self):
        rows = [f'{n} = {v:.6g} +- {s:.2g}' if ok else f'{n}: not identified by these data'
                for n, v, s, ok in zip(self.names, self.values, self.sigma, self.identified)]
        return '; '.join(rows + [f'chi2 = {self.chi2:.4g} for {self.freedom} degrees of freedom', self.reason])


def _directions(J, scale):
    """(singular values, directions as rows) of J with each column times its scale, those
    that the arithmetic can tell from none; and the directions that it cannot."""
    _, s, V = np.linalg.svd(J * scale, full_matrices=False)
    there = s > 1e3 * np.finfo(float).eps * max(s[0], np.finfo(float).tiny)
    return s[there], V[there], V[~there]


def covariance(J, scale, most=1.0):
    """(covariance, which parameters are identified) from J over sigma."""
    J, scale = np.asarray(J, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    s, V, none = _directions(J, scale)
    half = V.T / s * scale[:, None]
    C = half @ half.T
    identified = (np.sqrt(np.diag(C)) <= most * scale) & ~(np.abs(none) > SHARE).any(axis=0)
    C[~identified], C[:, ~identified] = np.nan, np.nan
    return C, identified


def fit(model, start, data, sigma=None, resolution=0.0, names=None, scale=None, most=1.0, within=0.01,
        evaluations=40):
    data, at = np.asarray(data, dtype=np.float64), np.asarray(start, dtype=np.float64)
    names = tuple(names or (f'p{k}' for k in range(len(at))))
    scale = np.abs(at) if scale is None else np.asarray(scale, dtype=np.float64)
    if data.ndim != 1 or len(data) < len(at) or len(names) != len(at):
        raise ValueError(f'{len(at)} parameters called {names} need at least as many data, got {data.shape}')
    if not (np.isfinite(data).all() and np.isfinite(at).all() and np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError('data and start have to be finite, and every scale finite and above 0: give `scale` '
                         'for a parameter that starts from 0')
    if sigma is not None and not (np.isfinite(sigma) & (np.asarray(sigma) > 0)).all():
        raise ValueError('every sigma has to be finite and above 0')
    weight = np.broadcast_to(1.0 if sigma is None else 1 / np.asarray(sigma, dtype=np.float64), data.shape)
    enough = np.linalg.norm(np.broadcast_to(resolution, data.shape) * weight)
    enough = max(enough, 1e-13 * np.linalg.norm(data * weight))         # nor finer than the arithmetic
    count = limited = 0

    def ask(values):
        nonlocal count, limited
        count += 1
        seen = model(values)
        limited += getattr(seen, 'limited', 0)
        r, J = (seen.predicted - data) * weight, seen.slope * weight[:, None]
        if not (np.isfinite(r).all() and np.isfinite(J).all()):
            raise driver.RunFailure('the prediction or its slope is not finite')
        return r, J, getattr(seen, 'limited', 0)

    (r, J, last), path, damping = ask(at), [at], 0.0     # undamped as long as that works
    while True:
        s, V, _ = _directions(J, scale)
        one = 1.0 if sigma is not None else np.linalg.norm(r) / max(len(r) - len(s), 1) ** 0.5
        U = (J * scale) @ V.T / s
        left = U.T @ r                                          # what the linear problem would still remove
        # along a direction in which a sigma is more than its scale there is nothing to go after
        weak = (one / most) ** 2
        if np.linalg.norm(left * s ** 2 / (s ** 2 + weak)) <= max(enough, within * one):
            converged, reason = True, 'converged: a further step is less than a sigma or the run resolves'
            break
        if count >= evaluations:
            converged, reason = False, f'stopped after {count} evaluations without converging'
            break
        step = -(V.T @ (s * left / (s ** 2 + weak + damping * s[0] ** 2))) * scale
        try:
            new = ask(at + step)
        except driver.RunFailure as e:
            new, why = None, str(e)
        if new is not None and new[0] @ new[0] < r @ r:
            at, (r, J, last), damping = at + step, new, damping / 10 if damping > 1e-9 else 0.0
            path.append(at)
            continue
        damping = max(10 * damping, 1e-3)
        if damping > 1e6:
            converged, reason = False, 'no step makes the sum of squares smaller' + (
                f'; the last could not be run: {why}' if new is None else '')
            break
    chi2 = float(r @ r)
    slope = J / weight[:, None]
    if sigma is None:
        J = J / max((chi2 / max(len(r) - len(s), 1)) ** 0.5, np.finfo(float).tiny)
    C, identified = covariance(J, scale, most)
    freedom = len(r) - len(s)
    return Fit(names=names, values=np.where(identified, at, np.nan), sigma=np.sqrt(np.diag(C)), covariance=C,
               identified=tuple(bool(i) for i in identified), chi2=chi2, freedom=freedom, converged=converged,
               reason=reason, path=tuple(path), evaluations=count, limited=limited, limited_at_the_end=last,
               residuals=r / weight, slope=slope, at=at)
