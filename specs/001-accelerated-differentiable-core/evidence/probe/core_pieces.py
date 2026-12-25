#!/usr/bin/env python3
"""Where one right-hand side of the real core spends its time on this device.

    python3 core_pieces.py --out results/<device>-core-pieces.json
    python3 core_pieces.py --root CHECKOUT --decks pulse --out FILE

The core's operator (`apollo/core/dg.py`, `Cubature.rhs`) is taken apart at
the seams its own source has: to the cubature points, the volume fluxes, their
products with the basis gradients, the sources, to the edge points, the states
across each edge, the numerical flux, and the lift with the inverse mass
matrix. Each piece is timed alone inside a compiled loop, on arrays that the
pieces before it made, and so is the whole. The state is the one the deck
reaches after a few steps, so that no component is still at its initial zero.

Two things are also timed in other forms. Every product of an element matrix
with the state, as a sum over the columns of the matrix, each term an
elementwise product. And the sources, twice: added up component by component
before they are put into one array over the whole state, where the core has
each source make such an array and adds the arrays; and with the components
kept apart, the component as the first index and not the last, until the
product with the element matrix has been taken. And the core's own lines,
unchanged, with every `stack` and `concatenate` given arrays that are finished
before they are put together. And the whole operator with the component
first: everything the physics makes (fluxes, numerical flux, sources) is put
together as [Neq, K, points], every product is taken in that layout, and one
transposition at the end gives the state's own [K, Np, Neq]; once with the
state still read as the core holds it, and once with the state transposed on
the way in as well, so that nothing between the two transpositions has the
component last; and that second one also with its products taken by columns.
No line of the physics is different in any of them: it is handed a namespace
whose `stack` puts the components first, and, in the second, a state that
answers `q[..., i]` from an array held the other way round. All are
candidates. The core uses none of them.

A row is to be trusted when its piece ends as it does in the operator, in a
product or a gather. `volume fluxes`, `numerical flux` and the sources added
up with no product end in an array that is put together from its components
and goes straight into the loop's sum, and the compiler may then never make
that array: those rows are lower bounds, and the rows `with their products`,
`with the lift` and `and its product` are there because of it. The pieces do
not add up to the whole either, in any form: what the compiler joins into one
kernel depends on what stands next to it. A statement about the operator
rests on a row of the whole operator.

The checks come before any time is taken, and nothing is timed without them:
the pieces put together give `Cubature.rhs`, and they give it with each of
the other forms too, to 1e-12 of the size of the terms of each component. That size
is the operator with the absolute value of every term in it. The difference
over the largest value of the right-hand side itself is recorded beside it,
and has no bound: where terms cancel it is round-off over what is left.

How a time is taken. The piece is called n times in one compiled loop. Each
call multiplies the time and every array the piece is given by 1 + c, and c is
1e-300 times the sum of what the call before returned, so that a call cannot
start before the last has finished and nothing that depends on the state or
the time can be dropped or moved out of the loop. The compiler does move out
what it can: with only its first array multiplied, the antenna, which reads
the time and not the state, cost 0.0000 ms on a CPU. What depends on the mesh
alone is still moved out, as it is in a run. The row `the loop alone` is that
multiplication and that sum with no piece between them, on the state: what
the method itself costs for one array. It is not subtracted.

A step is timed as well, and that is the figure a run is made of. The
driver's own compiled loop (`apollo/core/driver.py`, the one a run and
`python3 -m apollo estimate` use) is compiled afresh with one of the forms
standing where it calls `Cubature.rhs`, and its steps are timed from the same
state: the rows `a step in the driver's loop`. The row for the core's own form
is to be compared with what `estimate` reports on the same device. A form is
counted as it is traced, and a loop that was compiled without it is refused.

The last line is `PIECES DONE <file>` or `PIECES FAILED <why>`.
"""

import argparse
import functools
import hashlib
import json
import math
import operator
import os
import platform
import subprocess
import sys
import tempfile
import time

DECKS = {
    'formation': 'examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation/formation.pin',
    'pulse': 'examples/unstructuredDG/maxwell/circularPulse/circularPulse.pin',
}
_FORMATION = 'examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation'
_PULSE = 'examples/unstructuredDG/maxwell/circularPulse'
# Added for T306, which has to know whether what gains on the formation deck and
# loses on the pulse deck goes by the size, by the components or by the sources:
# the two-fluid system on the pulse deck's mesh, Maxwell alone on the formation
# deck's, and the formation deck without its sources. Each is made from the
# committed configuration of its deck: (configuration, mesh folder, changes).
VARIANTS = {
    'formation-small': (_FORMATION, _PULSE, {'mesh': 'square.msh'}),
    'maxwell-large': (_PULSE, _FORMATION, {'mesh': 'disc.msh'}),
    'formation-no-sources': (_FORMATION, _FORMATION, {'sources': []}),
}
BOUND = 1e-12        # of the size of a component's terms
WARM_STEPS = 20


class Failed(Exception):
    pass


def device_info(jax, np, root):
    dev = jax.devices()[0]
    info = dict(jax=jax.__version__, numpy=np.__version__, backend=jax.default_backend(),
                device=str(dev), device_kind=getattr(dev, 'device_kind', 'unknown'),
                x64=bool(jax.config.jax_enable_x64), python=platform.python_version(),
                cores=len(os.sched_getaffinity(0)), xla_flags=os.environ.get('XLA_FLAGS', ''))
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                info['cpu'] = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
        if q.returncode == 0:
            info['nvidia_smi'] = q.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    info['repo_commit'] = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'],
                                         capture_output=True, text=True).stdout.strip()
    with open(os.path.abspath(__file__), 'rb') as fh:     # this file may be newer than the checkout
        info['this_file_sha256'] = hashlib.sha256(fh.read()).hexdigest()
    info['date_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    info['command'] = ' '.join(sys.argv)
    return info


def deck_of(root, name, work):
    """(source, mesh folder) of a deck or of a variant, which is written to `work`."""
    if name in DECKS:
        return os.path.join(root, DECKS[name]), None
    folder, meshes, changes = VARIANTS[name]
    path = next(os.path.join(root, folder, f) for f in ('formation.json', 'circularPulse.json')
                if os.path.isfile(os.path.join(root, folder, f)))
    with open(path) as fh:
        c = dict(json.load(fh), **changes)
    source = os.path.join(work, name + '.json')
    with open(source, 'w') as fh:
        json.dump(c, fh)
    return source, os.path.join(root, meshes)


def measure(root, names, seconds, repeats, out, checks_only=False, steps_only=False):
    sys.path.insert(0, root)
    import numpy as np
    from apollo.core import backend, driver, timestep
    from apollo.core.physics import twofluid
    from apollo.tools import runs
    jnp = backend.get('jax')
    import jax

    # ---- the two forms of a product: m [A, B] with a [K, B, E] -> [K, A, E]
    def by_matmul(m, a):
        return jnp.matmul(m, a)                       # as apollo/core/dg.py writes it

    def by_columns(m, a):
        return functools.reduce(operator.add, [m[None, :, j, None] * a[:, j, None, :]
                                               for j in range(m.shape[1])])

    # ---- the pieces, each with the lines of Cubature.rhs that it is
    def to_cubature(d, s, t, mm, u):
        return mm(d.V, u)

    def volume_flux(d, s, t, mm, q):
        return d._flux(q, s, jnp)

    def volume_products(d, s, t, mm, f, g):
        jrx, jry, jsx, jsy = d.metric
        return (mm(d.Dr.T, d.cub_w * (jrx * f + jry * g))
                + mm(d.Ds.T, d.cub_w * (jsx * f + jsy * g)))

    def sources(d, s, t, mm, q):
        total = sum(x.source(q, d.cub_x, d.cub_y, t, jnp) for x in s.sources)
        return mm(d.V.T, d.cub_w * d.J * total)

    class ByComponent:
        """What sources add, as {component: value}: not yet an array over the state."""

        def __init__(self, values):
            self.values = dict(values)

        def __add__(self, other):
            if isinstance(other, ByComponent):
                merged = dict(self.values)
                for c, v in other.values.items():
                    merged[c] = merged[c] + v if c in merged else v
                return ByComponent(merged)
            if isinstance(other, int) and other == 0:     # sum() starts from 0
                return self
            raise Failed('a source did not go through twofluid._place')

        __radd__ = __add__

    def added_by_component(d, s, t, q):
        """[what the sources add to component c, over [K, Nc]] for every c."""
        place = twofluid._place
        twofluid._place = lambda q, values, xp: ByComponent(values)
        try:
            total = sum(x.source(q, d.cub_x, d.cub_y, t, jnp) for x in s.sources)
        finally:
            twofluid._place = place
        if not isinstance(total, ByComponent):
            raise Failed('a source did not go through twofluid._place')
        zero = jnp.zeros_like(q[..., 0])
        return [zero + total.values.get(c, 0.0) for c in range(q.shape[-1])]

    def sources_by_component(d, s, t, mm, q, product=True):
        """The same sources, added up component by component and only then put
        into one array over the whole state. In the core each source makes
        such an array, zero in most components, and the arrays are added."""
        total = jnp.stack(added_by_component(d, s, t, q), axis=-1)
        return mm(d.V.T, d.cub_w * d.J * total) if product else total

    def sources_component_first(d, s, t, mm, q):
        """The same sources once more, with the components kept apart until
        the product has been taken: they are put together as [Neq, K, Nc], the
        component first and not last, that goes into the product, and only
        its result is turned into the state's own [K, Np, Neq]."""
        w = (d.cub_w * d.J)[..., 0]                                   # [K, Nc]
        rows = jnp.stack([v * w for v in added_by_component(d, s, t, q)], axis=0)
        return jnp.moveaxis(jnp.matmul(rows, d.V), 0, -1)

    def to_edges(d, s, t, mm, u):
        return mm(d.interp, u)

    def across(d, s, t, mm, inner):
        return d._outer_traces(inner, t, s, jnp)

    def numerical_flux(d, s, t, mm, inner, outer):
        return d._numerical_flux(inner, outer, s, jnp)

    def lift_and_mass(d, s, t, mm, r, flux):
        return mm(d.inv_mass, r - mm(d.interp.T, d.edge_w * flux)) / d.J

    def together(d, s, t, mm, u, src=sources):
        q = to_cubature(d, s, t, mm, u)
        r = volume_products(d, s, t, mm, *volume_flux(d, s, t, mm, q))
        if s.sources:
            r = r + src(d, s, t, mm, q)
        inner = to_edges(d, s, t, mm, u)
        flux = numerical_flux(d, s, t, mm, inner, across(d, s, t, mm, inner))
        return lift_and_mass(d, s, t, mm, r, flux)

    def the_core(d, s, t, mm, u):
        return d.rhs(u, t, s)

    def flux_and_products(d, s, t, mm, q):
        return volume_products(d, s, t, mm, *volume_flux(d, s, t, mm, q))

    def flux_and_lift(d, s, t, mm, inner, outer, r):
        return lift_and_mass(d, s, t, mm, r, numerical_flux(d, s, t, mm, inner, outer))

    class First:
        """jax.numpy as the physics is handed it, except that `stack`, which
        the fluxes and the sources of these decks call once each, over the
        components, puts the components first. Physics that put a state
        together in another way would come out in the wrong layout, and the
        check against Cubature.rhs, which every form passes before it is
        timed, is what would say so."""

        def __getattr__(self, name):
            return getattr(jnp, name)

        @staticmethod
        def stack(arrays, axis):
            return jnp.stack(arrays, axis=0)

    first = First()

    class Last:
        """An array held with the component first, [Neq, ...], which answers
        the two ways the physics reads the core's state: q[..., i] and
        q[..., a:b]."""

        def __init__(self, a):
            self.a = a

        @property
        def shape(self):
            return self.a.shape[1:] + self.a.shape[:1]

        def __getitem__(self, key):
            if not (isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis
                    and isinstance(key[1], (int, slice))):
                raise Failed('the physics read the state in a way this form does not know')
            return Last(self.a[key[1]]) if isinstance(key[1], slice) else self.a[key[1]]

    def component_first(d, s, t, mm, u, throughout=False, by_component=False, columns=False):
        """The whole operator with the component first (see the top of the file)."""
        def product(a, m):                       # a [Neq, K, B] with m [B, A] -> [Neq, K, A]
            if not columns:
                return jnp.matmul(a, m)
            return functools.reduce(operator.add, [a[..., j, None] * m[j] for j in range(m.shape[0])])

        jrx, jry, jsx, jsy = (m[..., 0] for m in d.metric)                   # [K, 1]
        cw, jac, ew = d.cub_w[:, 0], d.J[..., 0], d.edge_w[..., 0]           # [Nc], [K, 1], [K, Nf]
        nx, ny = d.edge_nx[..., 0], d.edge_ny[..., 0]                        # [K, Nf]
        if throughout:
            v = jnp.moveaxis(u, -1, 0)                                       # [Neq, K, Np]
            q, inner = Last(product(v, d.V.T)), product(v, d.interp.T)
            flat = inner.reshape(inner.shape[0], -1)                         # [Neq, K Nf]
            ghosts = [s.boundaries[tag].ghost(flat[:, at].T, bnx, bny, x, y, t, jnp).T
                      for tag, (at, bnx, bny, x, y) in zip(d.tags, d.boundary)]
            outer = Last(jnp.concatenate([flat] + ghosts, axis=1)[:, d.outside])
            inner = Last(inner)

            def apart(qa, qb):
                return qa.a - qb.a
        else:
            q, inner = jnp.matmul(d.V, u), jnp.matmul(d.interp, u)           # as the core
            outer = d._outer_traces(inner, t, s, jnp)

            def apart(qa, qb):
                return jnp.moveaxis(qa - qb, -1, 0)

        pairs = [e.flux(q[..., sl], first) for e, sl in s.slices()]
        f = jnp.concatenate([p[0] for p in pairs], axis=0)                   # [Neq, K, Nc]
        g = jnp.concatenate([p[1] for p in pairs], axis=0)
        r = (product(cw * (jrx * f + jry * g), d.Dr)
             + product(cw * (jsx * f + jsy * g), d.Ds))                      # [Neq, K, Np]
        if s.sources:
            if by_component:
                total = jnp.stack(added_by_component(d, s, t, q), axis=0)
            else:
                total = sum(x.source(q, d.cub_x, d.cub_y, t, first) for x in s.sources)
            r = r + product(cw * jac * total, d.V)
        parts = []
        for e, sl in s.slices():
            qa, qb = inner[..., sl], outer[..., sl]
            (fa, ga), (fb, gb) = e.flux(qa, first), e.flux(qb, first)
            speed = jnp.maximum(e.max_speed(qa, jnp), e.max_speed(qb, jnp))
            parts.append(0.5 * (nx * (fa + fb) + ny * (ga + gb) + speed * apart(qa, qb)))
        r = r - product(ew * jnp.concatenate(parts, axis=0), d.interp)
        return jnp.moveaxis(product(r, d.inv_mass.T) / jac, 0, -1)

    FIRST = [('what the physics makes', {}),
             ('what the physics makes, sources by component', {'by_component': True}),
             ('throughout', {'throughout': True}),
             ('throughout, sources by component', {'throughout': True, 'by_component': True}),
             ('throughout, products by columns', {'throughout': True, 'columns': True}),
             ('throughout, sources by component, products by columns',
              {'throughout': True, 'by_component': True, 'columns': True})]

    def finished_arrays(fn):
        """fn, traced with every `stack` and `concatenate` of jax.numpy given
        arrays that are finished before they are put together
        (lax.optimization_barrier on the arguments). Nothing else changes,
        and no line of the core is different."""
        def barred(original):
            def call(arrays, *a, **k):
                return original(jax.lax.optimization_barrier(list(arrays)), *a, **k)
            return call

        def wrapped(*args, **kw):
            stack, concatenate = jnp.stack, jnp.concatenate
            jnp.stack, jnp.concatenate = barred(stack), barred(concatenate)
            try:
                return fn(*args, **kw)
            finally:
                jnp.stack, jnp.concatenate = stack, concatenate
        return wrapped

    def nothing(d, s, t, mm, u):
        return u

    def summed(x):
        return sum(jnp.sum(v) for v in x) if isinstance(x, tuple) else jnp.sum(x)

    def looped(piece, mm):
        @jax.jit
        def run(d, s, t, n, *arrays):
            def body(_, c):
                k = 1.0 + c           # 1 exactly; the compiler cannot know that
                return 1e-300 * summed(piece(d, s, t * k, mm, *[a * k for a in arrays]))
            return jax.lax.fori_loop(0, n, body, jnp.zeros(()))
        return run

    def clock(run, d, s, t, arrays):
        """(seconds for one call inside the loop, calls in the timed loop)."""
        n = 4
        float(run(d, s, t, n, *arrays))               # compiles; n is not part of the program
        while True:
            start = time.perf_counter()
            c = float(run(d, s, t, n, *arrays))
            took = time.perf_counter() - start
            if took >= seconds or n >= 1 << 24:
                break
            n = max(2 * n, math.ceil(1.2 * n * seconds / max(took, 1e-9)))
        times = [took]
        for _ in range(repeats - 1):
            start = time.perf_counter()
            c = float(run(d, s, t, n, *arrays))
            times.append(time.perf_counter() - start)
        if not math.isfinite(c):
            raise Failed('a timed loop returned a value that is not finite')
        return min(times) / n, n

    def step_clock(d, s, u, t, dt, integrator, form):
        """(seconds for one step of the driver's compiled loop with `form` as
        its right-hand side, None for the core's own; steps in the timed loop)."""
        cls, original, traced = type(d), type(d).rhs, []

        def stands_in(self, v, tt, system):
            traced.append(1)
            return form(self, system, tt, None, v)

        if form is not None:
            cls.rhs = stands_in
        try:
            n = 4
            while True:
                advance = driver._compiled.__wrapped__(integrator, n)     # not the cached one
                advance(d, s, u, t, dt, dt).block_until_ready()           # traced and compiled here
                if form is not None and not traced:
                    raise Failed('the driver\'s loop was compiled without the form')
                times = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    after = advance(d, s, u, t, dt, dt)
                    after.block_until_ready()
                    times.append(time.perf_counter() - start)
                if min(times) >= seconds or n >= 1 << 16:
                    break
                n = max(2 * n, math.ceil(1.2 * n * seconds / max(min(times), 1e-9)))
                del traced[:]
        finally:
            cls.rhs = original
        if not bool(jnp.isfinite(after).all()):
            raise Failed('the state after the timed steps is not finite')
        return min(times) / n, n

    result = {'provenance': device_info(jax, np, root), 'bound': BOUND,
              'warm_steps': WARM_STEPS, 'decks': {}}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out + '.tmp', 'w') as fh:
            json.dump(result, fh, indent=1, allow_nan=False)
        os.replace(out + '.tmp', out)

    for name in names:
        with tempfile.TemporaryDirectory() as work:
            p = runs._problem(*deck_of(root, name, work))[0]
        d, s, loop = p.disc, p.system, p.loop
        u0, t0 = jnp.asarray(p.u0), loop.times[0]
        target = loop.safety * float(timestep.bound(d, u0, t0, s, loop.cfl))
        dt = (loop.times[1] - t0) / driver.steps_for(loop.times[1] - t0, target)
        u = driver._compiled(loop.integrator, WARM_STEPS)(d, s, u0, t0, dt, dt)
        t = jnp.asarray(t0 + WARM_STEPS * dt)
        if not bool(jnp.isfinite(u).all()):
            raise Failed(f'{name}: the state after {WARM_STEPS} steps is not finite')

        # the arrays each piece starts from, in the core's own form
        q = to_cubature(d, s, t, by_matmul, u)
        f, g = volume_flux(d, s, t, by_matmul, q)
        r_vol = volume_products(d, s, t, by_matmul, f, g)
        r_src = sources(d, s, t, by_matmul, q) if s.sources else None
        inner = to_edges(d, s, t, by_matmul, u)
        outer = across(d, s, t, by_matmul, inner)
        flux = numerical_flux(d, s, t, by_matmul, inner, outer)
        r = r_vol if r_src is None else r_vol + r_src

        # ---- the checks. The size of a component's terms is the operator with
        # the absolute value of every term in it. Without that a cancellation
        # passes for a difference: where the state is smooth the two traces of
        # an edge nearly cancel in the flux's dissipation, their round-off is
        # multiplied by the wave speed, and it is not small beside what is left.
        jrx, jry, jsx, jsy = (jnp.abs(m) for m in d.metric)
        w, af, ag = jnp.abs(d.cub_w), jnp.abs(f), jnp.abs(g)
        vol = (by_matmul(jnp.abs(d.Dr.T), w * (jrx * af + jry * ag))
               + by_matmul(jnp.abs(d.Ds.T), w * (jsx * af + jsy * ag)))
        if s.sources:
            each = sum(jnp.abs(x.source(q, d.cub_x, d.cub_y, t, jnp)) for x in s.sources)
            vol = vol + by_matmul(jnp.abs(d.V.T), w * d.J * each)
        parts = []
        for e, sl in s.slices():
            qa, qb = inner[..., sl], outer[..., sl]
            (fa, ga), (fb, gb) = e.flux(qa, jnp), e.flux(qb, jnp)
            speed = jnp.maximum(e.max_speed(qa, jnp), e.max_speed(qb, jnp))
            parts.append(0.5 * (jnp.abs(d.edge_nx) * (jnp.abs(fa) + jnp.abs(fb))
                                + jnp.abs(d.edge_ny) * (jnp.abs(ga) + jnp.abs(gb))
                                + speed[..., None] * (jnp.abs(qa) + jnp.abs(qb))))
        surf = by_matmul(jnp.abs(d.interp.T), d.edge_w * jnp.concatenate(parts, axis=-1))
        size = np.asarray(by_matmul(jnp.abs(d.inv_mass), vol + surf) / d.J).max(axis=(0, 1))
        ref = np.asarray(jax.jit(the_core)(d, s, t, None, u))
        if not np.isfinite(ref).all():
            raise Failed(f'{name}: the right-hand side is not finite')
        checks, against = {}, {}
        forms = [('as the core writes it', by_matmul, sources), ('by columns', by_columns, sources)]
        if s.sources:
            forms.append(('with the sources by component', by_matmul, sources_by_component))
            forms.append(('with the sources component first', by_matmul, sources_component_first))
        forms = [(form, functools.partial(together, mm=mm, src=src)) for form, mm, src in forms]
        forms.append(('with finished arrays into every stack',
                      lambda d, s, t, u: finished_arrays(the_core)(d, s, t, None, u)))
        for form, how in FIRST:
            if s.sources or 'by_component' not in how:
                forms.append(('component first, ' + form,
                              functools.partial(component_first, mm=None, **how)))
        for form, fn in forms:
            got = np.asarray(jax.jit(fn)(d, s, t, u=u))
            diff = np.abs(got - ref).max(axis=(0, 1))
            if (diff[size == 0] != 0).any():
                raise Failed(f'{name}, the pieces {form}: a component whose terms are all zero '
                             'differs from Cubature.rhs')
            worst = float((diff[size > 0] / size[size > 0]).max()) if (size > 0).any() else 0.0
            checks[form] = worst
            against[form] = float(np.abs(got - ref).max() / np.abs(ref).max())
            if not worst <= BOUND:
                raise Failed(f'{name}: the pieces {form} differ from Cubature.rhs by {worst:.1e} '
                             f'of the size of the terms (bound {BOUND:.0e})')

        k, n_p, neq = u.shape
        entry = {'triangles': k, 'nodes': n_p, 'cubature_points': int(d.V.shape[0]),
                 'edge_points': int(d.interp.shape[0]), 'components': neq,
                 'unknowns': k * n_p * neq, 'integrator': loop.integrator,
                 'components_with_terms': int((size > 0).sum()),
                 'pieces_against_rhs': checks,
                 'pieces_against_rhs_over_its_largest_value': against, 'rows': []}
        result['decks'][name] = entry
        print(f'\n{name}: {k} triangles, {n_p} nodes, {entry["cubature_points"]} cubature and '
              f'{entry["edge_points"]} edge points, {neq} components; against Cubature.rhs, '
              'of the size of the terms:', flush=True)
        for form, worst in checks.items():
            print(f'  check: {form:72s} {worst:.1e}', flush=True)
        if checks_only:
            save()
            continue

        def row(what, form, piece, mm, *arrays, kind='piece'):
            sec, n = clock(looped(piece, mm), d, s, t, arrays)
            entry['rows'].append({'what': what, 'form': form, 'kind': kind,
                                  'ms': 1e3 * sec, 'calls': n})
            print(f'  {what:46s} {form:54s} {1e3 * sec:10.4f} ms', flush=True)
            save()

        stepped = [('core', None),
                   ('the pieces together, columns', functools.partial(together, mm=by_columns))]
        for form, how in FIRST:
            if 'throughout' in how and (('by_component' in how) == bool(s.sources)):
                stepped.append(('component first, ' + form,
                                lambda d, s, t, mm, u, how=how: component_first(d, s, t, None, u, **how)))
        for form, fn in stepped:
            if fn is not None and form.startswith('the pieces'):
                fn = (lambda d, s, t, mm, u, fn=fn: fn(d, s, t, u=u))
            sec, n = step_clock(d, s, u, t, dt, loop.integrator, fn)
            entry['rows'].append({'what': 'a step in the driver\'s loop', 'form': form,
                                  'kind': 'step', 'ms': 1e3 * sec, 'calls': n})
            print(f'  {"a step in the driver loop, " + loop.integrator:46s} {form:54s} '
                  f'{1e3 * sec:10.4f} ms', flush=True)
            save()

        if steps_only:
            continue
        row('the loop alone', '-', nothing, None, u, kind='method')
        row('Cubature.rhs', 'core', the_core, None, u, kind='whole')
        row('the pieces together', 'core', together, by_matmul, u, kind='whole')
        row('the pieces together', 'columns', together, by_columns, u, kind='whole')
        for form, mm in (('core', by_matmul), ('columns', by_columns)):
            row('to the cubature points', form, to_cubature, mm, u)
            row('products with the basis gradients', form, volume_products, mm, f, g)
            if r_src is not None:
                row('sources', form, sources, mm, q)
            row('to the edge points', form, to_edges, mm, u)
            row('lift and inverse mass', form, lift_and_mass, mm, r, flux)
        if r_src is not None:
            row('the pieces together', 'sources by component',
                functools.partial(together, src=sources_by_component), by_matmul, u, kind='whole')
            row('sources', 'by component', sources_by_component, by_matmul, q)
            row('the pieces together', 'sources component first',
                functools.partial(together, src=sources_component_first), by_matmul, u, kind='whole')
            row('sources', 'component first', sources_component_first, by_matmul, q)
            row('the sources added up, no product', 'core', lambda d, s, t, mm, q: sum(
                x.source(q, d.cub_x, d.cub_y, t, jnp) for x in s.sources), None, q, kind='source')
            row('the sources added up, no product', 'by component', functools.partial(
                sources_by_component, product=False), by_matmul, q, kind='source')
            for i, x in enumerate(s.sources):
                row(f'source {i + 1} alone and its product: {type(x).__name__}', 'core',
                    lambda d, s, t, mm, q, i=i: mm(d.V.T, d.cub_w * d.J * s.sources[i].source(
                        q, d.cub_x, d.cub_y, t, jnp)), by_matmul, q, kind='source')
        row('volume fluxes', '-', volume_flux, None, q)
        row('states across the edges', '-', across, None, inner)
        row('numerical flux', '-', numerical_flux, None, inner, outer)
        row('volume fluxes with their products', 'core', flux_and_products, by_matmul, q)
        row('numerical flux with the lift', 'core', flux_and_lift, by_matmul, inner, outer, r)
        for form, how in FIRST:
            if s.sources or 'by_component' not in how:
                row('component first', form, functools.partial(component_first, **how),
                    None, u, kind='whole')
        barred = 'finished arrays'
        row('Cubature.rhs', barred, finished_arrays(the_core), None, u, kind='whole')
        row('volume fluxes with their products', barred, finished_arrays(flux_and_products),
            by_matmul, q)
        row('numerical flux with the lift', barred, finished_arrays(flux_and_lift),
            by_matmul, inner, outer, r)
        row('states across the edges', barred, finished_arrays(across), None, inner)
        if r_src is not None:
            row('sources', barred, finished_arrays(sources), by_matmul, q)

        # ---- what the device does with one array of the size of q
        x = jnp.abs(q) + 1.0
        y = x + 0.5
        for what, fn in (('multiply and add', lambda d, s, t, mm, a, b: a * b + b),
                         ('divide', lambda d, s, t, mm, a, b: a / b),
                         ('square root', lambda d, s, t, mm, a, b: jnp.sqrt(a))):
            sec, n = clock(looped(fn, None), d, s, t, (x, y))
            entry['rows'].append({'what': what, 'form': '-', 'kind': 'elementary',
                                  'ms': 1e3 * sec, 'calls': n,
                                  'ns_per_element': 1e9 * sec / x.size})
            print(f'  {what:46s} {"":54s} {1e3 * sec:10.4f} ms   '
                  f'{1e9 * sec / x.size:.3f} ns per element of {x.size}', flush=True)
            save()
        sec, n = clock(looped(nothing, None), d, s, t, (x,))
        entry['rows'].append({'what': 'the loop alone, on that array', 'form': '-',
                              'kind': 'method', 'ms': 1e3 * sec, 'calls': n,
                              'ns_per_element': 1e9 * sec / x.size})
        print(f'  {"the loop alone, on that array":46s} {"":54s} {1e3 * sec:10.4f} ms   '
              f'{1e9 * sec / x.size:.3f} ns per element', flush=True)
        save()
    result['finished'] = not checks_only
    save()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--root', default=os.path.abspath(os.path.join(here, '..', '..', '..', '..')),
                    help='the checkout whose core is timed (default: the one this file is in)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--decks', nargs='+', default=list(DECKS),
                    choices=[*DECKS, *VARIANTS])
    ap.add_argument('--seconds', type=float, default=0.5,
                    help='the least time one timed loop takes (default 0.5)')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--steps-only', action='store_true',
                    help='after the checks, only the steps in the driver\'s loop')
    ap.add_argument('--checks-only', action='store_true', help='make the two checks and take no time')
    a = ap.parse_args()
    if not os.path.isdir(os.path.join(a.root, 'apollo', 'core')):
        print(f'PIECES FAILED there is no core under {a.root}')
        return 1
    try:
        measure(a.root, a.decks, a.seconds, a.repeats, a.out, a.checks_only, a.steps_only)
    except Failed as e:
        print(f'PIECES FAILED {e}')
        return 1
    print(f'PIECES DONE {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
