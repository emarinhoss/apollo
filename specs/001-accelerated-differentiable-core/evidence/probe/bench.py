#!/usr/bin/env python3
"""Measure the stack probe on whatever device JAX finds: speed, device
agreement, gradients through the time loop, and batched runs.

    python3 bench.py --out results.json                 # CPU, about ten minutes
    python3 bench.py --out results.json --refine 0 1 2 3 4 --batch 1 4 16 64   # a GPU

It needs numpy and jax, nothing else, and no C++ solver: the operator it times
is the one parity.py compares with the solver to round-off. Run it on a GPU
runtime (Colab) or a GPU node (Slurm) and commit the JSON it writes - that file
is the evidence, and it carries the device, driver and versions it came from.

What each section answers:

  rhs       how long one right-hand side takes, NumPy against jitted JAX, on
            the shipped Maxwell-pulse mesh and on uniform refinements of it,
            and whether the two agree to round-off ON THIS DEVICE. A GPU that
            computes float64 quickly and wrongly is the failure this guards
            against.
  loop      steps per second inside one compiled time loop, which is how a real
            run executes: no Python between steps.
  gradient  d(misfit)/d(four parameters) through the whole time loop, three
            independent ways - reverse mode with checkpointing, forward mode,
            central differences - with the cost and memory of each.
  batch     B simulations with different parameters advanced together on one
            device: throughput, and whether a batched member equals the same
            simulation run alone.

Float64 throughout. The script refuses to run if JAX's x64 mode did not take,
because JAX's failure mode there is silent truncation to float32.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
DEFAULT_MESH = os.path.join(REPO, 'examples', 'unstructuredDG', 'maxwell',
                            'circularPulse', 'square.msh')

import jax                                        # noqa: E402
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp                           # noqa: E402
from jax import lax                               # noqa: E402

import dg_maxwell as dg                           # noqa: E402
import mesh as meshlib                            # noqa: E402

TRUE = dict(xc=0.35, yc=0.25, width=0.10, c0=1.0)
GUESS = dict(xc=0.30, yc=0.20, width=0.12, c0=0.95)
NAMES = ('xc', 'yc', 'width', 'c0')


def best(fn, repeats):
    """Smallest wall time of `repeats` calls. fn must block until done."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def device_info():
    dev = jax.devices()[0]
    info = dict(jax=jax.__version__, numpy=np.__version__, backend=jax.default_backend(),
                device=str(dev), device_kind=getattr(dev, 'device_kind', 'unknown'),
                x64=bool(jax.config.jax_enable_x64), python=platform.python_version(),
                machine=platform.machine(), cores=os.cpu_count(),
                xla_flags=os.environ.get('XLA_FLAGS', ''))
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
    info['repo_commit'] = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'],
                                         capture_output=True, text=True).stdout.strip()
    info['date_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    info['command'] = ' '.join(sys.argv)
    return info


def params(theta):
    """Operator parameters from the 4-vector (xc, yc, width, c0)."""
    return dict(c0=theta[3], chi=1.0, gamma=1.0)


def make_loop(stepper):
    """u(T) after n steps, as one compiled function of (mesh, u0, theta, dt)."""
    def run(mj, u0, theta, dt, n):
        p = params(theta)

        def body(u, _):
            return stepper(lambda v: dg.rhs(v, mj, p, jnp), u, dt), None
        return lax.scan(body, u0, None, length=n)[0]
    return run


def make_checkpointed_loop(stepper):
    """The same loop as n_outer segments of n_inner steps, each segment
    rematerialised on the reverse pass. Memory is n_outer states plus the tape
    of ONE segment, instead of the tape of every step."""
    def run(mj, u0, theta, dt, n_outer, n_inner):
        p = params(theta)

        def body(u, _):
            return stepper(lambda v: dg.rhs(v, mj, p, jnp), u, dt), None

        def segment(u, _):
            return lax.scan(body, u, None, length=n_inner)[0], None
        segment = jax.checkpoint(segment, prevent_cse=False)
        return lax.scan(segment, u0, None, length=n_outer)[0]
    return run


def temp_mb(fn, *args):
    """Size of the temporaries XLA allocates for a compiled function, in MB."""
    try:
        an = jax.jit(fn).lower(*args).compile().memory_analysis()
        return round(an.temp_size_in_bytes / 1e6, 1)
    except Exception:           # not every backend reports it
        return None


def refusal(rows, level, k, err):
    """Record a size that could not be run - visibly, in the results and on the
    screen - and tell the caller to stop going larger."""
    msg = f'{type(err).__name__}: {str(err)[:300]}'
    rows.append(dict(level=level, triangles=k, error=msg))
    print(f'  level {level}: {k:8d} triangles  NOT RUN - {msg}', flush=True)


def section_rhs(base, levels, repeats):
    rows = []
    msh = base
    for level in range(max(levels) + 1):
        if level:
            msh = meshlib.refine(msh)
        if level not in levels:
            continue
        k = len(msh['tri'])
        try:
            m = meshlib.p1_dg(msh)
            p = dict(c0=1.0, chi=1.0, gamma=1.0)
            rng = np.random.default_rng(level)
            u = rng.standard_normal((k, 3, dg.NEQ))
            ref = dg.rhs(u, m, p, np)
            t_np = best(lambda: dg.rhs(u, m, p, np), 2)

            mj = {key: jnp.asarray(val) for key, val in m.items()}
            uj = jnp.asarray(u)
            f = jax.jit(lambda mm, v: dg.rhs(v, mm, p, jnp))
            t0 = time.perf_counter()
            out = f(mj, uj).block_until_ready()
            t_compile = time.perf_counter() - t0
            t_jax = best(lambda: f(mj, uj).block_until_ready(), repeats)
            scale = np.abs(ref).max()

            # The same operator in single precision, labelled as such: a data
            # point for a later mixed-precision path, never a headline number.
            m32 = {key: (val.astype(jnp.float32) if val.dtype == jnp.float64 else val)
                   for key, val in mj.items()}
            u32 = uj.astype(jnp.float32)
            out32 = f(m32, u32).block_until_ready()
            if out32.dtype != jnp.float32:
                raise RuntimeError(f'single-precision run produced {out32.dtype}')
            t_32 = best(lambda: f(m32, u32).block_until_ready(), repeats)
            rows.append(dict(level=level, triangles=k, unknowns=k * 3 * dg.NEQ,
                             numpy_ms=1e3 * t_np, jax_ms=1e3 * t_jax,
                             jax_first_call_s=round(t_compile, 2),
                             jax_vs_numpy=float(np.abs(np.asarray(out) - ref).max() / scale),
                             jax_ns_per_unknown=1e9 * t_jax / (k * 3 * dg.NEQ),
                             jax_float32_ms=1e3 * t_32,
                             float32_vs_float64=float(np.abs(np.asarray(out32) - ref).max()
                                                      / scale)))
        except Exception as err:            # out of memory on a small card, typically
            refusal(rows, level, k, err)
            break
        r = rows[-1]
        print(f'  level {level}: {k:8d} triangles  numpy {r["numpy_ms"]:9.3f} ms  '
              f'jax {r["jax_ms"]:9.3f} ms  agree {r["jax_vs_numpy"]:.1e}   '
              f'[float32 {r["jax_float32_ms"]:9.3f} ms, differs {r["float32_vs_float64"]:.1e}]',
              flush=True)
    return rows


def stable_dt(m, c0=1.0):
    """A step well inside the stability limit of both integrators here; chosen
    for timing and for differentiating, not tuned."""
    return 0.2 * float(m['rmin'].min()) / c0


def section_loop(base, levels, steps, repeats):
    """`steps` is the count on the unrefined mesh; each refinement halves it
    (never below 20), so that the largest mesh does not dominate the session."""
    rows = []
    msh = base
    for level in range(max(levels) + 1):
        if level:
            msh = meshlib.refine(msh)
        if level not in levels:
            continue
        k = len(msh['tri'])
        n = max(20, steps // 2 ** level)
        try:
            m = meshlib.p1_dg(msh)
            mj = {key: jnp.asarray(val) for key, val in m.items()}
            theta = jnp.asarray([TRUE[nm] for nm in NAMES])
            u0 = dg.initial_pulse(mj, theta[0], theta[1], theta[2], jnp)
            dt = stable_dt(m)
            for name, (stepper, stages) in dg.STEPPERS.items():
                run = jax.jit(make_loop(stepper), static_argnums=4)
                t0 = time.perf_counter()
                out = run(mj, u0, theta, dt, n).block_until_ready()
                t_first = time.perf_counter() - t0
                t = best(lambda: run(mj, u0, theta, dt, n).block_until_ready(), repeats)
                if not bool(jnp.isfinite(out).all()):
                    raise RuntimeError(f'{name} went non-finite: dt is not stable')
                rows.append(dict(level=level, triangles=k, integrator=name, stages=stages,
                                 steps=n, first_call_s=round(t_first, 2),
                                 ms_per_step=1e3 * t / n,
                                 ms_per_rhs=1e3 * t / (n * stages),
                                 max_abs=float(jnp.abs(out).max())))
                print(f'  level {level}: {k:8d} triangles  {name:9s} '
                      f'{1e3 * t / n:9.3f} ms/step  {1e3 * t / (n * stages):8.4f} ms/RHS',
                      flush=True)
        except Exception as err:
            refusal(rows, level, k, err)
            break
    return rows


def section_gradient(base, n_outer, n_inner, repeats):
    m = meshlib.p1_dg(base)
    mj = {key: jnp.asarray(val) for key, val in m.items()}
    k = len(base['tri'])
    n = n_outer * n_inner
    stepper = dg.step_ssprk104
    dt = stable_dt(m)
    probes = jnp.asarray(np.random.default_rng(1).choice(k * 3, size=64, replace=False))
    plain = make_loop(stepper)
    ckpt = make_checkpointed_loop(stepper)

    def observe(u):
        return u.reshape(-1, dg.NEQ)[probes, 5]            # Bz at 64 nodes

    truth = jnp.asarray([TRUE[nm] for nm in NAMES])
    data = observe(plain(mj, dg.initial_pulse(mj, truth[0], truth[1], truth[2], jnp),
                         truth, dt, n))

    def loss_plain(theta):
        u0 = dg.initial_pulse(mj, theta[0], theta[1], theta[2], jnp)
        return 0.5 * jnp.sum((observe(plain(mj, u0, theta, dt, n)) - data) ** 2)

    def loss_ckpt(theta):
        u0 = dg.initial_pulse(mj, theta[0], theta[1], theta[2], jnp)
        return 0.5 * jnp.sum((observe(ckpt(mj, u0, theta, dt, n_outer, n_inner)) - data) ** 2)

    theta = jnp.asarray([GUESS[nm] for nm in NAMES])
    f = jax.jit(loss_plain)
    f(theta).block_until_ready()
    t_fwd = best(lambda: f(theta).block_until_ready(), repeats)

    g_rev = jax.jit(jax.grad(loss_ckpt))
    t0 = time.perf_counter()
    rev = np.asarray(g_rev(theta))
    t_rev_first = time.perf_counter() - t0
    t_rev = best(lambda: g_rev(theta).block_until_ready(), repeats)

    g_fwd = jax.jit(jax.jacfwd(loss_plain))
    fwd = np.asarray(g_fwd(theta))
    t_jvp = best(lambda: g_fwd(theta).block_until_ready(), repeats)

    fd = []
    for i in range(4):
        h = 1e-6 * max(1.0, abs(float(theta[i])))
        e = jnp.zeros(4).at[i].set(h)
        fd.append((float(f(theta + e)) - float(f(theta - e))) / (2 * h))
    fd = np.array(fd)

    out = dict(triangles=k, steps=n, n_outer=n_outer, n_inner=n_inner,
               integrator='ssprk104', rhs_evaluations=10 * n, parameters=list(NAMES),
               loss=float(f(theta)),
               reverse=rev.tolist(), forward=fwd.tolist(), finite_difference=fd.tolist(),
               reverse_vs_forward=float(np.abs(rev / fwd - 1).max()),
               reverse_vs_fd=float(np.abs(rev / fd - 1).max()),
               forward_run_s=t_fwd, reverse_s=t_rev, reverse_first_call_s=round(t_rev_first, 2),
               forward_mode_4_parameters_s=t_jvp,
               reverse_cost_over_forward_run=t_rev / t_fwd,
               forward_mode_cost_over_forward_run=t_jvp / t_fwd,
               temp_mb_forward=temp_mb(loss_plain, theta),
               temp_mb_reverse_checkpointed=temp_mb(jax.grad(loss_ckpt), theta),
               state_mb=k * 3 * dg.NEQ * 8 / 1e6)
    if n <= 400:
        # the un-checkpointed tape, to show what the checkpointing buys
        out['temp_mb_reverse_plain'] = temp_mb(jax.grad(loss_plain), theta)
    print(f'  {n} steps ({10 * n} RHS) on {k} triangles')
    for i, nm in enumerate(NAMES):
        print(f'    d/d{nm:6s} reverse {rev[i]: .12e}  forward {fwd[i]: .12e}  FD {fd[i]: .12e}')
    print(f'    forward run {t_fwd:.2f} s; reverse {t_rev:.2f} s ({t_rev / t_fwd:.1f}x); '
          f'forward-mode x4 {t_jvp:.2f} s ({t_jvp / t_fwd:.1f}x)')
    print(f'    temporaries: forward {out["temp_mb_forward"]} MB, checkpointed reverse '
          f'{out["temp_mb_reverse_checkpointed"]} MB, plain reverse '
          f'{out.get("temp_mb_reverse_plain", "not measured")} MB', flush=True)
    return out


def section_batch(base, level, sizes, steps, repeats):
    msh = base
    for _ in range(level):
        msh = meshlib.refine(msh)
    m = meshlib.p1_dg(msh)
    mj = {key: jnp.asarray(val) for key, val in m.items()}
    k = len(msh['tri'])
    dt = stable_dt(m, c0=1.1)
    run = make_loop(dg.step_ssprk104)

    def one(theta):
        u0 = dg.initial_pulse(mj, theta[0], theta[1], theta[2], jnp)
        return run(mj, u0, theta, dt, steps)

    rng = np.random.default_rng(7)
    single = jax.jit(one)
    rows = []
    for b in sizes:
        thetas = np.stack([rng.uniform(-0.3, 0.3, b), rng.uniform(-0.3, 0.3, b),
                           rng.uniform(0.08, 0.15, b), rng.uniform(0.9, 1.1, b)], axis=1)
        tj = jnp.asarray(thetas)
        try:
            batched = jax.jit(jax.vmap(one))
            out = batched(tj).block_until_ready()
            t = best(lambda: batched(tj).block_until_ready(), repeats)
            alone = single(tj[b - 1]).block_until_ready()
            same = float(jnp.abs(out[b - 1] - alone).max() / jnp.abs(alone).max())
        except Exception as err:
            msg = f'{type(err).__name__}: {str(err)[:300]}'
            rows.append(dict(batch=b, triangles=k, error=msg))
            print(f'  batch {b:4d}: NOT RUN - {msg}', flush=True)
            break
        rows.append(dict(batch=b, triangles=k, steps=steps, wall_s=t,
                         member_steps_per_s=b * steps / t,
                         ms_per_member_step=1e3 * t / (b * steps),
                         last_member_vs_alone=same))
        print(f'  batch {b:4d}: {t:8.3f} s  {b * steps / t:10.1f} member-steps/s  '
              f'member vs alone {same:.1e}', flush=True)
    done = [r for r in rows if 'error' not in r]
    for r in done:
        r['throughput_vs_first_row'] = r['member_steps_per_s'] / done[0]['member_steps_per_s']
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--mesh', default=DEFAULT_MESH)
    ap.add_argument('--refine', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--grad', type=int, nargs=2, default=[20, 20], metavar=('OUTER', 'INNER'),
                    help='gradient through OUTER x INNER steps')
    ap.add_argument('--batch', type=int, nargs='+', default=[1, 4, 16])
    ap.add_argument('--batch-level', type=int, default=0)
    ap.add_argument('--batch-steps', type=int, default=None,
                    help='steps per batched run (default: --steps)')
    ap.add_argument('--skip', nargs='*', default=[], choices=['rhs', 'loop', 'gradient', 'batch'])
    a = ap.parse_args()

    if jnp.zeros(1).dtype != np.float64:
        raise SystemExit('JAX is not in float64 mode; refusing to benchmark float32 '
                         'under a float64 label')
    info = device_info()
    print(json.dumps(info, indent=1))
    base = meshlib.read_gmsh22(a.mesh)
    out = dict(provenance=info, mesh=os.path.relpath(a.mesh, REPO))

    def save():
        out['peak_rss_mb'] = round(rss_mb(), 1)
        try:
            stats = jax.devices()[0].memory_stats()
            if stats:
                out['device_peak_mb'] = round(stats.get('peak_bytes_in_use', 0) / 1e6, 1)
        except Exception:        # the CPU backend has no such counter
            pass
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1)
            fh.write('\n')

    # The file is rewritten after every section, so a failure late in a GPU
    # session does not take the earlier sections with it.
    out['sections_completed'] = []
    sections = [('rhs', lambda: section_rhs(base, a.refine, a.repeats)),
                ('loop', lambda: section_loop(base, a.refine, a.steps, max(2, a.repeats // 2))),
                ('gradient', lambda: section_gradient(base, a.grad[0], a.grad[1],
                                                      max(2, a.repeats // 2))),
                ('batch', lambda: section_batch(base, a.batch_level, a.batch,
                                                a.batch_steps or a.steps,
                                                max(2, a.repeats // 2)))]
    for name, run in sections:
        if name in a.skip:
            continue
        print('\n' + name)
        out[name] = run()
        out['sections_completed'].append(name)
        save()
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
