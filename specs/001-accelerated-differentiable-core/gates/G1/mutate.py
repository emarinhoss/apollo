"""Gate G1 review: plant defects of the reviewer's own choosing and see which
tests fail.

    git clone . /tmp/g1-clone && git -C /tmp/g1-clone checkout 5675766
    python3 specs/001-accelerated-differentiable-core/gates/G1/mutate.py /tmp/g1-clone OUT.json [name ...]

Each defect is one textual substitution in a clean checkout of the delivered
Milestone 1. The test modules that should notice run in a fresh interpreter
with no bytecode cache; the file is restored afterwards and its restoration
checked. **Give it a clone made for the purpose**: it rewrites files, and it
refuses a checkout that has changes in it.

G1_SKIP names test modules to leave out, and G1_FAILFAST=1 stops a run at its
first failure. The results in results/mutations.json are of three passes:
without the solver (APOLLO_BIN unset, G1_SKIP naming the modules that need
it); with it, G1_FAILFAST=1, for the defects the first pass could not judge;
and the two Euler defects once more with test_parity_twofluid left out.

A "seen" is a test that fails. With G1_FAILFAST the run stops at the first, so
the modules listed after the one that failed did not run: a defect that a
parity test caught was not thereby shown to escape the tests that need no
solver.
"""
import json
import os
import subprocess
import sys
import time

CHECKOUT, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
SKIP = set(os.environ.get('G1_SKIP', '').split())      # test modules to leave out
FAILFAST = ['-f'] if os.environ.get('G1_FAILFAST') else []  # stop a run at its first failure

# name, file, old, new, test modules (those that should notice), needs the solver
DEFECTS = [
    ('mesh: inscribed radius halved',
     'apollo/core/mesh.py', 'inradius=2 * area / length.sum(axis=1)',
     'inradius=area / length.sum(axis=1)', ['test_mesh', 'test_driver']),
    ('mesh: tags of the line elements taken in reverse order',
     'apollo/core/mesh.py', 'skey, stag = skey[so], seg_tag[so]',
     'skey, stag = skey[so], seg_tag[so][::-1]', ['test_mesh', 'test_driver', 'test_oracle']),
    ('element: P2 integrates with the P3 cubature',
     'apollo/core/element.py', 'element_tables.CUBATURE[3 * (order + 1)]',
     'element_tables.CUBATURE[12 if order == 2 else 3 * (order + 1)]',
     ['test_element', 'test_parity_maxwell', 'test_parity_euler']),
    ('element: one edge point fewer weight (Gauss rule of 2P+1 points)',
     'apollo/core/element.py', 'np.polynomial.legendre.leggauss(2 * (order + 1))',
     'np.polynomial.legendre.leggauss(2 * (order + 1) - 1)',
     ['test_element', 'test_parity_maxwell']),
    ('dg: sources evaluated at the nodes of the wrong axis (x and y exchanged)',
     'apollo/core/dg.py', 's.source(q, self.cub_x, self.cub_y, t, xp)',
     's.source(q, self.cub_y, self.cub_x, t, xp)', ['test_parity_twofluid', 'test_exact']),
    ('dg: the timestep bound ignores the states outside the boundary',
     'apollo/core/dg.py',
     'points = [xp.matmul(self.V, u), inner, self._outer_traces(inner, t, system, xp)]',
     'points = [xp.matmul(self.V, u), inner]', ['test_driver']),
    ('euler: z momentum left out of the kinetic energy',
     'apollo/core/physics/euler.py',
     "(q[..., 4] - 0.5 * (q[..., 1] ** 2 + q[..., 2] ** 2\n"
     "                                                          + q[..., 3] ** 2) / q[..., 0])",
     "(q[..., 4] - 0.5 * (q[..., 1] ** 2 + q[..., 2] ** 2\n"
     "                                                          + 0 * q[..., 3] ** 2) / q[..., 0])",
     ['test_parity_twofluid', 'test_parity_euler', 'test_driver', 'test_exact']),
    ('euler: z momentum left out of the wave speed',
     'apollo/core/physics/euler.py',
     'root(q[..., 1] ** 2 + q[..., 2] ** 2 + q[..., 3] ** 2, xp) / rho',
     'root(q[..., 1] ** 2 + q[..., 2] ** 2, xp) / rho',
     ['test_parity_twofluid', 'test_parity_euler', 'test_driver']),
    ('maxwell: the wall reverses psi',
     'apollo/core/physics/phmaxwell.py', '-bn * nx + bt * ny, -bn * ny - bt * nx, bz, -phi, psi]',
     '-bn * nx + bt * ny, -bn * ny - bt * nx, bz, -phi, -psi]', ['test_parity_maxwell']),
    ('two-fluid: heat exchange with 2 instead of 3',
     'apollo/core/physics/twofluid.py', 'heat = 3 / self.ion_mass * k',
     'heat = 2 / self.ion_mass * k', ['test_parity_twofluid']),
    ('two-fluid: friction heats the ions instead of the electrons',
     'apollo/core/physics/twofluid.py', 'work = sum(r * b for r, b in zip(friction, ui))',
     'work = sum(r * b for r, b in zip(friction, ue))', ['test_parity_twofluid']),
    ('two-fluid: E.m_z left out of the work of the field',
     'apollo/core/physics/twofluid.py', 's + 4: r * (mx * ex + my * ey + mz * ez)}',
     's + 4: r * (mx * ex + my * ey)}', ['test_parity_twofluid', 'test_oscillation']),
    ('two-fluid: antenna rises twice as slowly',
     'apollo/core/physics/twofluid.py', 'rise = -xp.expm1(-t / self.rise_time)',
     'rise = -xp.expm1(-t / (2 * self.rise_time))', ['test_parity_twofluid', 'test_exact']),
    ('two-fluid: antenna profile not normalised by its width',
     'apollo/core/physics/twofluid.py', '(1 + xp.cos(2 * pi * z)) / self.width, 0.0)',
     '(1 + xp.cos(2 * pi * z)) / 1.0, 0.0)', ['test_parity_twofluid', 'test_exact']),
    ('integrate: ssprk104 second loop one stage time late',
     'apollo/core/integrate.py',
     "    for i in range(2, 6):\n        a = a + dt / 6 * f(a, t + i * dt / 6)",
     "    for i in range(2, 6):\n        a = a + dt / 6 * f(a, t + (i + 1) * dt / 6)",
     ['test_integrate', 'test_driver']),
    ('integrate: ssprk33 last stage at the end of the step',
     'apollo/core/integrate.py', 'f(a, t + dt / 2))', 'f(a, t + dt))',
     ['test_integrate', 'test_driver']),
    ('integrate: rks2 final weights 0.75 / 0.25',
     'apollo/core/integrate.py', 'return 0.8 * a + dt / 5 * f(a, t + dt) + u / 5',
     'return 0.75 * a + dt / 5 * f(a, t + dt) + u / 4', ['test_integrate', 'test_driver', 'test_oscillation']),
    ('timestep: 1/2 instead of 2/3',
     'apollo/core/timestep.py', 'return 2 / 3 * cfl * disc.size', 'return 1 / 2 * cfl * disc.size',
     ['test_driver']),
    ('driver: the bound at the end of a frame is not looked at',
     'apollo/core/driver.py', 'within = sound and dt <= min(allowed, after) * (1 + 1e-12)',
     'within = sound and dt <= allowed * (1 + 1e-12)', ['test_driver', 'test_io']),
    ('driver: every step one step late in time',
     'apollo/core/driver.py', 'return step(f, v, t0 + i * dt, dt), None',
     'return step(f, v, t0 + (i + 1) * dt, dt), None', ['test_driver', 'test_exact']),
    ('driver: the safety factor is not applied after a refusal',
     'apollo/core/driver.py', 'target = min(loop.safety * after, dt / 1.1) if sound else dt / 2',
     'target = min(after, dt / 1.1) if sound else dt / 2', ['test_driver', 'test_io']),
    ('driver: a refused frame continues from the refused state',
     'apollo/core/driver.py',
     "            refusals += 1\n",
     "            refusals += 1\n            u = new if sound else u\n", ['test_driver', 'test_io']),
    ('frames: resume accepts another integrator',
     'apollo/io/frames.py', "for name, wanted in (('integrator', loop.integrator), ('cfl', cfl),",
     "for name, wanted in (('cfl', cfl),", ['test_io']),
    ('provenance: a modified checkout is not marked dirty',
     'apollo/io/provenance.py', "('-dirty' if git('status', '--porcelain') else '')",
     "('-dirty' if False else '')", ['test_io']),
    ('vtu: the byte count before a block counts values, not bytes',
     'apollo/io/vtu.py', "np.uint64(data.nbytes).astype('<u8').tobytes() + data.tobytes()",
     "np.uint64(data.size).astype('<u8').tobytes() + data.tobytes()", ['test_io']),
]


def run(modules):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    began = time.time()
    r = subprocess.run([sys.executable, '-m', 'unittest'] + FAILFAST
                       + [f'apollo.tests.{m}' for m in modules],
                       cwd=CHECKOUT, env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    verdict = tail[-1] if tail else ''
    failing = sorted({ln.split()[1] for ln in tail if ln.startswith(('FAIL:', 'ERROR:'))})
    return dict(exit=r.returncode, verdict=verdict, failing=failing[:12],
                failing_count=len(failing), seconds=round(time.time() - began))


def main():
    status = subprocess.run(['git', 'status', '--short'], cwd=CHECKOUT, capture_output=True, text=True)
    if status.returncode or status.stdout.strip():
        sys.exit(f'{CHECKOUT} is not a clean git checkout; this program rewrites files in it')
    try:
        with open(OUT) as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {}
    for name, path, old, new, modules in DEFECTS:
        modules = [m for m in modules if m not in SKIP]
        if not modules or (ONLY and name not in ONLY) or (not ONLY and name in results):
            continue
        full = os.path.join(CHECKOUT, path)
        with open(full) as fh:
            clean = fh.read()
        if clean.count(old) != 1:
            results[name] = dict(error=f'the text to replace occurs {clean.count(old)} times')
            print(name, '->', results[name], flush=True)
            continue
        try:
            with open(full, 'w') as fh:
                fh.write(clean.replace(old, new))
            results[name] = dict(file=path, tests=modules, **run(modules))
        finally:
            with open(full, 'w') as fh:
                fh.write(clean)
        status = subprocess.run(['git', 'status', '--short'], cwd=CHECKOUT, capture_output=True,
                                text=True).stdout.strip()
        assert status == '', f'the checkout was not restored: {status}'
        r = results[name]
        print(f'{"SEEN  " if r["exit"] else "UNSEEN"} {name}: {r["verdict"]} '
              f'({r["failing_count"]} failing, {r["seconds"]} s)', flush=True)
        with open(OUT, 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
