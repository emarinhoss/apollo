"""Everything Milestone 3 needs from a GPU, as one job.

    python3 colab_milestone3.py --commit SHA [--parts estimate pieces ...]    # on a Colab machine
    python3 colab_milestone3.py --here --rehearse                             # here, on the CPU

It clones the branch at the commit, and beside it the core as Gate G2 left it
(BEFORE), and does these parts in this order, each a command of the repository:

    estimate   T306   seconds per step of both decks, before and after, three times each,
                      and the formation deck without the limiter
    pieces     T306   a step of the driver's loop with the operator in each of its forms, on the
                      core BEFORE, on five decks: what decides, the size, the components or
                      the sources? And on the formation deck, on the core as it is now
    devices    T302   the same runs on this machine's CPU and on its GPU
    short      T301   the pulse deck and the formation deck's first output interval, run: the
                      time against the estimate, the memory against the card's own peak
    solver     T305   the formation deck with the C++ solver's own integrator and step, over
                      --window output intervals
    cfl        T305   the search for that cfl, over the first tenth of a period
    run        T305   the timed run at the deck's cfl, 21 output intervals
    edge       T304   the plasma edge of known-issues 22 without the limiter, to its refusal
    larger     T305   the same at the largest cfl that keeps the answer, found by `cfl`

Every part writes into OUT/<part>/ and is packed as OUT/<part>.tar.gz as soon as
it is done, so a lost machine costs what was still running. A part that fails is
reported and the next one goes on. With --pinned every part runs in an
environment of its own with what requirements-core.txt pins, in place of the
JAX the machine came with: the two do not give the same time (research.md
section 6). machine.json names the JAX either way. The last line is `MILESTONE 3 DONE` or
`MILESTONE 3 FAILED <parts>`.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

REMOTE = 'https://github.com/emarinhoss/apollo.git'
BRANCH = 'claude/confident-ptolemy-3rpz92'
BEFORE = '607d97a'
SPEC = os.path.join('specs', '001-accelerated-differentiable-core', 'evidence')
DECKS = {'formation': 'examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation/formation.pin',
         'pulse': 'examples/unstructuredDG/maxwell/circularPulse/circularPulse.pin'}
PARTS = ('estimate', 'pieces', 'devices', 'short', 'solver', 'edge', 'cfl', 'run', 'larger')


def say(*words):
    print(time.strftime('%H:%M:%S'), *words, flush=True)


def call(argv, cwd, log=None, **kw):
    """The standard output of a command; its status must be 0. The log has both streams."""
    say('$', ' '.join(argv))
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, **kw)
    if log:
        with open(log, 'a') as fh:
            fh.write(f'$ {" ".join(argv)}\n{r.stdout}\n{r.stderr}\nexit {r.returncode}\n')
    if r.returncode:
        raise RuntimeError(f'exit {r.returncode}: {(r.stdout + r.stderr)[-1500:]}')
    return r.stdout


def pinned(new, root):
    """The Python of an environment with the pinned packages, and JAX's CUDA libraries.

    Made without pip and filled by the machine's own, because a Colab machine's
    Python need not have ensurepip.
    """
    python = os.path.join(root, 'pinned', 'bin', 'python')
    if not os.path.isfile(python):
        call([sys.executable, '-m', 'venv', '--without-pip', os.path.join(root, 'pinned')], root)
    with open(os.path.join(new, 'requirements-core.txt')) as fh:
        version = next(ln.split()[0] for ln in fh if ln.startswith('jax=='))
    call([sys.executable, '-m', 'pip', '--python', python, 'install', '-q', '-r',
          os.path.join(new, 'requirements-core.txt'), version.replace('jax', 'jax[cuda13]')], root)
    return python


def jax_seen():
    """The versions, and the devices JAX finds: asked in a process of its own, which gives the card back."""
    ask = ('import json, jax, jaxlib, numpy; print(json.dumps({"jax": jax.__version__, "jaxlib": '
           'jaxlib.__version__, "numpy": numpy.__version__, "devices": [str(d) for d in jax.devices()], '
           '"platform": jax.default_backend()}))')
    return json.loads(call([sys.executable, '-c', ask], None).splitlines()[-1])


class Job:
    def __init__(self, a, new, old, out):
        self.a, self.new, self.old, self.out = a, new, old, out
        self.device = 'cpu' if a.rehearse else 'gpu'
        self.case = os.path.join(new, SPEC, 'formation', 'case.py')

    def folder(self, part):
        path = os.path.join(self.out, part)
        os.makedirs(path, exist_ok=True)
        return path

    def estimate(self, to):
        """Interleaved, so that a card that slows down slows both."""
        off = os.path.join(to, 'formation-no-limiter.json')
        with open(os.path.join(self.new, DECKS['formation'].replace('.pin', '.json'))) as fh:
            c = json.load(fh)
        with open(off, 'w') as fh:
            json.dump(dict(c, positivity='none'), fh)
        meshes = os.path.dirname(os.path.join(self.new, DECKS['formation']))
        rows = []
        for i in range(1 if self.a.rehearse else 3):
            for deck in DECKS:
                for label, tree, more in (('before', self.old, []),
                                          ('after', self.new, ['--device', self.device])):
                    said = json.loads(call([sys.executable, '-m', 'apollo', 'estimate', DECKS[deck],
                                            *more], tree, os.path.join(to, 'log')))
                    rows.append(dict(deck=deck, core=label, commit=self.commit(tree), **said))
                    say(deck, label, said['seconds_per_step'], 's per step,', said['memory_bytes'])
            said = json.loads(call([sys.executable, '-m', 'apollo', 'estimate', off, '--meshes', meshes,
                                    '--device', self.device], self.new, os.path.join(to, 'log')))
            rows.append(dict(deck='formation', core='after, no limiter', commit=self.commit(self.new), **said))
            say('formation, no limiter', said['seconds_per_step'])
            with open(os.path.join(to, 'estimates.json'), 'w') as fh:
                json.dump(rows, fh, indent=1)

    def pieces(self, to):
        for name, root, decks in (('steps-after', self.new, ['formation']),
                                  ('steps', self.old, ['formation', 'pulse', 'formation-small',
                                                       'maxwell-large', 'formation-no-sources'])):
            call([sys.executable, os.path.join(self.new, SPEC, 'probe', 'core_pieces.py'), '--root', root,
                  '--steps-only', '--decks', *decks, '--seconds', '0.05' if self.a.rehearse else '0.5',
                  '--out', os.path.join(to, name + '.json')], self.new, os.path.join(to, 'log'))

    def devices(self, to):
        if self.a.rehearse:         # two runs on the CPU: the path, not the question
            call([sys.executable, '-m', 'apollo.verify.independence', 'threads', 'vortex', '--out',
                  os.path.join(to, 'devices.json')], self.new, os.path.join(to, 'log'))
            return
        call([sys.executable, '-m', 'apollo.verify.independence', 'devices', 'pulse', 'vortex',
              'vortex-P3', 'formation', 'gap', 'formation-long', '--out', os.path.join(to, 'devices.json')],
             self.new, os.path.join(to, 'log'))
        call([sys.executable, '-m', 'apollo.verify.independence', 'batch', 'pulse', 'vortex',
              'vortex-P3', 'formation', 'gap', '--out', os.path.join(to, 'batch.json')],
             self.new, os.path.join(to, 'log'))
        call([sys.executable, '-m', 'apollo.verify.independence', 'rounding', 'pulse', 'vortex',
              'vortex-P3', 'formation', 'gap', 'formation-long', '--out',
              os.path.join(to, 'rounding.json')], self.new, os.path.join(to, 'log'))

    def one_run(self, to, name, *more, keep):
        folder = os.path.join(to, name)
        said = json.loads(call([sys.executable, self.case, name, '--out', folder, '--device', self.device,
                                *more], self.new, os.path.join(to, 'log')))
        say(name, 'status', said['status'], 'actual', said['actual'], 'score', said['score'],
            'memory', said['memory'], 'limited', said['limited'])
        for f in sorted(os.listdir(folder)):            # the frames that are wanted, no others
            if f.startswith('frame_') and int(f[6:10]) not in keep:
                os.remove(os.path.join(folder, f))

    def short(self, to):
        self.one_run(to, 'pulse', keep=())
        self.one_run(to, 'formation-short' if self.a.rehearse else 'formation-first-frame', keep=(1,))

    def solver(self, to):
        call([sys.executable, os.path.join(self.new, SPEC, 'formation', 'solver_steps.py'), '--out', to,
              '--device', self.device, '--frames', str(self.a.window),
              *(['--steps', '5'] if self.a.rehearse else [])], self.new, os.path.join(to, 'log'))

    def run(self, to, *more):
        try:
            self.one_run(to, 'formation-short' if self.a.rehearse else 'formation', *more,
                         keep=(*range(1, self.a.window + 1), 21))
        except RuntimeError as e:       # refused on the way: how far it came is the result
            if '"refused": "run_failed"' not in str(e):
                raise
            say('the run was refused:', e)

    def edge(self, to):
        edge = os.path.join(self.new, SPEC, 'edge', 'edge.py')
        call([sys.executable, edge, 'deck', to], self.new, os.path.join(to, 'log'))
        try:
            call([sys.executable, edge, 'core', to, 'unlimited', '--positivity', 'none', '--device',
                  self.device], self.new, os.path.join(to, 'log'))
        except RuntimeError as e:       # it is expected to be refused; the table has the reason
            say(e)
        call([sys.executable, edge, 'table', to, 'unlimited', '--out', os.path.join(to, 'unlimited.json')],
             self.new, os.path.join(to, 'log'))
        shutil.rmtree(os.path.join(to, 'unlimited'))

    def cfl(self, to):
        call([sys.executable, os.path.join(self.new, SPEC, 'formation', 'largest_cfl.py'), '--window',
              os.path.join(self.new, SPEC, 'formation', self.a.window_file), '--out',
              os.path.join(to, 'cfl.json'), '--device', self.device,
              *(['--steps', '12'] if self.a.rehearse else [])], self.new, os.path.join(to, 'log'))
        with open(os.path.join(to, 'cfl.json')) as fh:
            say('the largest cfl', json.load(fh)['largest'])

    def larger(self, to):
        found = os.path.join(self.out, 'cfl', 'cfl.json')
        if self.a.cfl is None and not os.path.isfile(found):
            raise RuntimeError('no --cfl was given and the part `cfl` has not found one')
        if self.a.cfl is None:
            with open(found) as fh:
                self.a.cfl = json.load(fh)['largest']
        self.run(to, '--cfl', repr(self.a.cfl))

    @staticmethod
    def commit(tree):
        return subprocess.run(['git', '-C', tree, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--commit')
    ap.add_argument('--root', default='/content')
    ap.add_argument('--here', action='store_true', help='use the checkout this file is in')
    ap.add_argument('--rehearse', action='store_true', help='on the CPU, everything short')
    ap.add_argument('--parts', nargs='+', default=PARTS, choices=PARTS)
    ap.add_argument('--pinned', action='store_true', help='with the packages requirements-core.txt pins')
    ap.add_argument('--window', type=int, default=1)
    ap.add_argument('--window-file', default='window.json')
    ap.add_argument('--cfl', type=float, help='for `larger`, in place of what `cfl` finds')
    a = ap.parse_args()
    if a.here:
        new = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
    else:
        new = os.path.join(a.root, 'apollo')
        if not os.path.isdir(new):
            call(['git', 'clone', '-q', '-b', BRANCH, REMOTE, new], a.root)
        call(['git', 'fetch', '-q', 'origin', BRANCH], new)
        call(['git', 'checkout', '-q', '--detach', a.commit], new)
    if a.pinned and sys.prefix != os.path.join(a.root, 'pinned'):
        python = pinned(new, a.root)
        os.execv(python, [python, '-u', os.path.abspath(__file__), *sys.argv[1:]])
    seen = jax_seen()
    say('JAX', json.dumps(seen))
    if not a.rehearse and seen['platform'] != 'gpu':
        sys.exit('JAX does not see a GPU here: nothing was run')
    old = os.path.join(a.root, 'apollo-before')
    if not os.path.isdir(old):
        call(['git', 'clone', '-q', new, old], a.root)
        call(['git', 'checkout', '-q', '--detach', BEFORE], old)
    out = os.path.join(a.root, 'm3')
    os.makedirs(out, exist_ok=True)
    if subprocess.run([sys.executable, '-c', 'import pydantic']).returncode:
        call([sys.executable, '-m', 'pip', 'install', '-q', 'pydantic>=2.0'], a.root)
    job = Job(a, new, old, out)
    with open(os.path.join(out, 'machine.json'), 'w') as fh:
        card = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                               '--format=csv,noheader'], capture_output=True, text=True).stdout.strip() \
            if shutil.which('nvidia-smi') else ''
        json.dump({'card': card, 'python': sys.version, 'commit': job.commit(new), 'before': job.commit(old),
                   'versions': seen,
                   'date_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'cores': os.cpu_count(),
                   'cpu': next((ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo')
                                if ln.startswith('model name')), ''), 'command': ' '.join(sys.argv)}, fh, indent=1)
    failed = []
    for part in a.parts:
        began, to = time.time(), job.folder(part)
        say('PART', part)
        try:
            getattr(job, part)(to)
        except Exception as e:          # whatever it was, the parts after it are still wanted
            failed.append(part)
            say('PART FAILED', part, type(e).__name__, str(e)[-1500:])
        with tarfile.open(os.path.join(out, part + '.tar.gz'), 'w:gz', compresslevel=1) as t:
            t.add(to, arcname=part)
        say('PART OVER', part, f'{time.time() - began:.0f} s,',
            os.path.getsize(os.path.join(out, part + '.tar.gz')), 'bytes')
    say('MILESTONE 3 FAILED ' + ' '.join(failed) if failed else 'MILESTONE 3 DONE')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
