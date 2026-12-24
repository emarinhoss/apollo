"""The steps of gpu_probe.ipynb as one program, for a GPU machine nobody is sitting at.

    python3 colab_probe.py                 # clone the branch, run the probe, time the core
    python3 colab_probe.py --here          # the same from inside an existing checkout
    python3 colab_probe.py --here --rehearse   # no GPU: a small probe, to check this file

The notebook is for a person with a browser: it ends each part with a download.
A runtime driven from a command line has no browser, so this file does what the
notebook's code cells do, in the same order and with the same arguments, and
leaves the two files where the notebook leaves them:

    results/gpu-<GPU name>.json                 bench.py, the prototype's Maxwell operator
    results/gpu-<GPU name>-core-estimate.json   python -m apollo estimate, the real core

Every step is a child process, so a JAX installed for the GPU in step 2 is the
JAX the later steps import: nothing has to be restarted. The last line printed
is `PROBE DONE <file> <file>` or `PROBE FAILED <why>`, and the exit status says
the same, so a caller that only reads the end of a log can tell which.

It needs git, Python and an NVIDIA GPU with its driver; it installs nothing
unless JAX cannot see the GPU (then the CUDA build of JAX) or pydantic is
missing (the core's one other dependency).
"""
import argparse
import json
import os
import subprocess
import sys

BRANCH = 'claude/confident-ptolemy-3rpz92'
REMOTE = 'https://github.com/emarinhoss/apollo.git'
PROBE = os.path.join('specs', '001-accelerated-differentiable-core', 'evidence', 'probe')
# gpu_probe.ipynb, the probe's cell, word for word
BENCH = ['--refine', '0', '1', '2', '3', '4', '--steps', '400', '--grad', '40', '25',
         '--batch', '1', '4', '16', '64', '--batch-level', '1', '--batch-steps', '100']
DECKS = {
    'formation': 'examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation/formation.pin',
    'pulse': 'examples/unstructuredDG/maxwell/circularPulse/circularPulse.pin',
}
# --rehearse: enough to go through every step on a CPU in a few minutes, and no more
SMALL = ['--refine', '0', '--steps', '20', '--grad', '5', '5',
         '--batch', '1', '2', '--batch-level', '0', '--batch-steps', '5']
BACKEND = ("import sys, jax; print('python', sys.version.split()[0], '| jax', jax.__version__,"
           " '| backend', jax.default_backend()); print(jax.devices())")


def say(*words):
    print(*words, flush=True)


def run(argv, **kw):
    """A child process whose output goes straight to ours; its exit status (127: no such program)."""
    say('$', ' '.join(argv))
    try:
        return subprocess.run(argv, **kw).returncode
    except FileNotFoundError:
        return 127


def output(argv, **kw):
    """(exit status, what a child process printed on stdout, stripped); 127 for no such program."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, **kw)
    except FileNotFoundError:
        return 127, ''
    return r.returncode, r.stdout.strip()


def backend():
    """'gpu', 'cpu', or '' when JAX cannot be imported: asked of a fresh interpreter."""
    status, out = output([sys.executable, '-c', 'import jax; print(jax.default_backend())'])
    return out.splitlines()[-1] if status == 0 and out else ''


def fail(why):
    say('PROBE FAILED', why)
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--here', action='store_true',
                   help='use the checkout this file is in instead of cloning one')
    p.add_argument('--root', default='/content' if os.path.isdir('/content') else os.getcwd(),
                   help='where the clone goes (default: /content on Colab, else the current directory)')
    p.add_argument('--branch', default=BRANCH)
    p.add_argument('--rehearse', action='store_true',
                   help='no GPU needed: every step with a small probe, to check this file; '
                        'its two files are named rehearsal*.json and are not evidence')
    a = p.parse_args(argv)

    # 1. the card and the JAX that is here (the notebook's first cell)
    status, card = output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                           '--format=csv,noheader'])
    if a.rehearse:
        say('REHEARSAL: no GPU is asked for and nothing this run writes is a measurement')
        name, driver = 'rehearsal', ''
    elif status != 0 or not card:
        return fail('nvidia-smi found no GPU on this machine')
    else:
        say('GPU:', card)
        name, driver = [w.strip() for w in card.splitlines()[0].split(',')][:2]
    run([sys.executable, '-c', BACKEND])

    # 2. a JAX that sees the card (the notebook's second cell, without the restart)
    if a.rehearse:
        pass
    elif backend() in ('', 'cpu'):
        # CUDA 13 wheels need NVIDIA driver 580 or newer; older drivers need the cuda12 extra.
        extra = 'cuda13' if int(driver.split('.')[0]) >= 580 else 'cuda12'
        say('installing jax[%s] for driver %s' % (extra, driver))
        run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'jax[%s]' % extra])
        run([sys.executable, '-c', BACKEND])
        if backend() in ('', 'cpu'):
            return fail('JAX does not see the GPU, also after installing jax[%s]' % extra)
    else:
        say('JAX already sees the GPU; nothing to install')

    # 3. the code (the notebook's third cell)
    if a.here:
        repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            '..', '..', '..', '..'))
    else:
        repo = os.path.join(a.root, 'apollo')
        if not os.path.isdir(repo):
            if run(['git', 'clone', '-q', '--depth', '1', '-b', a.branch, REMOTE, repo]) != 0:
                return fail('the clone of %s did not succeed' % a.branch)
    probe = os.path.join(repo, PROBE)
    _, commit = output(['git', 'rev-parse', 'HEAD'], cwd=repo)
    run(['git', 'log', '--oneline', '-1'], cwd=repo)

    # 4. the probe (the notebook's fourth cell): bench.py rewrites its file after every section
    out = os.path.join('results', ('' if a.rehearse else 'gpu-') + name.replace(' ', '-') + '.json')
    say('writing', out)
    bench = run([sys.executable, 'bench.py', '--out', out] + (SMALL if a.rehearse else BENCH),
                cwd=probe)
    if not os.path.isfile(os.path.join(probe, out)):
        return fail('bench.py wrote no file (exit status %d)' % bench)

    # 5. the real core on this card (the notebook's last cell)
    if output([sys.executable, '-c', 'import pydantic'])[0] != 0:
        run([sys.executable, '-m', 'pip', 'install', '-q', 'pydantic>=2.0'])
    est = out.replace('.json', '-core-estimate.json')
    estimates = {'commit': commit}
    for label, deck in DECKS.items():
        runs = []
        for _ in range(3):
            r = subprocess.run([sys.executable, '-m', 'apollo', 'estimate', deck],
                               cwd=repo, capture_output=True, text=True)
            try:
                runs.append(json.loads(r.stdout))
            except ValueError:
                runs.append({'failed': (r.stderr or r.stdout)[-3000:]})
                break
        estimates[label] = runs
        say(label, json.dumps(runs[-1], indent=1))
        say(label, 'seconds per step:', [e.get('seconds_per_step', 'failed') for e in runs])
        with open(os.path.join(probe, est), 'w') as fh:
            json.dump(estimates, fh, indent=1)

    if bench != 0:
        return fail('bench.py ended with exit status %d; its file holds the sections it finished: %s'
                    % (bench, os.path.join(probe, out)))
    say('PROBE DONE', os.path.join(probe, out), os.path.join(probe, est))
    return 0


if __name__ == '__main__':
    sys.exit(main())
