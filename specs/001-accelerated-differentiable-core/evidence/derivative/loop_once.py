"""The frames of the loop that is compiled once, against those of the loop before it.

    git clone . OLD && git -C OLD checkout 22525f0
    python3 .../evidence/derivative/loop_once.py OLD OUT.json [CASE ...]

Each case of apollo/verify/independence.py is run in two output intervals by the
command line, once with this repository and once with the clone OLD, whose loop
has the number of steps as a constant (T401, first step). `python3 -m apollo
compare` says whether every value of the last frame is the same; the largest
difference of any frame is beside it, over the size of its component.
"""
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, REPO)
from apollo.config import problem                                       # noqa: E402
from apollo.io import provenance                                        # noqa: E402
from apollo.verify import folders, independence                         # noqa: E402

CASES = ('pulse', 'vortex', 'vortex-P3', 'formation', 'gap')


def main():
    old, out, *cases = sys.argv[1:]
    rows = []
    commit = subprocess.run(['git', '-C', old, 'rev-parse', 'HEAD'], check=True, text=True,
                            capture_output=True).stdout.strip()
    with tempfile.TemporaryDirectory() as work:
        for name in cases or CASES:
            c, meshes = independence.configuration(name)
            source = os.path.join(work, name + '.json')
            with open(source, 'w') as fh:
                json.dump(dict(c.canonical(), frames=2), fh)
            runs = []
            for label, where in (('old', old), ('new', REPO)):
                folder = os.path.join(work, f'{name}-{label}')
                subprocess.run([sys.executable, '-m', 'apollo', 'run', source, '--meshes', meshes, '--out',
                                folder, '--device', 'cpu', '--no-vtu'], cwd=where, check=True,
                               stdout=subprocess.DEVNULL)
                runs.append(folders.Folder(folder))
            a, b = runs
            system = problem.system(a.configuration, (1,))
            seen = [independence.difference(system, b.frame(i).u, a.frame(i).u) for i in (1, 2)]
            said = folders.apollo('compare', a.folder, b.folder)
            rows.append(dict(case=name, steps=[a.frame(i).steps for i in (1, 2)],
                             steps_now=[b.frame(i).steps for i in (1, 2)], limited=b.status['limited'],
                             identical=said['identical'] and all(s for s, _ in seen),
                             over_the_size=max(d for _, d in seen)))
            print(json.dumps(rows[-1]), flush=True)
            with open(out, 'w') as fh:
                json.dump(dict(old=commit, commit=provenance._commit(), device=b.status['actual']['device'],
                               rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
