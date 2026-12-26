"""Gate G3 review: the cells of T301's notebook, executed in order without a browser.

    python3 .../gates/G3/review/notebook.py ROOT OUT.json [--case pulse] [--device cpu]

`evidence/formation/case.ipynb` is half of T301's deliverable. Nothing in the
repository executes it: no test, no gate program, and IPython is not among the
pinned packages. This runs its code cells in order, in one namespace, as "Run
all" does. A line that begins with `!` is given to the shell with the names in
braces filled in from that namespace, which is what IPython does with it, and
`name = !command` gets the command's lines. Execution stops at the first cell
that raises.

ROOT is a folder that holds a clone of the repository under the name `apollo`;
the notebook then does not clone one. The notebook reads APOLLO_CASE,
APOLLO_DEVICE, APOLLO_ROOT and APOLLO_OUT, and this sets them: the run goes to
a new folder beside OUT.json. With --device gpu on a machine without one the
notebook has to end without a run and without a zip.

The record says, for each code cell, whether it raised and with what, and what
was left: the status of the run, its steps, and the names in the zip. The exit
status is 0 when the outcome is the one the device asked for calls for.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.abspath(os.path.join(HERE, *['..'] * 3, 'evidence', 'formation', 'case.ipynb'))
BANG = re.compile(r'^(\s*)(?:(\w+)\s*=\s*)?!(.*)$')


def python_of(source, statuses):
    """The cell with each shell line made a call; `statuses` receives each command's exit status."""
    out = []
    for line in source.splitlines():
        m = BANG.match(line)
        if not m:
            out.append(line)
        elif m.group(2):
            out.append(f'{m.group(1)}{m.group(2)} = _lines({m.group(3)!r})')
        else:
            out.append(f'{m.group(1)}_shell({m.group(3)!r})')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--case', default='pulse')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    root, out = os.path.abspath(a.root), os.path.abspath(a.out)
    if not os.path.isdir(os.path.join(root, 'apollo', 'apollo')):
        sys.exit(f'{root} holds no clone of the repository named apollo')
    if not shutil.which('python'):
        sys.exit('the notebook calls `python`, and there is no such command here')
    work = tempfile.mkdtemp(prefix='notebook-', dir=os.path.dirname(out))
    os.environ.update(APOLLO_CASE=a.case, APOLLO_DEVICE=a.device, APOLLO_ROOT=root, APOLLO_OUT=work,
                      PYTHONDONTWRITEBYTECODE='1')
    with open(NOTEBOOK) as fh:
        cells = [''.join(c['source']) for c in json.load(fh)['cells'] if c['cell_type'] == 'code']
    statuses, names = [], {}

    def _shell(command):
        r = subprocess.run(command.format_map(names), shell=True)
        statuses.append([command.split()[0], r.returncode])

    def _lines(command):
        r = subprocess.run(command.format_map(names), shell=True, capture_output=True, text=True)
        statuses.append([command.split()[0], r.returncode])
        return r.stdout.splitlines()
    names.update(_shell=_shell, _lines=_lines, __name__='__main__')
    record = []
    for n, source in enumerate(cells, 1):
        before = len(statuses)
        try:
            exec(compile(python_of(source, statuses), f'cell {n}', 'exec'), names)
            raised = None
        except Exception as e:                          # noqa: BLE001, a cell may raise anything
            raised = f'{type(e).__name__}: {e}'.replace(work, 'WORK')
        record.append({'cell': n, 'raised': raised, 'commands': statuses[before:]})
        print(f'cell {n}:', 'raised ' + raised if raised else 'done', statuses[before:], flush=True)
        if raised:
            break
    folder = os.path.join(work, 'run-' + a.case)
    said = {'notebook': os.path.relpath(NOTEBOOK, os.path.join(HERE, *['..'] * 5)), 'code_cells': len(cells),
            'case': a.case, 'device': a.device, 'cells': record,
            'run_folder_left': os.path.isdir(folder), 'zip_left': os.path.exists(folder + '.zip')}
    if said['zip_left']:
        with zipfile.ZipFile(folder + '.zip') as z:
            said['zip'] = sorted(z.namelist())
    if os.path.exists(os.path.join(folder, 'run.json')):
        with open(os.path.join(folder, 'run.json')) as fh:
            r = json.load(fh)
        said['run'] = {'status': r.get('status'), 'steps': (r.get('actual') or {}).get('steps'),
                       'limited': r.get('limited')}
    ran = len(record) == len(cells) and not record[-1]['raised']
    if a.device == 'cpu':
        said['as_it_should_be'] = bool(ran and said['zip_left'] and said.get('run', {}).get('status') == 'finished')
    else:                                               # no GPU here: no run, no zip, and it does not go on
        said['as_it_should_be'] = bool(not said['run_folder_left'] and not said['zip_left'] and not ran
                                       and [2] == [s for c, s in sum((x['commands'] for x in record), [])
                                                   if c == 'python'])
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    print(json.dumps({k: v for k, v in said.items() if k != 'cells'}))
    shutil.rmtree(work)
    return int(not said['as_it_should_be'])


if __name__ == '__main__':
    sys.exit(main())
