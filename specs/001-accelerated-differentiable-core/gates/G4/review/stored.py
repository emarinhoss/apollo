"""Gate G4 review: which stored mutations of the gates still apply to the tree.

    python3 specs/001-accelerated-differentiable-core/gates/G4/review/stored.py OUT.json [--at COMMIT]

Every gate has a program that plants defects by replacing a text in a file: the
milestones' own (G3/mutate.py, G4/mutate.py) and the reviews' (G1/mutate.py,
G2/mutate.py, G3/review/planted.py and planted.py beside this file). A defect can
be planted only while its text occurs exactly once in its file. This reads each
list and the files as they are in this checkout, plants and runs nothing, and
says which defects can no longer be made. With --at it reads the files as they
were at that commit, and the lists as they are now: what had already gone by
then, for the programs that were there then.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GATES = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(GATES)))
PROGRAMS = ('G1/mutate.py', 'G2/mutate.py', 'G3/mutate.py', 'G3/review/planted.py', 'G4/mutate.py',
            'G4/review/planted.py')


def defects(program):
    """The list a program has, read without running it."""
    path = os.path.join(GATES, program)
    with open(path) as fh:
        source = fh.read()
    names = {'__file__': path, '__name__': 'stored'}
    argv, sys.argv = sys.argv, [path, REPO, os.devnull]     # some read their arguments as they load
    try:
        exec(compile(source, path, 'exec'), names)
    finally:
        sys.argv = argv
    return names['DEFECTS']


def text_of(file, at):
    """The file as it is here, or as it was at a commit; None if it is not there."""
    if at is None:
        full = os.path.join(REPO, file)
        if not os.path.exists(full):
            return None
        with open(full) as fh:
            return fh.read()
    r = subprocess.run(['git', '-C', REPO, 'show', f'{at}:{file}'], capture_output=True, text=True)
    return None if r.returncode else r.stdout


def main():
    out, said = sys.argv[1], {}
    at = sys.argv[sys.argv.index('--at') + 1] if '--at' in sys.argv else None
    for program in PROGRAMS:
        if at and text_of(os.path.relpath(os.path.join(GATES, program), REPO), at) is None:
            continue                                # a program of a later gate than that commit
        gone, texts = [], {}
        listed = defects(program)
        found = [d for d in listed if d[2] != d[3]]          # a control replaces a text by itself
        for name, file, old, *_ in found:
            if file not in texts:
                texts[file] = text_of(file, at)
            occurs = None if texts[file] is None else texts[file].count(old)
            if occurs != 1:
                gone.append(dict(defect=name, file=file, its_text_occurs=occurs))
        said[program] = dict(defects=len(found), controls=len(listed) - len(found), can_no_longer_be_made=gone)
        print(f'{program}: {len(found)} defects, {len(gone)} that can no longer be made', flush=True)
        for g in gone:
            print(f"    {g['defect']} ({g['file']}: its text occurs {g['its_text_occurs']} times)")
    commit = subprocess.run(['git', '-C', REPO, 'rev-parse', at or 'HEAD'], check=True, capture_output=True,
                            text=True).stdout.strip()
    with open(out, 'w') as fh:
        json.dump(dict(the_files_are_those_of=commit, the_lists_are_those_of='this checkout', programs=said),
                  fh, indent=1)


if __name__ == '__main__':
    main()
