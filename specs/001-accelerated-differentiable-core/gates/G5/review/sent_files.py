"""Gate G5 review: the files a job sent, rebuilt and held to what the job said of them.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/sent_files.py SENT.txt FOLDER

`evidence/sweep/run_t503_whole.sh` writes each result to its descriptor 3 as soon as
it is there: a line `FILE name N bytes sha256 H`, then the file, gzipped and in
base64, between `BEGIN name` and `END name`. This program rebuilds every file into
FOLDER, which must not be there yet, prints the other lines as they are (when each
part began, how it ended), and exits 1 if a file is not of the size and the SHA-256
its line says, or a block has no end.

What was sent is read as data. A name that is anything but letters, digits, dot,
dash and underscore is refused, and so is a name sent twice.
"""
import base64
import gzip
import hashlib
import os
import re
import sys
import zlib

FILE = re.compile(r'FILE (\S+) (\d+) bytes sha256 ([0-9a-f]{64})')
PLAIN = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]*')


def main():
    sent, folder = sys.argv[1:3]
    with open(sent) as fh:
        lines = fh.read().splitlines()
    try:
        os.makedirs(folder)                             # not there yet: nothing is written over
    except FileExistsError:
        sys.exit(f'refused: {folder} is there already')
    i, wrong, made = 0, 0, set()
    while i < len(lines):
        found = FILE.fullmatch(lines[i])
        if not found:
            print('  |', lines[i])
            i += 1
            continue
        name, size, digest = found.group(1), int(found.group(2)), found.group(3)
        if not PLAIN.fullmatch(name) or name in made:
            sys.exit(f'refused: the name {name!r} is not plain, or was sent twice')
        end = f'END {name}'
        if i + 1 >= len(lines) or lines[i + 1] != f'BEGIN {name}' or end not in lines[i + 2:]:
            print(f'NOT WHOLE {name}: its block has no beginning or no end')
            wrong, i = wrong + 1, i + 1
            continue
        j = lines.index(end, i + 2)
        try:
            data = gzip.decompress(base64.b64decode(''.join(lines[i + 2:j]), validate=True))
        except (ValueError, OSError, EOFError, zlib.error) as e:
            print(f'NOT REBUILT {name}: {type(e).__name__}: {e}')
            wrong, i = wrong + 1, j + 1
            continue
        same = len(data) == size and hashlib.sha256(data).hexdigest() == digest
        if same:
            with open(os.path.join(folder, name), 'xb') as fh:
                fh.write(data)
            made.add(name)
        print(f'{"REBUILT" if same else "NOT THE FILE IT SAYS"} {name}: {len(data)} bytes from {j - i - 2} lines')
        wrong, i = wrong + (not same), j + 1
    print(f'{len(made)} files rebuilt, {wrong} not')
    sys.exit(1 if wrong else 0)


if __name__ == '__main__':
    main()
