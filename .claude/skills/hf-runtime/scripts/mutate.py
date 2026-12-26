#!/usr/bin/env python3
"""Break each guard of from_transcript.py and of job.sh in turn, and see its check fail.

    python3 -I mutate.py [rebuild|job]

A check that still passes with a guard taken out does not check that guard.
Each line of the two tables below is one exact replacement, made alone in a
copy of the file: the copy of from_transcript.py is then run with --self-test,
the copy of job.sh with check_job.py --job. Either must end with a status
other than 0. A replacement that the check lets pass is printed as SURVIVED,
one whose text is not in the file exactly once as NOT APPLIED, and the exit
status is then 1.

Run it after any change to one of the two files or to its check. The table
for job.sh takes ten to twelve minutes; give `rebuild` or `job` for one table.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

REBUILD = [
    ('a piece is not held to its byte count', "if len(data) != r['bytes']:", "if False:"),
    ('a result of another kind for the same path is taken',
     "if r.get('op') != 'cat' or r.get('path') != remote:", "if r.get('path') != remote:"),
    ('a read of another path is taken',
     "if r.get('op') != 'cat' or r.get('path') != remote:", "if r.get('op') != 'cat':"),
    ('no read at all is not said',
     "    if not pieces:\n        print(f'NOT REBUILT: no read of {remote} is in {transcript}')\n        return 2\n", ""),
    ('a read from the start is not asked for', "    if 0 not in pieces:", "    if False:"),
    ('earlier reads are joined to a later start', "if p[2] >= start}", "if True}"),
    ('a gap is not seen', "        if at not in pieces:", "        if False:"),
    ('pieces of two sizes are joined', "        if said != size:", "        if False:"),
    ('pieces past the end are taken', "    if at != size:", "    if False:"),
    ('the checksum given is not held', "if want and digest != want.lower():", "if False:"),
    ('the checksum given is compared as typed', "if want and digest != want.lower():", "if want and digest != want:"),
    ('the oldest read of an offset wins',
     "pieces[offset] = (data, r['size'], number)", "pieces.setdefault(offset, (data, r['size'], number))"),
    ('the log of another job is taken', "or o.get('job_id') != job or", "or"),
    ('a result without lines is taken', " or not isinstance(o.get('lines'), list):", ":"),
    ('a log without END is taken', "        if end not in lines:", "        if False:"),
    ('a log without BEGIN is taken',
     "elif begin not in lines or not any(x.startswith(head) for x in lines):",
     "elif not any(x.startswith(head) for x in lines):"),
    ('a log without FILE is taken',
     "elif begin not in lines or not any(x.startswith(head) for x in lines):", "elif begin not in lines:"),
    ('a later short read hides the whole one',
     "            found = lines                # the newest read that holds the whole file",
     "            found = lines\n        if end not in lines: found = None"),
    ('the oldest whole read wins',
     "            found = lines                # the newest read that holds the whole file",
     "            found = found or lines"),
    ('the first END is taken', "last = len(found) - 1 - found[::-1].index(end)", "last = found.index(end)"),
    ('the first BEGIN is taken', "first = last - 1 - found[:last][::-1].index(begin)", "first = found.index(begin)"),
    ('a FILE line after the file is taken',
     "for x in found[:first] if x.startswith(head)]", "for x in found if x.startswith(head)]"),
    ('the first FILE line is taken',
     "size, want = int(said[-1][2]), said[-1][5]", "size, want = int(said[0][2]), said[0][5]"),
    ('a FILE line of another shape is taken', " or not said[-1][2].isdigit():", ":"),
    ('text that is not base64 is let through', "validate=True))", "validate=False))"),
    ('a bad base64 line stops the program',
     "except (binascii.Error, OSError, EOFError, zlib.error) as e:", "except (OSError, EOFError, zlib.error) as e:"),
    ('a file that is not gzip stops the program',
     "except (binascii.Error, OSError, EOFError, zlib.error) as e:", "except (binascii.Error, EOFError, zlib.error) as e:"),
    ('a gzip file cut short stops the program',
     "except (binascii.Error, OSError, EOFError, zlib.error) as e:", "except (binascii.Error, OSError, zlib.error) as e:"),
    ('a spoiled gzip block stops the program',
     "except (binascii.Error, OSError, EOFError, zlib.error) as e:", "except (binascii.Error, OSError, EOFError) as e:"),
    ('the size on the FILE line is not held', "if len(body) != size or digest != want:", "if digest != want:"),
    ('the checksum on the FILE line is not held', "if len(body) != size or digest != want:", "if len(body) != size:"),
    ('a refused file is written all the same, from reads',
     "    digest = hashlib.sha256(body).hexdigest()\n    if want and digest != want.lower():",
     "    open(out, 'wb').write(body)\n    digest = hashlib.sha256(body).hexdigest()\n    if want and digest != want.lower():"),
    ('a refused file is written all the same, from a log',
     "    digest = hashlib.sha256(body).hexdigest()\n    if len(body) != size or digest != want:",
     "    open(out, 'wb').write(body)\n    digest = hashlib.sha256(body).hexdigest()\n    if len(body) != size or digest != want:"),
    ("the command of another job is compared", "            if j['id'] == job:\n", "            if True:\n"),
    ('a thing with an id and no command is taken for a job',
     "if isinstance(obj.get('id'), str) and isinstance(obj.get('command'), list):", "if isinstance(obj.get('id'), str):"),
    ('a command that is not sh -lc is compared',
     "    if len(command) < 3 or command[:2] != ['/bin/sh', '-lc']:", "    if len(command) < 3:"),
    ('a command of two words is compared',
     "    if len(command) < 3 or command[:2] != ['/bin/sh', '-lc']:", "    if command[:2] != ['/bin/sh', '-lc']:"),
    ('a text that differs is called the same', "    if ran != want:", "    if False:"),
    ('a text cut short is said to differ at its start', "min(len(a), len(b)))", "0)"),
    ('a hidden value is not explained', "if '<redacted>' in ran and '<redacted>' not in want else ''", "if False else ''"),
    ('the settings of the job are not printed', "    for word in settings:\n        print('  ' + word)\n", ""),
    ('a RUN file is given and not compared', "    if run is not None:", "    if False:"),
    ('a RUN that differs is called the same', "        if runs[0] != want_run:", "        if False:"),
    ('a job with two RUN settings is compared', "        if len(runs) != 1:", "        if len(runs) < 1:"),
    ('a job with no RUN setting is compared', "        if len(runs) != 1:", "        if len(runs) > 1:"),
    ('the RUN is taken with a character missing', "runs = [w[4:] for w in settings", "runs = [w[5:] for w in settings"),
    ('the RUN is printed whole after it was compared',
     "        settings = [f'RUN=<the {len(want_run)} characters of {run}>' if w.startswith('RUN=') else w for w in settings]",
     "        pass"),
    ('a FILE line without its checksum is listed',
     "if len(p) == 6 and p[3:5] == ['bytes', 'sha256']]", "if p[3:5] == ['bytes', 'sha256']]"),
    ('a FILE line of other words is listed', "if len(p) == 6 and p[3:5] == ['bytes', 'sha256']]", "if len(p) == 6]"),
    ('the oldest log that names a file is listed',
     "            names = here                 # the newest read that names a file", "            names = names or here"),
    ('a newer log without files hides the files', "        if here:\n            names = here", "        if True:\n            names = here"),
    ('a job with no files is listed as nothing', "    if not names:\n        print('NO FILES: '", "    if False:\n        print('NO FILES: '"),
    ('a name that is not plain is listed',
     "        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):", "        if False:"),
    ('a name that begins with a dash is listed', "r'[A-Za-z0-9][A-Za-z0-9._-]*'", "r'[A-Za-z0-9._-]+'"),
    ('a name printed twice is listed twice', "dict.fromkeys(names)", "names"),
    ('that there is no log is said where a loop reads names',
     "else f'no log of job {job} is in {transcript}'), file=sys.stderr)", "else f'no log of job {job} is in {transcript}'))"),
    ('a refused name is said where a loop reads names',
     "which is not a name this program lists',\n                  file=sys.stderr)", "which is not a name this program lists')"),
]

NOT_SENT = '[ "$s" = 0 ] && { s=6; why="a file was not sent"; }'
JOB = [
    ('a job with no REPO goes on', '[ -n "${REPO:-}" ] || fail "no REPO was given" 5\n', ''),
    ('a job with no BRANCH goes on', '[ -n "${BRANCH:-}" ] || fail "no BRANCH was given" 5\n', ''),
    ('a job with no RUN goes on', '[ -n "${RUN:-}" ] || fail "no RUN was given" 5\n', ''),
    ('a word that is not a setting is passed over',
     """    *) fail "'$word' is not a setting: see the top of job.sh" 5;;""", '    *) true;;'),
    ('any word of the shape NAME=value is taken',
     'REPO=*|BRANCH=*|COMMIT=*|DEPTH=*|PIP=*|RUN=*|LIMIT=*|SEND_LINES=*|WORK=*) export "$word";;', '*=*) export "$word";;'),
    ('the words are not read', 'for word in "$@"; do', 'for word in; do'),
    ('a setting where the name goes is dropped without a word', '  *=*) fail "\'$0\' is where', '  *==*) fail "\'$0\' is where'),
    ('a failed clone is not named', ' || fail "git clone of $REPO, branch $BRANCH" 3', ''),
    ('a commit that is not there is passed over',
     ' || fail "commit $COMMIT is not in the last ${DEPTH:-200} commits of $BRANCH" 3', ''),
    ('COMMIT is not used', 'if [ -n "${COMMIT:-}" ]; then', 'if false; then'),
    ('DEPTH is not used', '--depth "${DEPTH:-200}"', '--depth 200'),
    ('a failed install is passed over', ' || { tail -n 15 "$WORK/pip.log"; fail "pip install $PIP" 4; }', ''),
    ('the program does not get PY', 'export PY OUT', 'export OUT'),
    ('the folder for results is not made', 'mkdir -p "$OUT"\n', ''),
    ('the program has no way to speak in the log', 'exec 3>&1\n', ''),
    ('LIMIT is not used', 'if [ -n "${LIMIT:-}" ]; then\n  timeout', 'if false; then\n  timeout'),
    ('status 124 is always called the limit',
     '[ "$s" = 124 ] && [ -n "${LIMIT:-}" ] && why=', '[ "$s" = 124 ] && why='),
    ("the end of the program's output is not printed", 'tail -n 25 "$WORK/run.log" | cut -c1-300\n', ''),
    ('a folder is sent as a file', '  [ -f "$f" ] || continue\n', ''),
    ('a name with a space is sent', '*[!A-Za-z0-9._-]*)', '*[!A-Za-z0-9._ -]*)'),
    ('a name that is not sent does not fail the job',
     "only\"\n      " + NOT_SENT, "only\"\n      true"),
    ('a name that is not sent hides the status of the program',
     "only\"\n      " + NOT_SENT, "only\"\n      s=6; why=\"a file was not sent\""),
    ('a file too large is sent', 'if [ "$lines" -gt "$left" ]; then', 'if false; then'),
    ('a file too large does not fail the job',
     "for this log\"\n    " + NOT_SENT, "for this log\"\n    true"),
    ('the lines sent are not counted', 'left=$((left - lines))', 'left=$left'),
    ('SEND_LINES is not used', 'left=${SEND_LINES:-400}', 'left=400'),
    ('the log takes more by default', 'left=${SEND_LINES:-400}', 'left=${SEND_LINES:-1500}'),
    ('the log takes less by default', 'left=${SEND_LINES:-400}', 'left=${SEND_LINES:-380}'),
    ('the size is of another file', 'echo "FILE $n $(wc -c < "$f") bytes', 'echo "FILE $n $(wc -c < "$WORK/packed") bytes'),
    ('the checksum is of another file', '$(sha256sum < "$f" | cut', '$(sha256sum < "$WORK/packed" | cut'),
    ('the file is sent without gzip', 'gzip -9 -c "$f" | base64 -w 76 >', 'base64 -w 76 "$f" >'),
    ('the status of the program is lost', '[ "$s" = 0 ] || fail "$why" "$s"', '[ "$s" = 0 ] || fail "$why" 1'),
    ('a failed program ends as done', '[ "$s" = 0 ] || fail "$why" "$s"\n', ''),
    ('the last line is not printed', 'echo "JOB DONE $(date -u +%FT%TZ)"\n', ''),
]


def mutate(source, table, command):
    with open(source) as fh:
        text = fh.read()
    base = subprocess.run(command(source), capture_output=True, text=True)
    print(os.path.basename(source), 'as it is:', (base.stdout.strip().splitlines() or ['?'])[-1])
    if base.returncode != 0:
        return len(table)
    missed = 0
    with tempfile.TemporaryDirectory() as work:
        for name, old, new in table:
            if text.count(old) != 1:
                print(f'NOT APPLIED  {name}: the text to replace is there {text.count(old)} times')
                missed += 1
                continue
            path = os.path.join(work, 'mutant' + os.path.splitext(source)[1])
            with open(path, 'w') as fh:
                fh.write(text.replace(old, new))
            run = subprocess.run(command(path), capture_output=True, text=True)
            wrong = [x for x in run.stdout.splitlines() if x.startswith('WRONG')]
            how = ('%d case%s wrong' % (len(wrong), '' if len(wrong) == 1 else 's') if wrong
                   else (run.stderr.strip().splitlines() or ['?'])[-1][:70])
            if run.returncode == 0:
                missed += 1
                print(f'SURVIVED     {name}')
            else:
                print(f'seen         {name}: {how}')
    print('%d replacements, %d not seen' % (len(table), missed))
    return missed


def main(argv):
    which = argv[1] if len(argv) == 2 else 'both'
    if len(argv) > 2 or which not in ('both', 'rebuild', 'job'):
        print(__doc__)
        return 2
    missed = 0
    if which in ('both', 'rebuild'):
        missed += mutate(os.path.join(HERE, 'from_transcript.py'), REBUILD,
                         lambda path: (sys.executable, '-I', path, '--self-test'))
    if which in ('both', 'job'):
        missed += mutate(os.path.join(HERE, 'job.sh'), JOB,
                         lambda path: (sys.executable, '-I', os.path.join(HERE, 'check_job.py'), '--job', path))
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
