#!/usr/bin/env python3
"""Rebuild a file that came back from a Hugging Face machine, from this session's own record.

    python3 -I from_transcript.py --job-command TRANSCRIPT.jsonl JOB_ID SCRIPT [RUN_FILE]
    python3 -I from_transcript.py --job-log TRANSCRIPT.jsonl JOB_ID
    python3 -I from_transcript.py --job-log TRANSCRIPT.jsonl JOB_ID NAME OUT
    python3 -I from_transcript.py TRANSCRIPT.jsonl /path/in/sandbox OUT [SHA256]
    python3 -I from_transcript.py --self-test

The Hugging Face connector has no tool that copies a file to the session. What
a tool returns is text, which the model sees and the session's transcript keeps
word for word. This program takes a file out of the transcript and holds it to
a checksum made on the machine, so that nothing is retyped and nothing is
trusted because it looks right.

`--job-command`: whether a job was started with the text of the file SCRIPT.
A job started as `/bin/sh -lc <text> <name> <settings>` gets its script as
text that the model writes out in the call, and a check of the file says
nothing about a job that ran a slip of the pen. The tool shows every job's
command when it is started, inspected or listed; this compares that text with
the file, character for character, and prints the job's settings. Exit status
0 when they are the same, 2 with the place of the first difference when not.
With RUN_FILE the job's one RUN setting is held to the text of that file in
the same way, its last newline included: a RUN of many lines is kept in a
file, the call's words are made from the file, and the job is then compared
with it. The RUN is not printed again after it was found the same.

`--job-log`: a file that a Job printed into its own log, which is all that a
job leaves behind. The job prints

    FILE NAME <bytes> bytes sha256 <hex>
    BEGIN NAME
    <the file through `gzip -9 -c FILE | base64 -w 76`>
    END NAME

and this program takes those lines from the newest `hf_jobs logs` result for
JOB_ID that holds all of them, undoes the base64 and the gzip, and holds the
result to the size and the SHA-256 on the FILE line. Where the log printed
NAME more than once, the last one is taken. Without NAME and OUT it prints
the names on the FILE lines of the newest log of the job that has any, one
to a line and each once, for a loop that rebuilds every file. It lists a
name of letters, digits, dot, dash and underscore that begins with a letter
or a digit, and refuses the log when it names a file in any other way. What
it refuses it says on the standard error, so that a loop gets no words.

Without `--job-log`: a file read from a sandbox with `hf_sandbox_fs cat`, in
one piece or in several (`--offset`). The pieces are put in the order of
their offsets, must join without a gap and add up to the size the sandbox
reported, and the SHA-256 is printed, to be compared with `sha256sum` run in
the sandbox, or is held to the one given. The file is the one of the newest
read that starts at byte 0: that read and the reads after it are used, so
reads of an earlier state of the file are left out, and a file that changed
is read again from its start. Text files only: `cat` returns text. Anything
else is made text in the sandbox first (base64).

Exit status 0 with the file written; 2 when the lines or pieces do not make
the file, with the reason, and nothing is written. `--self-test` makes every
refusal happen on records it writes itself, and exits 0 only if each one is
made.
"""
import base64
import binascii
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import zlib


def results(obj):
    """Every text of every tool result in one line of the transcript."""
    if isinstance(obj, dict):
        if obj.get('type') == 'tool_result':
            c = obj.get('content')
            if isinstance(c, str):
                yield c
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get('text'), str):
                        yield part['text']
        else:
            for v in obj.values():
                yield from results(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from results(v)


def tool_results(transcript, *words):
    """The tool results, as objects, of the transcript's lines that hold every word."""
    with open(transcript, errors='replace') as fh:
        for number, line in enumerate(fh):
            if any(w not in line for w in words):
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            for text in results(entry.get('message', entry)):
                try:
                    r = json.loads(text)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    yield number, r


def jobs_in(obj):
    """Every job a tool result shows: a thing with an id and the command it was started with."""
    if isinstance(obj, dict):
        if isinstance(obj.get('id'), str) and isinstance(obj.get('command'), list):
            yield obj
        for v in obj.values():
            yield from jobs_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from jobs_in(v)


def first_difference(a, b):
    """Where two texts first differ: the length of the shorter one when it begins the other."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def job_command(transcript, job, script, run=None):
    """Whether a job was started as `/bin/sh -lc` with the text of this file, and its RUN with that one's."""
    command = None
    for _, r in tool_results(transcript, job):
        for j in jobs_in(r):
            if j['id'] == job:
                command = j['command']
    if command is None:
        print(f'NOT COMPARED: no command of job {job} is in {transcript}: '
              'the result of its run shows it, and so does an inspect of it')
        return 2
    if len(command) < 3 or command[:2] != ['/bin/sh', '-lc']:
        print(f'NOT COMPARED: job {job} was not started as /bin/sh -lc <text> <name> <settings>')
        return 2
    with open(script) as fh:
        want = fh.read()
    ran = command[2]
    if ran != want:
        at = first_difference(ran, want)
        hidden = ('. A value given in the job\'s env is hidden wherever the command is shown: give the settings as words'
                  if '<redacted>' in ran and '<redacted>' not in want else '')
        print(f'DIFFERENT: job {job} ran {len(ran)} characters and {script} has {len(want)}. They first differ at '
              f'character {at}: the job has {ran[at:at + 40]!r}, the file {want[at:at + 40]!r}{hidden}')
        return 2
    settings = command[4:]
    if run is not None:
        with open(run) as fh:
            want_run = fh.read()
        runs = [w[4:] for w in settings if w.startswith('RUN=')]
        if len(runs) != 1:
            print(f'NOT COMPARED: job {job} has {len(runs)} RUN settings, and one is held to {run}')
            return 2
        if runs[0] != want_run:
            at = first_difference(runs[0], want_run)
            print(f'DIFFERENT: the RUN of job {job} has {len(runs[0])} characters and {run} has {len(want_run)}. '
                  f'They first differ at character {at}: the job has {runs[0][at:at + 40]!r}, '
                  f'the file {want_run[at:at + 40]!r}')
            return 2
        settings = [f'RUN=<the {len(want_run)} characters of {run}>' if w.startswith('RUN=') else w for w in settings]
    print(f'SAME: job {job} ran the {len(want)} characters of {script}, with the settings')
    for word in settings:
        print('  ' + word)
    return 0


def logs_of(transcript, job):
    """The lines of every `hf_jobs logs` result for a job that the transcript holds, the oldest first."""
    for _, r in tool_results(transcript, job):
        o = r.get('outcome')
        if not isinstance(o, dict) or o.get('job_id') != job or not isinstance(o.get('lines'), list):
            continue
        yield o['lines']


def job_files(transcript, job):
    """The names on the FILE lines of the newest log of a job that has any."""
    names, read = [], False
    for lines in logs_of(transcript, job):
        read = True
        here = [p[1] for p in (x.split() for x in lines if x.startswith('FILE '))
                if len(p) == 6 and p[3:5] == ['bytes', 'sha256']]
        if here:
            names = here                 # the newest read that names a file
    if not names:
        print('NO FILES: ' + (f'no log of job {job} read so far has a FILE line' if read
                              else f'no log of job {job} is in {transcript}'), file=sys.stderr)
        return 2
    for name in names:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
            print(f'NO FILES: the log of job {job} names {name!r}, which is not a name this program lists',
                  file=sys.stderr)
            return 2
    print('\n'.join(dict.fromkeys(names)))
    return 0


def from_job_log(transcript, job, name, out):
    """A file a job printed between BEGIN and END, held to its FILE line."""
    head, begin, end = f'FILE {name} ', f'BEGIN {name}', f'END {name}'
    found, why = None, f'no log of job {job} is in {transcript}'
    for lines in logs_of(transcript, job):
        if end not in lines:
            why = f'no log of job {job} read so far has the line {end}'
        elif begin not in lines or not any(x.startswith(head) for x in lines):
            why = (f'the log read last has {end} and not both {begin} and the line '
                   f'{head}<bytes> bytes sha256 <hex>: ask for more lines with tail')
        else:
            found = lines                # the newest read that holds the whole file
    if found is None:
        print('NOT REBUILT: ' + why)
        return 2
    last = len(found) - 1 - found[::-1].index(end)
    first = last - 1 - found[:last][::-1].index(begin)
    said = [x.split() for x in found[:first] if x.startswith(head)]
    if not said or len(said[-1]) != 6 or said[-1][3:5] != ['bytes', 'sha256'] or not said[-1][2].isdigit():
        print(f'NOT REBUILT: no line {head}<bytes> bytes sha256 <hex> is before the last {begin}')
        return 2
    size, want = int(said[-1][2]), said[-1][5]
    try:
        body = gzip.decompress(base64.b64decode(''.join(found[first + 1:last]), validate=True))
    except (binascii.Error, OSError, EOFError, zlib.error) as e:
        print(f'NOT REBUILT: the lines between {begin} and {end} are not a gzip file in base64: '
              f'{type(e).__name__}: {e}')
        return 2
    digest = hashlib.sha256(body).hexdigest()
    if len(body) != size or digest != want:
        print(f'NOT REBUILT: {len(body)} bytes with SHA-256 {digest}; the job printed {size} bytes and {want}')
        return 2
    with open(out, 'wb') as fh:
        fh.write(body)
    print(f'REBUILT {out}: {size} bytes from {last - first - 1} lines of the log, SHA-256 {digest} as the job printed')
    return 0


def from_reads(transcript, remote, out, want=None):
    """A file read from a sandbox in pieces, joined in the order of their offsets."""
    pieces = {}                      # offset -> (bytes, size the sandbox said, line): the newest read wins
    for number, r in tool_results(transcript, remote):
        if r.get('op') != 'cat' or r.get('path') != remote:
            continue
        data = r['content'].encode('utf-8')
        if len(data) != r['bytes']:
            print(f'NOT REBUILT: a piece says {r["bytes"]} bytes and holds {len(data)}: '
                  'the file is not plain text, read it as base64')
            return 2
        offset = r['next_offset'] - r['bytes'] if r.get('truncated') else r['size'] - r['bytes']
        pieces[offset] = (data, r['size'], number)
    if not pieces:
        print(f'NOT REBUILT: no read of {remote} is in {transcript}')
        return 2
    if 0 not in pieces:
        print(f'NOT REBUILT: no read of {remote} starts at byte 0; read it from its start')
        return 2
    size, start = pieces[0][1], pieces[0][2]
    pieces = {o: p for o, p in pieces.items() if p[2] >= start}
    body, at = b'', 0
    while at < size:
        if at not in pieces:
            print(f'NOT REBUILT: no piece starts at byte {at} of {size} after the last read of byte 0; '
                  f'read it with --offset {at}')
            return 2
        data, said, _ = pieces[at]
        if said != size:
            print(f'NOT REBUILT: the piece at {at} is of a file of {said} bytes, the read of byte 0 of one of {size}: '
                  'the file changed between reads, read it all again')
            return 2
        body += data
        at += len(data)
    if at != size:
        print(f'NOT REBUILT: the pieces add up to {at} bytes, the sandbox said {size}')
        return 2
    digest = hashlib.sha256(body).hexdigest()
    if want and digest != want.lower():
        print(f'NOT REBUILT: SHA-256 {digest}, expected {want.lower()}')
        return 2
    with open(out, 'wb') as fh:
        fh.write(body)
    print(f'REBUILT {out}: {size} bytes in {len([o for o in pieces if o < size])} pieces, SHA-256 {digest}'
          + (' as expected' if want else ' (compare with sha256sum in the sandbox)'))
    return 0


def self_test():
    """Each refusal on a record made for it, and the good cases."""
    def result(r, as_list):
        text = json.dumps(r)
        return json.dumps({'type': 'user', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'x',
             'content': [{'type': 'text', 'text': text}] if as_list else text}]}})

    def reads(path, pieces, lie=0):
        """What `cat` returns for a file read in these pieces, one transcript line each."""
        size = len(''.join(pieces).encode())
        lines, at = [], 0
        for i, piece in enumerate(pieces):
            n = len(piece.encode())
            r = {'op': 'cat', 'path': path, 'content': piece, 'bytes': n + lie, 'size': size,
                 'truncated': i < len(pieces) - 1}
            if r['truncated']:
                r['next_offset'] = at + n + lie
            at += n
            lines.append(result(r, i % 2 == 0))
        return lines

    def log(lines, job='j1'):
        return result({'operation': 'logs', 'outcome': {'kind': 'logs', 'job_id': job, 'lines': lines}}, False)

    text = ['{"a": [1.5, 2.5e-07],\n', ' "b": "quote \\" and backslash \\\\"}\n']
    body = ''.join(text).encode()
    good = hashlib.sha256(body).hexdigest()
    other = ['a' * 22, 'b' * 35]                     # another file of the same size, in pieces of the same sizes
    beyond = result({'op': 'cat', 'path': '/f', 'content': 'x' * 22, 'bytes': 22, 'size': 10,
                     'truncated': True, 'next_offset': 22}, True)
    written = result({'op': 'write', 'path': '/f', 'bytes': len(body)}, False)

    def pack(data, spoil=None):
        z = bytearray(gzip.compress(data, 9, mtime=0))
        if spoil == 'block':
            z[10] |= 0b110                           # a deflate block of the reserved type
        return base64.encodebytes(bytes(z)).decode().split()

    def printed(data, name='f.json', size=None, digest=None, spoil=None):
        return ['FILE %s %d bytes sha256 %s' % (name, len(data) if size is None else size,
                                                 digest or hashlib.sha256(data).hexdigest()),
                'BEGIN ' + name] + pack(data, spoil) + ['END ' + name]

    def shown(command, job='j1', how='run'):
        """What the tool returns when it starts, inspects or lists a job."""
        j = {'id': job, 'command': command, 'flavor': 'cpu-basic', 'owner': {'id': 'someone', 'name': 'n'}}
        outcome = {'run': {'kind': 'job', 'job': j},
                   'inspect': {'kind': 'inspections', 'inspections': [{'job_id': job, 'status': 'COMPLETED', 'job': j}]},
                   'ps': {'kind': 'jobs', 'jobs': [{'id': 'j0', 'command': ['true']}, j]}}[how]
        return result({'operation': how, 'outcome': outcome}, how == 'ps')

    script = 'set -u\necho "one $1"\n# numpy==2.5.3\n'
    run_text = 'echo "$OUT"'
    start = ['/bin/sh', '-lc', script, 'job.sh', 'REPO=https://example.invalid/r', 'RUN=' + run_text]
    whole = ['RUN'] + printed(body) + ['RUNS DONE']
    assert len(whole) == 7, whole                    # the file is lines 3 and 4, which the cases below take out
    stale = printed(b'an earlier state of the file, which the job printed first\n')
    cases = [
        # what is asked for, the transcript, exit status, words of the answer
        (['/f', good], reads('/f', text), 0, 'REBUILT'),
        (['/f'], reads('/f', text), 0, 'compare with sha256sum'),
        (['/f', good.upper()], reads('/f', text), 0, 'as expected'),
        (['/f', '0' * 64], reads('/f', text), 2, 'expected 0000'),
        (['/f'], reads('/f.bak', text), 2, 'no read of /f is in'),
        (['/f', good], [written] + reads('/f', text), 0, 'REBUILT'),
        (['/f'], reads('/f', text)[:1], 2, 'no piece starts at byte 22'),
        (['/f'], reads('/f', text, lie=1), 2, 'not plain text'),
        (['/f'], reads('/f', text)[:1] + reads('/f', ['y' * 22, 'tail!'])[1:], 2, 'changed between reads'),
        (['/f'], [beyond], 2, 'add up to 22 bytes'),
        (['/f', good], reads('/f', ['old\n']) + reads('/f', text), 0, 'REBUILT'),
        (['/f', good], reads('/f', other + ['c' * 30]) + reads('/f', text), 0, 'REBUILT'),
        (['/f'], reads('/f', other)[1:] + reads('/f', text)[:1], 2, 'after the last read of byte 0'),
        (['/f'], reads('/f', text)[1:], 2, 'starts at byte 0'),
        (['--job-log', 'j1', 'f.json'], [log(whole)], 0, 'REBUILT'),
        (['--job-log', 'j1', 'f.json'], [log(whole + ['see j1'], 'j2')], 2, 'no log of job j1 is in'),
        (['--job-log', 'j1', 'f.json'], [result({'outcome': {'kind': 'inspections', 'job_id': 'j1'}}, False)],
         2, 'no log of job j1 is in'),
        (['--job-log', 'j1', 'f.json'], [log(whole[:-3])], 2, 'has the line END f.json'),
        (['--job-log', 'j1', 'f.json'], [log(whole[3:])], 2, 'ask for more lines'),
        (['--job-log', 'j1', 'f.json'], [log(whole[2:])], 2, 'ask for more lines'),
        (['--job-log', 'j1', 'f.json'], [log(whole[:2] + whole[3:])], 2, 'ask for more lines'),
        (['--job-log', 'j1', 'f.json'], [log(whole), log(whole[3:]), log(whole[:-3])], 0, 'REBUILT'),
        (['--job-log', 'j1', 'f.json'], [log(printed(b'something else\n')), log(whole)], 0, 'REBUILT'),
        (['--job-log', 'j1', 'f.json'], [log(stale + whole)], 0, 'REBUILT'),
        (['--job-log', 'j1', 'f.json'], [log(whole[2:] + stale[:1])], 2, 'is before the last BEGIN'),
        (['--job-log', 'j1', 'f.json'], [log(['FILE f.json many bytes sha256 ' + good] + whole[2:])], 2,
         'is before the last BEGIN'),
        (['--job-log', 'j1', 'f.json'], [log(whole[:3] + whole[4:])], 2, 'BadGzipFile'),
        (['--job-log', 'j1', 'f.json'], [log(whole[:4] + whole[5:])], 2, 'EOFError'),
        (['--job-log', 'j1', 'f.json'], [log(whole[:3] + ['not base64!'] + whole[4:])], 2, 'Error: '),
        (['--job-log', 'j1', 'f.json'], [log(printed(body, spoil='block'))], 2, 'error: Error -3'),
        (['--job-log', 'j1', 'f.json'], [log(printed(body, digest='0' * 64))], 2, 'the job printed 57 bytes and 0000'),
        (['--job-log', 'j1', 'f.json'], [log(printed(body, size=56))], 2, 'the job printed 56 bytes'),
        (['--job-command', 'j1'], [shown(start)], 0, 'SAME: job j1 ran the %d characters of ' % len(script)),
        (['--job-command', 'j1'], [shown(start, how='inspect')], 0, '\n  RUN=echo "$OUT"'),
        (['--job-command', 'j1'], [shown(start, how='ps')], 0, '\n  REPO=https://example.invalid/r\n'),
        (['--job-command', 'j1'], [shown(start[:2] + [script.replace('one', 'two')] + start[3:])], 2,
         "They first differ at character 13: the job has 'two $1"),
        (['--job-command', 'j1'], [shown(start[:2] + [script + 'more\n'] + start[3:])], 2,
         "They first differ at character %d: the job has 'more" % len(script)),
        (['--job-command', 'j1'], [shown(start[:2] + [script[:-3]] + start[3:])], 2,
         "They first differ at character %d: the job has ''" % (len(script) - 3)),
        (['--job-command', 'j1'], [shown(start + ['NOTE=as j1 had it'], job='j2')], 2, 'no command of job j1 is in'),
        (['--job-command', 'j1'], [log(whole)], 2, 'no command of job j1 is in'),
        (['--job-command', 'j1'], [result({'operation': 'x', 'outcome': {'owner': {'id': 'j1', 'name': 'n'}}}, False)],
         2, 'no command of job j1 is in'),
        (['--job-command', 'j1'], [shown(['python3', '-c', script])], 2, 'was not started as /bin/sh -lc'),
        (['--job-command', 'j1'], [shown(['/bin/sh', '-lc'])], 2, 'was not started as /bin/sh -lc'),
        (['--job-command', 'j1'], [shown(start[:2] + [script.replace('numpy==2.5.3', '<redacted>')] + start[3:])], 2,
         'give the settings as words'),
        (['--job-command', 'j1'], [shown(start[:2] + [script.replace('one', 'two')] + start[3:])], 2,
         "the file 'one $1"),
        (['--job-command', 'j1', 'run'], [shown(start)], 0, '\n  RUN=<the %d characters of ' % len(run_text)),
        (['--job-command', 'j1', 'run'], [shown(start)], 0, '\n  REPO=https://example.invalid/r\n'),
        (['--job-command', 'j1', 'run'], [shown(start[:5] + [start[5] + ' more'])], 2,
         "They first differ at character %d: the job has ' more', the file ''" % len(run_text)),
        (['--job-command', 'j1', 'run'], [shown(start[:5] + ['RUN=echo'])], 2,
         "the RUN of job j1 has 4 characters and"),
        (['--job-command', 'j1', 'run'], [shown(start[:5] + ['RUN=echo'])], 2,
         "They first differ at character 4: the job has '', the file ' \"$OUT\"'"),
        (['--job-command', 'j1', 'run'], [shown(start[:5])], 2, 'has 0 RUN settings'),
        (['--job-command', 'j1', 'run'], [shown(start + [start[5]])], 2, 'has 2 RUN settings'),
        (['--job-command', 'j1', 'run'], [shown(start[:2] + [script + 'more\n'] + start[3:])], 2,
         "They first differ at character %d: the job has 'more" % len(script)),
        (['--job-log', 'j1'], [log(whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(printed(b'x\n', name='a.txt') + whole)], 0, 'a.txt\nf.json'),
        (['--job-log', 'j1'], [log(stale + whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(printed(b'x\n', name='a.txt')), log(whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(whole), log(['RUN'])], 0, 'f.json'),
        (['--job-log', 'j1'], [log(['FILE of the day'] + whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(['FILE x.bin 3 octets sha256 ' + good] + whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(['FILE y.bin 3 bytes sha256'] + whole)], 0, 'f.json'),
        (['--job-log', 'j1'], [log(whole + ['see j1'], 'j2')], 2, 'no log of job j1 is in'),
        (['--job-log', 'j1'], [log(['RUN', 'RUNS DONE'])], 2, 'read so far has a FILE line'),
        (['--job-log', 'j1'], [log(printed(body, name='../x') + whole)], 2, "names '../x', which is not a name"),
        (['--job-log', 'j1'], [log(printed(body, name='-x') + whole)], 2, "names '-x', which is not a name"),
    ]
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        t, out, sh = os.path.join(d, 't.jsonl'), os.path.join(d, 'out'), os.path.join(d, 'job.sh')
        rn = os.path.join(d, 'run.sh')
        with open(sh, 'w') as fh:
            fh.write(script)
        with open(rn, 'w') as fh:
            fh.write(run_text)
        for args, lines, status, words in cases:
            if os.path.exists(out):
                os.remove(out)
            with open(t, 'w') as fh:
                fh.write('\n'.join(lines) + '\n')
            said, aside = io.StringIO(), io.StringIO()
            names = args[0] == '--job-log' and len(args) == 2       # the files of a log are asked for
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(aside):
                got = main(['x'] + ([args[0], t, args[1], sh] + [rn] * (args[2:] == ['run']) if args[0] == '--job-command'
                                    else [args[0], t, args[1]] if names
                                    else [args[0], t] + args[1:] + [out] if args[0] == '--job-log'
                                    else [t, args[0], out] + args[1:]))
            answer = (said.getvalue() + aside.getvalue()).strip()
            makes = status == 0 and args[0] != '--job-command' and not names    # only a rebuilt file is written
            ok = got == status and words in answer and os.path.exists(out) == makes
            if names:                       # these names and no others, or nothing that a loop would take for a name
                ok = ok and said.getvalue().strip() == (words if status == 0 else '')
            else:
                ok = ok and not aside.getvalue()
            if ok and makes:
                with open(out, 'rb') as fh:
                    ok = fh.read() == body
            failed += not ok
            print(('ok    ' if ok else 'WRONG ') + answer.replace(d, '').replace('\n', ' | ')[:150])
    print('SELF-TEST ' + ('PASSED: %d cases' % len(cases) if not failed
                          else 'FAILED: %d of %d' % (failed, len(cases))))
    return 1 if failed else 0


def main(argv):
    if argv[1:] == ['--self-test']:
        return self_test()
    if len(argv) in (5, 6) and argv[1] == '--job-command':
        return job_command(*argv[2:])
    if len(argv) == 4 and argv[1] == '--job-log':
        return job_files(*argv[2:])
    if len(argv) == 6 and argv[1] == '--job-log':
        return from_job_log(*argv[2:])
    if len(argv) in (4, 5) and not argv[1].startswith('--'):
        return from_reads(*argv[1:])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
