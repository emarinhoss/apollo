#!/usr/bin/env python3
"""Run job.sh on this machine, on a small repository made for it, and rebuild what it sends.

    python3 -I check_job.py [--keep] [--job PATH]

Nothing is rented. Each case runs job.sh with its settings as a job would,
`/bin/sh -lc <text> job.sh NAME=value ...`, in a folder of its own, and holds
its exit status and its log to what job.sh says it does. Files it sends are rebuilt from the log with from_transcript.py,
by the way a session rebuilds them, and compared byte for byte with what the
case wrote. The one thing not done here is `pip install` of a real package,
which needs the network: a job does that.

Exit status 0 if every case is as expected, 1 if not. `--keep` leaves the
folders for reading. `--job PATH` checks another copy of job.sh, which is how
mutate.py sees that a broken one is noticed.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, 'job.sh')
REBUILD = os.path.join(HERE, 'from_transcript.py')
EVERY_BYTE = bytes(range(256)) * 3
SETTINGS = ('REPO', 'BRANCH', 'COMMIT', 'DEPTH', 'PIP', 'RUN', 'LIMIT', 'SEND_LINES', 'WORK')


def git(folder, *words):
    subprocess.run(('git', '-c', 'user.name=check', '-c', 'user.email=check@example.invalid',
                    '-c', 'commit.gpgsign=false') + words, cwd=folder, check=True, capture_output=True)


def repository(top):
    """Two commits on branch `work`: version.txt says 1, then 2."""
    folder = os.path.join(top, 'origin')
    os.mkdir(folder)
    git(folder, 'init', '-q', '-b', 'work')
    commits = []
    for version in ('1', '2'):
        with open(os.path.join(folder, 'version.txt'), 'w') as fh:
            fh.write(version + '\n')
        git(folder, 'add', 'version.txt')
        git(folder, 'commit', '-q', '-m', 'version ' + version)
        done = subprocess.run(('git', 'rev-parse', 'HEAD'), cwd=folder, check=True, capture_output=True, text=True)
        commits.append(done.stdout.strip())
    return 'file://' + folder, commits


def rebuilt(folder, log, name):
    """The file NAME as from_transcript.py makes it from this log, or the reason it does not."""
    transcript, out = os.path.join(folder, 'transcript.jsonl'), os.path.join(folder, 'rebuilt-' + name)
    answer = {'operation': 'logs', 'outcome': {'kind': 'logs', 'job_id': 'job-1', 'lines': log.splitlines()}}
    with open(transcript, 'w') as fh:
        fh.write(json.dumps({'type': 'user', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'x', 'content': json.dumps(answer)}]}}) + '\n')
    done = subprocess.run((sys.executable, '-I', REBUILD, '--job-log', transcript, 'job-1', name, out),
                          capture_output=True, text=True)
    if done.returncode != 0:
        return done.stdout.strip()
    with open(out, 'rb') as fh:
        return fh.read()


def main(argv):
    words = argv[1:]
    keep = '--keep' in words
    job = words[words.index('--job') + 1] if '--job' in words else JOB
    with open(job) as fh:
        script = fh.read()
    top = tempfile.mkdtemp(prefix='check-job-')
    repo, commits = repository(top)
    with open(os.path.join(top, 'every-byte.bin'), 'wb') as fh:
        fh.write(EVERY_BYTE)
    write = 'printf "two\\nlines\\n" > "$OUT/a.txt"; cp "%s" "$OUT/every-byte.bin"' % os.path.join(top, 'every-byte.bin')
    base = {'REPO': repo, 'BRANCH': 'work', 'RUN': write}
    two = {'a.txt': b'two\nlines\n', 'every-byte.bin': EVERY_BYTE}
    cases = [
        # name, settings changed, exit status, lines the log must have, files it must send, names it must not send
        ('two files, one of every byte', {}, 0, ['JOB DONE 2'], two, []),
        ('the branch head', {'RUN': 'cp version.txt "$OUT/v.txt"; "$PY" -c "import sys; print(sys.prefix)" > "$OUT/py.txt"'},
         0, ['JOB DONE 2', ' version 2'], {'v.txt': b'2\n', 'py.txt': None}, []),
        ('an earlier commit', {'COMMIT': commits[0], 'RUN': 'cp version.txt "$OUT/v.txt"'},
         0, ['JOB DONE 2', ' version 1'], {'v.txt': b'1\n'}, []),
        ('a commit the clone does not reach', {'COMMIT': commits[0], 'DEPTH': '1'},
         3, ['JOB FAILED 2', 'is not in the last 1 commits of work'], {}, ['a.txt']),
        ('no such branch', {'BRANCH': 'nowhere'}, 3, ['JOB FAILED 2', 'git clone of ', 'branch nowhere'], {}, ['a.txt']),
        ('no REPO', {'REPO': None}, 5, ['no REPO was given'], {}, []),
        ('no BRANCH', {'BRANCH': None}, 5, ['no BRANCH was given'], {}, []),
        ('no RUN', {'RUN': None}, 5, ['no RUN was given'], {}, []),
        ('an empty RUN', {'RUN': ''}, 5, ['no RUN was given'], {}, []),
        ('a setting misspelt', {'BRANHC': 'work'}, 5, ["'BRANHC=work' is not a setting"], {}, []),
        ('a word that is not NAME=value', {'': 'work'}, 5, ["'work' is not a setting"], {}, []),
        ('a setting where the name goes', {'name': 'COMMIT=' + commits[0], 'RUN': 'cp version.txt "$OUT/v.txt"'},
         5, ["is where the script's name goes"], {}, ['v.txt']),
        ('settings left in env', {'env': {'COMMIT': commits[0], 'RUN': 'cp version.txt "$OUT/v.txt"'}, 'RUN': None},
         0, ['JOB DONE 2', ' version 1'], {'v.txt': b'1\n'}, []),
        ('a word goes before env', {'env': {'COMMIT': commits[0]}, 'COMMIT': commits[1], 'RUN': 'cp version.txt "$OUT/v.txt"'},
         0, ['JOB DONE 2', ' version 2'], {'v.txt': b'2\n'}, []),
        ('a setting with quotes, a dollar and two lines',
         {'RUN': 'printf "%s\\n" "it\'s $HOME" > "$OUT/q.txt"\necho second >> "$OUT/q.txt"'},
         0, ['JOB DONE 2'], {'q.txt': b"it's " + os.environ.get('HOME', '').encode() + b'\nsecond\n'}, []),
        ('a package that cannot be installed', {'PIP': '/no/such/package'}, 4, ['JOB FAILED 2', 'pip install /no/such/package'],
         {}, ['a.txt']),
        ('a line for the log while the program runs',
         {'RUN': write + '; echo "half way there" >&3; echo kept until the end', 'LIMIT': '20s'},
         0, ['JOB DONE 2', 'half way there', 'kept until the end'], two, []),
        ('the program fails after writing', {'RUN': write + '; echo told on the way out; exit 7'},
         7, ['JOB FAILED 2', 'RUN ended with status 7', 'told on the way out', 'exit 7 2'], two, []),
        ('the program runs into its limit', {'RUN': write + '; sleep 30', 'LIMIT': '2s'},
         124, ['JOB FAILED 2', 'RUN was stopped at its limit of 2s'], two, []),
        ('status 124 with no limit set', {'RUN': 'exit 124'}, 124, ['RUN ended with status 124'], {}, []),
        ('a file too large for the log', {'RUN': write + '; head -c 4000 /dev/urandom > "$OUT/big.bin"', 'SEND_LINES': '20'},
         6, ['JOB FAILED 2', 'a file was not sent', 'NOT SENT big.bin: '], two, ['big.bin']),
        ('a file under the default for the log', {'RUN': 'head -c 22000 /dev/urandom > "$OUT/r.bin"'},
         0, ['JOB DONE 2'], {'r.bin': None}, []),
        ('a file over the default for the log', {'RUN': 'head -c 23500 /dev/urandom > "$OUT/big.bin"'},
         6, ['JOB FAILED 2', 'NOT SENT big.bin: ', 'and 400 are left for this log'], {}, ['big.bin']),
        ('two files that fit one at a time and not together',
         {'RUN': 'head -c 1000 /dev/urandom > "$OUT/r1.bin"; head -c 1000 /dev/urandom > "$OUT/r2.bin"', 'SEND_LINES': '25'},
         6, ['JOB FAILED 2', 'NOT SENT r2.bin: ', ' are left for this log'], {'r1.bin': None}, ['r2.bin']),
        ('a name with a space', {'RUN': write + '; echo x > "$OUT/b c.txt"'},
         6, ['JOB FAILED 2', 'a file was not sent', "NOT SENT 'b c.txt'"], two, ['b c.txt', 'b', 'c.txt']),
        ('a folder among the files', {'RUN': write + '; mkdir "$OUT/sub"; echo x > "$OUT/sub/inner.txt"'},
         0, ['JOB DONE 2'], two, ['sub', 'inner.txt']),
        ('a file not sent does not hide the program\'s own failure',
         {'RUN': write + '; echo x > "$OUT/b c.txt"; exit 7'}, 7, ['RUN ended with status 7'], two, ['b c.txt']),
    ]
    def run(numbered):
        number, changed = numbered[0], numbered[1][1]
        work = os.path.join(top, 'case-%02d' % number)
        os.mkdir(work)
        env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
        env.update(changed.get('env', {}))
        settings = dict(base, WORK=work)
        settings.update({k: v for k, v in changed.items() if k not in ('env', 'name')})
        words = [(k + '=' if k else '') + v for k, v in settings.items() if v is not None]
        return work, subprocess.run(['/bin/sh', '-lc', script, changed.get('name', 'job.sh')] + words, env=env,
                                    capture_output=True, text=True, cwd=top)

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        ran = list(pool.map(run, enumerate(cases)))
    wrong = 0
    for (name, changed, status, needed, files, absent), (work, done) in zip(cases, ran):
        log = done.stdout
        faults = []
        if done.returncode != status:
            faults.append('exit status %d, not %d' % (done.returncode, status))
        faults += ['the log has no "%s"' % x for x in needed if x not in log]
        last = log.strip().splitlines()[-1] if log.strip() else ''
        if not last.startswith('JOB DONE 2' if status == 0 else 'JOB FAILED 2'):
            faults.append('the last line is "%s"' % last[:60])
        for x, content in files.items():
            got = rebuilt(work, log, x)
            if not isinstance(got, bytes):
                faults.append('%s: %s' % (x, got[:90]))
            elif content is not None and got != content:
                faults.append('%s came back as other bytes' % x)
        faults += ['"%s" was sent' % x for x in absent if 'BEGIN ' + x in log.splitlines()]
        sent = [x.split(' ', 1)[1] for x in log.splitlines() if x.startswith('BEGIN ')]
        if sorted(sent) != sorted(files):
            faults.append('sent %s, not %s' % (sorted(sent), sorted(files)))
        wrong += bool(faults)
        print(('ok    ' if not faults else 'WRONG ') + name + (': ' + '; '.join(faults) if faults else ''))
    if keep:
        print('kept: ' + top)
    else:
        shutil.rmtree(top)
    print('CHECK ' + ('PASSED: %d cases' % len(cases) if not wrong else 'FAILED: %d of %d' % (wrong, len(cases))))
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
