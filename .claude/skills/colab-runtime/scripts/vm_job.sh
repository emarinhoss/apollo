#!/usr/bin/env bash
# Run a long Python program on a Colab machine without holding a connection open.
#
#   vm_job.sh start  SESSION SCRIPT.py [ARGS...]   upload SCRIPT, start it detached, return at once;
#                                                  prints JOB STARTED pid <n> id <id>, or exits 1
#   vm_job.sh poll   SESSION [BYTES]               the end of its log, JOB <id>, then RUNNING or STOPPED <status>
#   vm_job.sh wait   SESSION [SECONDS]             poll every minute until it stops (default: 3000 s);
#                                                  exit 3 if it is still running then, 4 if the machine is gone
#   vm_job.sh fetch  SESSION REMOTE LOCAL          copy one file back from the machine
#
# `colab exec` waits for the code it sent, and gives up after --timeout seconds
# without output. A job of ten minutes or more is therefore started as its own
# process on the machine, with its output in /content/job.log, and looked at
# with short calls. Each short call also counts as activity, which keeps an
# otherwise idle machine from being taken back.
#
# COLAB    the tool (default: colab on PATH)
set -u
COLAB=${COLAB:-colab}
cmd=${1:-}; session=${2:-}
[ -n "$cmd" ] && [ -n "$session" ] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# The tool is run from /tmp, away from the caller's files, so every path the
# caller gave is made absolute first: a relative one would otherwise be looked
# for, or written, under /tmp.
here=$PWD
abspath() { case "$1" in /*) printf '%s\n' "$1";; *) printf '%s\n' "$here/$1";; esac; }
self=$(abspath "$0")
cd /tmp || exit 1

run_on_vm() {      # run_on_vm FILE.py SECONDS: the kernel runs FILE; nothing else is printed
    timeout $(( $2 + 30 )) "$COLAB" exec -s "$session" -f "$1" --timeout "$2" 2>&1
}

case "$cmd" in
start)
    script=$(abspath "${3:?the Python file to run on the machine}"); shift 3
    [ -f "$script" ] || { echo "no such file: $script"; exit 1; }
    timeout 120 "$COLAB" upload -s "$session" "$script" /content/job.py || { echo "upload failed"; exit 1; }
    job=$(date -u +%Y%m%dT%H%M%S)-$$
    python3 - "$job" "$@" > "$tmp/start.py" <<'PY'
import shlex, sys
# The job runs under a shell that writes its exit status when it ends, so that
# a later call can tell "ended with status N" from "still running" without
# being the parent of the job (the kernel may have been restarted since).
job, args = sys.argv[1], sys.argv[2:]
line = ('python3 -u /content/job.py %s > /content/job.log 2>&1; echo $? > /content/job.status'
        % ' '.join(shlex.quote(a) for a in args))
print("import os, subprocess")
print("job = %r" % job)
print("seen = open('/content/job.id').read().strip() if os.path.exists('/content/job.id') else ''")
print("if seen != job:        # sent twice, this starts one job: see the loop that sends it")
print("    for f in ('/content/job.status', '/content/job.log'):")
print("        if os.path.exists(f): os.remove(f)")
print("    p = subprocess.Popen(['bash', '-c', %r], cwd='/content', start_new_session=True," % line)
print("                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)")
print("    open('/content/job.pid', 'w').write(str(p.pid))")
print("    open('/content/job.id', 'w').write(job)")
print("print('JOB STARTED pid', open('/content/job.pid').read().strip(), 'id', job)")
PY
    # The connection to the machine is sometimes lost as this is sent ("Connection
    # was lost", twice in eleven starts on 24 December 2026). Then nothing says
    # whether the job began, and the files of the job before it are still there
    # for poll to report. So it is sent again, and the machine starts the job
    # only if it has not already started the one with this id.
    for attempt in 1 2 3; do
        out=$(run_on_vm "$tmp/start.py" 60 | tail -3)
        case "$out" in *"JOB STARTED pid"*) printf '%s\n' "$out" | grep "JOB STARTED pid"; exit 0;; esac
        echo "start, attempt $attempt: no answer ($(printf '%s\n' "$out" | tail -1 | cut -c1-100))"
        sleep 5
    done
    echo "JOB NOT STARTED. If poll shows a job, it is an earlier one: compare its id."
    exit 1
    ;;
poll)
    bytes=${3:-1500}
    cat > "$tmp/poll.py" <<PY
import os
log = '/content/job.log'
if os.path.exists(log):
    with open(log, 'rb') as fh:
        fh.seek(max(0, os.path.getsize(log) - $bytes))
        print(fh.read().decode('utf-8', 'replace'))
print('JOB', open('/content/job.id').read().strip() if os.path.exists('/content/job.id') else 'without an id')
if os.path.exists('/content/job.status'):
    print('STOPPED', open('/content/job.status').read().strip())
else:
    pid = open('/content/job.pid').read().strip() if os.path.exists('/content/job.pid') else ''
    try:    # the third field of /proc/PID/stat is the state; Z is a process that has ended
        alive = open('/proc/%s/stat' % pid).read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        alive = False
    print('RUNNING' if alive else 'STOPPED without a status (killed, or never started)')
PY
    run_on_vm "$tmp/poll.py" 60
    ;;
wait)
    limit=${3:-3000}; t0=$(date +%s)
    while :; do
        out=$(bash "$self" poll "$session" 400)
        last=$(printf '%s\n' "$out" | tail -1)
        case "$last" in STOPPED*) printf '%s\n' "$out"; exit 0;; esac
        # A machine Colab has taken back does not come back: say so and stop waiting.
        case "$out" in *"not found"*|*"No active sessions"*)
            printf '%s\n' "$out" | tail -2; echo "the machine '$session' is gone"; exit 4;; esac
        printf '%s  %s\n' "$(date -u +%H:%M:%S)" "$(printf '%s\n' "$out" | grep -v -e '^RUNNING$' -e '^JOB ' | grep . | tail -1 | cut -c1-150)"
        [ $(( $(date +%s) - t0 )) -ge "$limit" ] && { echo "still RUNNING after $limit s"; exit 3; }
        sleep 60
    done
    ;;
fetch)
    remote=${3:?the file on the machine}; local=$(abspath "${4:?where to put it here}")
    mkdir -p "$(dirname "$local")" || exit 1
    timeout 180 "$COLAB" download -s "$session" "$remote" "$local" 2>&1 | tail -2
    [ -s "$local" ] && echo "fetched $local ($(wc -c < "$local") bytes)" || { echo "nothing fetched"; exit 1; }
    ;;
*)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2
    ;;
esac
