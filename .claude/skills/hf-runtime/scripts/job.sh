#!/bin/sh
# The command of a Hugging Face Job: clone a public repository, install what
# the program needs, run it, and print its result files into the job's log.
# from_transcript.py --job-log rebuilds the files from that log.
#
# Give hf_jobs run this file's text as the third word of the command, a name
# as the fourth (sh takes that word as $0, whatever it is), and one word for
# each setting after it:
#
#     "command": ["/bin/sh", "-lc", "<the text of this file>", "job.sh",
#                 "REPO=https://github.com/OWNER/NAME", "BRANCH=main",
#                 "RUN=\"$PY\" tools/measure.py --out \"$OUT/result.json\""]
#
#   REPO        https address of a public git repository
#   BRANCH      the branch to clone
#   COMMIT      optional: the commit to check out; the clone must reach it
#   DEPTH       optional: how many commits to clone (200)
#   PIP         optional: what to install, as pip takes it, for example
#               PIP=jax[cuda13]==0.12.2 numpy==2.5.3
#   RUN         the command, run by sh in the repository's top folder. "$PY"
#               is the Python that has PIP's packages. Files written to
#               "$OUT" are sent back. What it prints is kept on the machine
#               and the last 25 lines are shown when it ends; a line it
#               writes to descriptor 3 (echo "step 2 of 5" >&3) is in the
#               job's log at once.
#   LIMIT       optional: the longest RUN may take, as timeout(1) takes it
#               (25m). Set it some minutes under the job's own timeout: at
#               the job's timeout the machine is taken away and nothing more
#               is printed, at LIMIT the files written so far are still sent.
#   SEND_LINES  optional: the most lines of base64 for all files together
#               (400: about 22 kB of files that do not compress; a JSON
#               result of 16.5 kB took 55). The session reads the log in one
#               piece, so do not raise it past what a log has been seen to
#               bring back.
#   WORK        optional: the folder to work in (/tmp)
#
# A setting is a word and not a value in the job's "env", because a job's log
# hides an env value wherever it appears (a commit given as COMMIT in env read
# "<redacted>" in the log) and hf_jobs inspect shows the words and not the
# env. A setting left in env is still read.
#
# The log ends with "JOB DONE <time>" or "JOB FAILED <time>: <why>", and the
# job's exit status is RUN's, or 3 clone, 4 install, 5 settings, 6 a file not
# sent, 124 RUN stopped at LIMIT.
set -u
fail() { echo "JOB FAILED $(date -u +%FT%TZ): $1"; exit "$2"; }

echo "START $(date -u +%FT%TZ)"
if command -v nvidia-smi > /dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "no nvidia-smi: $(nproc) CPUs"
fi
case "$0" in
  *=*) fail "'$0' is where the script's name goes, and is not read: put a name, job.sh, before the settings" 5;;
esac
for word in "$@"; do
  case "$word" in
    REPO=*|BRANCH=*|COMMIT=*|DEPTH=*|PIP=*|RUN=*|LIMIT=*|SEND_LINES=*|WORK=*) export "$word";;
    *) fail "'$word' is not a setting: see the top of job.sh" 5;;
  esac
done
[ -n "${REPO:-}" ] || fail "no REPO was given" 5
[ -n "${BRANCH:-}" ] || fail "no BRANCH was given" 5
[ -n "${RUN:-}" ] || fail "no RUN was given" 5
WORK=${WORK:-/tmp}
cd "$WORK" || fail "no folder $WORK" 5

git clone -q --depth "${DEPTH:-200}" -b "$BRANCH" "$REPO" repo || fail "git clone of $REPO, branch $BRANCH" 3
cd repo || fail "no folder repo" 3
if [ -n "${COMMIT:-}" ]; then
  git checkout -q "$COMMIT" || fail "commit $COMMIT is not in the last ${DEPTH:-200} commits of $BRANCH" 3
fi
git log --oneline -1 | cut -c1-100

python3 -m venv "$WORK/env" > "$WORK/pip.log" 2>&1 || { tail -n 15 "$WORK/pip.log"; fail "python3 -m venv" 4; }
"$WORK/env/bin/pip" install -q --upgrade pip >> "$WORK/pip.log" 2>&1
if [ -n "${PIP:-}" ]; then
  # PIP is a list of words, so it is not quoted
  "$WORK/env/bin/pip" install -q $PIP >> "$WORK/pip.log" 2>&1 || { tail -n 15 "$WORK/pip.log"; fail "pip install $PIP" 4; }
fi

PY="$WORK/env/bin/python"
OUT="$WORK/out"
export PY OUT
mkdir -p "$OUT"
echo "RUN $(date -u +%FT%TZ)"
exec 3>&1
if [ -n "${LIMIT:-}" ]; then
  timeout "$LIMIT" sh -c "$RUN" > "$WORK/run.log" 2>&1
else
  sh -c "$RUN" > "$WORK/run.log" 2>&1
fi
s=$?
tail -n 25 "$WORK/run.log" | cut -c1-300
echo "exit $s $(date -u +%FT%TZ)"
why="RUN ended with status $s"
[ "$s" = 124 ] && [ -n "${LIMIT:-}" ] && why="RUN was stopped at its limit of $LIMIT"

left=${SEND_LINES:-400}
for f in "$OUT"/*; do
  [ -f "$f" ] || continue
  n=$(basename "$f")
  case "$n" in
    *[!A-Za-z0-9._-]*)
      echo "NOT SENT '$n': a name may hold letters, digits, dot, dash and underscore only"
      [ "$s" = 0 ] && { s=6; why="a file was not sent"; }
      continue;;
  esac
  gzip -9 -c "$f" | base64 -w 76 > "$WORK/packed"
  lines=$(wc -l < "$WORK/packed")
  if [ "$lines" -gt "$left" ]; then
    echo "NOT SENT $n: $lines lines of base64, and $left are left for this log"
    [ "$s" = 0 ] && { s=6; why="a file was not sent"; }
    continue
  fi
  left=$((left - lines))
  echo "FILE $n $(wc -c < "$f") bytes sha256 $(sha256sum < "$f" | cut -d' ' -f1)"
  echo "BEGIN $n"
  cat "$WORK/packed"
  echo "END $n"
done

[ "$s" = 0 ] || fail "$why" "$s"
echo "JOB DONE $(date -u +%FT%TZ)"
