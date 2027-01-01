---
name: "hf-runtime"
description: "Run a program on a rented Hugging Face machine (GPU or CPU) from a cloud session with the Hugging Face connector: say the price, start a Job that clones a public repository and runs a command, watch it, bring its result files back through the job's log, and confirm that nothing is left running. Use when the user asks to run something on Hugging Face, on a Hugging Face GPU, as a Hugging Face Job, in a Hugging Face sandbox or workspace, or says hf-runtime."
---

# hf-runtime

Run a program on a Hugging Face machine from a session, and bring its files back.

Everything goes through the Hugging Face connector's tools (`hf_jobs`, `hf_sandbox`, `hf_sandbox_exec`, `hf_sandbox_fs`, `hf_whoami`). The session's container never talks to huggingface.co, so there is no sign-in step and no change to the environment's network.

The four scripts are in the `scripts` folder beside this file. Paths below are relative to this file's folder, and `$SCRATCH` stands for the session's scratchpad folder.

Not for Colab (that is `colab-runtime`), not for a private repository, and not for results larger than a job's log carries: see "Not established". When what the run makes is too large for a log, see first whether the question can be answered on the machine, so that only the answer comes back: the third finding below.

Three rules that are not findings:

- **The owner's token never goes on the machine.** No `secrets`, no forwarded token. A public repository is cloned without one.
- **A word of the command is shown whole to anyone who can list the account's jobs, and is kept in the session's transcript.** Never put a secret in the command or in a setting.
- **Nothing is uploaded to the Hub.** Creating a repository or a bucket needs the owner's word, and a file removed from a public repository stays in its history.

## What is known to work

Checked on 25, 26 and 30 December 2026, on an account without a Pro subscription whose connector has the `jobs` scope.

- **The whole route on a GPU.** A Job on flavor `l4x1` with image `python:3.12` cloned a public GitHub repository, installed `jax[cuda13]` into two environments, ran a timing program for 11 minutes in each, and printed two result files of 16.5 kB into its log. Both were rebuilt in the session with the checksums the job printed. 23 minutes 15 seconds from creation to end: $0.31 at the list price.
- **The same on an A100, with `job.sh` as it is.** On the 26th a Job on flavor `a100-large` ran `scripts/job.sh` with a `RUN` of 44 lines: it made a second environment, checked out a second commit, and ran a measuring program three times, 7 to 12 minutes each. Eleven files, 44 kB together, came back in a log of 311 lines and 24,243 characters and were rebuilt with the checksums the job printed. 27 minutes 35 seconds from creation to end: $1.15 at the list price, where the owner had been told 30 to 40 minutes.
- **A run held to reference files that are not on the machine, and whose own files do not come back.** On the 30th a Job on `a100-large` ran a `RUN` of one line: a program of the repository that does three things and writes what each found as soon as it has it. A run of 14 minutes; a second computation of a minute, which stands in for reference files of megabytes; and the comparison of the two, on the machine. Beside the comparison it wrote a few exact sums of the stand-in's arrays, and those were held to a reference file in the session afterwards. Three JSON files, 27.6 kB together, came back in a log of 211 lines and 15,302 characters. 16 minutes 35 seconds from creation to end: $0.69 at the list price, where the owner had been told 15 to 28 minutes of running and $2.50 at most. The program is `specs/001-accelerated-differentiable-core/evidence/formation/timed_window.py` of the Apollo repository.
- **A machine comes at once.** The command began 15 seconds after the job was created on `l4x1` (one job), 12 seconds after on `a100-large` (one job) and 2 to 11 seconds after on `cpu-basic` (four jobs). An L4 was asked for twice, an A100 once and a `cpu-basic` machine fifteen times, and every request was granted. On the 30th an A100 was asked for once more: the command began 5 seconds after the job was created.
- **A job ends by itself, and says how.** Stage `COMPLETED` when the command ends with status 0; `ERROR` with "Job failed with exit code: 124" when it ends with another; `ERROR` with "Job timeout" at its `timeout`, which counts from creation (a job with `timeout: "1m"` was gone 60.7 seconds after it was created, and the line it had printed stayed in its log); `CANCELED` after `cancel`.
- **A restart of the session does nothing to a job.** The session's worker was restarted while the L4 job ran. The job finished and its log was read afterwards.
- **A log outlives its job.** The L4 job's log was read again 65 minutes after the job ended. How long it is kept was not established.
- **The machine** (`python:3.12` on `l4x1`): Debian 13, Python 3.12.16, 8 CPUs (AMD EPYC 7R13), 30 GB, an NVIDIA L4 with 23,034 MiB, driver 620.73.04. `nvidia-smi` works in the plain image. git, curl, gzip, base64, sha256sum and timeout are there. The command runs as root with `HOME=/root`, and reaches GitHub and PyPI. `pip install "jax[cuda13]==0.11.1"` and `"jax[cuda13]==0.12.2"` each gave a JAX that sees the card with float64; the clone and the first install took about 47 seconds, the second install about 30. `cpu-basic` has 2 CPUs. On `a100-large` the same image has an NVIDIA A100-SXM4-80GB with 81,920 MiB and driver 595.112.13, the clone and the first install took 55 seconds and a second environment about 40. Python's `os.cpu_count()` and `os.sched_getaffinity(0)` both say 96 there (Xeon Platinum 8275CL) where the flavor lists 12 vCPU. On the 30th the same card and driver came again, and the clone with one install took 61 seconds.
- **Results come back through the log.** `scripts/job.sh` prints each result file as base64 between marker lines with its size and SHA-256, and `scripts/from_transcript.py` rebuilds it from the session's own transcript and holds it to that checksum. A file of 22,000 random bytes came back this way: 387 lines of base64, in a log of 401 lines and 31,265 characters that one `logs` call returned whole. A JSON file of 24.7 kB took 158 lines. The largest result of any kind the session kept in one piece from this connector was 36,479 characters.
- **The transcript keeps what was read.** Files were rebuilt again, to the same bytes, after the conversation had been summarized and after the session's container had restarted.
- **The script that ran is the script that was checked.** `scripts/from_transcript.py --job-command` compares the text a job was started with against `scripts/job.sh`, character for character. The text of `job.sh` as it is in this folder ran as a Job on `cpu-basic`, with a package list that has brackets and a `>=` in it, and its files came back. The L4 job ran an earlier form of the same steps, written into its command; the A100 job ran `job.sh` as it is. Given a file as its last argument, the comparison holds the job's `RUN` to that file as well: the A100 job's `RUN` was the 2,106 characters of a file, written out in the call, and was found the same.
- **The job can be rehearsed here first, for nothing.** `job.sh` runs on this machine as it runs there (step 2). Before the A100 was rented, the job ran here in 9.5 minutes with the program in its small form and the CPU's JAX: it showed that the three runs gave their files the names they were meant to have, each with the JAX it was meant to have, and that the log would be 243 lines. The A100 job then ran once, and nothing in it had to be changed.
- **Prices**, per hour at the list price, read on the 25th at 04:20 and 15:38 UTC, on the 26th at 03:41 and 13:25 and on the 30th at 21:07, the same each time, billed by the minute: `cpu-basic` $0.01 (2 CPUs, 16 GB), `cpu-upgrade` $0.03, `t4-small` $0.40, `t4-medium` $0.60, `l4x1` $0.80 (8 CPUs, 30 GB, 24 GB card), `a10g-small` $1.00, `a10g-large` $1.50, `l40sx1` $1.80 (48 GB card), `a100-large` $2.50 (12 CPUs, 142 GB, 80 GB card), `rtx-pro-6000` $2.75 (96 GB card), `h200` $5.00 (141 GB card). Read them again before you quote one: step 1.
- **Cost seen.** Everything done on the 25th, which was one L4 job of 23 minutes, one L4 sandbox that lasted 91 minutes, four CPU sandboxes and nine CPU jobs, comes to about $1.54 at these prices. On the 26th: one A100 job of 27.6 minutes, $1.15, and two price lists of seconds each. On the 30th: one A100 job of 16.6 minutes, $0.69, and one price list. The bill itself was not read: no tool shows it.

Do not spend time on these, which went wrong or misled:

- **A sandbox for a run.** The first timing run was started detached in an L4 sandbox. The session was then away for eight hours, the sandbox ended 45 minutes after the last call to it, and the result files went with it: 91 minutes of an L4, $1.22, for nothing. A sandbox is for trying commands by hand. A run is a Job.
- **Settings in the job's `env`.** A value given there is hidden wherever it appears in the log and in the command the tools show: a commit id given as `COMMIT` read `<redacted>` in the log, and `numpy==2.5.3` given as `PIP` was blanked inside the script's own comment. Values of one to three characters were not hidden. `inspect` shows the names of env variables and not their values. `job.sh` takes its settings as words of the command, which are shown as they are.
- **The `finished` and `truncated` fields of a `logs` result.** `finished` read `false` for jobs that had completed, and `truncated` read `false` for the last 3 lines of 401. The stage is in `inspect`; that a file is whole is what its checksum says.
- **`ps` with no arguments to find a finished job.** It lists running jobs only. `{"all": true}` lists every job of the account.
- **`ps` with `all` to read one job's times.** It returned 60 kB, every job of the account with its whole command, and the session did not keep that in one piece. `inspect` of the one job has `created_at`, `finished_at` and the stage.
- **A `run` call that waits for the owner.** On the 26th one `run` call, for a `cpu-upgrade` machine, waited for an answer in the owner's app, got none while the owner was away, and was closed with nothing started: `ps` showed no job. The `run` calls before it and after it, the A100's among them, were not held. After a `run` call that returned no job id, look with `ps` before you start the job again; and what can be tried here is tried here (step 2), not on a machine that needs a call.
- **A `timeout` set from the running time alone.** On 31 December 2026 a Job on `l4x1` with `timeout: "30m"` waited about 6 minutes for its machine, since `timeout` counts from creation, printed nothing, and read `CANCELED` after the session had watched it run for 23 minutes; nobody had cancelled it, and why was not established. About $0.32 by the list price.
- **A second Job without looking at the account.** The next `run` call, minutes later, was refused with "402 Payment Required" and started nothing.
- **A foreground command in a sandbox that takes more than 55 seconds.** It is killed with signal 9 at its limit, which is 30 seconds unless `--timeout` says more, and 55 at most.

## Not established

- How long a finished job's log is kept beyond an hour.
- The largest log a session takes in one piece. 31,265 characters did; `hf_jobs logs` returns the last `tail` lines, 2000 at most, and has no way to read a log in parts.
- A bucket or a volume for results too large for a log. Not tried: it needs storage on the Hub, which needs the owner's word.
- Any flavor other than `cpu-basic`, `l4x1` and `a100-large`, and any image other than `python:3.12`.
- Why one `run` call waited for the owner's answer and the others did not.
- How many of the 96 CPUs that an `a100-large` machine shows a job may use.
- `hf_jobs uv` and scheduled jobs.
- How minutes are rounded. Costs here are minutes from `created_at` to `finished_at` times the list price.
- A `logs` call made by a subagent. `from_transcript.py` reads the transcript of the main conversation, and the calls here were made there.

## Steps

### 1. Say the price and ask

`hf_whoami` names the account the connector is signed in to. Read the prices with a job on the smallest machine:

```json
{"operation": "run", "args": {"name": "price-list", "image": "python:3.12", "flavor": "cpu-basic",
 "timeout": "5m", "detach": true, "command": ["/bin/sh", "-lc",
 "date -u +%FT%TZ; curl -sS -m 20 https://huggingface.co/api/jobs/hardware | python3 -c \"import json, sys\nfor h in json.load(sys.stdin):\n    a = h.get('accelerator') or {}\n    print(h['name'], h.get('cpu'), h.get('ram'), a.get('quantity', ''), a.get('model', '-'), a.get('vram', ''), round(h['unitCostUSD'] * 60, 2), h.get('availability', ''))\""]}}
```

Then `{"operation": "logs", "args": {"job_id": "<id>", "tail": 60}}`: one line for each flavor, such as `l4x1 8 vCPU 30 GB 1 L4 24 GB 0.8 available`, where 0.8 is dollars per hour.

Tell the owner the flavor, its price per hour, how long you expect the run to take, and the job's `timeout`, which is the most the run can cost. The owner asking for that run is the approval for that run. A larger card, a longer limit or a second run is a new question.

### 2. Check the script here, and rehearse the job

```bash
python3 -I scripts/check_job.py        # CHECK PASSED: 27 cases, in about 20 seconds on four cores
```

It runs `job.sh` on this machine against a small repository it makes, for every way a job can end, and rebuilds each file the script sends. Nothing is rented. After any change to `job.sh` or to `from_transcript.py`, also run `python3 -I scripts/mutate.py`: it breaks each guard in turn (91 replacements, 10 to 13 minutes) and must end with `0 not seen` twice.

Then run the job itself here, when its program has a small form that a CPU can run:

```bash
W=$(mktemp -d "$SCRATCH/rehearsal.XXXXXX")
/bin/sh -lc "$(cat scripts/job.sh)" job.sh "REPO=file://$(git -C /path/to/checkout rev-parse --show-toplevel)" \
    BRANCH=main COMMIT=<commit id> "PIP=jax==0.12.2 numpy==2.5.3" "RUN=$(cat "$SCRATCH/run-small.sh")" \
    LIMIT=40m "WORK=$W" > "$W.log" 2>&1; echo "status $?"; tail -n 3 "$W.log"; ls -l "$W/out"
```

- It is the job's own script and the job's own `RUN`, with the program in its small form and the packages in their CPU form. Keep the `RUN` in a file, and make the small form differ from the real one in as few words as you can: here it was two lines, `REHEARSE=--rehearse` for `REHEARSE=` and `JAX=jax` for `JAX=jax[cuda13]`.
- `REPO=file://...` clones the checkout here, so the work must be committed here, and need not be pushed. `WORK` is a new folder: the script clones into it and makes its environment there.
- Read the log as the job's log will read: the notes on descriptor 3, the `FILE` lines with the names you expect, how many lines of the 400 the files took, and `JOB DONE`.
- What a rehearsal cannot show: the GPU's packages, and whatever the program does only on a GPU.

### 3. Start the job

The job's command is `/bin/sh -lc`, the text of `scripts/job.sh`, a name, and one word for each setting:

```json
{"operation": "run", "args": {"name": "NAME", "image": "python:3.12", "flavor": "l4x1",
 "timeout": "40m", "scheduling_timeout": "10m", "detach": true,
 "command": ["/bin/sh", "-lc", "<the text of scripts/job.sh>", "job.sh",
  "REPO=https://github.com/OWNER/NAME", "BRANCH=main", "COMMIT=<commit id>",
  "PIP=jax[cuda13]==0.12.2 numpy==2.5.3",
  "RUN=\"$PY\" tools/measure.py --out \"$OUT/result.json\"",
  "LIMIT=30m"]}}
```

- The settings are listed at the top of `job.sh`. `RUN` is run by `sh` in the repository's top folder; `"$PY"` is the Python that has `PIP`'s packages; a file written to `"$OUT"` is sent back.
- `python3 -I -c "import json; print(json.dumps(open('scripts/job.sh').read()))"` prints the text as the JSON string to put in the call.
- A `RUN` of more than a line goes in a file, and the whole `command` is made from the two files, not typed: `python3 -I -c "import json, sys; print(json.dumps(['/bin/sh', '-lc', open('scripts/job.sh').read(), 'job.sh'] + sys.argv[2:] + ['RUN=' + open(sys.argv[1]).read()]))" "$SCRATCH/run.sh" REPO=https://github.com/OWNER/NAME BRANCH=main "PIP=jax[cuda13]==0.12.2 numpy==2.5.3" LIMIT=30m` prints it as JSON.
- The fourth word is the script's name and is not read. A setting put there is refused, not dropped.
- `timeout` is the job's hard limit and what the run can cost at most. Its default is 30 minutes. At that limit the machine is taken away and nothing more is printed.
- `LIMIT` stops `RUN` while the job still has time to send what was written. Set it some minutes under `timeout`.
- `detach: true` returns at once with the job's id.

Then, before anything else, see that the job runs the text that was checked:

```bash
T=$(ls -t ~/.claude/projects/*/*.jsonl | head -n 1)      # this session's transcript
python3 -I scripts/from_transcript.py --job-command "$T" JOB_ID scripts/job.sh
python3 -I scripts/from_transcript.py --job-command "$T" JOB_ID scripts/job.sh "$SCRATCH/run.sh"   # when RUN is a file
```

`SAME: job ... ran the 5334 characters of scripts/job.sh`, and the settings as the job has them; with the file, `RUN=<the 2106 characters of .../run.sh>` among them, which says that the job's `RUN` is that file's text, its last newline included. `DIFFERENT` names the first character that differs, in the script or in the `RUN`: cancel the job and start it again.

### 4. Watch it

```json
{"operation": "logs", "args": {"job_id": "JOB_ID", "tail": 5}}
{"operation": "inspect", "args": {"job_id": "JOB_ID"}}
{"operation": "cancel", "args": {"job_id": "JOB_ID"}}
```

- The log shows `START <time>`, the card (or `no nvidia-smi: 2 CPUs`), the commit, `RUN <time>`, and then nothing until the program ends: what the program prints is kept on the machine, and its last 25 lines are shown when it ends. A line that `RUN` writes to descriptor 3 is in the log at once: `echo "step 2 of 5 $(date -u +%T)" >&3`. On the 30th a program wrote one as each of its three parts ended (`--log-fd 3`), and a look at the last lines of the log said which part the job was in.
- The last line is `JOB DONE <time>` or `JOB FAILED <time>: <why>`. The job's exit status is `RUN`'s, or 3 for the clone, 4 for the install, 5 for the settings, 6 for a file that was not sent, 124 for `RUN` stopped at `LIMIT`.
- A job needs no keeping alive and no polling. Look every few minutes, or come back when it is due.
- When `RUN` fails or runs into `LIMIT`, the files it had written are still sent.

### 5. Bring the files back

Read the whole log in one call, in the main conversation, with a `tail` larger than the log (600 covers the default `SEND_LINES` of 400):

```json
{"operation": "logs", "args": {"job_id": "JOB_ID", "tail": 600}}
```

Then rebuild each file from the transcript. Do not copy the lines by hand.

```bash
python3 -I scripts/from_transcript.py --job-log "$T" JOB_ID result.json "$SCRATCH/results/result.json"
```

`REBUILT ...: <n> bytes from <k> lines of the log, SHA-256 ... as the job printed`, or `NOT REBUILT` with the reason, and then nothing is written. Put the files in a new folder of their own and open them as data, not as code.

For a job with several files, the same command without a name and a place lists the names on the log's `FILE` lines, and a loop rebuilds each:

```bash
mkdir "$SCRATCH/results" && names=$(python3 -I scripts/from_transcript.py --job-log "$T" JOB_ID) && for n in $names; do
  python3 -I scripts/from_transcript.py --job-log "$T" JOB_ID "$n" "$SCRATCH/results/$n" || break
done
```

- A file's name may hold letters, digits, dot, dash and underscore. Folders inside `$OUT` are not sent.
- All files of one job share 400 lines of base64 (`SEND_LINES`): about 22 kB of files that do not compress; a JSON result of 16.5 kB took 55, and eleven files of JSON and text, 44 kB together, took 263. A file that does not fit is `NOT SENT` and the job fails with status 6. Raise `SEND_LINES` only in steps, and only after a log of that length has come back whole.

### 6. See that nothing is running, and say what it cost

```json
{"operation": "ps", "args": {}}
```

`"jobs": []`. Then `inspect` gives `created_at` and `finished_at`: the minutes between them times the price is the cost to report, as an estimate. Say it beside what you told the owner in step 1.

`{"operation": "ps", "args": {"all": true}}` shows every job of the account with its whole command, jobs of other work among them, and is long: use it only to find a job whose id is lost, and do not paste it into a file that is committed.

## A sandbox, for trying commands by hand

A sandbox is a machine that stays up between calls. Use the cheapest one to find out what a command does before it goes into a job's `RUN`. It is itself a Job, with a limit of 24 hours.

```json
{"cmd": "create", "args": ["--name", "NAME", "--flavor", "cpu-basic", "--timeout", "10m", "--scheduling-timeout", "5m"]}
{"cmd": "exec", "args": ["HANDLE", "nproc; python3 --version", "--timeout", "50"]}
{"cmd": "exec", "args": ["HANDLE", "sh /sbx/home/work/long.sh", "--detach", "--tag", "long-1"]}
{"cmd": "ps", "args": ["HANDLE"]}
{"cmd": "kill", "args": ["HANDLE", "p-0"]}
{"cmd": "write", "args": ["HANDLE", "/sbx/home/work/long.sh", "--text", "..."]}
{"cmd": "cat", "args": ["HANDLE", "/sbx/home/work/out.json", "--offset", "20000"]}
{"cmd": "terminate", "args": ["HANDLE"]}
```

`create`, `ps`, `kill`, `status` and `terminate` are `hf_sandbox`; `exec` is `hf_sandbox_exec`; `write`, `cat`, `ls` and `mkdir` are `hf_sandbox_fs`. `create` returned `READY` at once all five times, with the handle to use in the other calls. Commands run as user 20000 with home `/sbx/home`. `exec` also takes `--stdin`, `--env NAME=value` and `--workdir`.

- **When a sandbox ends by itself.** When `--timeout` has passed since the last call to it and no detached process is running. Seen: a sandbox with `--timeout 3m` and no call after `create` ended 3 minutes 9 seconds after it was created; one with a detached loop was still up 14 minutes after the last call; then, with a detached `sleep 300` in place of the loop, it ended 5 seconds after the sleep did.
- So a detached process keeps the sandbox, and its price, for as long as it runs, and a hung one for up to 24 hours. Give a detached command its own `timeout`.
- And when the process has ended and the session is away, the sandbox goes with its files.
- `terminate` when the trial is over: `terminated: true`, then `status` says `STOPPED`.
- A text file comes back with `cat`, 20,000 bytes a read (`--max-bytes` up to 100,000, `--offset` for the next part), and is put together with `python3 -I scripts/from_transcript.py "$T" /path/in/sandbox OUT [SHA256]`, which wants the pieces to join without a gap and prints the SHA-256 to compare with `sha256sum` in the sandbox. A file of 21,235 bytes came back in two pieces this way.
