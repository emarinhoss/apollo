---
name: "colab-runtime"
description: "Run a program on a Google Colab machine (GPU or CPU) from a cloud session with Google's colab command-line tool: sign in without a browser, start a machine, run a long job detached, copy the results back, stop the machine. Use when the user asks to run something on Colab, on a Colab GPU, with the Colab CLI, or says colab-runtime."
---

# colab-runtime

Run a program on a Colab machine from a session that has no browser, and bring its files back.

The two scripts are in the `scripts` folder beside this file. Paths below are relative to this file's folder, and `$SCRATCH` stands for the session's scratchpad folder.

Not for a notebook a person will run by hand in the browser, and not for Hugging Face Jobs.

## What is known to work

Checked on 24 December 2026 with `google-colab-cli` 0.8.1, from a cloud session behind the session proxy.

- **The whole route**: sign-in, a machine in 4 seconds, code run on it, a 17-minute job run detached on a T4, files copied back, machine stopped. Commands to the machine's kernel are WebSocket traffic and they do pass the session proxy. The same route was used that evening on three L4 machines, two T4 machines and a CPU machine.
- **The pattern `*.prod.r.colab.dev` works at once.** After the owner added it in the environment's settings, a new machine was reachable from the session that was already running, with no card.
- **Sign-in survives restarts.** The token is kept in `~/.local/share/python_keyring/keyring_pass.cfg` and was still valid after three restarts of the session's container.
- **Machine types** the owner's subscription may ask for: `T4`, `L4`, `A100`, `G4` (and no `--gpu` for a CPU machine). A T4 and a CPU machine were granted within 4 seconds every time they were asked for. An L4 was granted on some requests and not on others, and an A100 never: see "A larger card" below.
- **Cost seen**: CPU machine 0.08 compute units an hour, T4 1.32, L4 2.73. Everything done on 24 December 2026, on three L4 machines, four T4 machines and two CPU machines, took the balance from 200.00 to 194.62. Read the rate from `colab usage` once the machine exists; do not quote these for another type.
- **The machine**: Python 3.13, JAX 0.11.1 and git were there, and JAX saw the T4 with nothing installed. It reaches GitHub and PyPI.

Do not spend time on these, which failed when tested in December 2026:

- **Leaving a process waiting for the sign-in code.** The tool's own sign-in prints a link and waits on its terminal. The container was restarted while the owner fetched the code, the process died, and the code could not be used ("Invalid code verifier"). `scripts/signin.py` splits the sign-in into two short steps and keeps the pending part in a file.
- **Leaving a machine unattended while an approval card waits.** One T4 with nothing connected was gone when its card was answered after 29 minutes; by the units it had used it lasted about 20. Another was still there after 12 minutes. The container is stopped while a card waits, so nothing here can keep the machine alive. See step 4.
- **A second GPU machine while one is held.** Refused at once with "Allocation refused (precondition failed)". Stop the first one.
- **Waiting for an A100, or taking one refusal of an L4 as final.** See "A larger card" below.
- **The Drive API through the proxied Google credential** (`curl https://www.googleapis.com/drive/v3/...`): HTTP 403, `ACCESS_DENIED`. Use the Google Drive connector tools for Drive.
- **`colab auth` and `colab drivemount` for the tool's own sign-in.** They sign the *machine* in to Google Cloud or mount Drive on it. They are not the tool's sign-in.

## What T503 showed, 31 December 2026 and 1 January 2027

- **An L4 was refused six times in 15 minutes with HTTP 503; a T4 was granted at the first request**, both times one was asked for.
- **A job that runs unattended** was one script on this side: ask until granted, `vm_job.sh start`, poll, fetch one results file and the log every three minutes, stop the machine at the limit or the end. The job appended each result, gzipped and in base64 between marker lines with its size and SHA-256, to that one file, so a cut job had already given back what it had finished.
- **One limit for a whole job lets one part take the others' time.** The second job was cut at 60 minutes while still in its first part, and the three parts after it, each a few minutes, never began. Give every part a limit of its own and put the sure parts first.
- **`python3 -m venv` on the machine fails at `ensurepip`** and exits nonzero; `|| (pip install -q virtualenv && virtualenv -q venv)` worked.
- The balance can go up between two readings (the account was topped up), so what a job cost is worked out from its minutes and the rate.

## A larger card

What 24 December 2026 showed, from the tool's own log (`~/.config/colab-cli/colab.log`):

- **L4**: refused nine times running over three hours (16:34 to 19:45 UTC), then granted on three of the next seven requests (19:49, 20:33 and 21:04). The answer to every request, granted or refused, came after about 30 seconds. So one refusal says little: ask again a few times, 20 seconds apart, before giving up.
- **A100**: refused all fourteen times it was asked for while no other GPU was held, from 16:37 to 21:58 UTC, twice of those with `--high-mem`. It was never granted.
- **G4**: refused twice in the same way, and with `--high-mem` rejected at once with HTTP 400, "Backend rejected accelerator", which the message reads as no quota or entitlement.
- Always ask with `COLAB_CLI_ASSIGN_RETRIES=0`, so that one refused attempt takes 30 seconds and not 3 minutes.
- The tool ignores `--high-mem` for an L4, which has one shape.
- Why a request is refused was not established. The tool's own message names two causes: an account that is newly entitled or has not yet accepted Colab's terms in the browser, and no capacity. That the L4 was granted between refusals points to capacity for that type.
- If the work can run on a T4, run it there first and keep the result; a larger card is then a second file, not the only one.

## Steps

### 1. Check the network

The tool talks to two kinds of host.

| Host | What for | How it gets allowed |
|---|---|---|
| `colab.research.google.com` | start, list and stop machines | `update_environment`, one approval card, once |
| `8080-<machine>-<x>.<region>.prod.r.colab.dev` | run code and copy files on one machine | see step 4 |

Google's sign-in hosts (`oauth2.googleapis.com` and others under `googleapis.com`) are in the default list when the environment's "Allow package managers" box is ticked.

Call `get_environment` first. If `*.prod.r.colab.dev` is already in the allowed hosts, step 4 needs no card.

### 2. Install the tool

```bash
python3 -m venv "$SCRATCH/colab-env"
"$SCRATCH/colab-env/bin/pip" install -q google-colab-cli keyrings.alt
export COLAB="$SCRATCH/colab-env/bin/colab"
```

`keyrings.alt` gives the tool a keyring that works without a desktop. Without it the tool asks for a new code on every command.

Run every `colab` command from `/tmp` or another folder that holds none of your own Python files.

### 3. Sign in

```bash
"$SCRATCH/colab-env/bin/python" scripts/signin.py status     # already signed in? then skip this step
"$SCRATCH/colab-env/bin/python" scripts/signin.py start      # prints PKCE: yes, and LINK: ...
```

Give the owner the link. Tell them, in a few lines:

- to open it with the Google account that has the Colab subscription, and approve
- that Google then shows a one-time code, and that you need that code
- what the approval covers: Colab, Google Cloud, Drive files the tool creates, their email and profile
- that the code works once and only together with a file kept on this machine (this is what `PKCE: yes` means; if the script prints `PKCE: NO`, stop and do not ask for the code)
- that the sign-in is stored in plain text in this session's container only, and that they can remove it under third-party access in their Google account

When the code arrives:

```bash
printf '%s\n' 'THE-CODE' | "$SCRATCH/colab-env/bin/python" scripts/signin.py finish   # SIGNED IN: ...
```

If Google refuses the code, run `start` again and send the new link. A code never works with a link other than the one it came from.

### 4. Start a machine and get its address allowed

Say what the run will cost before the first machine: the type, the expected time, and the balance from `colab usage`. The owner asking for a Colab run is the approval for that run; a larger or different run is a new question.

```bash
cd /tmp
"$COLAB" usage                                   # balance, and the types the account may use
COLAB_CLI_ASSIGN_RETRIES=0 timeout 120 "$COLAB" new -s NAME --gpu T4     # "Session READY." in about 4 s
python3 -I -c "import json,os; d=json.load(open(os.path.expanduser('~/.config/colab-cli/sessions.json'))); print(d['NAME']['url'])"
```

The last line prints the machine's own address. That file also holds the machine's access token: print the `url` field only.

If `*.prod.r.colab.dev` is not allowed in the environment, the address needs a card now:

1. Call `get_environment`, then `update_environment` with the exact host in `add_allowed_hosts`. Remove the hosts of machines that are gone in the same call. The last machine's address stays in the list when the work ends: tell the owner, and remove it with the next change.
2. **Before the call, tell the owner that the card must be answered within about 15 minutes**, because Colab takes back a machine that nothing is connected to. If the card waits longer, the machine is gone when you come back: `colab sessions` says "No active sessions found", and you start again with a new machine and a new card.
3. `update_environment` refuses a pattern such as `*.prod.r.colab.dev`. Only the owner can add it, in the environment's settings (the environment menu in the session's title bar, Edit, Network access, Allowed domains). With it there are no cards and no time limit. Recommend it when more than one machine is expected.

### 5. Run the job

Short code, which ends within the time limit you give:

```bash
timeout 150 "$COLAB" exec -s NAME -f short.py --timeout 120
```

Always put an outer `timeout` around `colab`, a little longer than `--timeout`. `--timeout` counts seconds without output, and its default is 30.

A job of minutes or hours runs as its own process on the machine:

```bash
bash scripts/vm_job.sh start NAME job.py [ARGS...]    # uploads job.py, starts it, returns at once
bash scripts/vm_job.sh poll  NAME                     # end of its log, JOB <id>, then RUNNING or STOPPED <status>
bash scripts/vm_job.sh wait  NAME 3000                # one line a minute until it stops
```

- `start` ends with `JOB STARTED pid <n> id <id>` and exit status 0, or with `JOB NOT STARTED` and exit status 1. Read that line. Do not pipe `start` into `tail` and go on: the pipe hides the status.
- The job's output is in `/content/job.log` on the machine, its exit status in `/content/job.status`, its id in `/content/job.id`.
- `STOPPED 0` means the job ended well. `STOPPED without a status` means it was killed or never started.
- **A call can fail with "Connection was lost"**: it happened to two of the 21 job starts on 24 December 2026, the fourth and the tenth, and to two polls. A poll that fails is simply made again. A start is the dangerous one: the job may or may not have begun, and the files of the job before it are still on the machine, so the next `poll` can report that earlier job's `STOPPED 0`. This cost a wrong reading once. `start` therefore gives each job an id, sends the start up to three times, and the machine starts a job only if it has not seen that id; `poll` prints the id, so compare it with the one `start` printed when in doubt.
- There is no command to stop a job. Send a short `colab exec` that ends the process group of the pid in `/content/job.pid`, or stop the machine.
- Poll every few minutes. The job that worked was polled every one to three minutes; the other session kept its machines with one small `colab exec` every five.
- `wait` ends with status 3 if the job is still running at the limit, and 4 if the machine is gone. Do not pipe it into `tail` or `cut` when you want to watch it: the pipe holds the lines back until the end.
- Make the job print its own last line (`DONE <files>` or `FAILED <why>`), and write its result files as it goes. Copy a result file back as soon as the log says it is written, so that a lost machine costs only what was still running.

A public repository is cloned by the job itself, on the machine. Do not upload a checkout file by file.

### 6. Copy the results back

```bash
bash scripts/vm_job.sh fetch NAME /content/path/on/machine.json local/path.json
```

One file per call; the local folder is made if it is not there. For many files, make the job pack them into one archive first. Open what comes back as data, not as code.

### 7. Stop the machine and check

```bash
timeout 120 "$COLAB" stop -s NAME
"$COLAB" sessions        # "No active sessions found on server."
"$COLAB" usage           # Usage rate: 0.00/hr
```

Colab bills for as long as the machine exists, whether a job runs on it or not. A machine that is not stopped keeps spending compute units until Colab takes it back. Report the balance before and after.

When the work is finished, run `"$COLAB" logout` unless the owner asked to keep the sign-in for a later run, and say which you did.

## Google Drive on the machine

Not needed to bring back a few files: step 6 does that. Drive is for a queue or for results too large to copy.

This part worked in another session in November 2026 and was not run again in December:

- `colab drivemount -s NAME` prints a second Google link. The owner approves it; there is no code. The command then waits for Enter on its standard input.
- If the command then fails with a timeout after "Credentials propagated", mount from the machine instead: run `from google.colab import drive; drive.mount('/content/drive', timeout_ms=300000)` with `colab exec ... --timeout 330`.
- The approval is needed again on every new machine.
