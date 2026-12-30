# The formation run timed on a rented A100, 2026-12-30

What `../../timed_window.py` wrote on the card, and what its scoring says of
it. `tasks.md`, "SC-005 on an A100, 2026-12-30", and `research.md` §6, "An
A100", quote from `score.txt`.

| file | made by | where |
| --- | --- | --- |
| `machine.json`, `run.json`, `window.json` | `timed_window.py job --out "$OUT" --log-fd 3` at commit a501f36, as the `RUN` of `.claude/skills/hf-runtime/scripts/job.sh`, with `PIP=jax[cuda13]==0.12.2 numpy==2.5.3 scipy==1.18.1 pydantic==2.13.5` and `LIMIT=55m` | a Hugging Face Job on flavor `a100-large`, image `python:3.12`, with a time limit of 59 minutes: an NVIDIA A100-SXM4-80GB, driver 595.112.13, Python 3.12.16. Created at 21:17:28 UTC and ended at 21:34:03 |
| `score.json`, `score.txt` | `timed_window.py score FOLDER --solver RUN --steps STEPS --out FOLDER/score.json`, as that program is at the commit which added this folder. `score.txt` is what it printed. RUN is a folder of `../../cpp_frames.py` at the deck's step that holds frame 1, and STEPS one of `../../solver_steps.py --frames 1 --device cpu` | the development container |

- `machine.json`: the card, the versions, the commit, and how each of the
  job's three parts ended, with the answer of `python3 -m apollo run`.
- `run.json`: what `../../timed_run.py` says of the run's folder: the seconds
  and the steps of each of the 21 output intervals.
- `window.json`: the run's frames 1 to 6 against the frames of the core
  stepped as the C++ solver steps, by the committed window; and, for each of
  those stepped frames, four exact sums of every component under fixed
  signs, to hold against the solver's own frames wherever those are.

The run's frames are megabytes each and stayed on the machine. The three files
came back through the job's log and were rebuilt from it by
`.claude/skills/hf-runtime/scripts/from_transcript.py`, which holds each to
the SHA-256 the job printed:

    451672c5bb731f460c44e0fdcfc7eadebb8f8d9eb1263d8f51ab57b8040a727a  machine.json
    97ca78d518aa38479de2571bfd6ba87c319b402d8d7b849f697ca88487740627  run.json
    283037ee2390a70e85b7d5581649a9370ca9c6106386be2112ce87d1115b88d4  window.json

Without `--solver`, `score` prints everything but the last three lines,
which need a frame of the C++ solver: about half an hour of one core for
frame 1 with `cpp_frames.py`, and the frame must be the one whose digest
`../../window.json` carries, or the comparison is refused. The last line
also needs STEPS, 43 minutes on this container's four cores. That folder's
record names its commit as `6a5771d…-dirty`: it was started at a501f36, the
branch was brought to 6a5771d under it while it ran, and the files of this
commit were not yet committed when it ended. No file under `apollo/core`,
`apollo/config`, `apollo/io` or `evidence/formation` differs between
a501f36 and 6a5771d.
