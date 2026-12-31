# A trial merge with specification 002, 2026-12-31

Specification 002 reached its gate on `claude/normalized-multifluid`, at
`03fcb2e`, while Milestone 5 stood at T503 on this branch, at `b24d3b1`.
Action 10 of `gates/G4.md` has the two meet on a merged head. This is what the
review ran before anyone merged, to find what that merge has to settle.
Nothing here is a merge of record, and nothing was pushed to either branch.

All of it ran on the four cores of a CPU, in clean clones, with the C++ solver
built and named by `APOLLO_BIN`.

## Specification 002's own head

| command, at `03fcb2e` | what it said |
| --- | --- |
| `python3 -m apollo.verify.gate_g1 --jobs 2 --check` | `the evidence is reproduced`, in 15 minutes |
| `python3 -m apollo.verify.gate_g2 --check`, and `gate_g3`, `gate_g4` | `the committed evidence is reproduced`, each |
| `python3 -m apollo.verify.decks --jobs 2` | `29 decks run, 21 are refused; worst initial state 2.8e-16, worst residual over its terms 4.8e-15` |

The last line is that of `gates/G2.md` §3.5, figure for figure. These are the
checks that specification 002's task file lists as not run at its gate. It
lists them for the merged head, which is next.

T404's fit with `references` was made by specification 002 on its branch
(its N07, `evidence/results/fit-with-references.txt` there): 2.4e-11 of the
stored sigma from the stored value. The review read that file and did not run
the fit.

## The merge

`git merge` of `03fcb2e` into `b24d3b1` stops at three conflicts:

- `.github/workflows/ci.yml`: the number of tests, 330 here and 341 there,
  in two jobs;
- `apollo/config/parameters.py`: an import on each side;
- `apollo/core/driver.py`: `run`, which both branches rewrote. Milestone 5
  took what it decides at a frame apart into functions that
  `apollo/sweep/batch.py` calls as well. Specification 002 gave it `outside`,
  the units its frames are written in.

`resolve.py` resolves them one way: Milestone 5's functions stay, and `run`
takes `outside` as specification 002 has it. On that tree:

| command | what it said |
| --- | --- |
| `python3 apollo/tests/run.py --expect-tests 376 --expect-skips 0` | `376 ran, 0 skipped, as expected`, in 62 minutes beside other runs |
| `python3 -m apollo.verify.gate_g1 --jobs 2 --check` | `the evidence is reproduced`, in 12 minutes |
| `gate_g2 --check`, `gate_g3 --check`, `gate_g4 --check` | `the committed evidence is reproduced`, each |
| `python3 -m apollo.verify.decks` | the line above |

376 is the 330 of this branch and the 46 that specification 002 added to the
295 it started from. The suite ran on the merge with `7a9eeb8`, one commit
before `b24d3b1`; the two differ in `evidence/sweep/run_t503.sh` alone, and
`resolve.py` gives the same three files on both.

`python3 specs/001-accelerated-differentiable-core/gates/G4/review/stored.py OUT`
on that tree: every defect of the milestones' own programs can still be
planted, the 62 of `G3/mutate.py` and the 31 of `G4/mutate.py`, and
`test_stored`, which holds that and `G5/mutate.py` to it, is among the 376.
Of the reviews' lists three more can not, their lines being ones that
specification 002 rewrote: two of `G2/mutate.py` (`problem: the initial state
is evaluated at the start time, not at 0` and `problem: the integrator of the
configuration is not passed on`) and one of `planted.py` beside this folder
(`parameters: of two numbers of one block the second undoes the first`).

## Two things that no test of either branch can see

Each needs code that one branch has and a configuration that only the other
allows.

**A sweep of a configuration with `references` is not refused, and its rows
are not in SI.** `apollo/sweep/batch.py` takes a problem's `disc`, its `loop`
and its `make`, which with `references` are in the units they make, and knows
nothing of `outside`; `apollo/sweep/column.py` reads what it is handed as SI.
`sweep_with_references.py` plans the same two members twice
(`results/sweep-with-references.json`):

| | without `references` | with |
| --- | --- | --- |
| both members | `sound` | `unsound`: `greatest_density`, `gauss_over_ne` |
| steps of each | 1038 | 1038 |
| `t` of the three frames | 0, 1e-07, 2e-07 | 0, 0.0262, 0.0523 |
| `well_G` at the end, first member | 1.13e-07 | -53173 |
| `least_density` at the end, first member | 0.99988 | 5.98e+06 |

The runs are the same runs. It is the reading of them that is wrong, and with
this rule it is wrong loudly. Under a rule without the bounds on the density
and on Gauss's law both members would have been called sound.

**`parameters.written` puts a value in SI into a configuration that is
written in normalized units.** It makes the configuration of one member of a
sweep, and a row records that configuration's hash as what can be run again
(`apollo/sweep/dataset.py`). `written_normalized.py`
(`results/written-normalized.txt`): for the column written in normalized
units the configuration holds a resistivity of 0.24468; `parameters.of` gives
5.03e-05, which is that value in SI, as specification 002 means it to; and
`parameters.written` with it holds 5.03e-05, another case, 4,864 times less
resistive, under another hash. For the same column written in SI with
`references`, the call gives back the configuration it was given.

## What the merge has to settle

1. The three conflicts.
2. `apollo/sweep` and `references`: a refusal, or frames in SI as
   `Problem.run` gives them. With a test, and the test's mutation.
3. `parameters.written` and a configuration written in normalized units: the
   member's own case, or a refusal. With a test, and the test's mutation.
4. CI's number of tests, from a run on the merged head.
5. On the merged head, as action 10 says: `gate_g1` to `gate_g4 --check`, and
   Gate G5's once it has evidence; `apollo.verify.decks`; the suite with the
   solver.
6. The review's part, at the review of the merged head: its one defect
   written for the merged lines, and `planted.py` run there.

## To run it again

In a clone of its own, never in a checkout that is pushed from, at the commit
that added this folder, which is `b24d3b1` and this record:

```bash
R=specs/001-accelerated-differentiable-core/gates/G4/review/merge-002
git fetch origin claude/normalized-multifluid
git merge --no-ff --no-edit 03fcb2e                     # stops at the three conflicts
python3 -I $R/resolve.py . 376 && git add -A && git commit -m 'a trial merge'

mkdir $G/sweep $G/written                               # $G: an empty folder
PYTHONPATH=. python3 $R/sweep_with_references.py $G/sweep > $G/sweep.json     # five minutes
PYTHONPATH=. python3 $R/written_normalized.py $G/written                      # seconds
```

`resolve.py` is written for these two commits and stops at an assertion where
the text it expects is not there. Followed as written in a fresh clone, the
two programs gave the two files of `results/` byte for byte.
