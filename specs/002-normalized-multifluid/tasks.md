# Tasks — specification 002

**Status: released on 2026-12-30.** The owner agreed `plan.md` that day and
Gate G4 of specification 001 was accepted that day. Start with the merge that
`plan.md` names, then N01; stop after N03, and at the gate.

## Rules for every task

The "Rules for every task" of
`specs/001-accelerated-differentiable-core/tasks.md` apply as they stand, with
the note of each task at `specs/002-normalized-multifluid/notes/N<id>.md`.
Beside them:

- No physics part is edited: `git diff --stat -- apollo/core/physics
  apollo/core/limiter.py` is empty before every commit, as is
  `git diff --stat -- src`.
- No `.pin` file is edited.
- A tolerance below is a bar set from what `analysis.md` measured. If a task
  cannot meet it, the task stops and says why; the bar is not moved.

---

### N01 — The contract: `references` and `units` in the schema

Tier 1 reviews the contract below before it is written; tier 3 writes it.

`apollo/config/schema.py`: an optional block `references` (`n0`, `B0`, `L`
positive; `proton_mass`, `elementary_charge` positive, defaulting to
1.67262192369e-27 and 1.602176634e-19) and an optional `units`, `'SI'` or
`'normalized'`. `'normalized'` without `references` is refused with a message
that says why. Keys left out stay out of `canonical()`.

- **Acceptance**: `python3 -m unittest apollo.tests.test_config` with new
  tests: the four rows of the plan's table; and the hash of every
  configuration file committed under `examples/` and under
  `specs/001-accelerated-differentiable-core/evidence/` is what it was before
  this task (the hashes are computed at the task's start and committed with
  the test).
- **Mutation**: give `units` the default `'SI'` in place of absent. The hash
  test fails.

### N02 — `apollo/config/units.py`: the table of units

Tier 3. From `specs/002-normalized-multifluid/evidence/units.py`: the
reference values and what follows (`V_A`, `tau`, `p0`, `delta_p`,
`L/delta_p`), with the configuration's own two constants; for every kind in
`problem.EQUATIONS`, `BOUNDARIES` and `SOURCES` that a two-fluid system can
hold, the unit of every key; the units of the 18 components; and
`normalized(configuration)`. A kind or key without an entry raises
`problem.Unsupported` naming it. `python3 -m apollo.config.units FILE` prints
a configuration's dimensionless numbers: L/delta_p, V_A/c0, omega_p tau, each
A and Z, the Lundquist number.

- **Acceptance**: `python3 -m unittest apollo.tests.test_units`: every key
  that the schema gives each of those kinds has an entry; the numbers of
  `evidence/results/numbers.txt` for the column and the formation deck are
  reproduced to the digits written there; `normalized` applied twice is
  refused.
- **Mutation**: remove `conductor_radius` from the antenna's entry. The
  completeness test fails by name.

### N03 — `problem.build` in the note's units, and the comparison as a test

Tier 2. `problem.build` of a configuration with `references`: mesh over L,
`normalized` configuration, initial state divided by its units; the `Problem`
carries the units of its state. `apollo/verify/units.py` compares one
right-hand side on a random state and the fastest wave, SI against the note's
units, for the column and every shipped two-fluid deck the core accepts
(`vacuum.pin` among them, with reference values given to the function, since
N05's files do not exist yet).

- **Acceptance**: `python3 -m apollo.verify.units` prints the table of
  `evidence/results/decks.txt` for 27 cases, and
  `python3 -m unittest apollo.tests.test_units` asserts for each: all 18
  components of the right-hand side nonzero (8 for `vacuum.pin`'s fields, and
  its fluids' fluxes), largest difference over largest value at most 1e-12
  (measured: 1.3e-14), fastest wave within 1e-14.
- **Mutations**, each seen to fail and reverted: epsilon0's unit off by a
  thousandth (measured 1.9e-4); the resistivity's unit without L (5.4e-4); the
  mesh not divided by L.
- **Stop.** The table goes to the owner before N04 to N06 begin.

### Reviewed on 2026-12-30: N01 to N03, and what they change below

N01, N02 and N03 are done (`notes/N01.md` to `N03.md`) and were checked by the
session that wrote this plan: the acceptance commands re-run (44 tests, the 27
cases at 1.3e-14), and two mutations of its own seen to fail (psi's unit: 26
failures; the edge's pressure unit: 2). N03 found what `plan.md` had wrong:
`apollo/verify` and `apollo/fit` do need a change, since they take mesh and
nodes from `problem.build`, which with `references` are over L, and hold them
against radii in metres and frames in SI. Two rules follow, and they are part
of N04 and N07:

- **Whoever reads frames builds the problem in SI.** A function
  `problem.in_si(configuration)`, the configuration without its `references`,
  is what a reader of frames builds from; N04 adds it and uses it in
  `column.rows`, `well`, `against` and `gauss`.
- **Parameters are given and returned in SI.** `parameters.of` on a problem
  with `references` converts each value by its entry in `units.table`, and
  N03's refusal there is taken out. This is N07's first step, with a test that
  a derivative with `references` equals the one without to 1e-9 of its size on
  a run of 65 steps, and the mutation that the conversion of the resistivity
  is left out.

### N04 — Frames and `.vtu` in SI, restart exact

Tier 2. A run with `references` writes every frame and every `.vtu` in SI, and
continues at every output time from the state the frame holds. `frames.resume`
divides by the units. A frame's stored configuration is the one the user
wrote.

- **Acceptance**: `python3 -m unittest apollo.tests.test_io
  apollo.tests.test_runs` with new tests on the column at 30 G, 4 frames of 65
  steps: a run stopped after frame 2 and resumed equals the straight-through
  run bit for bit; its frames differ from those of the same configuration
  without `references` by at most 1e-11 of the largest value (measured over
  1040 steps: 3.8e-13); `python3 -m apollo.verify.column table` on both runs
  gives the same lines to the digits it prints.
- **The bar on the frames, made exact on 2026-12-30** by the session that
  wrote it, on what the implementation measured before anything was committed.
  "Of the largest value" did not say of what. Measured per frame, against each
  component's largest value in that frame, the first frame (12.5 ns, the ions'
  x momentum, 1/2000 of what it is at frame 4) is at 1.4e-11; the same run in
  SI against itself with its initial state one unit in the last place off is
  at 8.1e-12 there. So that number is the run's own round-off and not the
  units'. The bar is two bars: (1) at every frame and for every component, at
  most 1e-11 of that component's largest value over the whole run; (2) at
  every frame, the difference measured within the frame is at most 10 times
  that of the SI run against itself one unit in the last place off, which the
  test computes. The note gives all three rows of numbers.
- **Mutation**: leave out the round trip at output times. The restart test
  fails.

### N05 — `references.json` beside the decks, and the converter

Tier 3 for the converter, tier 4 for the files. `apollo/config/deck.py` reads
`references.json` from the deck's folder when it is there and puts it into the
configuration; a file with a key it does not know, or without one of `n0`,
`B0`, `L`, is refused by name. One file per folder of two-fluid decks under
`examples/unstructuredDG/multifluid/rmf_frc/` that the core accepts:

| folder | n0 [1/m3] | B0 [T] | L [m] | constants |
| --- | --- | --- | --- | --- |
| `antenna`, `phase3/00-divergence-gate`, `01-c-sensitivity`, `03-formation`, `04-vacuum-gap`, `05-winding-resolution` | 1e20 | 50e-4, each deck's `Bomega` | 0.030, each deck's `RAD_PLASMA` | 1.67e-27, 1.6e-19 |
| `phase3/02-threshold-scan` | 1e20 | 50e-4, one for the nine | 0.030 | 1.67e-27, 1.6e-19 |

The values are read from each deck's preamble by the person doing the task and
checked by the test, not assumed from this table. The configurations kept
beside the decks (`apollo.verify.decks --write`) are regenerated.

- **Acceptance**: `python3 -m apollo.verify.units` now takes its reference
  values from the files; `python3 -m unittest apollo.tests.test_units` asserts
  for every one of the 26 decks that the ions' Z and A are 1 to 1e-12, that
  n0 is the largest initial electron density over the electron's mass to
  1e-12, and N03's bars; `python3 -m apollo.verify.decks` (the parity with the
  C++ solver, which needs the built solver) reports what it reported before
  the task.
- **Three corrections, on 2026-12-30**, by the session that wrote the task, on
  what the implementation found before any file was written:
  1. **The configurations kept beside the decks are not regenerated.** They
     stay the SI configurations, byte for byte: `formation.json`'s hash is
     recorded in six committed files of specification 001, and 001's
     `evidence/formation/case.py`, `solver_steps.py` and
     `independence.configuration` read those files and run them without
     knowing of `references`. `plan.md` promised that 001's evidence stays
     reproducible, and that outranks this task's sentence. `decks --write`
     writes `problem.in_si` of the conversion, N01's hash test stays as it is,
     and a new test pins that a deck's conversion and the file beside it
     differ in `references` alone. The consequence, to be said in `CLAUDE.md`
     by N08: running `X.pin` computes in the note's units, running the
     `X.json` beside it computes in SI; the frames of both are in SI.
  2. **n0 is the preamble's `n_dens`**, a declared value, for every deck. The
     check against the largest initial electron density holds to 1e-12 for
     the 24 decks where the column is uniform, and for
     `04-vacuum-gap/frc2d.pin`, whose tanh edge leaves the largest density
     2.06e-9 below `n_dens`, to 1e-8 with that number in the test.
  3. **`antenna/vacuum.pin` states no mass, charge or density.** Z, A and n0
     are checked for 25 decks; for this one the test asserts that it states
     none. It takes its folder's file.
- **Mutation**: write 1.602176634e-19 into one file. The test of Z fails for
  that folder's decks.

### N06 — A configuration written normalized

Tier 3. `units: 'normalized'`: the numbers are used as written, the mesh is
still divided by L, the initial expressions are in x/L. `python3 -m
apollo.config.units FILE --write-normalized OUT` writes such a configuration
from an SI one whose initial condition is uniform (constants only), and
refuses any other by name.

- **Acceptance**: `python3 -m unittest apollo.tests.test_units`: the column
  written normalized by that command builds a `Problem` whose initial state
  and right-hand side equal those of the SI configuration with `references`,
  bit for bit; its frames are in SI.
- **Mutation**: divide the initial state by its units for a `'normalized'`
  configuration as well. The test fails.

### Reviewed on 2026-12-30: N04 to N06

Done (`notes/N04.md` to `N06.md`) and checked by the session that wrote this
plan: 148 tests of `test_config`, `test_units`, `test_io`, `test_runs`,
`test_problem` and `test_driver` re-run and passing, 3 skipped for want of the
C++ solver in that container; `evidence/bits.py` giving the file made at the
merge, so that a configuration without `references` builds and evaluates bit
for bit as before; nothing changed under `src/`, the physics parts, the
limiter, specification 001, any `.pin` or any configuration kept beside a
deck; and two mutations of its own seen to fail (L = 0.05 in `03-formation`:
its 2 decks; B0 = 60e-4 in the scan: its 9). The comparison with the C++
solver, `apollo.verify.decks`, was run by the implementation and not by the
reviewer: the same text before and after, 29 decks run, 21 refused, 2.8e-16
and 4.8e-15.

For N07, from `notes/N05.md` and `N06.md`: `column_fit` builds one problem
that it both runs and reads the well from, so it has to build the second with
`problem.in_si`, as well as convert the parameters.

### N07 — The column's whole run, both ways

Tier 2 to run, tier 1 to read. The column at 30 G to 15 us as
`evidence/column/RULES.md` has it, once without and once with `references`,
on this container's CPU (measured rate: 1040 steps in 59 s, so about 75
minutes each). No GPU.

- **Acceptance**: `python3 -m apollo.verify.column against RUN --other RUN`
  for the two, committed as `evidence/results/whole-run.txt`, with the
  limiter's count and the steps of every frame for both. There is no bar: the
  number is reported. If the wells differ by more than 0.2 G, the rule of
  `RULES.md` for a time step, the task stops for tier 1.
- **Mutation**: none; this is a measurement.

**And the fit** (added on 2026-12-30 at the owner's word). T404's fitted
resistivity is stored as 5.029e-5 +- 0.062e-5 ohm m, and its derivative ran
58,320 steps. The same fit is made with `references` in the column's
configuration and nothing else changed: `python3 -m apollo.verify.column_fit
fit OUT`, with the device, `cfl` and options that the stored `fit.json`
records, read from that file and not from this text. Before it is started the
task says what it will cost and on what, from `column_fit cost`; a rented GPU
needs the owner's word first.

- **Acceptance**: `evidence/results/fit-with-references.txt`: the fitted value
  and its uncertainty both ways, and their difference as a fraction of the
  stored sigma. There is no bar. A difference above a tenth of the sigma is a
  finding for both specifications and stops the task for tier 1.
- **Check before the long run**: with `--rehearse`, which cuts every run to a
  thousandth, the fit with `references` removed again writes the files of the
  unchanged core bit for bit. That shows the command is the stored one and
  that only `references` differs.

### N08 — The documents

Tier 4. `CLAUDE.md` gains a short entry: what `references` is, that frames are
SI, where the files beside the decks are. `analysis.md` gets a dated line for
each number N03, N04 and N07 measured that differs from what it says.
`docs/known-issues.md` is not touched unless a task found an issue.

- **Acceptance**: every command quoted in the new text runs as written.
- **Mutation**: none.

### Reviewed on 2026-12-31: N07 and N08, and where the gate stands

Done (`notes/N07.md`, `notes/N08.md`) and checked by the session that wrote
this plan.

**What was measured.**

- The column at 30 G to 15 us, the case as re-ruled on 2026-12-28, without
  and with `references`: 58,320 steps in both, nothing refused, the limiter
  at 0, the wells at most 1.3e-11 G apart where 0.2 G would have stopped the
  task (`evidence/results/whole-run.txt`; 71 minutes each on two CPU cores).
- T404's fit with `references`: 5.0289733302096e-5 ohm m against the stored
  5.0289733302111e-5, a difference of 2.4e-11 of the stored sigma, where a
  tenth of it would have been a finding
  (`evidence/results/fit-with-references.txt`). One Hugging Face Job on an
  NVIDIA L4, on the owner's word of 2026-12-30, started from the reviewing
  session: 57.1 minutes, about $0.76 at the list price, where the owner had
  been told $1.20 at most. Only the fit was repeated; the parts of the stored
  sigma that come from the mesh and from the digitization were not.
- A derivative with `references` against one without, 65 steps: 6.2e-12 for
  the resistivity, bar 1e-9.

**What the review found.** A mutation of the reviewer's, a parameter without a
unit divided by 2 on its way into a problem with `references`, passed all 32
tests of `test_units`. The code was right and the test was missing; `93da994`
adds the edge's phase and the electrons' gas_gamma to the parameters tested,
and the same mutation then failed for the reviewer (`gas_gamma` 0.505 for
1.01). The reviewer also re-ran `test_units`, `test_grad` and `test_fit` (59
tests, passing) and found nothing changed under `src/`, the physics parts, the
limiter, specification 001, any `.pin` or any configuration kept beside a deck.

**CI.** At `64a4e9d`: both Core jobs and "Core against the frozen solver"
passed, 341 tests and none skipped. At `99b212d`, which adds the test above:
all eight jobs passed, "Core against the frozen solver" among them.

**Not run, and to be run before this branch is merged anywhere.**

- `python3 -m apollo.verify.gate_g1 --check` to `gate_g4 --check` on the head
  merged with `claude/confident-ptolemy-3rpz92`, as `plan.md` says. That
  branch has moved since the merge of 2026-12-30.
- `python3 -m apollo.verify.decks`, the 29 decks against the C++ solver, was
  last run at N05. N07 changed `parameters.py` and `column_fit.py`, which it
  does not read; CI's job against the frozen solver covers the tests, not
  this command.

### Gate

**Accepted by the owner on 2026-12-31** ("I accept the gate"), on the record
above, with what it lists as not run still to be run before this branch is
merged anywhere. Number density as the state and the models of the note's
ladder were not decided, and nothing of them is released.

**After the gate, 2026-12-31.** The checks listed above as not run were run on
the owner's word, on this branch's head and on a trial merge with
`claude/confident-ptolemy-3rpz92` at `579d251`: `gate_g1` to `gate_g4 --check`
reproduce the evidence on both, and `apollo.verify.decks` prints the same line
on both (`evidence/results/gate-checks-2026-12-31.txt`). The merge itself has
three conflicts, and two defects that appear only once the branches meet;
both are recorded by specification 001's review in
`gates/G4/review/merge-002/README.md` on that branch, and neither is settled
here.

**The branch stays separate, 2026-12-31.** The owner's word: "Let's keep this
branch separate and open for now." No merge of record with
`claude/confident-ptolemy-3rpz92` is made and none is asked for; the three
conflicts and the two defects above stay as they are until the owner says
otherwise.
