# Plan — specification 002: the two-fluid core in normalized units

**Status: implemented; its gate was accepted by the owner on 2026-12-31**
(`tasks.md`, "Gate"). Agreed by the owner on 2026-12-30 ("I agree. Include N07."), with
N07 extended by the fit of specification 001's T404. Gate G4 of specification
001 was accepted the same day (`7d6a51c` on `claude/confident-ptolemy-3rpz92`),
so the tasks are released. As the reviewer's session relayed the owner's word,
this specification runs beside Milestone 5 of 001, each on its own branch.

**Before N01**: merge `claude/confident-ptolemy-3rpz92` into this branch. The
actions from Gate G4 add tests around `apollo/config/parameters.py`,
`apollo/config/problem.py`, `apollo/fit/` and `apollo/verify/column_fit.py`.
**At the merge of the two branches**, on the merged head:
`python3 -m apollo.verify.gate_g1 --check` to `gate_g4 --check` (`gates/G4.md`
of 001, action 10).

`analysis.md` in this folder is what this plan rests on. It is governed by
`.specify/memory/constitution.md`; the capability tiers are those of
`specs/001-accelerated-differentiable-core/plan.md`.

## What was decided, and by whom

By the owner on 2026-12-28, in the session that wrote this:

- **Units at the edges.** The core's parts and its state (mass density) stay as
  they are. A configuration may declare reference values; the core then
  computes in the units of Shumlak's note. Number density as the state is not
  chosen now; the note's other models were not asked for.
- **Reference values**: n0 the column's density, B0 the rotating field, L the
  column's radius. A scan declares one set for all its runs.
- **A configuration is in SI with reference values, or written normalized.**
- **Frames are always written in SI.**
- **A deck's reference values are in a file beside the deck.** The `.pin`
  files are not edited.
- **The constants are each deck's own**: its proton mass and elementary charge
  make its reference values, so its ions have Z = 1 and A = 1.
- **`antenna/vacuum.pin` converts without masses.** With mass density as the
  state none is needed.
- **Done** means: every two-fluid deck the converter accepts yields a
  normalized configuration whose right-hand side matches the SI one, and
  frames read back in SI.
- **Order**: implementation after Gate G4 of specification 001.

## What the analysis says this is worth

It changes no result: one right-hand side to 1.3e-14, the limiter identically,
1040 steps of the column to 3.8e-13. The limiter's thresholds are ratios
already, and the fit scales its own parameters. The value is that a case is
stated by its dimensionless numbers, that the reduced speed of light is one
declared number, and that a configuration can be written as the note writes
it. Constitution I asks that value be shown before adoption; for this plan it
is shown by the done criterion and by nothing numerical, and the plan says so.

## The design

**One optional block in a configuration**, `references`: `n0`, `B0`, `L`, and
the two constants `proton_mass` and `elementary_charge`, which default to the
real ones. And one optional key, `units`: `'SI'` (the default) or
`'normalized'`.

| `units` | `references` | what the numbers of the configuration are | what the core computes in |
| --- | --- | --- | --- |
| absent or `'SI'` | absent | SI | SI: today's behaviour, bit for bit |
| absent or `'SI'` | given | SI | the note's units |
| `'normalized'` | given | the note's units, initial expressions in x/L | the note's units |
| `'normalized'` | absent | refused: its frames could not be written in SI | |

Keys that are left out stay out of the canonical dictionary, so the hash of
every configuration that exists today is unchanged, and the evidence of
specification 001 stays reproducible with its recorded hashes.

**One module, `apollo/config/units.py`**, holds everything about units: the
reference values and what follows from them; for every kind of block the core
runs and every key of it, what the key is divided by; the units of the state's
components. A kind or a key it has no entry for is refused by name. This is
`evidence/units.py`'s table, made complete and held to the schema by a test.

**`problem.build`** with reference values: the mesh's vertices over L, the
configuration's numbers over their units, and the initial condition evaluated
as the configuration writes it and then divided. The `Problem` says which
units its state is in.

**Frames.** A frame of such a run is written in SI: the state times its units,
the times in seconds. So that a restart reproduces a straight-through run
exactly, as it does today, the run itself continues from what the frame holds:
at every output time the state goes to SI and back, whether or not anyone
restarts. `.vtu` output is in SI by the same route.

**Decks.** `references.json` in a deck's folder holds the reference values for
every deck of that folder, so a scan folder has one set. The converter reads
it if it is there; without it a deck converts as today. The converter gains
nothing else.

**Verification.** `apollo/verify/units.py`: the comparison of
`evidence/units.py decks`, of the core's right-hand side in SI against the
same configuration with reference values, for the column and every shipped
two-fluid deck the core accepts, `vacuum.pin` included.

## What is not in this plan

- Number density as the state, single precision, and the note's reduced
  models.
- Any change to a physics part, to the limiter, or to the parity with the C++
  solver.
- Normalized tolerances for the verification of specification 001, and
  normalized run diagnostics. The owner did not choose them.
- The Euler-only, Maxwell-only and advection decks. Their kinds get entries in
  the units table only if a two-fluid deck uses them; a configuration of
  another kind with `references` is refused by name.

## Order, tiers and stops

| | task | tier | depends on |
| --- | --- | --- | --- |
| N01 | The contract: `references` and `units` in the schema | 1 for the contract's review, 3 to write it | Gate G4 of 001 |
| N02 | `apollo/config/units.py`: the table of units | 3 | N01 |
| N03 | `problem.build` in the note's units, and the comparison as a test | 2 | N02 |
| **stop** | **the owner sees N03's table before anything writes a file** | | |
| N04 | Frames and `.vtu` in SI, restart exact | 2 | N03 |
| N05 | `references.json` beside the decks, and the converter | 3, then 4 for the files | N03 |
| N06 | A configuration written normalized | 3 | N03 |
| N07 | The column's whole run, both ways, and T404's fit with reference values | 2 to run, 1 to read | N04 |
| N08 | The documents | 4 | all |
| **gate** | **the owner accepts or sends back** | 1 | |

N04, N05 and N06 do not depend on each other. The session that runs this is at
tier 2; N07's reading and the gate are tier 1.

## Risks, and what was not established

- **Restart.** Going to SI and back at every frame makes a run with reference
  values differ, in the last bits, from the same run without the round trip.
  N04 measures by how much, and N07 over the whole run.
- **The whole run.** 1040 steps were compared, not 77,760. If the two runs
  drift apart visibly, that is a finding about the run's sensitivity, to be
  reported and not tuned away.
- **Timing against Milestone 4.** `apollo/config` and `apollo/io` are what
  Milestone 4's runs are made with. Nothing here lands before Gate G4; N01's
  hash test is what says the committed evidence stays reproducible afterwards.
- **`apollo/verify` and `apollo/fit` read frames.** With frames in SI they
  need no change; N04's test asserts that `column table` gives the same lines
  for a run with reference values.
