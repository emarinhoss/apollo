# Working on Apollo

Apollo is a discontinuous-Galerkin solver for hyperbolic PDEs on unstructured
triangular meshes, built on PETSc's DMPlex. Its largest application is a
two-fluid (five-moment) plasma model coupled to perfectly-hyperbolic Maxwell —
eighteen components: electrons 0–4, ions 5–9, **E** 10–12, **B** 13–15, and the
cleaning potentials φ and ψ at 16 and 17.

## A redesign is in progress — read this before adding code

A new solver core is being built beside the C++ one, as a Python package under
`apollo/` that the first task creates. It is governed by
`.specify/memory/constitution.md`, ratified on 2026-12-23, and specified in
`specs/001-accelerated-differentiable-core/`: `spec.md` (what and why),
`research.md` (the measurements behind every choice), `plan.md` (how, and in
what order) and `tasks.md` (the tasks, each with its acceptance test and the
mutation that proves the test).

What that changes for anyone working here:

- **`src/` is frozen.** The C++ solver is the reference the new core is checked
  against. Read it, build it, run it; never edit it. `git diff --stat -- src`
  is empty before every commit. Everything below about building and testing it
  still applies, and its suites stay green.
- **Work on the new core is done one task at a time from `tasks.md`**, and the
  "Rules for every task" at its top are not optional. A task is finished when
  its acceptance command passes and its mutation has been seen to fail.
- **Implementation stops at each milestone gate** for review. Do not start the
  next milestone on your own.

## A two-fluid run can be computed in normalized units

`specs/002-normalized-multifluid/` (`implementation.md` for what was built and
its three rules, `analysis.md` for why and its verdict in section 11,
`plan.md`, `tasks.md`, and a note for each task). A configuration of the new core may have a block
`references`: a density `n0`, a field `B0`, a length `L`, and a proton mass and
an elementary charge. With it the core computes in the units those make, which
are the ones of U. Shumlak's note. It changes no result beyond round-off; what
it gives is a case stated by its dimensionless numbers:

```bash
R=examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation
python3 -m apollo.config.deck $R/formation.pin > /tmp/formation.json
python3 -m apollo.config.units /tmp/formation.json                    # L/delta_p, V_A/c, omega_p tau, A, Z, the Lundquist number
python3 -m apollo.verify.units --only 03-formation                    # one right-hand side against the one in SI
```

- **Frames and `.vtu` are always in SI**, whatever the core computed in, and so
  are the values that `parameters.of` gives and takes. But `Problem.mesh`,
  `disc`, `u0` and `loop` are in the core's units when there are `references`.
  Whoever reads frames builds the problem from `problem.in_si(configuration)`.
- **The reference values of a deck are in `references.json` in its folder**, one
  file for every deck there; seven folders under `rmf_frc/` have one. The
  converter reads it; the `.pin` does not say it.
- **`X.pin` and the `X.json` beside it are not computed in the same units.** The
  `.pin` gets its folder's `references`; the `.json` files were left in SI,
  because specification 001's evidence reads them and records their hashes. The
  frames of both are in SI. The two have different hashes, so neither resumes a
  run of the other.
- **A formation run made from the `.pin` is refused by
  `apollo.verify.formation compare`**, with "is a run of another problem:
  references differ" (seen on 2026-12-30). Run `formation.json` for that
  comparison.

## GPU runs happen on Colab, driven from a session like this one

This container has no GPU. The redesign's GPU evidence is produced on the
owner's Google Colab subscription, with Google's `colab` command-line tool run
from the session. `.claude/skills/colab-runtime/` holds the procedure that
worked on 2026-12-24 and the two scripts it uses: a sign-in in two steps, and a
helper that runs a long job detached on the Colab machine and copies its files
back. What cost an afternoon that day:

- **A sign-in left waiting dies with the container.** The container was
  restarted while the owner fetched the one-time code, and a code works only
  with the link it came from. The skill's sign-in keeps the pending half in a
  file instead of a process.
- **Each Colab machine has an address of its own**, which the environment must
  allow before anything can run there, and Colab takes back a GPU machine that
  nothing is connected to: one was gone after about 20 minutes. Either
  `*.prod.r.colab.dev` is in the environment's allowed domains, which only the
  owner can add, or the owner answers the card for that machine's address
  within about 15 minutes. The owner added the pattern to the `apollo`
  environment that evening, and a new machine was then reachable at once.
- **The card you ask for may not be there, and one refusal is not the
  answer.** That day Colab refused an L4 nine times running over three hours
  and then granted one on three of the next seven requests, every answer
  taking 30 seconds. It refused an A100 all fourteen times, and granted a T4
  in 3 seconds whenever one was asked for
  (`specs/001-accelerated-differentiable-core/evidence/probe/results/colab-requests-2026-12-24.txt`).
- **A lost connection can make an old job look like the new one.** Twice the
  call that starts a job ended with "Connection was lost". The second time
  the files of the job before it were still on the machine, and the next poll
  reported that job's `STOPPED 0` for a job that had never begun. The helper
  now gives each job an id, starts it at most once however often it has to
  ask, and prints the id with every poll.

**A GPU can also be rented from Hugging Face**, by the minute, through the
Hugging Face connector, with no sign-in and no change to the network.
`.claude/skills/hf-runtime/` holds what worked on 2026-12-25 and its four
scripts. An L4 there costs $0.80 an hour and came within 15 seconds both
times one was asked for; an A100 costs $2.50 and came in 12 seconds the one
time, on 2026-12-26, when the GPU probe ran on it. What cost money on the
first day:

- **A run is a Job, never a sandbox.** A sandbox ends when nothing has called
  it for its idle time and nothing detached runs on it, and that day the
  session was restarted and away for eight hours: an L4 sandbox was gone with
  the result files on it, 91 minutes and $1.22 for nothing. A Job ends when
  its command ends, has a hard time limit, and its log is there afterwards.
- **A job leaves nothing behind but its log.** So the skill's `job.sh` prints
  each result file into the log with its checksum, and `from_transcript.py`
  rebuilds it from the session's own transcript and holds it to that
  checksum. About 22 kB of files come back this way; more was not tried.
- **A setting given in a job's `env` is hidden in its log**: a commit id read
  `<redacted>`. `job.sh` takes its settings as words of the command.
- **The job's script is text the model writes out in the call**, so a check
  of the file says nothing about a job that ran a slip of the pen.
  `from_transcript.py --job-command` compares the two, character for
  character, before the job is trusted.

`specs/001-accelerated-differentiable-core/evidence/probe/colab_probe.py` is
the job that produced the GPU probe's result, and `judge.py` beside it scores a
result file against the bars of `research.md` §6. `core_pieces.py`, in the
same folder, says where one right-hand side of the real core spends its time
on the device it is run on, a CPU included, and times a step with the
operator written in other ways. Read `research.md` §6 before changing how the
operator puts its arrays together: what is faster on one card is slower on
another, and a time for the right-hand side alone does not rank two forms the
way a step does.

## Build and test

```bash
cd src && PETSC_DIR=/usr/lib/petsc scons build-opt   # 85 objects, ~40 s on 4 cores
PETSC_DIR=/usr/lib/petsc make -C ../test/cxx        # C++ unit tests, 86 checks
cd .. && python3 -m unittest discover -s test       # Python tests
```

**Mind the working directory.** Those three lines run in sequence, and only the
first is from `src/`. Get it wrong and neither failure points at the cause:

- `make -C test/cxx` after `cd src` says
  `make: *** test/cxx: No such file or directory.  Stop.` — naming a path that
  *does* exist in the repo, just not relative to `src/`. So the error reads as
  nonsense: you look, `test/cxx` is right there.
- `python3 -m unittest discover -s test` from `src/` is worse. It prints
  `Ran 0 tests in 0.000s` / `OK` and exits 0. A green run that tested nothing.

Both verified by running them.

**`PETSC_DIR` on the scons line is not optional**, and this file used to say it
was: "`PETSC_DIR` defaults to `/usr/lib/petsc`". It does not. The build looks at
`petsc_base`, then `$PETSC_DIR`, then the compiler's own search paths — and
Debian's `libpetsc-real-dev` installs under `/usr/lib/petsc`, which is not one
of them. Without it the build stops at

    Checking for C++ header file petsc.h... no
    ERROR: the PETSc header 'petsc.h' was not found.

which at least names the fix. Both CI build jobs set `PETSC_DIR` explicitly;
only this file assumed otherwise. Inside a conda environment it is
`$CONDA_PREFIX`. There is a `build-debug` variant.
Apollo does **not** use CMake. See `README.md` for dependencies,
`requirements.txt` for the Python side, `environment.yml` for a conda
environment on a cluster.

**244 Python tests, and 4 modules are 99% of the runtime.** Measured on a
4-core container with a `build-opt` binary present:

| | tests | time |
| --- | --- | --- |
| `test_rmf_antenna_field.py` | 3 | 645 s |
| `test_restart.py` | 8 | 260 s |
| `test_rmf_bc_field.py` | 4 | 215 s |
| `test_vortex_accuracy.py` | 2 | 20 s |
| everything else (17 modules) | 227 | **8 s** |
| whole suite | 244 | ~1150 s |

So run the 227 while you work and the whole suite before you push. The 227 need
no solver, and naming them is the only reliable way to select them — a glob is
not, because the fast and slow modules interleave alphabetically:

```bash
cd test && python3 -m unittest \
    test_rmf_diagnostics test_rmf_scan test_rmf_cleaning_check \
    test_mkdiscmesh test_python_tooling test_deck_preprocess \
    test_vtu_reader test_eigen_paths test_include_paths \
    test_conda_paths test_petsc_compat test_run_fingerprint \
    test_run_growth test_run_one test_where_peak \
    test_ring_spectrum test_winding_anatomy
# Ran 227 tests in 8s -- OK
```

`cd test` first. From the repository root the stdlib's own `test` package wins
the import, so `python3 -m unittest test.test_rmf_scan` dies with
`ModuleNotFoundError: No module named 'test.test_rmf_scan'` — pointing at a file
that is plainly sitting there. Use `discover -s test`, or `cd test` and name the
modules as above. `test_petsc_compat` is in the fast set; it needs a C++
compiler but no PETSc. Install `requirements.txt` first: in a fresh container
without numpy the fast set reports 31 failures and 2 errors, each saying only
"numpy is required", which reads like a broken tree rather than a missing
package.

The 17 that do need a solver skip themselves without one, so **a green run does
not by itself mean they ran** — check the skip count. With a binary present the
suite reports `Ran 244 tests` and no skips.

## Things that will cost you a day if you do not know them

Most are in `docs/known-issues.md`, which is worth reading before trusting any
result. The ones that bite hardest while editing:

- **A deck value written without a decimal point aborts the run.** The parser
  types `3000000` as an integer, `get<REAL>` throws `std::bad_cast`, and the
  message names neither the key nor the file. **The mirror is just as fatal**:
  `Output_files` is read with `get<int>`, so `OUT = 6.0` dies the same way. Use
  `rmf_scan.deck_number()` and `deck_integer()` when generating decks. (§12)
- **Run one rank for anything whose numbers you will use — the solver's answer
  depends on the rank count.** (§15) This entry used to give a different reason:
  that MPI output was incomplete, one frame holding ~1/N of the cells. That was
  wrong. PETSc writes one `<Piece>` per rank and all of them are in the file;
  `test/vtu.py` flattened them so the last piece won, and the counts behind the
  old claim (7792, 3896, 1961) were that piece's size. The reader is fixed —
  a two-rank file reads back 4304 cells against the one-rank 4304 — and fixing
  it made the real problem visible for the first time: one rank and two ranks
  give materially different fields, on the Maxwell pulse as well as the RMF
  decks. A multi-rank run now produces a complete, plausible file that disagrees
  with the serial answer, which is worse than one that was obviously short.
- **The PETSc version decides whether it compiles at all.** `petsc_compat.h`
  substitutes for plex calls upstream removed at 3.13 and 3.14; the guards said
  3.18 for both, so Apollo built on 24.04 (PETSc 3.19) and would not compile on
  22.04 (PETSc 3.15) — including in Colab. Fixed, and pinned by
  `test/test_petsc_compat.py`, which compiles the header against a stub
  `<petsc.h>` for every release from 3.11 up. If you touch a version guard, run
  it: it fails in both directions.
- **The Python version decides whether a deck is preprocessed.** A `.pin`'s
  preamble is Python, and `wxinputparser.py` evaluates it to substitute names
  into the body. It used to `exec(co)` inside a method and recover each name
  with `eval(name)`, which works only because CPython ≤ 3.12 let exec() writes
  into `locals()` persist. PEP 667 ended that in 3.13: substitution silently
  stopped and the solver aborted with `unexpected symbol '/' on line 23`, naming
  neither key nor cause. Fixed by using an explicit namespace, and pinned by
  `test/test_deck_preprocess.py`, which also compares every `python3.x` on the
  machine — because the bug was invisible on the interpreter you happened to run.
  CI runs the Python gate on 3.11 and 3.13.
- **The `.vtu` layout is PETSc's, not Apollo's, so it changes with PETSc.**
  Output goes through `PETSCVIEWERVTK`, and the length prefix before each
  appended block is 4 bytes on PETSc 3.15 (no `header_type` attribute, so the
  VTK default UInt32) and 8 bytes on 3.19 (`header_type="UInt64"`).
  `test/vtu.py` assumed 8 and could not read a 3.15 run at all — it failed with
  numpy's "buffer size must be a multiple of element size", naming neither file
  nor cause, and every diagnostic in `scripts/` goes through it. It now reads
  the attribute and refuses with a diagnosable message when a block does not
  add up. Pinned by `test/test_vtu_reader.py`, which builds both layouts, and by
  a CI step that reads back a `.vtu` the job's own PETSc actually wrote — in
  **both** build jobs. It used to run only on the 22.04 job, so the sole check
  that the reader matches its writer was performed against exactly one PETSc,
  the oldest one; and that runner is being deprecated, which would have taken
  the check with it.
- **Restart exists now; use it on anything long.** A run writes
  `<runName>.checkpoint` at every output frame and `-r <file>` resumes from it,
  reproducing a straight-through run *exactly* — `0.000e+00` across all 378
  solution arrays, asserted by `test/test_restart.py`. It costs one rolling
  file (5.27 MB on the phase3 mesh), and it refuses rather than resuming into a
  different mesh, a different `Output_files`, or a finished run. This entry used
  to read "an interrupted run is a lost run", which cost someone 12 hours of a
  140-hour formation run. Frames written before the feature existed cannot be
  resumed from. For the phase3 folders, `APOLLO_RESUME=1 ./run_one.sh <deck>`
  continues a run and plain `./run_one.sh` **refuses** to overwrite an
  unfinished one; `slurm_array.sh` sets it, so resubmitting an array after a
  wall-clock kill picks every task up where it stopped. (§6)
- **The two-fluid slope limiter produces NaN** after a few tens of steps, so no
  multifluid case can be limited. (§2)
- **On PETSc 3.22 and newer the Euler limiter silently does nothing.** The
  limiters write back into the TS solution vector (`applyLimiter(in,in)`,
  `wxnodaldg2dmethod.cc:250`), which `TSComputeRHSFunction` locks read-only.
  PETSc always forbade this; 3.22 started *enforcing* it in optimized builds,
  where it used to compile to nothing. Apollo discards the error code, so the
  write is refused, a traceback prints once per RHS evaluation, and the run
  continues unlimited. Seven shipped Euler decks are affected; no RMF deck is.
  A compile-only gate cannot catch this — it is a runtime check inside PETSc,
  not a symbol that comes and goes. (§17)
- **The formation run dies at the ANTENNA, not anywhere the mesh is refined.**
  `03-formation/formation.pin` reaches 1.73 of 20 RMF periods. Every peak sits at
  r = 0.0350-0.0398; the winding is at 0.036 and the mesh refines only r < 0.030,
  so λ_D, c/ω_pe and the resistive skin depth are 0.27, 0.36 and 0.84 cells there
  against 0.40, 0.52 and 1.23 in the column. Neither refinement test could detect
  an improvement, and both were flawed the same way - every arm stayed
  under-resolved. Use `scripts/where_peak.py` before assuming where a run failed.
  (§19)
- **The antenna cannot sit in a tenuous gap at the reduced speed of light.** An
  electron in plasma too thin to screen the winding picks up e·ΔA_z/m_e when the
  antenna ramps, 5 c₀ at B_ω = 50 G, and screening at density n needs a drift
  ∝ n^-1/2 that crosses c₀ between 0.1 and 0.01 of the column density. The gap
  deck dies 5 ns after the rise with the Gauss residual flat — a third failure,
  distinct from §19's and §22's. §22's "usable at ≥ 1e-3" holds only for a
  region nothing drives. (§23)
- **You cannot pass PETSc options on Apollo's command line**, and the log will
  not tell you. `getopt_long(argc, argv, "hi:r:o:")` exits 2 on any `-ts_*`,
  `-dm_*` or `-log_view`; use `PETSC_OPTIONS=` or a `.petscrc`. The banner's
  "Time integration done using: ssp" prints before the options are read and says
  `ssp` for every scheme, so a dropped variable produces an identical log. Only
  `-ts_view` shows `Scheme:`. (§21)
- **`Numerical_Flux = Wave` aborts**, and `eigenSystem()` is dead code that is
  also wrong where it can be read. (§3, §4)
- **Only the first boundary condition in a deck's list is applied, and it is
  applied to every boundary edge.** The mesh is read with
  `interpolate = PETSC_FALSE`, so PETSc never copies the Gmsh tags into its
  "Face Sets" label; `DMPlexConstructGhostCells` then creates that label with
  the value 1 on every boundary face. Measured: 652 edges with tags 1, 2 and 3
  in `backwardFacingStep/grid2.msh` come back as 652 with value 1, and one
  right-hand side is bit for bit the same with `[inflow,bottomWall,noGrad]` as
  with `[inflow]`. Ten shipped decks list more than one condition - the step
  decks have inflow where their walls are, the scramjet inlet is a closed box.
  No deck under `rmf_frc/` is among them: each lists one. (§24)
- **Density and pressure floors are applied without a word.** 32 of the 50
  decks set `minDensity`/`minPressure`, the formation deck among them. Three
  pieces of code each decide differently when to replace a value, none prints
  or counts it, and the frames store the unfloored state. A run that is still
  going may be going on floors. At the formation deck's first frame nothing is
  within a factor 49 of one; when they first engage was not established. (§26)
- **A deck expression can carry a value from one mesh node to the next.** A
  `progn` statement that reads its own earlier value (`"n = n + 1"`), or assigns
  to a constant its block declares, accumulates over the mesh in the order the
  solver visits the nodes: 3138 different values at the 3138 nodes of the
  advection deck. And `min` and `max` drop a NaN or keep it by the order of
  their arguments, so `max(0.0, sqrt(...))` is quietly 0 where the root is NaN,
  and with the arguments exchanged the run stops. No shipped deck does either;
  a new one easily could. (§29)

## Conventions this codebase has settled on

- **Verify before claiming.** Several findings in `docs/` were once confidently
  wrong, and the corrections are recorded in place rather than quietly edited
  out. If you write "this test would catch X", reintroduce X and run it.
- **Tests are checked by mutation.** A guard nobody's test exercises is
  decoration: `current_layer_thickness` shipped an R² check that accepted a
  power law with R² = 1.00000 and that no test touched. Before adding a guard,
  break it deliberately and confirm the suite notices.
- **Diagnostics refuse rather than guess.** A number that looks plausible is
  worse than no number: a "40 mm skin layer" in a 30 mm column, a cycle average
  taken over a third of a cycle, a field on an axis that is not in the file.
  Return NaN and say why.
- **Numbers in documentation are measured, and say so.** Where something could
  not be established — the coefficient in the penetration threshold, for one —
  the documents say that rather than supplying a remembered value.

## Layout

| path | what |
| --- | --- |
| `src/lib` | geometry, deck parsing, logging, MPI helpers |
| `src/hyper`, `src/hyperapps` | equation sets, sources and boundary conditions |
| `src/solvers`, `src/subsolvers` | the DG scheme and time stepping |
| `examples/unstructuredDG/` | input decks, one directory per physics module |
| `scripts/` | deck preprocessing and post-processing |
| `test/cxx/` | C++ unit tests; `test/` the Python ones |
| `docs/` | the known-issues list and the RMF-FRC model assessment |

`scripts/` also holds several near-duplicate legacy visualisation scripts of
uncertain provenance (§14) — prefer `test/vtu.py` and `test/deckrun.py`, which
are small and current.

## The RMF-FRC work

`docs/rmf-frc-model-assessment.md` assesses `examples/.../multifluid/rmf_frc`
against the rotating-magnetic-field current-drive literature and carries a
phased plan. Phases 0–2 are done; Phase 3, the validation campaign, is
instrumented and priced but blocked on three findings about the shipped decks
(§3.10, known-issues §13 for the edge-driven decks, and known-issues §19 for the
antenna deck, whose formation run dies at 1.73 of its 20 periods). `examples/.../rmf_frc/phase3/` holds ready-to-run
input folders and a README explaining what to run and in what order.

Tools: `scripts/rmf_diagnostics.py` (what a run produced),
`scripts/rmf_scan.py` (parameter scans and what they cost),
`scripts/rmf_cleaning_check.py` (the gate on any long run),
`scripts/rmf_make_phase3_runs.py` (regenerates the run folders),
`scripts/run_fingerprint.py` (reduces a run to a few kB so two builds can be
compared - use it before trusting a long run on a PETSc this repository has not
executed, which today means anything above 3.19),
`scripts/run_growth.py` (per-frame max|value| for all 18 components - what to
reach for when a run DIES, because rmf_diagnostics answers "what physics did
this produce" and its radial bins can read healthy to the last frame),
`scripts/where_peak.py` (WHERE each component peaks - at the conducting wall, at
the antenna winding, or in the column. run_growth says which component is
growing and not where, and on this deck those are different failures with
indistinguishable growth tables: a peak at the winding is the drive loading up,
a peak in a wall cell is an unresolved electron sheath that kills the run).
