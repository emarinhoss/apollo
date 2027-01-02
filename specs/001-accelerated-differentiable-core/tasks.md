# Tasks — specification 001

**Status: Gate G1 was accepted by the project owner on 2026-12-24** on
`gates/G1-evidence.md`. **Gate G2 was accepted by the project owner on
2026-12-25** as reviewed in `gates/G2.md`, with its actions. Milestone 3 is
released for implementation. Start with what the two reviews left open ("From
the review at Gate G1" and "From the review at Gate G2" below), then T301 to
T306; stop at Gate G3.

**Milestone 3 stopped at Gate G3 on 2026-12-26 and was reviewed that day**
(`gates/G3.md`): passed, with SC-005's threshold not reached. **Gate G3 was
accepted by the project owner on 2026-12-26** as reviewed there, with its
actions, and Milestone 4 is released for implementation, refined below from
what that review measured: first "From the review at Gate G3", then T401 to
T405 as refined, with the stops T404 and T405 name; stop at Gate G4. Whether
SC-005 is tried again is the owner's to say, and open.

**Milestone 4 stopped at Gate G4 on 2026-12-30 and was reviewed that day**
(`gates/G4.md`): passed, with the fit to published measurements not made.
T401 to T404 are done, T404 as it was amended on 2026-12-28. **T405 was
closed without a fit on the owner's word of 2026-12-30**, given in the
session that ran the milestone; its acceptance is not met, and SC-007 is met
in the step that was added to it and not in its first sentence. What the
reason for closing it covers is in `gates/G4.md` §3.7.

**Gate G4 was accepted by the project owner on 2026-12-30** as reviewed
there, with its actions, and the owner decided the same day what the review
had left open:

- the session that ran Milestone 4 closes what "From the review at Gate G4"
  lists, at tier 2, and stops there;
- Milestone 5, refined below from what that review measured, is released for
  implementation at tier 3 once those are closed: T501 to T503 as refined,
  stopping at Gate G5;
- T405 stays closed, and is not tried again with ions at rest
  (`gates/G4.md` §5);
- specification 002 (`specs/002-normalized-multifluid/`, on a branch of its
  own) runs beside Milestone 5 once the owner has agreed its plan, and meets
  this one as action 10 of the gate says. *2026-12-31:* it is at its gate
  on that branch, and a trial merge by the review showed what the merge has
  to settle beside that action: three conflicts, one of them in
  `driver.run`, and two things about sweeps and `references` that no test
  of either branch can see (`gates/G4.md` §5,
  `gates/G4/review/merge-002/`). *Later that day:* the owner accepted it at
  its own gate, in its session, and decided to keep its branch separate and
  open for now. It is not merged, and action 10 stays open with no date;
- SC-005 is tried once more as the core stands: the formation window timed
  on a rented A100, and the number reported whatever it is
  (`gates/G3.md` §5).

**SC-005 was run for on 2026-12-30**, on a rented A100, once: 12.9 minutes to
1.73 periods, under the 41 of its threshold. "SC-005 on an A100, 2026-12-30"
below has the figures, how the run was held to the C++ frames on a machine
that gives none back, and what that leaves undone.

**The seven actions were closed on 2026-12-30** (`notes/G4-actions.md`) and
checked by the review that day (`gates/G4.md` §6). **Milestone 5 is released
for implementation** at tier 3: T501 to T503 as "Milestone 5, refined at G4"
has them, stopping at Gate G5.

**Milestone 5 was reviewed on 2026-12-31 with its last task still open**
(`gates/G5.md`), on the owner's request: **not passed.** T501 and T502 are
delivered and hold. T503 is a third done: its job on a T4 was cut at its
limit with three of seven items and one of the sweep's two batches. What the
review asks is under "From the review at Gate G5" below; the gate is
reviewed again when T503 is in, and Milestone 6 is not released.

**A second job on the T4 left nothing, and the owner ruled on it on
2027-01-01.** The job spent its limit in one frame of one member of the
sweep's second batch, a member that had been outside the sweep's rule since
its second frame (`gates/G5.md` §3.15). The ruling: **a member of a sweep
is advanced while it is inside the plan's rule.** It is an item of "From
the review at Gate G5" below, under that name, and no card is rented for
the sweep before it is built and the second batch has run on a CPU.

Milestone 1 is specified to the level at which it can be implemented from these
files alone. Milestones 2 to 6 are specified to the level of deliverable,
acceptance test and mutation, and are refined at the gate before each — their
details depend on what the previous milestone measured, and writing them out
now would be guessing.

## Rules for every task

These restate the constitution where it applies to the person or model doing
the work. They are not optional and a task does not override them.

1. **Read first**: `.specify/memory/constitution.md`, `plan.md` (especially its
   last section), `CLAUDE.md`, then the files the task lists.
2. **Never edit anything under `src/`.** `git diff --stat -- src` is empty
   before every commit.
3. **Never weaken a test, a tolerance, a reference value or a baseline to make
   a task pass, and never skip or disable a test.** If the acceptance test
   cannot be met as written, stop and write down why.
4. **A task is done when** its acceptance command passes, its mutation has been
   applied and *seen to fail* and then reverted, the existing fast set still
   passes (`CLAUDE.md`: 227 tests in about 8 s), and a note exists at
   `specs/001-accelerated-differentiable-core/notes/T<id>.md` of at most 40
   lines: what was compared with what, the acceptance output, the mutation and
   its failing output, and anything the next task needs to know.
5. **Commit and push after each task** on the development branch. The commit
   message says what changed and, for a numerical change, what the new answer
   was compared against.
6. **Two failures, then escalate.** A task whose acceptance test fails twice is
   handed up one tier with the note; it is not tried a third time.
7. **Float64 everywhere.** Every entry point asserts the dtype. No fallback to
   another device, precision or default.
8. **Numbers in notes and documents come from a command that is in the
   repository.**
9. Run the frozen solver with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, one
   rank, always.

Tiers are defined in `plan.md`. `[P]` marks a task that can run in parallel
with its neighbours.

---

## Milestone 1 — a verified core, on CPU

**Gate G1 passed on 2026-12-24** (`gates/G1.md`). Its five actions are in §6 of
that file; those that belong to a later task are repeated under it below.

Runs at tier 2. Exit: Gate G1.

### T101 — Package skeleton, pinned environment, a runner that proves it ran
- **Tier** 3 · **Depends on** — · **Serves** Articles III, X
- **Build**
  - `apollo/__init__.py`, `apollo/core/`, `apollo/verify/`, `apollo/tests/`;
    `apollo/core/backend.py` with `require_float64(x)` and the one place that
    sets `jax_enable_x64`.
  - `requirements-core.txt` with `jax` pinned to the version in
    `evidence/probe/results/cpu-container-4threads.json`, numpy, scipy, pydantic.
  - `apollo/tests/run.py`: runs `unittest` discovery on `apollo/tests` with the
    repository root as top-level directory, takes `--expect-tests N` and
    `--expect-skips M`, and exits non-zero unless exactly N ran and M skipped.
  - A test that fails if any module under `apollo/core`, `apollo/config`,
    `apollo/io`, `apollo/verify` or `apollo/fit` imports `apollo.sweep` or
    `apollo.tools`.
  - A CI job `core` (Python 3.12 and 3.13) that installs
    `requirements-core.txt` and runs `run.py` with the expected counts. The
    four existing jobs are not changed.
- **Accept** `python3 apollo/tests/run.py --expect-tests <n> --expect-skips 0`
  exits 0 from the repository root; the `core` job is green; the existing jobs
  are green.
- **Mutation** (a) add a test decorated `skip`: the runner exits non-zero.
  (b) add `import apollo.tools` to a core module: the dependency test fails.
- **Stop if** the existing CI jobs change behaviour.

### T102 — Mesh set-up arrays `[P]`
- **Tier** 3 · **Depends on** T101 · **Serves** FR-004, FR-010
- **Read first** `evidence/probe/mesh.py` (working P1 reference);
  `src/subsolvers/wxnodaldg2dmethod.cc` (`init`, `applyBc`, the
  `ElementTOElementANDFace` use); one deck with several boundary conditions,
  `examples/unstructuredDG/euler/backwardFacingStep/`.
- **Facts already established** (measured over the 74 shipped `.msh` files):
  all are Gmsh format 2.2; they hold triangles (type 2), boundary lines (type
  1) and, in 7 files under `advection/`, point elements (type 15); three hold
  triangles but no boundary lines (`advection/matlabMesh.msh`, which
  `advection.pin` uses, `advection/square_filtered.msh` and
  `euler/isentropicVortex/square_fine.msh`); one, `advection/periodic.msh`, is
  four line elements and no triangle.
- **Build** `apollo/core/mesh.py`, NumPy only: a Gmsh 2.2 ASCII reader that
  refuses anything else with a message naming the file and what was found;
  per element: vertex coordinates, counter-clockwise orientation, area, the
  three outward normals and edge lengths, inscribed radius; per face: neighbour
  element, neighbour's face index, and the boundary tag (−1 inside). Point
  elements are ignored. Record in the note **how a deck maps boundary
  conditions to boundary edges**, and what the C++ does with a boundary edge
  that has no line element.
- **Accept** tests: 73 of the 74 shipped files load and `periodic.msh` is
  refused for having no triangles; on every loaded mesh the element areas sum
  to `½ Σ x·n L` over the faces that have no neighbour (the divergence
  theorem); every interior face is matched exactly once and the match is
  symmetric; per element `Σ n·L = 0` to 1e-13; on the P1 pulse mesh the arrays
  equal those of `evidence/probe/mesh.py`.
- **Mutation** swap two neighbour indices in one element: the symmetry test
  fails.

### T103 — The reference triangle, P1 to P3 `[P]`
- **Tier** 2 · **Depends on** T101 · **Serves** FR-003, FR-008
- **Read first** `src/lib/wxcubature2d.cc` (whole file: it defines the
  operator), `src/lib/wxNodalDGMatrices.h`, `src/lib/wxcubaturedata2d.h`,
  `src/lib/wxnodaldggeometry2d.cc`.
- **Facts already established** (from `wxcubature2d.cc`): nodes per element
  `(P+1)(P+2)/2`; cubature order `3(P+1)`, i.e. 12, 19 and 36 points at P1, P2,
  P3; `2(P+1)` Gauss–Legendre points per edge; the three edges are
  parameterised `(z,−1)`, `(−z,z)`, `(−1,−z)`; the matrices are
  `V = Vand(cubature)·V⁻¹`, `Dr`, `Ds` at the cubature points, and
  `interp = Vand(edge points)·V⁻¹`.
- **Build** `apollo/core/element.py` returning, for an order, the nodes, the
  cubature points and weights, the edge points and weights, and those matrices.
  **The cubature tables are transcribed from the C++ header by a committed
  script, never by hand.**
- **Accept** tests: weights sum to the reference area; each rule integrates
  every monomial up to its order to 1e-13; `V` reproduces polynomials of degree
  ≤ P at the cubature points and `Dr`, `Ds` differentiate them, to 1e-12; the
  edge rule integrates every monomial up to degree `4P+3` to 1e-13; the P1 mass
  matrix equals the closed form used in `evidence/probe/dg_maxwell.py`.
- **Mutation** change one cubature weight by 1e-6: the exactness test fails.
- **Stop if** the C++ node set or basis cannot be identified from the sources
  with certainty. Do not substitute a textbook one: parity depends on it.

### T104 — The oracle hook as a tested module
- **Tier** 3 · **Depends on** T101 · **Serves** Article II
- **Read first** `evidence/oracle/oracle_shim.c`, `evidence/oracle/oracle.py`,
  `evidence/README.md`.
- **Build** `apollo/verify/oracle.py` and `apollo/verify/oracle_shim.c`, copied
  from the evidence folder and extended to any polynomial order the deck asks
  for. The evidence copies stay as they are.
- **Accept** tests, in a group that needs the built solver: two evaluations of
  the same state are bit-identical; an injected state is read back unchanged;
  the layout is recovered at P1, P2 and P3 on the pulse deck; more than one
  rank is refused; a state of the wrong length is refused. On a machine without
  the solver the group skips and the runner's `--expect-skips` says how many.
  A second new CI job, `core-parity` (ubuntu-24.04), builds the solver the way
  `build-and-smoke` does and runs the suite with `--expect-skips 0`, so that
  parity is checked on every push and not only where someone has a binary.
- **Mutation** make the shim write the state *after* the right-hand-side call
  into the residual file: the round-trip test fails.

### T105 — The DG operator; Maxwell to round-off
- **Tier** 2 · **Depends on** T102, T103, T104 · **Serves** SC-001, FR-003, FR-010
- **Read first** `src/subsolvers/wxnodaldg2dmethod.cc` (`step`, all of it),
  `src/hyperapps/maxwell/wxphmaxwelleqn.cc`,
  `src/hyperapps/maxwell/wxphmaxwellconductingwallbc.cc`,
  `evidence/probe/dg_maxwell.py`, `evidence/probe/parity.py`.
- **Build** `apollo/core/dg.py`: `rhs(u, t, params)` for the `cubature`
  discretization, written once against an array namespace and generic over the
  equation-set, source and boundary contracts of `plan.md`;
  `apollo/core/physics/phmaxwell.py`; `apollo/verify/parity.py`, a harness that
  takes a deck and returns the per-component difference from the oracle on the
  deck's own states and on random states.
- **Accept** on the pulse deck at P1, P2 and P3, NumPy and JAX: difference from
  the oracle ≤ 1e-11 of the largest residual on three random states and ≤ 1e-9
  on deck-reached states (measured with the prototype at P1: 1e-14 and 6e-13);
  NumPy and JAX agree to 1e-13; at P1 the operator equals
  `evidence/probe/dg_maxwell.rhs` to 1e-12.
- **Mutation** the four in `evidence/probe/parity.py` (dissipation 0.1 % low,
  wall leaves φ unreflected, one flux sign, neighbour edge reversed), plus a
  neighbour's edge points taken in the same direction as one's own. Each must
  exceed 1e-6.
- **Stop if** P2 or P3 cannot be brought under tolerance after the P1 result is
  in: report the size and pattern of the difference by component and by node.

### T106 — Euler, and the boundary conditions the vortex needs
- **Tier** 2 · **Depends on** T105 · **Serves** SC-001, FR-004
- **Read first** `src/hyperapps/euler/wxeulereqn.cc` (flux, primitive
  variables, `applyLax_FriedrichsFluxes`), `wxisentropicvortexbc.*`,
  `wxeulerwallbc.*`, `examples/unstructuredDG/euler/isentropicVortex/`,
  `test/test_vortex_accuracy.py`.
- **Build** `apollo/core/physics/euler.py`, the two boundary conditions, and an
  advection equation set as the smallest second implementation of the contract.
- **Accept** parity on the vortex deck at P1–P3 to the T105 tolerances, on
  deck-reached states at two times (the boundary condition is time-dependent:
  use the hook's time override) and on random *admissible* states — a base
  state multiplied by `1 + 0.1 ξ` per component, so density and pressure stay
  positive.
- **Mutation** use `|u| + c` of one side only in the dissipation; drop the
  time dependence of the boundary state.

### T107 — The two-fluid system: sources and wall
- **Tier** 2 · **Depends on** T106 · **Serves** SC-001, FR-004
- **Read first** `src/hyper/wxhyperboliceqnset.cc`, `wxhyperbolicsrcset.cc`,
  `src/hyperapps/multifluid/wxlorentzforcesrc.h`, `wxcurrentsrc.h`,
  `wxchargesrc.h`, `apconstantresistivity.h`,
  `src/hyperapps/maxwell/aprmfantennasrc.h`,
  `src/hyperapps/multifluid/wxtwofluidconductingwallbc.h`,
  `examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation/formation.pin`,
  `docs/known-issues.md` §16.
- **Build** the five source kinds and the wall as parts; the two-fluid system
  as a composition of two Euler sets and one Maxwell set. **Each equation's
  dissipation uses its own wave speed, as in the C++; the timestep bound (T108)
  does not.**
- **Accept** parity on the formation deck (11,989 triangles, 18 components),
  per component: first with each source enabled alone in a deck variant, then
  all together, at the initial condition, at a later frame, at a nonzero time
  (the antenna is time-dependent), and on admissible random states. Tolerances
  as T105, normalised per component.
  *Amended by the project owner, 2026-12-23:* on states the deck reaches the
  bound is 1e-13 of the terms that add up to the residual, not 1e-9 of the
  residual, which is itself round-off on this uniform start (`notes/T107.md`).
- **Mutation** one sign in the Lorentz force; the antenna phase advanced by a
  quarter period; the charge source applied to ψ instead of φ.
- **Stop if** a source cannot be matched: report which, and the pattern. Do not
  move on with a source "nearly" matching.

### T108 — Integrators, the timestep bound, the chunked driver
- **Tier** 2 · **Depends on** T105 · **Serves** SC-003, FR-005, FR-006
- **Read first** `evidence/probe/dg_maxwell.py` (the three steppers),
  `evidence/probe/stability.py`, `src/solvers/apsolver.cc` (`MonitorVTK`),
  `docs/known-issues.md` §16 and §20.
- **Build** `apollo/core/integrate.py` (`ssprk104` default, `ssprk33`, `rks2`);
  `apollo/core/timestep.py` (maximum over every equation and every element);
  `apollo/core/driver.py` (one `lax.scan` per output frame, fixed dt inside,
  the bound re-checked at the end of the frame with a counted refusal and
  redo); an explicit fixed-dt option that is recorded in the output.
- **Accept** each integrator shows its order (2, 3, 4) on a scalar ODE; the
  stability limits computed from the package's steppers equal
  `evidence/probe/results/stability.json`; the pulse deck run with `rks2` and
  the C++ step sequence ends within 1e-12 of the C++ final frame (prototype:
  2.3e-14); **a two-fluid configuration with its equations listed in a
  different order has the same dt**; a state that outruns the bound within a
  frame triggers the refusal path.
- **Mutation** take the speed of the last-listed equation: the reordering test
  fails. Make `rks2` the default: the T110 oscillator test fails.

### T109 — Exact solutions and the order of accuracy
- **Tier** 2 · **Depends on** T106, T107, T108 · **Serves** SC-002, FR-008
- **Read first** `test/test_vortex_accuracy.py`,
  `test/test_rmf_antenna_field.py`.
- **Facts already established** On the three shipped vortex meshes the C++
  solver's observed P1 order is 1.59 and then 2.10. (The existing test prints
  1.68 and 2.16: its cell counts — 290, 1110, 4454 — include the boundary line
  elements; the triangles number 250, 1030 and 4294.) Those meshes are not
  nested, which is why this task refines one mesh instead.
- **Build** `apollo/verify/exact.py` (isentropic vortex; a cavity mode of the
  conducting square for Maxwell) and a convergence harness over nested
  refinements of a shipped mesh (`refine` in `evidence/probe/mesh.py`), with
  the element size taken from the number of triangles.
- **Accept** at P1, P2 and P3 the observed L2 order between the two finest of
  three nested meshes is at least `P + 0.75` for both problems, and the table
  is written to the note; an order above `P + 1.25` is explained in the note,
  not just accepted. The antenna-in-vacuum deck
  (`examples/unstructuredDG/multifluid/rmf_frc/antenna/vacuum.pin`) passes the
  three closed-form checks of `test/test_rmf_antenna_field.py` — magnitude,
  uniformity, rotation rate — at that test's tolerances.
- **Mutation** evaluate the boundary state one step late: the order drops.
  Halve the antenna's image-current factor: the magnitude check fails.
- **Stop if** an order is not reached. Report the table; do not change the
  mesh sequence or the norm to obtain it.

### T110 — An undamped oscillation does not grow
- **Tier** 2 · **Depends on** T107, T108 · **Serves** SC-003, FR-006
- **Build** a spatially uniform cold two-fluid plasma oscillation with no
  resistivity, advanced by the package's own sources and integrator at
  ω_pe·dt = 0.2, as on the formation mesh, for 2000 steps. For a uniform state
  the fluxes contribute nothing; boundary faces are kept out of it by using the
  source-only right-hand side, so that the test isolates the integrator.
- **Accept** with the default integrator the oscillation energy does not
  increase; with `rks2` its amplitude grows at the rate `|R(iy)| − 1` of
  `evidence/probe/stability.py` to within 10 %, which shows the test would have
  caught the defect.
- **Mutation** is the second half of the acceptance test.

### T111 — Frames, provenance, restart `[P]`
- **Tier** 3 · **Depends on** T108 · **Serves** FR-013, FR-014
- **Read first** `test/vtu.py`, `test/test_vtu_reader.py`, `test/framebuilder.py`.
- **Build** `apollo/io/`: a `.vtu` writer in PETSc's layout; a native frame
  file carrying the configuration and the provenance block; restart.
- **Accept** `test/vtu.py` reads a written frame back to the values written; a
  run stopped at a frame and resumed equals the straight run bit for bit on
  CPU; a frame with an incomplete provenance block is refused at writing.
- **Mutation** omit the device from the provenance: the writer refuses.

### T112 — The Gate G1 evidence
- **Tier** 3 · **Depends on** all of the above
- **Build** one script that regenerates
  `specs/001-accelerated-differentiable-core/gates/G1-evidence.md`: the parity
  tables for the three systems and orders, the convergence tables, and the
  new core's CPU time per right-hand side against the C++ baseline in
  `evidence/baseline/results/` on the same three decks.
- **Accept** the script runs from a clean checkout with a built solver and
  reproduces the committed file except for timings.

---

## Milestone 2 — describe, check, cost, run, compare

Runs at tier 3. Exit: Gate G2. Refined at G1.

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T201 | 3 | A parser for preprocessed decks and the typed configuration (`apollo/config/`) | All 50 shipped `.pin` decks convert; serialise → read gives the same configuration and the same hash; `3000000` is accepted where a real is expected, and `6.0` where an integer is (known-issues §12) | Drop a key in the serialiser: the round trip fails |
| T202 | 3 | Configuration → `Problem` | Every deck within FR-004 builds; every other deck is refused with the unsupported `Kind` and the supported list; the count of each is in the note | Misspell a `Kind` in a deck copy: the error names the key, the file and the nearest valid value |
| T203 | 3 | A cost estimate before a run: steps, memory, wall time on a named device | On three decks the step count is exact and the time is within a factor recorded in the note; the estimate is stored with the run and scored afterwards | Report the wrong device: the scoring step refuses |
| T204 | 3 | `validate`, `estimate`, `run`, `resume`, `compare`, `diagnose` as functions with typed refusals, and `python -m apollo …` | Each works on the pulse deck from the command line; `compare` refuses two runs on different meshes | Remove a refusal: its test fails |
| T205 | 3 | The same functions as an MCP server (prototype, labeled) | A scripted client lists the tools and completes validate → estimate → run → compare; an over-budget run is refused with a reason code | Raise the budget check's limit to infinity: the refusal test fails |
| T206 | 4 | Converted configurations for all runnable decks, committed beside the decks | Each re-converts to the same hash | — |

### Milestone 2, refined at G1

The deliverables, acceptance tests and mutations in the table stand. What
follows adds what an inventory of the decks and Milestone 1 settled.

**Facts already established**
- Preprocessed, all 50 decks are plain nested blocks of `key = value` lines
  with integers, reals, words, and lists of integers, words or quoted strings.
- 43 pairs of `Type` and `Kind` occur. `wxinpparse.py` runs a deck's preamble
  as Python: only convert a deck that you would run.
- `euler/forwardFacingStep/grid5.msh` is not in the repository, so converting a
  deck must not need its mesh. Building its `Problem` does.
- Some keys in shipped decks are read by nothing in `src/` (`gamma` of
  `charges`, `filterOrder` of `nodalDG2d`), and `Xperiment/frc2d.pin` leaves out
  `B_axial`, which `twoFluidAntennaBC` reads unconditionally.

**T201.** `apollo/config/`: `deck.py` (preprocess, parse, convert) and
`schema.py` (one pydantic model per `Kind`, keys taken from the C++ readers; an
unknown key is refused with the block, the file and the nearest valid key). A
key the C++ does not read, a block no list names and a key the C++ would miss
are returned as notes beside the configuration, never dropped silently. The hash
is `provenance.configuration_hash` of the dumped model, so T111's files accept
it. The configuration is independent of where the deck lies.

**T202.** `Problem` is the discretization, the `System`, the initial state and a
`TimeLoop`. It replaces `parity.two_fluid_system` and its neighbours, and the
parity suite then runs on systems built from configurations, which is its
strongest test. The initial state is compared with the C++ solver's frame 0.
Expressions are parsed, not passed to `eval`. The core has no density or
pressure floor, limiter, HLL or Roe flux: a deck that asks for one is refused or
built with a stated difference, and the note says which and why.

**T203.** Steps cannot be exact where the wave speed changes during a run: exact
is required where it is constant (Maxwell, and the formation deck while light is
fastest), and the note records the factor elsewhere.

**T204, T205, T206** as in the table. `resume` builds the problem from the
stored configuration, which closes the gap T111 recorded.

### From the review at Gate G1, to close before Gate G2

The refinement above was written by the session that ran the milestone. The
review endorses it as written, T203's exact step count "where the wave speed is
constant" included (`gates/G1.md` §4). It adds three small things, each found by
planting a defect or by reading the evidence:

- **A test that every boundary edge carries the tag of its own Gmsh line**, on a
  mesh with several tags (`advection/plain_square_reg.msh` has four). The C++
  solver ignores the tags (known-issues §24), so parity cannot check this, and
  the present tests never place two different tags: they compare tag for tag
  only on the pulse mesh, which has one. Mutation:
  in `mesh.py`, pair the sorted lines with their tags in reverse order. Today
  that passes `test_mesh`, `test_problem`, `test_runs` and `test_config`.
- **A test that a refused frame is redone below the bound by the safety
  factor.** Mutation: leave `loop.safety` out of the new step in `driver.py`.
- **`evidence/baseline/results/container-4core-xeon-2.3GHz.json` records
  `"src_tree_clean": false`.** Say in `notes/T112.md` what was untracked or
  modified under `src/` in that checkout, or take the file again from a clean
  one.

### From the review at Gate G2, to close before Milestone 3 starts

`gates/G2.md` passed the milestone and asks for five small things, each with
the measurement behind it. The three items above are still open: the session
that has the code finished before that review was pushed. They go with these.

- **A refused run leaves the folder it refused as it found it.** `run` into a
  folder that is not empty answers `folder_in_use` and leaves an empty `.lock`
  there, or empties a file of that name: `_new_folder` opens the lock before it
  looks. Acceptance: `python3 specs/001-accelerated-differentiable-core/gates/G2/runs.py`
  exits 0; with two lines that look first, in a clone, it does. Mutation: the
  present code.
- **Expressions refuse what they cannot read as the solver does.** An
  assignment to a declared constant, to `_pi` or to `_e`; and a NaN that goes
  into `min`, `max` or `sign`, where the solver makes a number of it by a rule
  of its own. Nowhere else: a NaN in a comparison, as the condition of an `if`
  or in the branch of an `if` that is not taken is read alike by both codes,
  and a deck may guard a root with an `if`. And when a deck uses `asinh`,
  `acosh` or `atanh`, `Problem.differences` says that the solver's are formulas
  (known-issues §29). Acceptance of the refusals:
  `python3 specs/001-accelerated-differentiable-core/gates/G2/expressions.py OUT.json`
  exits 0: no case, by hand or at random, is `DIFFERENT`, `LENIENT` or a
  `hidden NaN`, and the 23 cases with a NaN or an infinity that both codes
  read alike are still read alike. The review tried it in a clone with five
  lines, and it does. Mutation for each refusal and for the sentence: take it
  out.
- **A mistyped constant of an initial condition is answered at conversion**,
  with the nearest name: a constant no expression reads beside a name an
  expression reads and nothing defines. And a mistyped entry of `PerStep`,
  `SubSolvers` or `Simulation` is answered with the nearest block that exists.
  Acceptance: `python3 specs/001-accelerated-differentiable-core/gates/G2/mistakes.py OUT.json`
  counts them under `named`; today 250 keys are under `later` and 143 names
  under `refused`. The review did not try this one. Mutation: leave the nearest
  name out, as T202's.
- **A test for each defect the review planted and nothing saw**, by the names
  they have in `gates/G2/mutate.py`: five functions of the expression evaluator
  exchanged or cut short (a row for each function with the value the solver's
  own parser gives, which `gates/G2/expressions.py` prints to 17 digits:
  `gates/G2/results/expressions.txt`); the `integrator` of a
  configuration not handed to the time loop; `compare` calling close runs
  identical; a key given twice in a configuration file; the notes of the
  conversion not stored with the run; `resume` holding the whole estimate
  against its budget; `diagnose` giving the place of the largest value where
  the largest magnitude is meant. And one round trip of a configuration with
  every optional key off its default: T201's own mutation is seen for `safety`
  and `integrator` only because T206's files are compared as text.
- **Each sentence of `Problem.differences` names its section of
  `docs/known-issues.md`** (Article VI): §24 the boundary conditions, §27 the
  advection speed, §20 the integrator, §16 the step, §26 the floors, §25 the
  slip wall, §29 the expressions.

And one sentence in a note. `notes/T203.md` has the estimate's time "within a
factor of 1.25" on the machine it was measured on. On another, 18 scorings of
runs of three seconds and more were between 0.92 and 1.18, and a run of one
second scored 0.89 to 1.63 in ten (`gates/G2.md` §3.6). The note should say
that the factor is for runs of some seconds and more.

## Milestone 3 — fast and robust

Runs at tier 2. Exit: Gate G3. **Does not start before the GPU probe result is
in.** Refined at G2. *The result came in on 2026-12-24: go (`research.md` §6).*

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T301 | 3 | One command, and a notebook, that run a named case on whatever accelerator is present and write a provenance-stamped file | Runs here on CPU; refuses if asked for a GPU and none is visible, or if any array is not float64 | Ask for a GPU on this machine: it refuses and does not fall back |
| T302 | 2 | Independence tests (FR-009) | One thread, four threads and a batch position give the same result to a bound stated from measurement | Seed a batch-dependent term: the test fails |
| T303 | 2 | The positivity limiter with activation counts | A near-vacuum Euler problem that the unlimited scheme drives negative stays positive; the count is reported; smooth-solution order (T109) is unchanged | Disable the limiter: negative pressure, refusal with location |
| T304 | 2 | The plasma-edge case of known-issues §22 (ramp to 1e-4) | Runs to its end time positive, **or** the reason it cannot is established and written up. Either is a pass; an unexplained death is not | — |
| T305 | 2 | The formation run to 1.73 periods: the new core on CPU and on a GPU (owner-run), against the C++ solver on one core | The three timings with hardware and baselines named. The C++ figure may be its measured cost per step times the step count — its dt is constant — and is labelled as such if so; C++ frames are needed only over the early window. Agreement with those frames over the window, with the window committed before the comparison is made (`plan.md`) | Compare against frames from a different deck: the comparison refuses |
| T306 | 2 | Only if T305 shows a bottleneck: one measured optimisation at a time | Each keeps parity (T105–T107) and reports before and after | — |

### Carried into Milestone 3 from Gate G1

`gates/G1.md` §5 has the measurements behind these.

**The GPU session before the milestone brings back two files.** The probe's,
which is judged against the bar of `research.md` §6, and
`gpu-<GPU-name>-core-estimate.json`, which the notebook's last cell writes with
Milestone 2's `python3 -m apollo estimate` on the formation and pulse decks:
the seconds per step of the real core on that GPU. The second has no bar. It is
what T305 will be read against, and it is known before the milestone starts.

**What that number is read against.** To 1.73 periods the core takes about
67,700 steps of `ssprk104`, 677,000 right-hand sides, where the C++ takes 61,000
steps and 305,000. Forty-one minutes is 0.036 s per step at that step, 3.6 ms
per right-hand side, and twice that at twice the step.

**T301, added.** Its notebook starts from `evidence/probe/gpu_probe.ipynb`,
whose last cell already runs a command of the core on a GPU. Its acceptance
gains one line: on a CPU, the time per step it reports for the formation deck
is consistent with `gates/G1/results/estimate-cpu.json` (0.62 to 0.76 s on
four cores and 1.5 to 1.9 s on one, at 2.30 GHz), or the difference is
explained.

**T305, added.** (a) The comparison window ends before the first C++ frame in
which a density or a pressure is below the deck's floor (known-issues §26);
that frame's number goes in the note with the window. (b) At each C++ frame
inside the window, one right-hand side of the core is compared with the
solver's at that state, over the size of its terms, bound 1e-13
(`gates/G1/developed.py` is the pattern and did it for the first frame).
(c) The step: before the timed run, find by measurement the largest `cfl` at
which `ssprk104` runs the first 0.1 period of this deck with the same answer to
the tolerance the comparison uses, and time the run at the deck's `cfl` and at
that one. Both go in the table.

**T306, a figure to aim at.** On one CPU core of the 2.30 GHz machine the
formation right-hand side costs 235 to 275 ns per unknown, the C++ 166, the
core's own Maxwell operator 94 on the pulse deck and the research probe's 38 on
that mesh. Where the differences go has not been measured. Start there.

**T306, the same figure on a GPU, 2026-12-24.** On a Colab T4 the formation
right-hand side costs 22.7 ns per unknown (14.7 ms; 0.147 s a step) and the
research probe's 1.37 at 17,216 triangles: 16.5 times, where one CPU core shows
2.5 to 2.9. The core's own Maxwell operator on the pulse deck costs 7.6 times
the probe's on the same mesh, where a CPU core shows 2.5. The headline of
SC-005 needs 0.036 s a step, a quarter of what the T4 takes; at the proportion
a CPU core shows the T4 would take 0.022 to 0.026 s (estimated). So the
condition T306 states, a bottleneck, is met on this card before T305 is run,
and the first thing to find is where the core's operator loses that factor on
a GPU. A larger card comes after that. (`research.md` §6;
`evidence/probe/results/gpu-Tesla-T4-core-estimate.json`.)

**T306, where the factor goes, and a first candidate, 2026-12-24.** On a Colab
L4 the same right-hand side costs 4.58 ms (0.0458 s a step), 1.27 times what
the headline needs. `evidence/probe/core_pieces.py` then timed it piece by
piece on the L4, the T4 and four CPU threads, and timed a step of the driver's
own loop with the operator written in other ways, each of which has to give
`Cubature.rhs` to round-off before it is timed (`research.md` §6, the tables;
`python3 evidence/probe/judge.py --pieces <file>` prints a file). What T306
starts from:

- **On the L4 the time is in how arrays over the whole state are put
  together, not in the arithmetic.** The eight sources are 3.0 of the 5.3 ms.
  With the component as the first index of every array inside the operator,
  and the sources added up component by component, a step is 0.0292 s where
  the core's is 0.0455: inside the 0.036 s the headline needs. The physics is
  not rewritten for it: `core_pieces.py` hands the physics a namespace whose
  `stack` puts the components first and a state that answers `q[..., i]`.
- **The same form is faster on all three devices for the formation deck**, and
  it is the only one measured that is: 0.64 of the core's step on the L4, 0.84
  on the T4 (0.122 s against 0.145), 0.81 to 0.90 on the CPU.
- **Products taken column by column are a choice per device.** Added to that
  form they bring the T4's step to 0.076 s, 0.52 of the core's, and they make
  the L4's 0.0351 s, a fifth longer than without them, and the CPU's 1.08 to
  1.26 times the core's. In the core's own layout they are the CPU's best
  (0.76 to 0.85) and the L4's worst (1.57).
- **The small Maxwell deck loses on both cards with the component first**:
  on the L4 0.0025 s a step against the core's 0.0020, on the T4 0.0172
  against 0.0116. It gains on the CPU (0.62 to 0.66 of the core's). Products
  by columns halve its step on the T4 and on the CPU and add a tenth on the
  L4. Whether the two decks differ by their size, by their 8 and 18
  components or by the sources was not separated. `core_pieces.py` knows
  these two decks by name (`DECKS`, at its top); a third goes there, and
  that is the first thing to separate.

So the first measured optimisation is the component first through the
operator for the two-fluid system, with the state `[K, Np, Neq]` as it is at
the operator's boundary so that nothing outside changes, and with the
Maxwell-only case either left as it is or shown not to lose. Its acceptance
is T306's own: T105 to T107 still pass, and before and after are reported as
a step in the driver's loop (`core_pieces.py`'s step rows, or `apollo
estimate`), on each device it is claimed for and for both decks. A time for
the right-hand side alone does not decide it: on the L4 the form with the
cheapest right-hand side has the slower step. Whether products go by columns
is decided per device by a measurement the code makes or the deck states,
never by the card this note happened to be written on. Not measured for any
candidate: the memory of the compiled loop, the cost of the reverse gradient
(T401), and a batch (T503).

**T305 and T306, which JAX a GPU time was taken with, 2026-12-25.** Colab
ships JAX 0.11.1 and `requirements-core.txt` pins 0.12.2, and on an L4 the
two do not give the same time. On one rented machine, one run each, the
core's own form took 0.0441 s a step with 0.11.1 and 0.0519 with 0.12.2,
while the component first with the sources by component took 0.0276 and
0.0265 (`research.md` §6, its last table). The job of
`evidence/formation/colab_milestone3.py` installs `pydantic` and nothing
else, so what it times on a Colab machine is JAX 0.11.1. A GPU time in
T305's record names the JAX it was taken with. The timings SC-005 is judged
on are taken with the pinned JAX, or the pin is changed first, by a task of
its own with the whole suite as its acceptance. T306's before and after are
taken with one JAX, and that one is named. `pip install "jax[cuda13]==0.12.2"`
gave a JAX that saw the L4 on a plain Debian machine in under a minute;
whether it does on a Colab machine was not tried.

**SC-005 on an A100, 2026-12-26.** A rented A100 was probed with the core of
607d97a and with the core as Milestone 3 left it (`research.md` §6, "An
A100"). The formation step is 0.01114 s for the first, with JAX 0.11.1 and
with 0.12.2 alike, and 0.00624 s for the second with the pinned JAX, where
the L4 takes 0.0303. No formation run was made on that card. *Estimated*
from the intervals of the L4's run of T305: 26 to 28 minutes to 1.73
periods, about half of it compiling the loop again for each interval's
number of steps. A time claimed for SC-005 on an A100 is a run by T305's
own job with the pinned JAX, held to the C++ frames as the L4's run was.
*Not tried:* how to hold it to them on a rented machine that gives back
only what its log carries, some tens of kB, when the L4's frames were
copied back to the session and compared there. What the record offers for
it: the part `solver` of that job makes, on the card, the frames of the
core with the solver's own integrator and step, which are 0.000 of the
tolerance from the C++ frames on the T4 (`compare-solver-steps-T4.json`);
`solver.json` has the size of every component in each C++ frame, and
`compare-run-L4.json` the L4 run's 108 differences from them, to set a
run's own beside.

**SC-005 on an A100, 2026-12-30.** The run was made, once, as the owner
decided that day: T305's command on a rented A100 with the pinned JAX, at
the deck's `cfl`, with the core as Milestone 4 left it (commit a501f36,
whose files under `apollo/` are those of e0430d9). **12.9 minutes to 1.73
periods, where the headline has 41.** That is 64 times faster than the 827
minutes of the C++ solver on one core which the threshold was set against,
and 43 times faster than its 560 on the faster of the two machines it was
timed on; both are its seconds a step times its 60,916 steps and not a run
(`gates/G3-evidence.md`). The L4 took 75.8 minutes, the T4 291.4 and four
CPU cores 1,409. The run ends at 1.75 periods, which took 13.9 minutes, and
the whole command with its estimate and its one compilation 14.3: 101,514
steps kept, four attempts refused, 77 scalings. A step takes 0.00627 s in
the first interval, where the probe of 2026-12-26 had 0.00624, and since
T401 no interval pays for compiling: the five after the first took within
0.1 s of their steps at that rate. The estimate above said 26 to 28 minutes
with the loop compiled again for each interval; `research.md` §6 derived
about 14 for a loop compiled once.

How the run was held to the C++ frames, which the paragraph above left as
not tried, is `evidence/formation/timed_window.py`. Three links, and a
check of the third:

- On the card, the job made the frames of the core with the solver's own
  integrator and step, and compared the run's six frames of the window
  with them node by node, by the committed window and with the arithmetic
  of `apollo/verify/formation.py`. All six are within; the worst is 0.8146
  of the tolerance, in B_z at the first frame, as on every machine at Gate
  G3. No scaling falls in the window.
- The 108 differences of that comparison are the ones the L4's, the T4's
  and the CPU's runs of Gate G3 have from the solver's own frames, to
  7.4e-6, 6.8e-6 and 3.2e-5 of themselves. Those three are 7.8e-6 to
  2.7e-5 from each other.
- What stood in for the solver's frames was itself held to one. The job
  wrote four sums of every component of each of those frames, under signs
  fixed by a text and summed exactly, so that they are the same numbers on
  any machine. At the first frame they are the sums of the C++ frame whose
  digest the window carries, to 4.4e-11 of the component's size. *Estimated
  from the four:* no node of it is further from the solver's than 2.5e-11
  of the size, 1.2e-4 of the tolerance; that estimate is 13 to 108 times
  the largest difference the T4 had node by node at Gate G3, where 1 to
  190 times is what it can be over 35,967 values.
- How near that stand-in is depends on the machine, which is why it was
  asked of the card. The same stepping on the development container's CPU
  is 9.7e-12 of the size from that C++ frame, node by node, and 3.0e-4 of
  the tolerance, where the T4's was 2.3e-13 and 1.8e-6. On that pair the
  truth is known, and it says what the four sums are worth: their root is
  0.54 to 1.22 of the true one over the components, and the largest node
  0.022 to 0.110 of it.

*Not done.* The sums of frames 2 to 6 were not held to their C++ frames:
those frames were not where the result was scored. The sums are in the
result, and `timed_window.py score --solver` holds them to any folder of
`cpp_frames.py` that has the frames. The comparison with the solver at half
its step, which action 7 of Gate G3 asks for when the run is made again,
was not made: no frame of the run comes back. The review of that gate made
it for the first frame of a run on its CPU (`gates/G3.md` §3.2), and this
run's 18 differences at that frame are that run's to 1.8e-6 of themselves.
And the state the run ends in is not one that two machines share. This run
and the three of Gate G3 take the same 86,754 steps to the end of the
twentieth interval and part in the last, the one the C++ solver dies in:
14,760 steps here and 15,011, 14,311 and 14,573 there, with the fastest
electrons at 16, 2.6, 6.8 and 4.9 times the deck's speed of light when it
ends. The 1.73 periods fall in that last interval, and the minutes to them
are interpolated in it as at Gate G3 (`apollo/verify/gate_g3.py`); what the
run holds at its end is not a result.

The result is in
`evidence/formation/results/gpu-NVIDIA-A100-SXM4-80GB-hf-a501f36-jax0.12.2/`.
The job took 16.6 minutes from its creation to its end, about $0.69 at the
$2.50 an hour read that day, where the owner had been told $2.50 at most.

### Carried into Milestone 3 from Gate G2

**T301 builds on what Milestone 2 delivered, not beside it.** `python3 -m
apollo run` and `estimate` are the "one command"; the run folder, with
`run.json` and the provenance in each frame, is the stamped file. What T301
adds is the request for a device, with its refusal, and the notebook.

**T301, added.** On the GPU the memory an estimate names is compared with the
peak the device itself reports. On a CPU the process grew by 0.75 to 1.34 times
the estimate while the compiled run ran (`gates/G2.md` §3.6); on a GPU nothing
has been measured, and that is where memory decides whether a batch fits. The
time estimate is scored there too: `gates/G2.md` §7.

**T301, the estimate against a run on a GPU, 2026-12-24.** The pulse deck,
run to its end three times with `python3 -m apollo run` by
`evidence/probe/timed_runs.py`, took 0.40 of its estimate on an L4 (2.59 to
2.60 s against 6.48 to 6.54) and 0.74 to 0.78 on a T4 (12.7 to 13.0 s against
16.6 to 17.2). `notes/T203.md` records a factor of 1.25 on a CPU, and the
same script on this container's four threads gave 0.96 to 0.99. The step
count was exact every time, and so, nearly, was the time per step: the runs
took 0.6 to 0.8 s more than their steps at the estimate's own figure. The
error is the compiler's share, 4.4 to 5.2 s on either card, which the
estimate adds and the run did not spend. The estimate compiles the loop of
the run's first interval, to read its memory (`apollo/config/estimate.py`),
and `run`, which makes its estimate in the process that then runs, uses that
loop again: `evidence/probe/compile_reuse.py` shows it on the CPU, where the
first call of that loop after an estimate cost 0.4 s more than the calls
after it and 1.7 to 1.8 s more when the estimate had not compiled it. So the
share is paid once, before the run's clock starts, and counted in the
estimate the run is scored against. On a run of hours the difference is
nothing. On the notebook's short case it is the whole error, so T301 says
which time the estimate is of, the command's or the run loop's, and scores
it against that one. The memory an estimate names for the formation deck was
211 MB in the T4's file and 155 MB in the L4's, for one deck and one core;
neither was compared with the device's own peak.

**T302 rests on the word `identical`.** One thread against four, one device
against another and one batch position against another are compared with
`compare`. No test yet shows that `compare` denies the word to runs that
differ (`gates/G2.md` §3.4), so that test, asked for above, comes first.

### From the review at Gate G3, to close before Milestone 4 starts

`gates/G3.md` passed the milestone and asks four things of whoever has the
code next, each with the measurement behind it. None changes what a run
computes.

- **A test for each defect the review planted and no test saw**
  (`gates/G3.md` §3.8), by the names they have in `gates/G3/review/planted.py`:
  - *the limiter acts only once a value is not positive*: a value above zero
    and under a thousandth of its element's mean is scaled, and counted;
  - *after a state that is not finite the frame is tried again with the same
    step*: a frame that fails at a step and holds at half of it is produced,
    with one refusal and half the step;
  - *where a limited run went wrong is looked for without the limiter*: the
    place a limited run is refused at is that of the limited loop, on a case
    where the unlimited loop goes wrong earlier;
  - *a run from another initial state is the same problem*: the same deck
    started otherwise is refused as another problem;
  - *a right-hand side may differ by a thousandth of its terms*: the bound of
    1e-13 on one right-hand side against the solver's is held by a test;
  - *each position of a batch is compared with itself*: a batch in which one
    position differs is not called identical;
  - *one compiled loop beside itself starts from the same values*: what
    rounding does, by that measure, is not zero;
  - *the loop it times is the one without the limiter*: the estimate of a
    limited configuration times the limited loop.
  Acceptance: in a clean clone,
  `python3 specs/001-accelerated-differentiable-core/gates/G3/review/planted.py CLONE OUT.json`
  reports all 33 seen and its control unseen, each new test being in a module
  that program names with its defect. Mutation: each defect is its own.
- **The plasma-edge record says what made it.** `gates/G3/results/T304/limited.json`
  and `unlimited.json` name neither the commit, the machine nor the versions of
  the runs they are tables of, and `limited.json` says `running`
  (`gates/G3.md` §3.7). `evidence/edge/edge.py table` writes the provenance its
  run folder's frames already carry, and the limited run is made again so that
  the record says how it ended. The review made frames 0 to 7 again and they
  are the record's in every digit (`gates/G3/review/results/edge-again.json`);
  `python3 specs/001-accelerated-differentiable-core/gates/G3/review/edge_again.py MINE.json OUT.json`
  says whether a new run's are too, and the note says so either way: that deck
  carries one rounding unit to 5e-4 in 145 steps, so another machine may
  differ, and that would be a finding and not a failure. Acceptance: both
  files name the commit, the device and the versions; `status` is `finished`
  or `not_scored` with its reason. Mutation: leave the commit out of the
  table.
- **A test runs the notebook.** `evidence/formation/case.ipynb` is half of
  T301 and nothing in the repository executes it; IPython is not among the
  pinned packages (`gates/G3.md` §3.6). `gates/G3/review/notebook.py` runs its
  code cells in order without IPython, giving each `!` line to the shell, and
  the test can do the same: on the CPU with the pulse case it holds that a
  finished run and its zip are left, and with a GPU asked for and none there,
  that neither is and that the cells do not go on. Mutation: misspell the case
  in the notebook's run cell.
- **FR-009's bound, restated so that a test can hold it** (`gates/G3.md`
  §3.5). It was stated as twice what rounding alone does. One device
  comparison of six is at 1.76 of that, and the two measures of rounding in
  the evidence differ by 5.6 times on the longest case. The bound is ten times
  the largest of at least three measures of what rounding does, each taken by
  the route of the comparison it is read against: a whole run through the
  driver, for a device or for a member of a batch. `notes/T302.md`, the
  independence program and T501's acceptance say the same number. Acceptance:
  the evidence has the three measures for each case, and every device
  comparison of `gates/G3/results/T302/` is inside the restated bound.
  Mutation: the bound as twice the smallest measure, whatever its route: the
  formation deck over 327 steps is then outside it, at 2.7 times the measure
  of one compiled loop. This one is needed by T501 and not before; it is here
  because it is small and the measures are CPU runs.

The review's other actions are written where they are done: the loop
compiled once and the unused `scipy` pin in "Milestone 4, refined at G3"
below, which is itself one of them, and what T501 and T503 take from the gate
in "Carried into Milestone 5 from Gate G3". SC-005 again, or not, is the
owner's (`gates/G3.md` §5).

## Milestone 4 — differentiable

Runs at tier 2. Exit: Gate G4. Refined at G3.

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T401 | 2 | `apollo/core/grad.py`: forward-mode Jacobians and three-level checkpointed reverse mode through the chunked driver | Reverse, forward and central differences agree on Maxwell and Euler (prototype: 4e-15 and 7e-11); peak memory measured and within the estimate | Detach one stage from the tape: reverse and forward disagree |
| T402 | 2 | An inverse problem with an exact answer: vortex parameters from samples of the *analytic* solution | From five starting points each recovers the parameters, with an error that falls at the design order under refinement | Sample at the wrong time: the fit converges to the wrong answer and the test says so |
| T403 | 2 | `apollo/fit/`: least squares, covariance, an identifiability check | Synthetic data with known parameters and noise: over 20 noise draws the stated one-sigma interval covers the truth in a fraction consistent with one sigma; a parameter the data do not constrain is reported as not identified, with no value | Halve the reported covariance: the coverage test fails |
| T404 | 2 | An inverse problem with a *published* answer (`research.md` §9): the column of LA-8516-MS Figs. 4–5 set up in the new core, driven at its edge, and ΔB_z(t) digitized twice from Fig. 4 | The fitted resistivity agrees with the 5.2e-5 Ω·m the report implies within its stated uncertainty, digitization included, or the difference is traced to a named term by varying it (ion mass, electron mass, speed of light, temperature); the 160 G history of Fig. 5 is predicted with nothing refitted | Fit Fig. 4 with the other case's amplitude, 160 G: the recovered resistivity leaves its interval and the comparison fails |
| T405 | 2, reviewed at 1 | The fit to published RMF measurements, on the target the owner confirmed on 2026-12-23: the flux build-up of the STX standard shot, 100–300 µs and no later (`research.md` §9). It starts with a cost estimate; if the fit cannot be afforded, that is reported and the window is shortened to the first penetration | The fitted effective resistivity with its uncertainty, beside the 130 µΩ·m (upper bound) and 112 µΩ·m the thesis reports; residuals against the probe's stated ±5 G and ±3 G; the digitization error; the RMF-amplitude scan predicted without refitting, pass or fail; and the model limits that could be absorbing error, in the report. Every number taken from the thesis is checked against its page image | — |

### Milestone 4, refined at G3

The deliverables, acceptance tests and mutations in the table stand. What
follows adds what Milestone 3 delivered and what the review at Gate G3
measured on it (`gates/G3.md` §3.10, §3.3, §3.4; its programs are in
`gates/G3/review/`, and `gradient.py` there is the one to read first).

**Facts already established.** All on a CPU, on the loop as Milestone 3 left
it; none on a GPU.

- `jax.jvp` and `jax.grad` go through `driver.frame_loop` as it is, limiter
  included. On a gas of 250 triangles over 40 steps, forward and reverse agree
  to 4e-16 where the limiter never acts and to 2e-15 where it acts 16,024
  times.
- Central differences agree with them to 1.4e-10 where the limiter never
  acts. Where it acts in every step they are off by 3.5e-3 to 6.2e-4 at steps
  of 1e-3 to 1e-5 of the parameter and agree to 2.2e-8 and 2.8e-9 only at 1e-6
  and 1e-7: the run is smooth in its parameter piece by piece, and the pieces
  are narrow. A limiter made continuous at its threshold behaves the same, so
  the limiter is not to be changed for this.
- One step more in a frame moves the result by 1.1e-4 of itself where the
  limiter acts in every step, and by 2.9e-12 where it never does. The driver
  chooses the number of steps from the state.
- A reverse pass through the formation deck's loop needs 2.03, 3.85 and
  10.09 GB for 1, 2 and 4 steps, by XLA's figure: 1.8 to 3.1 GB a step, 350 to
  600 states, where the loop alone needs 0.17 GB. A frame has 3,261 steps or
  more.
- A forward pass with one derivative takes 1.89 times the loop alone and 1.82
  times its memory, on three steps of the formation deck on an idle CPU. The
  prototype had 1.7 runs a parameter (`research.md` §4).
- A card's own peak is 1.05 to 12 times what XLA names for the forward loop
  (`notes/T301.md`).
- The loop is compiled again for each new number of steps: `_limited` and
  `_compiled` in `apollo/core/driver.py` are cached on it. On an L4's host
  that is about 30 s an interval for the formation deck, 12 of the 81 minutes
  T305's run took to its end there.
- The core's own error in time is far under what the solver's is. Over the
  first eighth of the formation deck's first interval the core at the deck's
  `cfl` of 1/3 differs from itself at 1/6 by 2e-4 to 4e-4 of the tolerance
  that twice the solver's difference between its two steps gives, and at a
  `cfl` of 1 by 0.013 to 0.021: a ratio of 34 to 95 by component, where fourth
  order gives 86. That is 408, 816 and 136 steps on a CPU, and nothing later
  in the run.
- What a run costs: the formation deck takes 44,400 steps a period at its
  `cfl` of 1/3 while the run is sound (62,909 in its first 17 output
  intervals, 39,100 to 47,800 a period among them) and more as it fails
  (101,765 to the 1.75 periods at which the L4's run ends), at 0.0303 s a
  step on an L4 and 0.83 s on four CPU cores at 2.30 GHz. On an A100 a step took 0.00624 s in a
  probe; no run was made there.

**T401**, in this order. Each step has its own test and mutation.

1. *The loop is compiled once.* The compiled unit takes the number of steps
   when it is run, or is a chunk of fixed length whose steps beyond the last
   are passed over; the choice is the task's, and reverse mode needs a loop of
   known length. Acceptance: a run of two intervals with different numbers of
   steps compiles one loop, counted in a test, and its frames agree with those
   of the loop as it is now to the bound of FR-009, identical where they are
   and the note says which. `gate_g3 --check` still reproduces. Mutation: key
   the compiled loop on the number of steps again. Every derivative below is
   compiled once in the same way.
2. *What is differentiated is the run with its steps held.* Each frame
   already records its steps, their size, the size of the last one and the
   attempts thrown away (`driver.Frame`). `grad.py` takes that record from a
   run, or makes the run, and differentiates the computation that was kept:
   the step is a constant of the derivative, a refused attempt is not part of
   it, and the differences a derivative is checked against are runs made with
   the same record. The note says so in its first lines. Mutation: let each
   run of a difference choose its own steps, on a limited case arranged so
   that the two runs differ by one step: the check fails.
3. *Forward mode.* A Jacobian by `jvp`, one pass a parameter or several at
   once; no tape. A parameter is a number of the `System` or the initial
   state. A parameter that reaches the state only through a deck's
   expressions, which NumPy evaluates, is refused by name until something
   differentiates the expression, and the note lists which parameters of the
   shipped decks are of which kind. Acceptance: against central differences
   with the steps held, on the pulse deck, the vortex deck and the formation
   deck over tens of steps, each as a table over the step of the difference.
   Where the limiter never acts, which the test asserts by its count, they
   agree to what the differences are good for, and the note gives that figure
   for each case (the prototype's was 7e-11; `gradient.py` has 1.4e-10). One
   case where the limiter acts is in the table too, with the step at which
   they agree and a sentence on which derivative it is: that of the piece the
   run is on.
4. *Reverse mode*, checkpointed at three levels. A tape of one step of the
   formation deck is some GB, so the innermost level holds one step or one
   stage. Acceptance: reverse and forward agree to 1e-12 of the derivative on
   the three systems, on cases small enough for CI; and on a run long enough
   that the tape without checkpoints would not fit the machine, the peak
   memory is measured, as the process's growth on a CPU and as the card's own
   peak on a GPU, and is within the figure `grad` named for it beforehand.
   The mutation is the table's.
5. *The horizon.* `research.md` §4 says a derivative's worth over a long run
   is not known. Forward mode against differences on the formation deck over
   30, 300 and, where a GPU is used, 3,261 steps: the agreement at each, and
   if it is lost, where. That is a result either way, and T404 and T405 state
   the horizon they rely on beside it.

A reverse-mode derivative through a whole frame of the formation deck is a
GPU job. It is run if the owner says so, with the hours named first; the
note says "not run" otherwise and gives the estimate.

**T402.** Every run of the fit asserts that the limiter never acted, as
`test_exact` now does: `positivity` is on unless a configuration says
otherwise, and an order of convergence is the smooth scheme's only while the
count is 0. The Jacobian is T401's.

**T403.** The Jacobian is T401's forward mode. The stopping rule is no finer
than what one step more or fewer does to a residual, which the task measures
on its own problem (2.9e-12 on the review's smooth case, 1.1e-4 on its
limited one). The cost of a fit is named before it starts, from `apollo
estimate` and 1.9 runs for each parameter at each evaluation of the Jacobian
(the forward pass gives the residual with it), and scored afterwards.
`scipy` has been pinned since Milestone 1 and nothing imports it: its
`least_squares` is the independent check on the synthetic problem, or the pin
goes.

**T404**, in this order, and it stops for the owner after its third step:

1. *The boundary, on its own.* The column is driven at its edge. The solver's
   edge-driven boundary feeds the cleaning potential without bound
   (known-issues §13), so there is no reference to be equal to and the
   boundary this task writes is accepted by what it does: in a column with no
   plasma the applied rotating field fills it as the closed form says, to a
   stated bound; at an amplitude too small for the Hall term to matter the
   field falls off as the linear closed form says, which is the resistive
   skin depth with the correction for electron inertia where that is not
   small; the cleaning potential over
   the electric field stays under a bound stated from the vacuum run, where
   the solver's reaches 12 in 210 steps; and two runs that differ in the
   cleaning speed alone agree to a stated bound, where the solver's differ by
   0.9 in B_x. Mutation: write the applied field into the ghost state as the
   solver does: the cleaning bound fails.
2. *One run of the 30 G case to its 15 µs*, which is 11.9 periods where the
   formation run dies at 1.73. Reported with it: how often the limiter acted
   and in which frames, the electrons' speed against the deck's speed of
   light, and the cleaning check. If the run does not get there sound, the
   window of the fit is what it reaches with the limiter's count at 0, and
   the report leads with that.
3. *The cost, before any fit*: from `apollo estimate` and steps 1 and 2, the
   mesh (the column alone has no antenna region), the `cfl`, the card and the
   GPU-hours for the fit, the two digitizations, the four variations and the
   prediction. On a mesh like the formation deck's and at its `cfl` one run of
   the 30 G case would be about four and a half hours on an L4, and a fit is
   tens of runs, so the estimate is where the mesh and the `cfl` are chosen.
   The `cfl` is chosen by a rule written before the runs it governs, from the
   core's agreement with itself at half of it; the deck's 1/3 is the solver's
   (`gates/G3.md` §5). One measurement toward it, on the formation deck over
   the first eighth of its first interval: against itself at a `cfl` of 1/6,
   the core at 1/3 differs by 2e-4 to 4e-4 of the tolerance the solver's own
   two steps allow, and at 1 by 0.013 to 0.021 (`gates/G3.md` §3.2). The owner
   names the hours.
4. The fit, the variations and the prediction, as in the table. Each fitted
   number comes with the limiter's count of the runs behind it.

**T405** is unchanged, and its cost estimate is made in the units T404 will
by then have measured on the card it means to use: the cost of a period, of a
derivative and of a fit. It states the resolution as known-issues §19 does,
in cells to the Debye length, the electron skin depth and the resistive skin
depth, since the formation run failed where those were 0.27, 0.36 and 0.84.
Whether it can be afforded is held against a number of GPU-hours the owner
names beforehand.

**T405, the drive and the edge.** *Added on 2026-12-26, after the gate was
accepted, because the report of Milestone 3 asked for it before T405.* The
formation run ends unphysical in the new core as it does in the solver: at
the end of T305's three runs the electrons are at 2.6, 4.9 and 6.8 times the
deck's speed of light (`notes/T305.md`), which the note puts down to the
failure at the antenna that known-issues §19 located in the solver's run.
Where the core's own runs peak was not looked at. An antenna in a tenuous
gap fails for a reason of its own (§23), and what §22 found usable, a ramp
down to a thin edge, holds only where nothing drives it. Whether a model of
STX does the same is not known, and it is settled by a run, not by a choice
made here. Before its cost estimate T405 says how the column is driven, by
the edge-driven boundary T404 verified or by an antenna, and what density
lies between the plasma and the drive; and it shows one run of that setup
with nothing fitted, as far as it stays sound: the limiter's count by frame,
the electrons' speed against the deck's speed of light, the cleaning check,
and where each component peaks, in the column, at the drive or at the wall
(`scripts/where_peak.py` asks that of the solver's frames). The window of
the fit is no longer than that run stays sound with the limiter's count at
0. If that is short of 300 µs the report leads with it, which is the table's
"shortened to the first penetration". An antenna in a gap is used only if
such a run stays sound past the 1.73 periods at which the formation deck
fails.

**T404, amended on 2026-12-28.** *Added after T404 stopped unaccepted, its
160 G case having failed twice (`notes/T404.md`), on the reviewer's
recommendation. The owner accepted the three rulings the same day.* The row
for T404 in the table stands except in three places.

1. *What the fitted value is held to.* The report states its parameter to two
   figures, 1.7. `evidence/calibration/results/penetration.json` has the
   5.1605e-5 Ω·m that 1.7 implies, of which 5.2e-5 is the rounding, and the
   parameter goes as the root of the resistivity, so 1.65 to 1.75 allows
   5.1605e-5 × (1.65/1.7)² to 5.1605e-5 × (1.75/1.7)²: 4.86e-5 to 5.47e-5.
   The row's "agrees with the 5.2e-5 Ω·m the report implies within its stated
   uncertainty, digitization included" is read as: the fitted value lies in
   that interval. Beside it the note gives the distance from 5.2e-5 and from
   5.1605e-5 in the fit's own sigmas, and says that this reading was settled
   after the first fit. That fit gave 5.07e-5 ± 0.08e-5, which is 1.6 of its
   sigmas from 5.2e-5 (`gates/G4/results/T404/score.json`) and, by the same
   arithmetic, 1.1 from 5.1605e-5. The second clause, tracing the difference
   to a term, is unchanged, and where it is not met the note goes on saying
   so.
2. *How the field starts.* It rises over 1 µs in both cases, where the rules
   of the fit had 0.1 µs, and the fit is made again with it before the 160 G
   history is predicted. There are two reasons, and neither is taken from
   Fig. 5. The model does not make the sudden start at 160 G: the run as
   ruled and the run with the speed of light raised both break up
   (`gates/G4/results/T404/hundred-and-sixty-as-ruled.json`,
   `hundred-and-sixty-light-raised.json`); on a mesh twice as fine it does
   worse; and with the 1 µs rise the same column reaches 4.2 µs with the
   limiter at 0. The last two are the reviewer's runs on a CPU, which are
   not in the repository: T404 makes them again before a note cites them.
   And Fig. 4 is followed more closely with it. `evidence/column/RULES.md`
   recorded before the fit that the report's model follows the figure to
   3.3 G rms when the field takes 1 µs to rise, and the core's own run with
   it, `fit/vary-rise_time-1e-06.json`, is nearer the figure than the fitted
   run of `fit/fit.json`: 3.8 G rms against 13.9, and a chi-squared of 51.5
   against 372.8 for the 30 points. That is the reviewer's arithmetic on the
   two files, with the fit's own data and sigmas; no command in the
   repository prints it yet, and T404's scoring does when the fit is made
   again. The rise is still not fitted. The reviewer's run of the 160 G case
   came before this ruling, so the prediction is no longer blind, and the
   note says so.
3. *The mutation.* Fit Fig. 4 with the column driven at 15 G, in place of
   160 G, which cannot be relied on to reach 15 µs. It counts as seen when
   the runs behind it are sound, the limiter at 0 and no step refused, and
   the comparison fails: the value the fit gives, or the last it tried if it
   does not converge, is outside the interval of 1 and more than five of the
   real fit's sigmas from the real fit. A fit that has no value because a
   run broke up does not count.

   *Corrected at Gate G4, 2026-12-30.* "Or the last it tried if it does not
   converge" was the reviewer's clause and it was wrong: a search that has
   not converged has no value, and the first search at 15 G, which stopped
   unconverged at 6.4e-5 Ω·m, would have counted by it. It is withdrawn. The
   mutation was counted by a search that converged, by bracketing: 2.036e-5
   ± 0.037e-5 Ω·m (`evidence/column/RULES.md`, `gates/G4.md` §3.6). The code
   and its test still have the clause for a fit by gradients; taking it out
   is an action of that review, below.

What the gate holds the prediction to, stated by the reviewer after that run
of its own and before T404's: the run finishes with the limiter at 0 and no
step refused; the well reaches half its greatest depth within 0.2 µs of the
figure's; its mean over 2.5 to 4.2 µs is within 5 % of the figure's; and over
2.1 to 4.2 µs it is nowhere more than 32 G from the figure. Beside these the
note gives, by frame, the range of the electrons' density and what Gauss's
law is off by: in the reviewer's run the density went from 0.43 to 2.10 of
the column's and Gauss's law was off by 0.98 n e at 4 µs, with the well still
on the figure. The job that does all this is priced and put to the owner
before it starts, as the first was.

### From the review at Gate G4, to close before T501

`gates/G4.md` passed the milestone, with the fit to published measurements
not made, and asks seven things of whoever has the code next, each with the
measurement behind it. None changes what a run computes and none changes a
stored result; one makes the evidence file again with a heading corrected.
None needs a GPU. The session that wrote the code is the one best placed to
do them, at tier 2. If Milestone 5's session does them instead, at tier 3,
the acceptance of each is the same, and `gates/G4/review/planted.py` is
what says the first is done. *Decided by the owner on 2026-12-30:* the
session that ran Milestone 4 does them. *Closed that day*
(`notes/G4-actions.md`), and checked by the review with that program and
the others of `gates/G4.md` §6: 79 of the 80 defects seen, each by an
assertion, the control and the one for a card not.

- **A test for each defect the review planted and no test saw**
  (`gates/G4.md` §3.8), by the names they have in `gates/G4/review/planted.py`.
  In what decides a fit of the column, `apollo/verify/column_fit.py` and
  `column.py`:
  - `score` is called by a test, on a folder whose numbers can be checked by
    hand, and that one test sees six of them: *the interval that 1.7 allows
    is twice as wide*; *the mesh gives the smaller of its two shifts to the
    uncertainty*; *the mesh is called converged whatever the two runs say*;
    *the uncertainty leaves out the digitization*; *the interval is not
    widened where chi2 is above its freedom*; and *the fitted value agrees
    wherever it is*, with a value that does not agree;
  - *the bracketing search ends before a run is made at its least*: a search
    that has made no run at its least has not converged;
  - *the search by whole runs ends at twice a sigma*: the width it ends at;
  - *a step is chosen 0.5 G from the well at half of it*: a step whose well
    is more than 0.2 G off is not chosen;
  - *the well is read at one point beside the axis*: on a state that is not
    the same all round the axis, the well is the mean of the points.

  In `apollo/config/parameters.py`:
  - *of two numbers of one block the second undoes the first*: two numbers
    of one block asked for together are both in the system that is made, and
    a derivative along each is what it is alone
    (`gates/G4/review/gradient.py block` is that check, as a program);
  - *a number of a boundary is put at its first tag alone*: a number of a
    boundary that several tags share reaches every one of them;
  - *a key is taken though the part has another value for it*: a key whose
    number the built part does not hold as written is not a parameter;
  - *the corner is looked for at chi alone*: `gamma` at the corner of
    max(chi, gamma, 1) is refused as `chi` is.

  In `apollo/fit/`:
  - *a step is taken though the sum of squares does not fall*: on a model
    where the full step overshoots, it is not taken;
  - *the count of the limiter in a forward pass is not passed on*: a fit
    through a run that the limiter acts in reports the count
    (`gates/G4/review/inverse_again.py` has such a start: 100 on the way, 0
    at the end);
  - *the refusals of the run whose steps are held are not counted*: a model
    whose held run was refused a step says so;
  - *a state is asked about the step before it alone*: held steps that a
    frame's state does not allow for the frame after it are not kept.

  And one each in three other files:
  - *the order is counted by the number of triangles, not by their side*
    (`apollo/verify/inverse.py`): the order between two rows of known errors
    is what it is by hand;
  - *a driven edge with nothing outside it is taken*
    (`apollo/config/problem.py`): a driven edge whose outside density is not
    positive is refused, as one whose pressure is not;
  - *a compilation is counted for every number of steps*
    (`apollo/config/estimate.py`): the estimate of a run whose frames differ
    in their number of steps counts one compilation, which is what T401
    made true of the run.

  *The states held beside the program are two, not six*
  (`apollo/core/grad.py`) changes no answer and only what a card holds: it
  is T503's, where the peak of a whole frame is read against what was named.
  Acceptance: in a clean clone,
  `python3 specs/001-accelerated-differentiable-core/gates/G4/review/planted.py CLONE OUT.json`
  reports every defect seen but that one, and its control unseen, each new
  test being in a module or a class that the program names with its
  defect. Mutation: each defect is its own.
- **The mutation of the bracketing search is seen by an assertion.** "T404:
  the bracketing search says it converged at its first least" is counted as
  seen because the mutated program hands back a value the test's arithmetic
  cannot take, and the run ends in a `TypeError` (`gates/G4.md` §3.9). A test
  says what such a search hands back, and fails by an assertion. Mutation:
  that one.
- **The reviewer's withdrawn clause leaves the code** ("T404, the mutation",
  above, as corrected at Gate G4). `column_fit.mutated` counts a value only
  if the search behind it converged, whatever kind of search it was; the
  first assertion of `test_edge.Fitting.test_when_the_mutation_is_seen`,
  which holds that a fit by gradients that did not converge is seen, is
  turned round; `evidence/column/RULES.md` marks the clause withdrawn where
  it stands, with its date. No stored result changes: none was counted by
  it. Mutation: the clause put back.
- **A heading of the evidence says what its cell computes.** "The mesh moves
  it by under a sigma" heads a cell that says the two refinements agree to
  within half the larger shift (`gates/G4.md` §3.6). The heading says that,
  and the table has the larger shift over the sigma beside it: 0.89 as the
  uncertainty was ruled. `G4-evidence.md` is written by
  `python3 -m apollo.verify.gate_g4` and is made again by it, not edited;
  `--check` then passes on the new file.
- **A stored mutation applies to the tree it is in.** Later commits moved
  the lines that seven stored defects replace, and each program stops when
  it reaches one (`gates/G4.md` §3.8, §4;
  `python3 specs/001-accelerated-differentiable-core/gates/G4/review/stored.py OUT.json`
  counts them). The three in the milestones' own programs, two in
  `gates/G3/mutate.py` and one in `gates/G4/mutate.py`, are written for the
  lines as they are, as `gates/G4/review/planted.py` has them; the reviews'
  own lists are records of the commits they name and stay. A test holds,
  for every defect of the milestones' programs, these two and those that
  follow, that its text occurs exactly once; and `mutations.json` names the
  commit each of its records was made at. Mutation: one defect's text
  changed by a character.
- **The evidence checks run in CI.** `python3 -m apollo.verify.gate_g4
  --check`, `gate_g3 --check` and `gate_g2 --check` took under a minute, a
  minute and nine seconds on the review's machine, and nothing runs them: a
  change to how a stored number is scored passes every test
  (`gates/G4.md` §3.8, where the check saw five planted defects that no test
  did). `gate_g1 --check` computes with the solver, took 49 minutes on the
  review's machine with two jobs beside other work, and may not fit a CI
  job; whoever adds the step says how long each took there.
- **`notes/T405.md` gains a dated paragraph**, before the report of
  Milestone 6 is written: that every case of its linear program has moving
  deuterium; what the review measured with ions at rest
  (`gates/G4.md` §3.7, `gates/G4/review/results/held-ions-*.json`); and that
  the program which calls a run sound does not have the bar the rules add
  for the edge. Nothing else of T405 is touched unless the owner asks for
  the attempt of `gates/G4.md` §5; if so, `setup.sound_to` gets that bar,
  and a test, first.

The review's other actions are written where they are done: Milestone 5's
tasks in "Milestone 5, refined at G4" below; what the tools of Milestone 6
return for a fit, and what the merge with specification 002 checks, in
`gates/G4.md` §5 and §6. T405 again with ions at rest, or not, and SC-005
again, or not, are the owner's. *Decided on 2026-12-30:* T405 is not tried
again, and SC-005 is tried once on an A100 (the top of this file). *Done
that day:* 12.9 minutes to 1.73 periods ("SC-005 on an A100, 2026-12-30").

## Milestone 5 — sweeps and a dataset (prototype)

Runs at tier 3. Exit: Gate G5. Refined at G4: the table below is the plan as
it stood, and "Milestone 5, refined at G4" after it has the tasks as they are
to be done. Where the two differ, that one holds.

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T501 | 3 | A batched driver over parameter sets, grouped by step count | Each member equals the same member run alone, to the bound of T302: ten times the largest of at least three measures of what rounding does to it, each a whole run through the driver | Share one parameter across the batch by mistake: the test fails |
| T502 | 3 | A dataset: one row per member with its provenance; resumable | An interrupted sweep resumes to a dataset identical to an uninterrupted one; a row with an incomplete provenance block is refused | Drop the configuration hash from a row: refused |
| T503 | 3 | Throughput in members per GPU-hour (owner-run) | A results file naming the hardware | — |

### Carried into Milestone 5 from the GPU probe, 2026-12-24

**T503 is now a measured-optimisation task**, by the rule of `research.md` §6:
bar (c) failed, on a T4 and on an L4. Sixteen members of 17,216 triangles took
22.5 and 26.3 times as long as one, and one run already fills either card: on
the L4 a single run on sixteen times the triangles takes 27.5 times as long.
With the smallest mesh as the member the L4 does gain, a little: four members
of 4,304 triangles go through 1.7 times the member-steps of one in a second,
sixteen 1.3 times, sixty-four 0.75 times
(`evidence/probe/results/gpu-NVIDIA-L4-batch-4304.json`). So on the L4 a
batch pays only while all of it together is no larger than the mesh the card
takes best, about 17,000 triangles of the probe's eight components, and a
formation member has 1.6 times the unknowns of that. On the T4, where a
right-hand side costs the same per triangle from the smallest mesh up,
nothing says it pays at all. All of this is the
probe's Maxwell operator. For the task it means: its first measurement is
with the core's own operator and the sweep's own member, on the card the
sweeps will use; it reports members per GPU-hour run one after another beside
members per GPU-hour run together; and where the two agree, the sweep is one
member to a card and its throughput is the number of cards. Nothing yet says
whether batching gains on an A100. *2026-12-26: it does, and little. On a
rented A100 sixteen members of 17,216 triangles go through 1.10 to 1.28
times the member-steps of one in a second and sixty-four 1.14 to 1.34 times,
so bar (c) fails there as on the other two cards (`research.md` §6, "An
A100"). That is again the probe's Maxwell operator, and the first
measurement this task owes is unchanged.*

### Carried into Milestone 5 from Gate G2

**T502, added.** A row carries the SHA-256 of its mesh, and a row without it is
refused with the others. A frame has the commit, the configuration's hash, the
hardware, the precision, the versions and the date; the configuration names the
mesh by file name only, so two meshes of one name give one hash. `run.json` has
the mesh's hash and `compare` uses it, but a frame taken out of its run folder,
which is what a row is, has lost it (`gates/G2.md` §5).

### Carried into Milestone 5 from Gate G3

**T501, the bound.** A batched member is held to "the bound of T302", which
was stated as twice what rounding alone does. One of six device comparisons
is at 1.76 of that, and the two measures of rounding in the evidence differ
by 5.6 times on the longest case (`gates/G3.md` §3.5). The bound T501 uses is
the one restated by the action of that review: ten times the largest of at
least three measures, each taken by the route of the comparison. A member in
a batch is not identical to the member alone (up to 8.4e-10 on the gap deck);
its position in the batch is.

**T503, what fits.** Whether a batch fits a card is read from the card's own
peak, which was 1.05 to 12 times what the estimate names for the same loop
(`notes/T301.md`).

### Milestone 5, refined at G4

The three deliverables stand. What Gate G4 adds is what is swept, what a
member is in a batch, what a row says, and the order of the work: first
"From the review at Gate G4" above, then T501 to T503; stop at Gate G5.

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T501 | 3 | `apollo/sweep/`: the driver's own frame, mapped over members that differ in the values `config/parameters.py` names and in nothing else. Each member keeps its own step, its own number of steps, its own count of the limiter and its own refusals | On two batches, T402's vortex with members whose numbers of steps alone differ, and T404's column with its driven edge, its sources and the limiter: every frame of every member equals that member run alone through `driver.run`, to the bound of T302 as restated at Gate G3; the steps, the limiter's count, the refusals and `within_bound` of each member are those of the member alone, exactly; a member that is refused alone is refused in the batch at the same frame and the others are as they are alone | Four, each seen by that test: one parameter shared across the batch; every member given the smallest step of the batch; the limiter's count of a member is the batch's; a member that is refused stops the batch, or is passed with it |
| T502 | 3 | A dataset: one row for each member, with its provenance and with what the run says of itself; resumable by batch | An interrupted sweep resumes to a dataset identical to an uninterrupted one, byte for byte; a row with an incomplete provenance block is refused, the mesh's SHA-256 and the batch it ran in among them; a member that was refused, or is not sound by the rule the sweep names, is a row that says so and says from which frame | Three: the configuration hash dropped from a row; a batch made again from the members that are left and not as planned; a member that is not sound left out of the dataset |
| T503 | 3 | Throughput in members per GPU-hour, of a member of a stated number of steps, on named hardware (owner-run, or a rented job the owner has approved) | A results file naming the hardware and the versions: members an hour run one after another beside members an hour run together, at each batch size tried; what the card held at its peak beside what was named, for each; and the dataset of that run, made by T502 | — |

**What is swept is T404's column.** It is the one model here that is held to
a published answer, and a sweep of it over the amplitude of the drive and
the resistivity is the report's own question: at which amplitude the field
gets in. It is small, 629 triangles at P2, 0.0034 s a step on an L4
(`gates/G4/results/T404/step-cost-L4.json`), so a member to 4.2 µs, the
length of the report's Fig. 5 and 16,338 steps, is about a minute of that
card: sixty-four of them one after another are an hour, $0.80 at the price
read on 2026-12-25. Those are estimates from the stored step cost and not
measurements of a sweep. The formation deck is not the member: one run of
it fills a card (the GPU probe, above), and it has no published answer.

**Batches are by cost, not by compilation.** T401 made the loop compile once
for any number of steps, so members whose numbers of steps differ can share
one compiled program; together they cost what the longest costs. Every
member of a sweep of the column has the same step, because the bound on a
step is from the fastest wave alone and that is the reduced speed of light:
on the fitted column the plasma frequency times the step is 1.45, with the
field of the deepest well of the 160 G run the two together are 2.16, and
the integrator is stable to 4.92 (`gates/G4/review/results/step-and-sources.json`).
A sweep that raised the density more than elevenfold at that step, or the
field past 1,000 G, would leave that range, and nothing would refuse it but
the run breaking up: a sweep over density or mass says what these products
are for its members before it runs. Whether grouping by the number of steps
pays is measured in T503 before anything is built for it.

**A member's result must not depend on what it ran beside.** A member in a
batch is not identical to the member alone, and its position in the batch
does not matter (`gates/G3.md` §3.5); whether the size of the batch matters
was not measured. So the unit a sweep is resumed by is the batch as it was
planned: the rows of a batch are written together when the batch ends, a
resumed sweep runs the batches that are not written, as planned, and a row
names its batch. A sweep that made its batches from whatever was left would
give rows that differ in their last digits from the uninterrupted one, and
T502's "identical" would fail for a reason that is not a defect of either.

**A row says what the run says of itself.** Beside the provenance of a frame
and the mesh's SHA-256 (Gate G2), a row has the values that were swept, the
steps it took, the limiter's count, the refusals, the last frame to which it
was sound and the ranges it was judged by: the electrons' density, their
speed over the reduced speed of light, and what Gauss's law is off by, as
`fit.json` has them for each run behind T404's fit. Milestone 4 is the
reason: the column at 160 G is not calm by 4 µs, the columns with ions of 1
and of 100 protons broke up, and every STX run stopped being sound within
microseconds. Where the model stops being sound is a part of what a sweep
finds, and a dataset that leaves those members out says something else.

**T503, the job.** Its first measurement is the one the GPU probe left it:
the core's own operator, the sweep's own member, on the card the sweep will
use. Three things are added by Milestone 4's jobs. *The time:* the two long
jobs took 3.9 and 3.8 hours where 2.6 and 3.1 had been named, and were cut
(`notes/T404.md`); a job is given one and a half times its estimate and
writes each batch's rows as the batch ends, so that a job that is cut has
lost one batch. *The way back:* what has come back whole through a rented
job's log is about 22 kB (`.claude/skills/hf-runtime/`), which is a table
of throughputs and a small dataset and no more. Where the dataset of the
showing is made and how it is kept is said to the owner before it is made;
storage on the Hub needs the owner's word. *The memory:* the record of a
whole frame, 871 MB named and 908 MB at the peak, was made before the
figure counted what is on the card beside the compiled program, and was
not made again (`gates/G4.md` §3.3); the job records named beside peak for
a whole frame of the sweep's member, forward and reverse.

### From the review at Gate G5, to close before the gate is reviewed again

`gates/G5.md` reviewed the milestone on 2026-12-31 with T503 still open and
did not pass it. T501 and T502 hold, each checked by a route the milestone
did not take. What follows is for the session that has the code, at tier 3,
each with the measurement behind it. None changes a frame that a member of a
batch computes. Only the first needs a card. The item of 2027-01-01, on a
member that has left the rule, changes no frame either: it ends a member's
frames sooner.

- **T503, as its task has it** (`gates/G5.md` §3.11, §5): every item at each
  batch size tried, the whole frame forward and in reverse with what was
  named beside the peak, the sweep's dataset whole, `notes/T503.md`,
  `gates/G5-evidence.md` from `python3 -m apollo.sweep.gate_g5`, and its
  `--check` in CI's evidence job. Three things with it:
  - `log.jsonl` comes back with the batches, and the evidence has the
    sweep's own members an hour beside the items'. The items time calm
    members; a batch with a member that is refused costs 2.6 to 8 times its
    steps (§3.5), and only the sweep's own times would show it;
  - every rate has the steps of its member beside it. An item's member is
    1,038 steps and a member of the sweep 21,777;
  - the note says what the job that was stopped after 23 minutes and the
    one that was cut at 45 had been estimated at. By the three items' own
    rates the job as scripted is about an hour and a half on a T4, and one
    and a half times that is the limit this file asks for. The job says,
    from its first items, how long each later part will take.
    *Corrected on 2027-01-01.* This item went on: "and makes first what
    cannot be estimated". The second job did, and spent its limit in one
    frame of the sweep with the parts that were sure still to come
    (`gates/G5.md` §3.15, §5). **Every part of a job has a limit of its
    own,** so that none can take another's time, and the parts that are
    sure come first;
  - *added on 2027-01-01:* what is still missing is made in one job, at the
    gate's commit, so that every rate and the sweep's dataset are of one
    commit: the items at every batch size, the two whole frames, and the
    sweep whole, since a sweep is not taken up at another commit. The first
    job's batch and items stay where they are as that job's record. That
    job comes after the item below on a member that has left the rule and
    after the sweep's second batch has run on a CPU, and the note says what
    the second job had been estimated at and what it left.
  - *added on 2027-01-02, from the review's checks at `71e80f0` and its
    rehearsal of that job's script on a CPU* (`gates/G5.md` §3.16). The
    second batch has run on a CPU and meets the acceptance of the item
    below. Before the job is started:
    - `ci.yml` asks for the 350 tests there are, and the job runs at a
      commit whose CI has passed;
    - the job sends `dataset.jsonl` with the sweep's other files. A sweep
      planned on a card is refused on a CPU, so nothing in the repository
      can make the dataset afterwards from the batches that came back;
    - `python3 -m apollo.sweep.gate_g5` has run whole, and its `--check`,
      on files that the job's script made on a CPU at a small size, with
      the sweep's own members an hour from `log.jsonl` in what it writes.
      What the evidence needs from the job is known then and not before,
      and `apollo/` at the gate's commit is what the job ran;
    - the record of the mutations (the next item; the control and the 29
      that `mutate.py` has now) is made before the job and not after it: a
      defect it finds changes the code the job would have timed. Run by the
      review at `71e80f0` it finds none, the control unseen and 29 of 29
      seen; the record itself is still to be made;
    - `forward` and `reverse` have limits that do not rest on a guess, or
      that are long enough not to matter. Nothing says what a derivative of
      the core takes on a card, and on a CPU the two took 659 s and 742 s
      against limits of 600 s;
    - what watches the job can be started again after two hours or a
      restart, finds the job by its id, and stops the machine only when the
      job has ended or its overall limit has passed.
- **The record of the mutations is made again at the gate's commit** (§3.13):
  the control and all 25, each naming its commit. The one that is there is
  of `388d0e4`, has 21 of the 26, and records one of T502's as not seen.
  `notes/T502.md` says nine more than the task's three; there are eight.
  "T501: a member that is refused is passed with the batch" and "T501: a
  start that is not admissible is run" are each seen by an assertion about
  the member, where today each is seen by `ValueError: cannot convert float
  NaN to integer`, which is `math.ceil` in the driver's planning of the next
  steps and nothing the test asks.
- **A test for each defect the review planted and no test saw** (§3.12), by
  the names they have in `gates/G5/review/planted.py`. Acceptance: that
  program, in a clean clone, reports every defect seen and its control
  unseen.
  In `apollo/sweep/dataset.py`:
  - *a member is called unsound from the last frame that breaks the rule*:
    a member that breaks the rule in two frames is unsound from the first
    of them. This is the acceptance's "says from which frame";
  - *the start is judged by the rule*: a member whose start is outside the
    rule and whose frames are inside it is sound;
  - *the refusals of a member that gave up are left out of its total* and
    *the limiter's total is the largest count of a frame*: the totals of a
    row are the sums of its lists, with the refusals of its failure;
  - *a row with other versions than the plan's is taken* and *a sweep goes
    on with another driver, precision or version*: each pinned key, set to
    a value that is complete and is not the plan's, is refused in a row and
    at a start. The test's altered versions are refused today for not being
    complete, which is another check;
  - *a plan whose batches leave a member out is taken*: refused when read;
  - *a batch's rows are written in place and not put there whole*: a write
    that stops half way leaves no batch file.

  In `apollo/sweep/column.py`: `RULE` is held, number by number, to the
  rule of `evidence/stx/RULES.md` that `notes/T502.md` says it is. In
  `apollo/sweep/sizes.py`: on a measurement in which one size differs, the
  program says so of that size and of no other, and its difference from the
  member alone is from the member alone. In `apollo/sweep/throughput.py`:
  what `show` gives for stored items is the named amount with the states
  beside the program, and the steps of one member for members run alone. In
  `apollo/sweep/batch.py`: `Frame.bound` of a member in a batch is its bound
  alone, to rounding; the message of a member that gives up is its message
  alone, whole; and a batch whose members start from different states.
- **A row is held to itself** (§3.7), when it is written and when it is
  read: its status, `sound_to`, `unsound_from` and `broke` worked out again
  from its frames and the rule it carries, its totals and its ranges from
  its lists, its lists of one length. Ten alterations of a finished row that
  leave its plan and provenance alone are all taken today. Acceptance:
  `gates/G5/review/row_itself.py` reports ten of ten refused. Mutation: the
  check taken out.
- **A number that is not finite is a row, not the end of the sweep** (§3.7).
  An observer that gives `nan` or `inf` makes its member not sound from
  that frame, and the sweep goes on; today the batch is computed, nothing
  is written, and every start after it stops the same way. And a rule is
  held to what the observer gives when the sweep is planned, or at the
  latest before a batch is computed. Each with a test.
- **The cap on the drive is worked out from the plan** (§3.8). A plan says,
  for each member, the plasma frequency times the step, that with the
  electrons' cyclotron frequency in its drive, and what the integrator
  holds; a member past it is refused when the sweep is planned.
  `column.MOST_GAUSS`, 1,000 G, is that limit for one mesh and one cfl: with
  `--h 6e-3` the limit is 512 G. `notes/T501.md` says that its member at
  700 G is past it on the test's mesh. With a test at two meshes.
- **What a refused member costs is said** where `batch.py` says what a
  batch costs, and in `notes/T501.md` (§3.5). Nothing is built for it
  before T503 has timed a sweep with such a member. *Added on 2027-01-01:*
  T503 has met one. What is built is the next item, and what a batch costs
  is said as that item leaves it.
- **A member of a sweep is advanced while it is inside the plan's rule**
  (§3.15, §5; the owner's ruling of 2027-01-01). As the code is, a member
  that stays finite is advanced to the last frame whatever the dataset will
  say of it, and a batch waits for it: of the second batch's four members
  three leave the rule in frames 2, 2 and 3, and one of those is first
  refused in frame 13 and does not end its frame 17 in 25 minutes of a CPU,
  where a calm frame takes under two. What is built:
  - a member's first frame outside the rule is its last. The frame stays in
    its row, which says from which frame it is not sound and what broke, as
    now. From then on the member has no steps, as a member that gave up has
    none, and the batch keeps its size;
  - a refusal that the rule does not allow ends the member in that frame,
    without another try, and its row says so as the row of a member that
    gave up says so now. With the rule of `evidence/stx/RULES.md` that is
    the first refusal. A rule with no bound on refusals leaves the loop's
    own allowance as it is;
  - a frame whose numbers from the observer are not finite is outside the
    rule, with the item above on such a number;
  - what stops a member and what its row says of it are one verdict, made
    once. The start is not judged, as now;
  - a member that stays inside the rule has the bits it has today, frame
    for frame, and so have the others of its batch. A batch that is given
    no rule, which is T501's and the throughput items', is as it is, and
    T501's tests are not touched;
  - `batch.py` and `notes/T501.md` say what a batch then costs: the steps
    its members plan while they are inside the rule, each frame once;
  - a row with a frame after its first frame outside the rule is refused,
    where a row is held to itself.

  Tests, each with a mutation that it sees. A batch in which one member
  leaves the rule and would then take more steps: the steps the loop runs
  after that frame are the others', counted, and the others' frames, and
  that member's as far as its last, are bit for bit those of the same batch
  given no rule. A member refused once under a rule that allows none: the
  loop is not run again for that frame. A stopped member's row is the same
  row from a batch of one. The row with a frame too many. The mutations:
  the stop taken out; the refused member tried again; the check of the row
  taken out. Tests of T502 that hold a row's frames or its totals past its
  first frame outside the rule change to what the ruling gives; each is
  named in `notes/T502.md` with the ruling as its reason, and no tolerance
  changes.

  Acceptance, on a CPU and before a card is rented: the second batch of
  T503's plan ends, by the sweep's own route, and `log.jsonl` says when.
  Member 5 is sound to frame 21 with 21,777 steps. Members 4, 6 and 7 are
  not sound from frames 2, 2 and 3, which are their last, with 2,074, 2,074
  and 3,111 steps. `gates/G5/review/results/past-the-rule-member-*.txt` has
  the four alone, frame by frame, to hold the rows against.
- **The provenance of a batch's rows is the one read when the sweep was
  started** (§3.10), which is when its code was loaded. A file written into
  the tree while a batch runs costs that batch today, after it has been
  computed. A sweep started in a tree that is not the plan's is refused, as
  now. Acceptance: `gates/G5/review/tree_changes.py`, in a clean clone:
  case 2 ends in the bytes of case 1, and cases 3 and 5 are refused as they
  are.

Before Milestone 6's report, and not before the gate:

- a temporary file left by a write that was killed does not stay for good
  and does not stop the write that follows it. This is
  `apollo/io/frames.py`, T111's, which every frame, every `.vtu` and every
  record of a run goes through: with a test, and with T111's own tests as
  they are (§3.6);
- a name that two blocks share is refused by `parameters.of` and by
  `parameters.written`, with a test (§3.9);
- `gate_g3`, `gate_g4` and `gate_g5` say that history is missing when the
  clone is too shallow to hold the commit they compare `src/` with;
- what the jobs of 2026-12-31 showed about a route to a card goes into the
  skill of that route, by the session that saw it.

## Milestone 6 — an agent study, and the showing

Exit: Gate G6. Refined at G5, when that gate is passed; what its first
review already carries is under "Carried into Milestone 6 from Gate G5".

| Task | Tier | Deliverable | Acceptance | Mutation |
| --- | --- | --- | --- | --- |
| T601 | 2 | One study, stated with its question and budget, completed by an agent through the tools of T205 alone; transcript archived | The study's conclusion is reproduced by rerunning its recorded tool calls | Give it an over-budget request: it is refused and the agent recovers unaided |
| T602 | 3 | The results report, every number generated | A script regenerates the report from committed result files | Change a result file: the report changes or refuses |
| T603 | 3 | A notebook that reproduces the headline numbers on a Colab GPU from a clean checkout | Runs top to bottom on a fresh runtime (owner-run) | — |
| T604 | 2, reviewed at 1 | A short technical paper | Every figure and number traceable to T602 | — |
| T605 | 2 | Stretch: the winding-resolution ladder of `phase3/05-winding-resolution` | The decision rule its README states in advance is applied to the result, whichever way it goes | — |

### Carried into Milestone 6 from Gate G2

T601 is a study "completed by an agent through the tools of T205 alone". With
the tools as Milestone 2 delivered them that cannot be done, for reasons the
milestone was not asked to remove (`gates/G2.md` §5). Before T601:

- **A tool that stores a configuration.** Every tool takes the path of a file
  that is already under the server's root, and a study varies something. The
  tool takes a configuration as JSON, validates it against the schema and
  writes it under the root; nothing else may write there.
- **A stop when the clock passes the budget.** The budget is held against the
  estimate only. A run is stopped at the end of the frame in which the clock
  passes it, with a refusal code that says how far it came; it can be resumed.
  Mutation: take the stop out, and a run whose step shrinks outlives its budget.
- **A budget for the study.** The server's `--limit` is for one run. The server
  adds up what a client has spent and refuses a run that would take the study
  past its budget, with what is left in the answer.
- **Configurations only, where a client can write.** Converting a `.pin` runs
  its preamble as Python, and the server's own text says to start it only for
  clients one trusts. With the first item a client can write, so a server
  started with that tool takes `.json` and refuses a deck.

T601's own mutation, an over-budget request that is refused and from which the
agent recovers unaided, stands, and now has a second case: a run that is
stopped at its budget.

### Carried into Milestone 6 from Gate G4

Three things, each from a measurement of `gates/G4.md`:

- **A fit returned through a tool comes with its residual.** A fit that goes
  downhill says "converged" at any least of its sum of squares. One of the
  review's starts for T402's vortex, two lengths to the right, ended at a
  second least: a residual 18 times the right answer's, a strength of the
  other sign, and "converged" (§3.4). If T601's study fits anything, the
  tool that returns the fit returns the rms of its residuals and the
  limiter's count at its end beside the values, and the study says how a
  second least was ruled out: by more than one start, as T402 does, or by
  the size of the residual.
- **The report says what the calibration is against.** T404 recovered the
  resistivity behind a published computation. The fit to a measurement,
  T405, was closed without a fit (§3.7, §5). T602 and T604 say so in those
  words, and give T404's value with both of its readings and with the 1.5
  to 2.5 % that is not traced to a term (§3.6).
- **Where the model stops is a result.** The column at 160 G whose electrons
  are not calm by 4 µs, and the STX start that moving deuterium breaks up
  and ions at rest do not, are in the report, each with the measurement
  that shows it (§3.6, §3.7).

*Added on 2026-12-30, from the run of "SC-005 on an A100, 2026-12-30":*

- **The report says what the speed figure is.** 12.9 minutes on an A100
  against 827 for the C++ solver on one core is the headline SC-005 names.
  T602 and T604 give it with the L4's 75.8, the T4's 291.4 and the 1,409 of
  four CPU cores beside it; say that the C++ figure is its seconds a step
  times its steps and not a run, and that on the CPU the new core is the
  slower of the two; and say how the run was held to the solver's frames,
  and for which of the six that was by sums at one remove.

### Carried into Milestone 6 from Gate G5

From the review of 2026-12-31 (`gates/G5.md`), which did not pass the gate.
Milestone 6 is not released by it; these are what it already knows.

- **A sweep and a fit are not tools yet.** FR-015 names them among the
  typed tools. The server of T205 has validate, estimate, run, resume,
  diagnose and compare; a sweep is `python3 -m apollo.sweep.column`, and a
  fit is a program. A study "through the tools of T205 alone" that sweeps
  or fits has them as tools first: plan, run and show, with the refusals
  the sweep already gives as codes a client can read, and what "Carried
  into Milestone 6 from Gate G4" asks of a fit.
- **A study does not write in the repository while a sweep runs** (§3.10).
  A file git does not know makes the tree another commit, and the batch
  that ends next is refused. This is G2's "configurations only where a
  client can write", with a cost now measured; the server's root for a
  study is outside the repository.
- **What a report quotes from a dataset.** A member's counts past
  `sound_to` are one draw: in 28 runs of seven drives the first frame that
  is not sound never moved, and the counts after it did at four of the
  seven (§3.4). A rate in members an hour has its member's steps, its mesh
  and its card beside it. And T602 and T604 say what the first card said: on
  a T4 four members together go through 256 an hour where one after
  another they go through 281 to 291 (§3.11).
- **What the study asks is the owner's to say.** The review's proposal: the
  drive at which the field gets into T404's column, as the resistivity
  changes, found by bisection through the sweep tool. It is the question
  of the report the column is held to, each member has a published answer
  to be near, and it fits a CPU or some minutes of a rented card.
  *Added on 2027-01-01* (`gates/G5.md` §3.15): on the sweep's mesh of
  2.5 mm the well ends at 120 and 140 G with a drive of 30 G and near
  300 G with 60 G and more, so that drive lies between 30 and 60 G. The
  sound range ends between 60 and 120 G at 3e-5 Ω·m and between 120 and
  160 G at 5.03e-5 Ω·m, and on the 6 mm mesh the member at 120 G and
  3e-5 Ω·m is sound too (§3.14): the study says at which mesh it was made.
- **What a sweep costs can be said before it is run,** once the ruling of
  2027-01-01 is built: a batch costs what its members plan while they are
  inside the rule, each frame once. The sweep tool's estimate says it, and
  the study's budget is held against it. A run that is wanted past the
  rule is a run of one member, through the run tool.

