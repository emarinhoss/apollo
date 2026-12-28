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

## Milestone 5 — sweeps and a dataset (prototype)

Runs at tier 3. Exit: Gate G5. Refined at G4.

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

## Milestone 6 — an agent study, and the showing

Exit: Gate G6. Refined at G5.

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
