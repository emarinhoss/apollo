# Implementation plan — specification 001

| | |
| --- | --- |
| **Status** | IN FORCE for Milestones 1 and 2 since 2026-12-23, when conditions 1 and 2 of "Gate G0" were met. Both have passed their gates (`gates/G1.md`, `gates/G2.md`, 2026-12-24). Condition 3 of "Gate G0" was met on 2026-12-24: go, on a T4 and, later that day, on an L4 (`research.md` §6). Gate G2 was accepted by the project owner on 2026-12-25 as reviewed in `gates/G2.md`, with its actions, and Milestone 3 is released: those actions first, then T301 to T306, stopping at Gate G3. Milestone 3 stopped there on 2026-12-26 and was reviewed that day (`gates/G3.md`): passed, with the speed SC-005 calls a headline not reached, 75.8 minutes on an L4 against 41. Gate G3 was accepted by the project owner on 2026-12-26 as reviewed in `gates/G3.md`, with its actions, and Milestone 4 is released: what `tasks.md` lists under "From the review at Gate G3" first, then T401 to T405 as refined there, stopping at Gate G4. Milestone 4 stopped there on 2026-12-30 and was reviewed that day (`gates/G4.md`): passed, with the fit to published measurements not made. T405 was closed without a fit on the owner's word of 2026-12-30, so SC-007 is met in its added step and not in its first sentence. Gate G4 was accepted by the project owner on 2026-12-30 as reviewed in `gates/G4.md`, with its actions. The session that ran Milestone 4 closes what `tasks.md` lists under "From the review at Gate G4", and Milestone 5 is then released at tier 3: T501 to T503 as refined there, stopping at Gate G5. Those were closed on 2026-12-30 and checked by the review (`gates/G4.md` §6): Milestone 5 is released. The owner's decisions of that day on what the review left open: T405 stays closed; specification 002 runs beside Milestone 5 on its own branch; SC-005 is tried once more as the core stands, on a rented A100 (`gates/G3.md` §5). That run was made the same day: 12.9 minutes to 1.73 periods, under the 41 of the threshold (`research.md` §6, "An A100"; `tasks.md`, "SC-005 on an A100, 2026-12-30"). Milestone 5 was reviewed on 2026-12-31 with its last task still open, on the owner's request (`gates/G5.md`): not passed. T501 and T502 are delivered and hold; T503 is a third done, its job on a T4 cut at its limit. The gate is reviewed again when T503 is in, and Milestone 6 is not released. A second job on the T4 left nothing: a batch waits for a member that has left the sweep's rule and broken up. The owner ruled on 2027-01-01 that a member of a sweep is advanced while it is inside the plan's rule (`gates/G5.md` §3.15, §5, action 14) |
| **Created** | 2026-12-23 |
| **Inputs** | `spec.md` (what and why), `research.md` (the evidence), `.specify/memory/constitution.md` |
| **Output of this document** | how it will be built, in what order, and what each gate checks. `tasks.md` holds the tasks |

## Summary

Build a new solver core as a Python package, written against NumPy-style array
operations and executed by JAX in double precision, verified against the frozen
C++ solver one right-hand side at a time and against exact solutions, then put
it on a GPU, differentiate it, batch it, and expose it as typed tools.

`research.md` is the reason for every choice below. In one line each:

- **JAX** is the only one of the four candidates in which gradients through the
  time loop come from the tool with nothing hand-written, and a prototype of it
  matched the C++ operator to 1e-14.
- **Nodal DG on triangles stays**, because operator parity, 50 decks and 74
  meshes depend on it and the gather-based operator was not the bottleneck.
- **The time integrator changes** to SSPRK(10,4): the C++ default amplifies
  every oscillation, this one is stable to ω·dt = 4.92 and costs the same per
  unit of simulated time.
- **One decision is still open**: how fast the JAX operator is on a GPU. Nothing
  in this container can measure it. The plan is ordered so that the first
  milestone does not depend on the answer.

## Gate G0 — before any implementation

1. The owner ratifies the constitution, with any amendments.
   **Met 2026-12-23**: ratified as drafted, version 1.0.0.
2. The owner confirms or strikes the five assumptions at the end of `spec.md`
   and accepts, or changes, the stack recommendation in `research.md` §8.
   **Met 2026-12-23**: all five confirmed, the recommendation accepted, and
   with them the two thresholds of `research.md` §10.
3. The GPU probe (`evidence/probe/gpu_probe.ipynb`, 5–15 minutes on Colab) has
   been run and its result file committed. Its bar is written down in advance
   in `research.md` §6. **Met 2026-12-24**, on a Colab T4: (a) and (b) pass and
   (c) fails, which the rule of `research.md` §6 reads as go, with batched
   throughput (T503) a measured-optimisation task. The run was made without a
   browser by `evidence/probe/colab_probe.py`, and `evidence/probe/judge.py`
   reads the bars off the file. Later that day Colab granted an L4, and the
   same command there gave the same verdict; both of its files are committed.
   Colab granted no A100. The same command on one adds a file; it is still
   wanted, for (c), and it does not reopen this condition.
   *Added at Gate G1, 2026-12-24:* the notebook's last cell also runs
   `python3 -m apollo estimate` on the formation deck and on the pulse deck and
   writes a second file, `gpu-<GPU-name>-core-estimate.json`: the seconds per
   step of the real core on that GPU, inside the compiled loop a run uses. Both
   files are committed. The bar is not changed and this number has none; it is
   the one the 41 minutes of SC-005 turn on (0.036 s per step at the step the
   core takes, 0.073 s at twice it: `gates/G1.md` §5), and the probe does not
   measure it.

Milestone 1 may start, since 1 and 2 are done: it runs entirely on CPU and is
the same work whichever way 3 comes out. Milestone 3 may not start before 3.
*3 was met on 2026-12-24.*

One decision could have waited until Gate G3: the calibration targets
recommended in `research.md` §9, and the step they add under SC-007. The owner
confirmed both on 2026-12-23. Nothing before Milestone 4 depends on them.

## Technical context

| | |
| --- | --- |
| Language | Python ≥ 3.12 (JAX 0.12 does not support 3.11) |
| Compute | `jax` 0.12.x in float64 (`jax_enable_x64`), pinned to a minor version; NumPy ≥ 2 for everything done once at set-up |
| Reference backend | the same operator source run on NumPy — the "slower reference implementation of the same mathematics" of Article II |
| Configuration | `pydantic` v2 models; canonical JSON; SHA-256 of the canonical form is the configuration hash |
| Fitting | `scipy.optimize.least_squares` as the outer loop, with residuals and Jacobian from the core |
| Tool server | the MCP Python SDK, in the prototype layer only |
| Testing | stdlib `unittest`, as the rest of the repository; no new test runner |
| Platforms | CPU-only Linux for development and CI; NVIDIA GPUs on Colab and Slurm, run by the owner |
| Frozen oracle | `src/`, reached through `evidence/oracle/` (an `LD_PRELOAD` hook; nothing under `src/` changes) |
| Licences | jax Apache-2.0; numpy, scipy BSD-3-Clause; pydantic, MCP SDK MIT |

New runtime dependencies go into a new `requirements-core.txt`, not into
`requirements.txt`: the existing tooling and its CI job keep working with numpy
alone on Python 3.11.

## Constitution check

| Article | How this plan complies |
| --- | --- |
| I. Value shown first | Stack chosen on a measured prototype; the unmeasured part (GPU) is a gate with a bar fixed beforehand. |
| II. Independent reference | Every operator task ends in a parity test against the frozen C++ operator; every integrator and whole-run task in an exact solution. The NumPy backend is kept as a second reference for the JAX one. |
| III. Seen to fail | Every task in `tasks.md` names its mutation. The parity harness already carries four. |
| IV. Refuse, never silently | Typed refusals in the tool layer; limiter activations counted and reported; no device or precision fallback — a missing GPU or a float32 array is an error. |
| V. Measured and attributed | One provenance block (commit, configuration hash, device, driver, precision, versions, date) written by one function and required by every writer. |
| VI. Correct by default | dt from the fastest wave of the whole system; SSPRK(10,4) default; batch/device independence tested. |
| VII. Robustness and order | Positivity limiter with tests; convergence studies at each order; error estimates in reports. |
| VIII. One typed description | pydantic configuration; all 50 decks convert; output embeds it. |
| IX. Replaceable parts | Five contracts, below. Each has a contract test a second implementation must pass. |
| X. Labeled prototypes | `apollo/sweep`, `apollo/tools` and the agent study are marked prototype; a CI check forbids the core importing them. |
| XI. For agents | Typed tools with cost estimates and refusals; tasks written to be done from the files alone. |

No article needs an exception.

## Architecture

### Layout

```
apollo/                 the new package. Nothing in it imports scripts/ or test/
  core/
    mesh.py             Gmsh reader -> flat arrays: connectivity, geometric factors, boundary tags
    element.py          reference triangle P1-P3: nodes, cubature, edge Gauss points, the matrices
    physics/            advection, euler, phmaxwell, twofluid; sources; boundary conditions
    dg.py               the DG right-hand side assembled from mesh + element + physics
    integrate.py        ssprk104 (default), ssprk33, rks2 (kept for whole-run parity)
    timestep.py         the dt bound from the fastest wave of the whole system
    limiter.py          positivity (Zhang-Shu scaling), with activation counts
    driver.py           chunked time loop: one compiled scan per output frame
    grad.py             forward-mode Jacobians; checkpointed reverse mode
  config/               the typed run description; .pin/.inp converter
  io/                   .vtu writer, native frames, restart, provenance
  verify/               oracle hook, exact solutions, parity and convergence harnesses
  fit/                  least-squares calibration and its uncertainty
  sweep/                PROTOTYPE - batched runs and the dataset
  tools/                PROTOTYPE - command line and MCP server
  tests/                unittest suite for all of the above
specs/001-.../evidence/ the investigation; not imported by the package
```

`evidence/probe/` is not grown into the product. It is the reference the first
tasks are checked against and is then left as it is.

### Data flow

```
.pin deck --(existing preprocessor)--> .inp --(converter)--> Configuration (typed, hashed)
Configuration + mesh file --(set-up, NumPy, once)--> Problem
        Problem = arrays (connectivity, geometry, element matrices)
                + pure functions (flux, sources, boundary states)
Problem --> rhs(u, t, params) --> integrator step --> chunk (one output frame)
        --> frames + restart + provenance
```

Everything after set-up is a pure function of arrays, which is what makes it
compilable, differentiable and batchable by the same three transforms
(`jit`, `grad`/`jvp`, `vmap`) without a second code path.

### State layout

`u[K, Np, Neq]`: element, node, component. This is the frozen solver's own
ordering (measured, `research.md` §3), so a parity comparison needs a
permutation of elements and nodes and nothing else. A batch adds a leading axis.

### The five contracts (Article IX)

| Part | Contract | First implementations |
| --- | --- | --- |
| Equation set | `flux(q) -> (F, G)`; `max_speed(q)`; component names. Pure, over `[..., Neq]` | advection, Euler, perfectly-hyperbolic Maxwell |
| Source | `source(q, x, y, t, params) -> dq/dt` at points | Lorentz force, currents, charges, constant resistivity, RMF antenna |
| Boundary condition | `ghost(q, nx, ny, x, y, t, params) -> q_outside` | conducting wall (Maxwell, two-fluid), Euler wall, exact-solution Dirichlet |
| Discretization | `rhs(u, t, params) -> du/dt` | `cubature`: the frozen solver's scheme, quadrature for quadrature |
| Integrator | `step(f, u, t, dt) -> u` | `ssprk104`, `ssprk33`, `rks2` |

The compute backend is the array namespace handed to these functions: `numpy`
or `jax.numpy`. A two-fluid system is a composition — two Euler sets, one
Maxwell set, a list of sources — not a class of its own; a third species is a
longer list.

### The time loop

- **One compiled `lax.scan` per output frame**, with a fixed step count and a
  fixed dt inside it. Output, restart files and limiter counts are handled
  between scans, in Python. This is also the unit of checkpointing for reverse
  mode and the unit of resumption.
- **dt** is chosen at the start of each frame from the maximum wave speed over
  every equation and every element, times a safety factor recorded in the
  configuration. At the end of the frame the bound is evaluated again; if the
  state outran it, the frame is refused and redone with a smaller step, and the
  event is counted in the output. Nothing is clamped quietly.
- **The gradient is that of the discrete scheme with its step sequence held
  fixed.** dt selection is not differentiated through.

### Gradients

- **Few parameters (up to about ten): forward mode.** Measured at 1.7× a forward
  run per parameter with no extra memory, and it returns the full Jacobian of
  the residuals, which is what least squares and the uncertainty estimate need.
- **Many parameters or fields: reverse mode**, with `jax.checkpoint` at three
  levels — frame, step, stage — because the un-checkpointed tape measured 44.7
  MB per step for a 0.83 MB state.
- Both exist from the start and are tested against each other and against
  central differences; that is the "two independent derivatives" of SC-006.

### What is deliberately not built yet

Implicit or locally-implicit sources; a second flux (HLL, Roe); quadrilateral or
structured elements; adaptive meshes; mixed precision; multi-GPU. Each is a new
implementation of an existing contract, and `research.md` §7 says what evidence
would justify it.

## Milestones and gates

The windows are targets. Each ends in a gate: an independent review and a
verification run by the most capable reviewer, recorded in
`specs/001-.../gates/G<n>.md`.

| | Milestone | Shows | Stories / criteria | Window |
| --- | --- | --- | --- | --- |
| M1 | **A verified core, on CPU** | The new operator equals the C++ one to round-off for Maxwell, Euler and the two-fluid system; design order on the vortex; the timestep and integrator defects are not reproduced | Story 1 scenarios 1–4; SC-001, 002, 003 | 26 Dec – 4 Jan |
| M2 | **Describe, check, cost, run, compare** | Every deck converts; a run is validated, priced, executed, resumed and compared from the command line and as typed tools | Story 2; FR-011–015 | 5 – 9 Jan |
| M3 | **Fast and robust** | The formation run on a GPU with its three-way timing; positivity enforced | Story 1 scenarios 5–6; SC-004, 005 | 9 – 13 Jan |
| M4 | **Differentiable** | Verified gradients; an inverse problem with an exact answer and one with a published answer recovered; one fit to published RMF measurements with uncertainty | Story 3; SC-006, 007 | 13 – 17 Jan |
| M5 | **Sweeps and a dataset** | Batched members equal single runs; resumable; throughput on named hardware | Story 4; SC-008 | 17 – 20 Jan |
| M6 | **An agent study, and the showing** | A study through the tools alone; the report, the notebook, the paper | Story 5; SC-009, 011 | 20 – 23 Jan |
| — | Stretch | The winding-resolution ladder | Story 6 | after M6 |

**Owner-run GPU sessions**, each one command that writes a provenance-stamped
file: the probe (before M3), the formation gate (M3), sweep throughput (M5), and
the notebook check (M6). Four round trips in all.

**The comparison window of the speed gate** (spec assumption 3) is fixed from
the C++ run alone, before the new core's frames are looked at. Task T305 reads
the C++ frames with `scripts/run_growth.py` and `scripts/where_peak.py`,
together with the account in known-issues §19 and §20 of where and when that
run departs, commits the window and the reason for it, and only then compares.
The gate checks the order of those two commits.

*Added at Gate G1:* the window also ends before the first frame at which the
C++ solver's own state is below one of the deck's density or pressure floors.
The solver applies those without saying so and the new core has none
(known-issues §26), so from that frame on the two solve different equations.
At each frame inside the window one right-hand side is compared as well as the
state, over the size of its terms, as `gates/G1/developed.py` does at the first.

### What each gate checks

Every gate: the existing suites are green and their counts are what they were
(244 Python tests, 86 C++ checks); `git diff --stat <base> -- src` is empty;
every test, tolerance and reference file changed since the last gate has a
stated reason; each task's mutation was seen to fail; a sample of quoted numbers
is traced back to its command.

In addition:

- **G1**: parity tables for the three systems at every order the C++ solver
  supports; the vortex convergence table; the reordered-equations and
  undamped-oscillator tests with their mutations.
- **G2**: 50 of 50 decks convert and round-trip; a mistyped key produces an
  error naming key, file and fix; the cost estimate is scored against a real run.
- **G3**: the formation timing on three configurations with baselines and
  hardware named; device and thread independence within the stated bound; the
  §22 edge case result, whichever way it comes out.
- **G4**: reverse against forward against finite differences; the exact-answer
  inverse problem from several starts; the published-answer one, with its
  prediction of the second case; the fit's uncertainty and its stated model
  limits. *Added at Gate G3:* every derivative names the steps it held and
  the number of steps over which it was checked against differences; the
  edge-driven boundary passes its own checks before anything is fitted
  through it; and each fitted number comes with the limiter's count of the
  runs behind it (`gates/G3.md` §3.10, §5).
- **G5**: batched against single; interrupted against uninterrupted; refusal of
  an incomplete provenance block. *Added at Gate G2:* the block includes the
  hash of the mesh, which a frame does not carry today (`gates/G2.md` §5).
  *Added at Gate G4:* in a batch, a member's step, its count of the limiter
  and its refusals are its own; a member that is refused or is not sound is a
  row that says so, not a missing row; every stored mutation of the
  milestones applies to the tree at the gate's commit; and the earlier gates'
  evidence is reproduced there (`gates/G4.md` §3.8, §5). *Added on the
  owner's ruling of 2027-01-01:* a member of a sweep is advanced while it is
  inside the plan's rule, its first frame outside the rule is its last, and
  a batch costs what its members plan while they are sound
  (`gates/G5.md` §3.15, §5).
- **G6**: the archived transcript; every number in the report regenerated by a
  committed command. *Added at Gate G2:* the study's budget is one figure for
  the whole study and is held against the clock, and the transcript shows no
  file reaching the server's folder except through its tools. *Added at Gate
  G5, at its first review:* a sweep or a fit of the study is made through a
  tool; nothing is written into the repository while a sweep runs; and a
  rate that is quoted has the steps of its member beside it (`gates/G5.md`
  §3.10, §3.11, §5).

## Capability tiers

Tasks are assigned the least expensive tier likely to finish them correctly
(Constitution, "Workflow and gates"). A task that fails its acceptance test
twice is escalated one tier, not tried a third time.

| Tier | For | Typical tasks |
| --- | --- | --- |
| 1 | Review and design | Gates; any change to a contract, a tolerance or this plan; anything escalated twice |
| 2 | Numerics and differentiation — work where a wrong answer does not crash | Operators ported to round-off parity; integrators; the limiter; checkpointed gradients; the fit |
| 3 | Structured engineering against a written contract | Configuration and converter; I/O; command line and tool server; harnesses; packaging |
| 4 | Mechanical application of an established pattern | Converting the remaining decks; regenerating documented results; tables |

A milestone is run by a session at the highest tier its tasks need, which hands
lower-tier tasks to lower-tier workers. M1, M3 and M4 need tier 2; M2 and M5
need tier 3; M6 needs tier 2 for the study and tier 3 for the write-up.

## If the GPU bar is missed

The bar is in `research.md` §6. If the JAX operator on a GPU does not clear it:

1. **M1 and M2 are unaffected** — they are CPU work, and the parity harness,
   the configuration and the tools do not depend on what executes the operator.
2. One day is spent on the known causes (kernel fragmentation inside the
   compiled loop, scatter in the reverse pass), measured with the same script.
3. If that fails, the right-hand side is prototyped as a single NVIDIA Warp
   kernel called from JAX, which keeps JAX's loop, checkpointing and batching
   (`research.md` §5 records that this combination returned a correct gradient).
   That costs forward mode through the kernel and non-NVIDIA GPUs, so it would
   be a constitutional question for the owner, not an implementation detail.

## Risks

| Risk | Sign | Response |
| --- | --- | --- |
| Operator parity for the two-fluid system takes longer than Maxwell did | T107 not closed in two days | It is isolated per source term through the hook: each source is compared on its own, so the search is linear, not combinatorial |
| The GPU clears the probe's bar and the formation run still misses 41 minutes | the formation right-hand side on the GPU takes more than 3.6 ms (`gates/G1.md` §5) | Found at Gate G1: on one CPU core the real two-fluid operator costs 2.5 to 2.9 times the probe's per unknown and 3.9 to 4.6 times per right-hand side, and the core takes 2.2 times the right-hand sides the C++ does. Measured in the same GPU session as the probe (Gate G0, condition 3), by the notebook's last cell. If it misses: T306, one measured change at a time, first the step `ssprk104` can take on this system, then the operator; the three numbers of SC-005 are reported whatever they are. *Seen on 2026-12-24:* 14.7 ms on a T4 and 4.58 ms on an L4. Where the time goes was measured the same day on both, and one form of the operator, giving the same numbers to round-off, brings the L4's measured step to 0.0292 s where 0.036 is needed (`research.md` §6). The core does not have that form; T306 starts from it. *Seen since:* 75.8 minutes on an L4 at Gate G3, and on 2026-12-30, with the loop compiled once, 12.9 minutes on a rented A100 (`research.md` §6, "An A100") |
| The formation run is unstable in the new core as well | NaN or refusal before 1.73 periods | Expected to be possible: §19 attributes the C++ failure to resolution at the winding, not to the integrator. Reported as measured; the speed gate compares the early, resolved part (spec assumption 3) |
| GPU round trips stall the schedule | a session waits on a result | Four sessions only, each prepared in advance; CPU work is ordered ahead of each |
| Gradients over ~10⁵ steps are ill-conditioned whatever the tool | reverse and forward agree with each other but the fit does not converge | Fit over short windows first; state the horizon in the report. `research.md` §7 |
| The edge-driven column of the published-answer fit cannot be run stably | T404 not closed in two days | The C++ boundary for it is defective (known-issues §13), so the boundary is new work. If it does not close, drive the same column with the antenna and say what that changes. If neither reproduces the published histories, the experimental fit is reported as not validated on RMF physics, and that statement leads the result (Article IV) |
| The experimental fit costs more than the month has | the cost estimate that opens T405 | It is the least certain item (`research.md` §9): 70 RMF periods in a column 0.2 m in radius. Shorten the window to the first penetration, coarsen with the resolution stated, or report the fit as not done and why. T404 does not depend on it |
| An agent cannot carry a study through the tools as they are | T601's question needs a configuration that is not already in the server's folder; or a run outlives its budget | Found at Gate G2 (`gates/G2.md` §5): no tool makes or changes a configuration, the budget is held against the estimate and not against the clock, and the limit is for one run. Four additions are in `tasks.md` under Milestone 6, to be made before T601. If they are not made, the study is laid out beforehand by a person and the report says that the agent ran it and did not plan it |
| JAX API churn (0.x, monthly) | a new release breaks the pin | Pin the minor version; one task per upgrade, with the whole suite as its acceptance test |
| The cluster's NVIDIA driver is older than JAX's wheels need | install fails on the cluster | Ask for the driver version now; fall back to the last release that supports it |
| The month is too short for six milestones | M3 gate later than 14 Jan | The order is the priority. M5 and M6 are prototypes by constitution; they shrink first, and the report says what was not done |

## What the investigation already established, so that nobody pays for it twice

About the frozen solver:

- Its solution vector is ordered `[cell][node][component]`. Gmsh boundary
  **line** elements are cells too, placed after the triangles, with zero
  right-hand side: the pulse mesh has 4304 triangles and 160 of these.
- It takes five right-hand sides per step (PETSc `TSSSP`, `rks2`), resets dt at
  every output frame, and shortens the last step of a frame to land on the
  frame time.
- **Run it with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.** The "one-rank"
  binary links a threaded BLAS whose idle workers spin: an unpinned run used
  422 CPU-seconds in 146 wall-seconds. Its own "Advance completed in N seconds"
  is CPU time summed over threads, not wall time.
- A preloaded shim must reference only PETSc *functions*. A data symbol such as
  `PETSC_COMM_WORLD` breaks Open MPI's helper process, which inherits
  `LD_PRELOAD` and does not link PETSc.
- valgrind cannot run the optimized binary on an AVX-512 machine; profile by
  sampling (`evidence/baseline/sample_stacks.py`).
- Of the 74 shipped meshes, 7 carry Gmsh point elements, 3 carry no boundary
  lines and one (`advection/periodic.msh`) has no triangles at all.
- `test/test_vortex_accuracy.py` counts boundary line elements as cells. Counted
  by triangles, the C++ solver's observed P1 order on the shipped vortex meshes
  is 1.59 and then 2.10, not the 1.68 and 2.16 the test prints. It passes its
  1.5 bar either way.

About JAX:

- `jax_enable_x64` must be set before any array is made; without it float64 is
  truncated to float32 with only a warning. Every entry point asserts the dtype.
- Out-of-range indices never raise: a gather returns a value and a scatter is
  dropped. Connectivity is validated in NumPy at set-up, where it does raise.
- `where(x > 0, sqrt(x), 0)` has a NaN gradient at 0. Guard the argument as
  well as the result (the "double where").
- `while_loop` cannot be reverse-differentiated; `scan` can.
- Under `vmap` a `cond` runs both branches, and a batched loop runs until its
  slowest member finishes.
- On a GPU, scatter-add — which is what the reverse pass turns a gather into —
  is not bit-reproducible from run to run. Forward runs here are gather-only.
- The CPU backend is memory-bound on meshes above about 10⁴ triangles
  (`research.md` §4): do not optimise for it.

About the RMF problem (`research.md` §9):

- The penetration condition is (ν_ei/ω_ce)(R/δ) < 1, with ω_ce in the
  *rotating* field. The shipped formation deck is at 0.38. A published
  computation at the deck's own density and frequency has 0.3 penetrating
  completely in about 1.5 µs and 1.7 penetrating partially;
  `evidence/calibration/penetration_parameter.py` is the arithmetic.
- The long-cylinder experiments are open access: the STX thesis (University of
  Washington, 2001) and the TCS conference paper (IAEA, 2002). The thesis is a
  184-page scan with no text layer. `tesseract` reads it (`apt-get install
  tesseract-ocr`, then `pdftoppm -r 200 -gray` and `--psm 6`, a page at a
  time); check any number against the page image.
- The thesis gives the answer its own data should be fitted to — 130 µΩ·m
  (upper bound) and 112 µΩ·m in a two-dimensional simulation, during the flux
  build-up — and says that a two-dimensional model fails after it.
