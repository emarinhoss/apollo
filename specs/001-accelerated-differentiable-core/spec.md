# Specification 001 — an accelerated, differentiable, verifiable core

| | |
| --- | --- |
| **Status** | ACCEPTED by the project owner on 2026-12-23, including the calibration targets and the step they add under SC-007 |
| **Created** | 2026-12-23 |
| **Branch** | `claude/confident-ptolemy-3rpz92` |
| **First showable milestone** | within about a month: target 2027-01-23 |
| **Governed by** | `.specify/memory/constitution.md` |

This document says **what** is wanted and **why**. It does not choose a
language, a framework or a numerical scheme; `research.md` gathers the evidence
for those choices and `plan.md` makes them.

## Why

Apollo should be more flexible, faster, more accurate and easier to validate, so
that it can take on more complex physics than it does today. Every technology is
on the table — GPUs, differentiable programming, other languages — but each has
to show real value on an Apollo problem before it is adopted (Constitution,
Article I).

The measured state of the current solver is the reason for each of the four
words.

**Fast.** The largest shipped case, the RMF formation run, is a small problem:
11,989 triangles at P1 with 18 components, 647,406 unknowns. It needs about
704,000 explicit steps, and on one core it reached 1.73 of its 20 periods in
about 12 hours (known-issues §19) — roughly 140 hours for the whole run. The
only existing route to more speed is MPI ranks, and the answer changes with the
rank count (§15), so that route is not usable. A refinement ladder that would
test why the run dies has never been run because of its cost.

**Accurate.** The timestep is set by whichever equation the deck lists last
(§16). The default integrator amplifies every oscillatory mode (§20). The only
two-fluid limiter produces NaN (§2), and runs die on positivity at a plasma edge
(§22) and in a driven tenuous gap (§23).

**Flexible.** Adding physics means adding C++ classes to a tree in which 129 of
the 188 files in `src/lib` are not compiled into anything (§5). Nothing can be
differentiated, so fitting a parameter to data means a manual scan.

**Easy to validate.** Verification today is one exact-solution test for Euler
and closed-form checks of the antenna field. A wrong answer that does not crash
is found by reading output, usually late.

## What the first milestone must show

Four results, in the order they will be built. The fourth depends on the other
three, and a thin version of its tool interface is built early so that it is
exercised all month rather than left to the last week.

1. **A verified speedup on the formation run.**
2. **A parameter fitted to data through the solver's own gradient**, with the
   gradient verified and the uncertainty of the fit stated.
3. **Batched parameter sweeps** producing a dataset in which every row carries
   its provenance.
4. **An agent completing a small study** through typed solver tools alone.

They are delivered as a results report in this repository, a notebook that
reproduces the headline numbers on a Colab GPU from a clean checkout, and a
short technical paper.

## User stories

Each story can be built, tested and shown without the ones after it.

### Story 1 — a result I can trust, sooner (priority 1)

A researcher takes an existing input deck, runs it on the new core, and gets a
result that is demonstrably correct in far less time.

**Independent test.** Runs on a CPU-only machine. Compared with the frozen C++
operator, with exact solutions, and timed against the C++ solver.

**Acceptance scenarios**

1. *Given* one mesh and one state, *when* both solvers evaluate a single
   right-hand side for the discretization the C++ solver implements, *then* the
   two agree to round-off.
2. *Given* the isentropic vortex on the three shipped meshes, *when* it is run
   at each supported order, *then* the observed order of convergence is the
   design order.
3. *Given* a configuration whose equations are listed in a different order,
   *then* the timestep is unchanged (the §16 defect is not reproduced).
4. *Given* an undamped plasma oscillation, *then* the default integrator does
   not amplify it (the §20 defect is not reproduced).
5. *Given* a state that an unlimited scheme would drive to negative density or
   pressure, *then* the scheme keeps both positive, or stops with a refusal that
   says where and why. It never writes NaN frames.
6. *Given* the formation configuration, *when* it is run to 1.73 RMF periods on
   a GPU, *then* the wall-clock time, the baseline it is compared with, and its
   agreement with the C++ frames over the early, resolved part of the run are
   reported with full provenance.

### Story 2 — describe, check, cost, run, compare (priority 2)

A researcher or an agent describes a run in a typed configuration, has it
validated, learns what it will cost before spending anything, runs it, and
compares the result with another.

**Independent test.** Every shipped deck converts and validates. Each operation
works from the command line and as a typed tool.

**Acceptance scenarios**

1. *Given* a shipped `.pin` deck, *when* it is converted, *then* a validated
   configuration is produced, and serializing and re-reading it gives the same
   configuration.
2. *Given* a value written without a decimal point where a real is expected,
   *then* it is accepted as a real. *Given* an unknown or mistyped key, *then*
   the error names the key, the file and the fix.
3. *Given* a valid configuration, *when* its cost is requested, *then* the step
   count, memory and estimated wall-clock time on a named device are returned
   before anything runs, and the estimate is later scored against the actual
   run.
4. *Given* two results, *when* they are compared, *then* a structured
   per-component comparison is returned, or a refusal if the two are not
   comparable.

### Story 3 — gradients and calibration (priority 3)

A researcher differentiates an output of a run with respect to model parameters
and uses that gradient to fit the model to data.

**Independent test.** The gradient is checked against two independent
derivatives. The fitting pipeline recovers a known answer before it is pointed
at real data.

**Acceptance scenarios**

1. *Given* a scalar output and a parameter, *then* the gradient through the
   whole time loop agrees with finite differences and with a second independent
   derivative to a stated tolerance.
2. *Given* an inverse problem on Maxwell or Euler alone whose exact answer is
   known, *when* it is fitted from several starting points, *then* each recovers
   the answer to a stated tolerance.
3. *Given* synthetic measurements generated by the model itself with known
   parameters and added noise, *then* the pipeline recovers those parameters
   within its own stated uncertainty. This is a test of the pipeline, not a
   headline result.
4. *Given* a published computation of RMF penetration whose resistivity is in
   print (`research.md` §9), *when* the model is fitted to its digitized
   history, *then* the fit recovers that resistivity within its stated
   uncertainty, or names the term in which the two models differ.
5. *Given* the chosen published RMF measurements, *then* the fit reports the
   parameters with their uncertainty, the residuals, the digitization error, and
   the model limitations that could be absorbing error. *Given* data that do not
   identify a parameter, *then* the fit says so instead of returning a value.

### Story 4 — batched sweeps and a dataset (priority 4)

A researcher runs many members of a parameter scan together and gets a dataset
that can be trusted row by row.

**Independent test.** A batched member equals the same member run alone. An
interrupted sweep resumes to the same dataset.

**Acceptance scenarios**

1. *Given* a scan, *when* its members are advanced together on one device,
   *then* each member's result equals that member run alone, to a stated
   round-off bound.
2. *Given* a sweep interrupted at an arbitrary point, *when* it is resumed,
   *then* the finished dataset is identical to an uninterrupted one.
3. *Given* a result with an incomplete provenance block, *then* it is refused
   at the point of writing.
4. *Then* throughput in members per GPU-hour is measured on named hardware.

This layer may ship as a labeled prototype (Constitution, Article X).

### Story 5 — an agent runs a study (priority 5)

An agent, using only the solver's tools, plans a small study, estimates its
cost, runs it, diagnoses the outcome, compares results and writes them up.

**Independent test.** The study is completed with no access to the solver other
than through the tools, and the transcript and artifacts are archived.

**Acceptance scenarios**

1. *Given* a study question and a compute budget, *then* the agent completes the
   study within the budget through the tools alone.
2. *Given* a request that is invalid or over budget, *then* the tool refuses
   with a reason the agent can act on, and the agent recovers without help.

This layer may ship as a labeled prototype.

### Story 6 — use the speed on the open physics question (stretch)

With the new core, the winding-resolution ladder that has been waiting under
`phase3/05-winding-resolution` — four meshes at 0.29, 0.40, 0.62 and 1.06 cells
per Debye length at the winding, plus a rotated control — is run, and the
decision rule its README states in advance is applied.

The outcome is not known and the run may still die. Either result is reported.

## Requirements

**Core**

- **FR-001** The core runs in IEEE double precision on a GPU and on a CPU-only
  machine, from one source.
- **FR-002** Gradients of scalar outputs through the whole time loop are
  produced by the tool, not by hand-written adjoint code.
- **FR-003** The discretization the C++ solver implements is available as one
  selectable discretization, so that operator parity can be tested.
- **FR-004** The equation sets carried at the first milestone are advection,
  compressible Euler, perfectly hyperbolic Maxwell, and the two-fluid
  five-moment system with its Lorentz, current, charge, resistive and RMF
  antenna sources, with the boundary conditions the verification cases need.
- **FR-005** The timestep bound uses the fastest wave of the whole system.
- **FR-006** The default time integrator is stable for undamped oscillatory
  source terms at the timestep the bound allows.
- **FR-007** Density and pressure positivity is enforced by the scheme and
  demonstrated by tests.
- **FR-008** At least one order above the present second order is available,
  with its order demonstrated by a convergence study.
- **FR-009** A result does not depend on batch position, device or thread count
  beyond a stated round-off bound.
- **FR-010** Physics, discretization, time integration and compute backend are
  separate parts with written contracts.

**Description, input and output**

- **FR-011** A schema-validated configuration is the canonical description of a
  run and is embedded in every output.
- **FR-012** Every shipped `.pin` deck converts to that configuration.
- **FR-013** `.vtu` frames remain a supported output, readable by the existing
  diagnostics.
- **FR-014** Every output carries provenance: commit, configuration hash,
  hardware, precision, library versions and date.

**Tools**

- **FR-015** Validate, estimate cost, run, resume, diagnose, compare, sweep and
  fit are available as typed tools with machine-readable refusals, and from the
  command line.
- **FR-016** GPU work is packaged so that the project owner can run it on Colab
  or a Slurm cluster with one command that writes a provenance-stamped results
  file.

**The frozen oracle**

- **FR-017** Nothing under `src/` is edited. The C++ solver keeps building and
  its existing tests keep passing in CI.

## Success criteria

Two criteria had a threshold that was deliberately left open until it could be
set from a measurement. `research.md` §10 proposed one for each, with the
measurement behind it, and the owner accepted both on 2026-12-23.

A third item was added after the survey of calibration data: the step under
SC-007 that `research.md` §9 recommends. The owner accepted it, together with
the calibration targets, later the same day.

- **SC-001 Operator parity.** A single right-hand-side evaluation matches the
  frozen C++ operator on the Maxwell pulse, the Euler vortex and a two-fluid
  formation state. Threshold, accepted 2026-12-23: at most 1e-11 of the
  largest residual on random admissible states and 1e-9 on states a deck
  reaches, per component; every seeded defect must exceed 1e-6. Measured on
  the Maxwell pulse at P1: 1e-14 and 6e-13, with the smallest seeded defect at
  8e-4.
  *Amended at T107 on 2026-12-23, recorded here at Gate G1:* for the formation
  deck, on states the deck reaches, the bound is 1e-13 of the size of the terms
  that add up to each component's residual, in place of 1e-9 of the residual;
  on random states that deck is held to 1e-11 of each component's own largest
  residual, which is stricter than the criterion above.
  The owner decided this on 2026-12-23, when T107 stopped on the criterion as
  first written (`notes/T107.md`; `gates/G1.md` §4). Measured at the
  gate on the deck's own first output frame, at P1 to P3: the residual is
  2e-7 to 6e-2 of its terms, the two codes differ by up to 2.6e-9 of the
  residual and by at most 3.1e-14 of the terms, and each of ten planted
  defects stands at 4.5e-8 of the terms or more.
- **SC-002 Design order.** The vortex converges at the design order at every
  supported order, and the antenna-in-vacuum case matches its closed form.
- **SC-003 Defects not reproduced.** The reordered-equations, undamped
  oscillator and batch-independence tests pass.
- **SC-004 Robustness.** The plasma-edge case of §22 (ramp to 1e-4 of the
  column density) runs to its end time with positive density and pressure, or
  the reason it cannot is established and recorded.
- **SC-005 Speed gate.** The formation run to 1.73 periods is timed on the C++
  solver on one core, on the new core on CPU, and on the new core on a GPU, with
  the early-run agreement stated. Threshold, accepted 2026-12-23: a headline
  if the GPU run takes under 41 minutes, 20 times faster than the 13.8 hours
  measured for the C++ solver on one core; all three numbers are reported
  whatever they are.
- **SC-006 Gradient.** Gradients agree with two independent derivatives, and the
  simple inverse problem recovers its exact answer.
- **SC-007 Calibration.** One fit to published RMF measurements, with
  uncertainty, residuals, digitization error and stated model limits.
  Added step, accepted 2026-12-23: before it, the resistivity behind a
  published computation is recovered from that computation's digitized
  history.
- **SC-008 Sweeps.** Batched members equal single runs, an interrupted sweep
  resumes to the same dataset, and throughput is measured on named hardware.
- **SC-009 Agent study.** One study completed through the tools alone, with its
  transcript archived.
- **SC-010 Nothing regressed.** `git diff` under `src/` is empty and the
  existing suites are green at every gate.
- **SC-011 Reproducible showing.** The report, the notebook and the paper exist,
  and every number in them can be regenerated by a committed command.

## Scope

**In the first milestone:** the four results above, in two dimensions.

**Designed for, not built yet:** more species and chemistry (neutrals,
ionization, temperature-dependent resistivity, the collisional-radiative model);
kinetic effects (a particle or hybrid rung, or higher-moment closures).

**Not in the first milestone:** a surrogate model; cheaper physics rungs; a
multi-agent system; r-z or 3-D geometry; implicit time stepping aimed at the
real speed of light and mass ratio; thermal or structural coupling; any fix to
the C++ solver.

## Decisions recorded on 2026-12-23

These are the project owner's answers, not inferences.

| Topic | Decision |
| --- | --- |
| Goal | A more flexible, faster, more accurate framework that is easier to validate, for more complex physics later. All technologies on the table; each must show real value first. |
| First showing | Within about a month. |
| Headline results | Formation-run speedup, gradient calibration, sweep throughput, an agent-run study. |
| Existing C++ solver | Frozen as the oracle. |
| How the oracle is used | Operator parity to round-off for the C++ discretization, plus exact and manufactured solutions. No mode that reproduces C++ defects. |
| Known C++ defects | Corrected from day one. |
| Technology study | A paper study of JAX, NVIDIA Warp, Rust, and restructuring the C++ in place; only the front-runner is prototyped. |
| Hard requirements | Double precision on GPU; runs without NVIDIA hardware; automatic differentiation. A single language end to end is *not* required. |
| GPU resources | Paid Colab (L4 / A100 class) and a Slurm cluster, run by the owner from prepared scripts. |
| Discretization | Open to rethinking it if the study justifies that. |
| Meshes | Unstructured or structured: decided on evidence. |
| What "more accurate" means | Robustness (no NaN deaths), higher order, quantified error. Removing the reduced speed of light is not a priority. |
| Physics to design for | More species and chemistry; kinetic effects. r-z and 3-D, and thermal or structural coupling, are not priorities. |
| Describing a run | A typed configuration is canonical; `.pin` decks are converted; `.vtu` is still written. |
| Formation run | The gate is a verified speedup to 1.73 periods; the stretch is the refinement ladder. |
| Inverse problems | A simple case with an exact answer, then a fit to published RMF data. |
| Data for the fit | Published figures only. The dataset is recommended after a survey, open-access sources first. |
| Sweeps | Batched sweeps and a dataset. No surrogate and no cheaper physics rungs in the first month. |
| Agents | A tool server and one study, with a thin tool layer built early. |
| Rigor | Rigorous core, labeled prototypes outside it. |
| Review | The most capable reviewer checks each milestone; implementation runs a whole milestone between gates. |
| Maintainer's languages | Python and C++; Rust would be learned. Language should not limit the choice. |
| Form of the showing | A results report in the repo, a runnable Colab notebook, a short technical paper. |

### Gate G0, also 2026-12-23

The constitution, this specification, `research.md` and `plan.md` were put to
the owner, who decided:

| Topic | Decision |
| --- | --- |
| Constitution | Ratified as drafted: version 1.0.0. |
| The five assumptions below | Confirmed, all five. |
| Thresholds for SC-001 and SC-005 | Accepted as proposed in `research.md` §10. |
| Compute stack | JAX in double precision, with NumPy as a second backend for the same operator source (`research.md` §8). Its condition, the GPU measurement of §6, still stands. |
| Calibration targets (decided later the same day) | Confirmed as recommended in `research.md` §9, in its order: closed forms; the published computation of LA-8516-MS, Figs. 4–5; the flux build-up of the STX standard shot, 100–300 µs and no later; TCS as a second device if time allows. |
| The step added under SC-007 (likewise) | Accepted: the published computation's resistivity is recovered from its digitized history before the experimental fit. |

### Gate G1, 2026-12-24

Milestone 1 was reviewed and passed: `gates/G1.md`. What that changes here:

| Topic | Outcome |
| --- | --- |
| SC-001 | Met for the three systems at P1 to P3. The amendment the owner made at T107 is recorded under the criterion, with what the review measured on a developed state |
| SC-002 | Met: the design order on the vortex and on a cavity at P1 to P3 (observed 1.97 to 4.01, against P + 0.75 needed), and the shipped antenna-in-vacuum test asked of the core |
| SC-003 | The reordered-equations and undamped-oscillation tests pass, each with its mutation seen to fail. Batch independence belongs to Milestone 3 (T302) |
| SC-005 | Not judged before Milestone 3. The first timings of the real operator say that the GPU session before it has to time the formation deck through the real core as well as the probe (`gates/G1.md` §5); the notebook now does both |
| Differences from the C++ solver | Five defects of the frozen solver that the milestone found are now `docs/known-issues.md` §24 to §28 |

## Assumptions made while writing this — confirmed by the owner

All five were put to the project owner and confirmed as written on 2026-12-23.
They now carry the same weight as the decisions above.

1. **A recovery test on synthetic data is included in Story 3** although the
   twin experiment was not chosen as a demonstration. It is there as the test
   that the fitting pipeline works before real data is involved (Article II),
   not as a result to show.
2. **The C++ tree stays where it is, under `src/`.** "Frozen" is read as "not
   touched", which includes not moving it: 244 tests, CI and the documentation
   refer to those paths.
3. **The formation speed gate compares the early, resolved part of the run.**
   With the timestep rule and integrator corrected, the new core will not
   reproduce a run that ends in a grid-scale numerical instability, so "verified
   against the C++ frames" is read as agreement within discretization error
   before that instability dominates. `plan.md` says how the comparison window
   is fixed: from the C++ run alone, before the two are compared.
4. **GPU measurements are batched into a few sessions**, because each one is a
   round trip through the owner.
5. **The month is counted from 2026-12-23.**

## Open items

- The GPU measurement. The owner accepted the stack recommended in
  `research.md` §8, whose condition is a measurement on a GPU against the bar
  fixed in §6. The owner runs it; Milestone 3 does not start before it. Since
  Gate G1 the same notebook also times the formation deck through the real
  core and writes a second file (`plan.md`, Gate G0, condition 3).
- The cluster's GPU models, NVIDIA driver version, wall-clock limit, and
  whether compute nodes have internet access.
