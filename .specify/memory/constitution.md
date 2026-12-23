# Apollo Constitution

**Status: RATIFIED — version 1.0.0.** The project owner approved it on
2026-12-23 as drafted, without amendment. It binds all new work from that date.

Apollo is being redesigned to be more flexible, faster, more accurate and easier
to validate, so that it can carry more complex physics than it does today. This
document says what may not be traded away while that happens. It governs the new
work; `CLAUDE.md` remains the operating guide for the existing C++ tree.

Each article gives the rule, why this repository in particular needs it, and how
compliance is checked. The "why" lines are not decoration: every one names
something that already went wrong here.

## Core principles

### I. Value is shown before it is adopted

No language, framework, numerical scheme or architectural layer enters the core
on reputation. A candidate earns its place by a measurement on an Apollo
problem. Where a measurement is not yet possible, primary documentation quoted
in `research.md` may stand in for it, and is replaced by the measurement as soon
as one can be made. Every adoption records what it was chosen over and on which
criterion.

Three properties are hard requirements of the compute stack. A candidate that
fails one is eliminated however fast it is:

1. IEEE double precision on the GPU.
2. It runs on a machine with no NVIDIA hardware — at minimum on CPU.
3. Gradients through the whole time loop come from the tool, not from
   hand-written adjoint code.

*Why.* The README once advertised "10-60x" from OpenMP, BLAS and fast-math. It
was never measured, and the OpenMP part was negative: 1.65x slower on four
threads. Binding OpenBLAS in place of the reference CBLAS was the obvious
speedup and measured as none at all — 88 s either way (known-issues §18).

*Checked by.* `research.md` carries the evidence for every adopted component;
a milestone review rejects an adoption with no entry there.

### II. Nothing is trusted without an independent reference

Every kernel, scheme, gradient and accelerated path is merged together with the
reference it is tested against. In order of preference:

1. an exact or manufactured solution, with the expected order of convergence;
2. the frozen C++ operator — one right-hand-side evaluation on an identical
   state, agreeing to round-off, for the discretization the C++ solver
   implements;
3. a slower reference implementation of the same mathematics;
4. for a gradient: finite differences, plus a second independent derivative
   (forward mode or complex step) wherever the stack provides one.

Whole runs are judged against exact and manufactured solutions. They are
compared with C++ runs only to within discretization error, because the C++
timestep rule and default integrator are known to be wrong (§16, §20) and are
not reproduced (Article VI).

The C++ solver under `src/` is frozen: not edited, kept building and tested in
CI, and retired only by an amendment to this document.

*Why.* "A bug here usually does not crash: it produces a number that is wrong"
(`CONTRIBUTING.md`). For years a two-rank run gave a different answer from a
one-rank run and nothing compared them (§15).

*Checked by.* Each task names its reference. A change to the core with no
reference test is not mergeable. `git diff` under `src/` is empty at every gate.

### III. A test counts only after it has been seen to fail

For every acceptance test and every guard, the defect it exists to catch is
introduced once and the test is observed to fail. The mutation is recorded
beside the test. A green run must also prove that it ran: the number of tests
executed and the number skipped are asserted, never assumed.

*Why.* `current_layer_thickness` shipped an R² guard that accepted a power law
with R² = 1.00000, and no test touched it. `unittest discover` from the wrong
directory prints `Ran 0 tests` / `OK` and exits 0. The restart tests once ran
nowhere at all while CI was green.

*Checked by.* A task is not complete until its completion note names the
mutation and shows the failing output.

### IV. Refuse rather than guess, and never fail silently

A diagnostic, tool or solver path whose preconditions are not met returns a
refusal that says why: NaN with a reason for a number, a typed machine-readable
error for a tool. It never returns a plausible value. There is no silent
fallback — not to another device, precision, backend, integrator or default.
Error returns are never discarded. A clamp or floor is counted and reported,
never applied quietly.

*Why.* On PETSc 3.22 the limiter's write is refused, a traceback prints, and the
run continues unlimited (§17). A dropped integrator option produces a log
identical to a correct run (§21). A diagnostic once reported a 40 mm skin layer
in a 30 mm column.

*Checked by.* Each refusal path has a test that triggers it. A review searches
new code for ignored return values and unconditional fallbacks.

### V. Numbers are measured, attributed and reproducible, and corrections stay visible

Every number in documentation, a report or a paper comes from a committed
command and carries its provenance: commit, configuration hash, hardware,
precision, library versions and date. A performance claim also states its
baseline, the hardware on both sides, and what was verified about the fast
result, and one command regenerates it. What could not be established is stated
as not established. When a finding turns out to be wrong, the correction is
written in place together with what it replaces.

*Why.* A "2.2e6 s⁻¹ growth rate" in this repository turned out to be a fit
artefact (§19). A run's banner prints the same integrator name for every scheme
(§21), so a result could not be attributed to what produced it.

*Checked by.* Results files are refused by the reporting tools unless the
provenance block is complete. A review traces a sample of quoted numbers back to
their command.

### VI. Correct by default

The new core does the right thing from its first commit and does not reproduce
known defects of the old one. The timestep bound comes from the fastest wave of
the whole system. A default integrator is stable for the class of problem it is
the default for. A result does not depend on partitioning, batch position,
device or thread count beyond a stated round-off bound. Where the new core and
the C++ solver disagree, the difference is attributed either to a named defect
(a known-issues section) or to discretization error shown to converge away.

*Why.* The C++ timestep is set by whichever equation the deck lists last (§16).
Its default integrator amplifies every oscillatory mode (§20). Its answer
changes with the rank count (§15).

*Checked by.* A test per defect class: a deck with its equations reordered gives
the same timestep; an undamped oscillator does not grow under the default
integrator; batched, partitioned and single runs agree to the stated bound.

### VII. Robustness, order and error bars are part of accuracy

A run that ends in NaN is a wrong answer, not an unlucky one. Positivity of
density and pressure is a property the scheme enforces and a test demonstrates,
not a floor applied afterwards. A claimed order of accuracy is demonstrated by a
convergence study. A physical result is reported with an error estimate — from
refinement, a manufactured solution, or sensitivity to a numerical parameter —
or is labeled as not yet quantified.

*Why.* The only two-fluid limiter produces NaN (§2). Runs die on positivity at a
plasma edge (§22) and at a driven tenuous gap (§23). Two refinement studies
could not detect an improvement because every arm stayed under-resolved (§19).

*Checked by.* Positivity and convergence tests are part of the core's suite. The
reporting tools refuse a physical result that has neither an error estimate nor
the "not yet quantified" label.

### VIII. One typed description of a simulation

A schema-validated configuration is the single source of truth for what a run
is, for people, sweeps and agents alike. `.pin` decks are converted into it and
`.vtu` frames remain a supported output, so existing decks, diagnostics and
comparisons keep working. Anything that changes a result is in the
configuration; nothing that changes a result is read from the environment or
from a default the output does not record. A validation error names the key, the
file and the fix.

*Why.* A deck value written without a decimal point aborts with
`std::bad_cast`, naming neither key nor file (§12). An integrator chosen through
an environment variable leaves no trace in the log (§21). A Python upgrade
silently stopped deck preprocessing.

*Checked by.* Round-trip tests: every shipped deck converts, validates and
re-serializes to the same configuration. A run's output embeds the exact
configuration that produced it.

### IX. Composed from replaceable parts

Physics (equations, sources, boundary conditions), discretization, time
integration and compute backend are separate parts with written contracts. A new
species, reaction set or kinetic model is added by composing parts, not by
editing the core loop. The discretization the C++ solver implements is one such
part and is kept, because operator parity (Article II) depends on it. Generality
is designed for the physics the project is aiming at — more species and
chemistry, kinetic effects — and built only when a milestone needs it.

*Why.* 129 of the 188 files in `src/lib` are not compiled into anything (§5):
generality written ahead of need became a maintenance cost nobody could read
through.

*Checked by.* Each part has a contract test that a second implementation must
also pass. A review rejects an abstraction that has only a hypothetical user.

### X. Rigor where it carries weight; prototypes are labeled

The solver core, its gradients and every performance number meet Articles II to
VII without exception. The sweep, dataset and agent layers may ship as
prototypes, provided each is labeled as a prototype where its user will see it
and nothing in the core depends on it. A prototype is promoted by meeting the
core's standard, not by age.

*Checked by.* A dependency check in CI: no import from the core into a module
marked prototype.

### XI. Written to be used and extended by agents

Tools expose typed inputs and outputs, estimate the cost of a run before
spending it, and refuse (Article IV) in terms an agent can act on. Work is
specified so that it can be done from the files alone: each task states its
inputs, its acceptance test, the mutation that proves the test, its stop
conditions, and the capability tier it is assigned to.

Whoever implements a task, person or model, never weakens a test, a tolerance, a
reference value or a baseline to make it pass, and never skips or disables a
test to get a green run. If an acceptance test cannot be met as written, the
work stops and the reason is reported.

*Checked by.* A milestone review diffs every test, tolerance and reference file
changed since the previous gate and requires a stated reason for each.

## Constraints

- **Public repository, MIT licence.** Only technical content is committed.
  Third-party data is cited with its source and its digitization error, and
  open-access sources are preferred.
- **Double precision is the default and the verification precision.** A reduced
  or mixed precision path is an accelerated path under Article II, with the
  double-precision result as its reference, and is opt-in.
- **CPU-only Linux is always a supported target**, because development and CI
  run there. GPU results come from jobs the project owner runs on Colab or a
  cluster, each packaged as one command that writes a provenance-stamped
  results file.
- **New runtime dependencies of the core** are recorded in `research.md` with
  their licence and what they were chosen over.
- **The existing suites stay green**: 244 Python tests and 86 C++ checks at the
  time of writing.

## Workflow and gates

- The flow is constitution, specification, research, plan, tasks,
  implementation. The files live under `.specify/` and `specs/NNN-name/`.
- Work proceeds one milestone at a time. Each task is committed and pushed when
  its acceptance test passes. Implementation stops at the milestone gate, or
  earlier if an acceptance test cannot be met as written.
- Every gate is an independent review and verification run, by the most capable
  reviewer available, before the next milestone starts. The review checks
  compliance article by article and records the result.
- Each task is assigned the least expensive capability tier likely to finish it
  correctly. A task that fails its acceptance test twice is escalated, not tried
  a third time at the same tier.
- Commit messages say what changed and why. For a numerical change they say what
  the new answer was compared against.

## Governance

This constitution overrides the plan, the task list and habit. A conflict is
resolved by amending this document, never by an exception.

An amendment is proposed in writing with its reason, approved by the project
owner, and recorded with a new version and date. A removed or redefined
principle is a major version; an added or materially expanded one is a minor
version; a clarification is a patch.

**Version**: 1.0.0 | **Ratified**: 2026-12-23 | **Last amended**: never
