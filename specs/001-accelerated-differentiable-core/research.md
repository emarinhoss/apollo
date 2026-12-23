# Research — specification 001

| | |
| --- | --- |
| **Status** | Investigation complete except for one measurement that needs a GPU (§6) and one choice that needs sources this environment could not open (§9) |
| **Date** | 2026-12-23 |
| **Machine** | 4-core Intel Xeon @ 2.10 GHz container, no GPU, PETSc 3.19.6, Python 3.13, JAX 0.12.2 |
| **Reproduce** | `evidence/README.md`; every measured number below names its result file |

Three kinds of statement appear here and are kept apart:

- **Measured** — produced by a script under `evidence/`, result file committed.
- **Documented** — read in a primary source during the paper study and quoted;
  not run here. Sources are in §12. A dagger (†) marks one that rests on a
  search summary because the page could not be opened.
- **Estimated** — arithmetic on the two above, always labelled.

## 1. The short answer

1. **The C++ solver spends most of its time on overhead, not physics.** One
   right-hand side of the 4304-triangle Maxwell pulse costs 28.6 ms on one
   core; 59 % of that is calls to a reference BLAS on matrices of a few rows.
   The formation run costs 162 ms per right-hand side and needs about 3.5
   million of them: 159 hours on this core (§2).
2. **The frozen solver can be matched to round-off without touching it.** A
   preloaded hook returns one right-hand side from the production binary for
   any state. An operator of about 50 lines, written from the equations,
   agrees with it to 1e-14, and four seeded defects each show up at 8e-4 or
   more (§3).
3. **That same operator, run by JAX on this CPU, is 6–7 times faster than the
   C++ on one core and 11–13 times on four**, and a plain NumPy version is
   about 3.5 times faster. This is restructuring, not hardware — and a
   rewritten C++ kernel would be faster still on a CPU (§4).
4. **Gradients through the time loop work and agree three ways**: reverse mode
   with checkpointing, forward mode, and central differences, to 4e-15 and
   7e-11. Without checkpointing the reverse pass would need 17.9 GB for 400
   steps of a 0.8 MB state (§4).
5. **Of the four candidate stacks, only JAX meets all three hard requirements
   as written.** The others need the reversal of the time loop, or the
   checkpointing, or both, written by hand (§5).
6. **What is not known is the one thing this machine cannot measure: speed on a
   GPU.** On the CPU the JAX operator becomes memory-bound above about 10⁴
   triangles and batching does not pay. A GPU run of the committed benchmark
   settles it in minutes, against a bar written down here in advance (§6).
7. **The discretization stays; the time integrator changes.** The C++ default
   amplifies every undamped oscillation; SSPRK(10,4) does not, and costs the
   same per unit of simulated time (§7).

Recommendation: §8. Open choice on calibration data: §9.

## 2. The baseline: the C++ solver as shipped

`evidence/baseline/run_baseline.py`, one rank, `OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1`, PETSc's own log for the counts and seconds, best of
three. Result: `evidence/baseline/results/container-4core-xeon.json`.

| deck | triangles | components | unknowns | per RHS | per triangle per RHS | per unknown per RHS | spread of three runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Maxwell pulse (`circularPulse.pin`) | 4,304 | 8 | 103,296 | 28.6 ms | 6.65 µs | 277 ns | 134.5 – 144.1 s |
| Euler vortex (`isentropicVortex.pin`) | 1,030 | 5 | 15,450 | 5.04 ms | 4.89 µs | 326 ns | 2.52 – 3.04 s |
| Formation, first 202 steps (`formation.pin`) | 11,989 | 18 | 647,406 | 161.8 ms | 13.50 µs | 250 ns | 163.4 – 182.4 s |

All three are P1 with three nodes per triangle. The right-hand side is over
99 % of every step, and there are exactly five per step (PETSc `TSSSP`, scheme
`rks2`). The last column is the seconds spent in the right-hand side over the
whole run.

**The formation run, estimated from the 202 measured steps:** 0.814 s per step
and about 704,000 steps for 20 RMF periods is 159 hours; the 1.73 periods the
shipped run reaches before it dies is 13.8 hours. This is the "before" figure
for SC-005. It is one core of a shared container; the spread column is the
honest size of its uncertainty.

### Where that time goes

`evidence/baseline/sample_stacks.py` stops the running solver 80 times and
reads its call stack (valgrind cannot run the optimized build on this machine:
it does not know AVX-512). Results: `baseline/results/stacks-*.json`. With 80
samples a share is known to about ±5 points.

Share of samples by the function the program counter was in:

| | Maxwell pulse | Formation |
| --- | --- | --- |
| `cblas_dgemm`, from GSL's reference CBLAS | 59 % | 36 % |
| the per-element driver loop (`WxNodalDG2dMethod::step`) | 14 % | 11 % |
| physics: fluxes and the numerical flux | 14 % | 24 % |
| physics: source terms | — | 11 % |
| quadrature and geometry routines | 5 % | 9 % |
| `memset` | 6 % | 5 % |
| everything else | 2 % | 4 % |

The matrices passed to `dgemm` have between 3 and 12 rows: they interpolate one
element's nodes to its quadrature points and back. This agrees with
known-issues §18, which found that swapping in OpenBLAS changed nothing — for
matrices this small the call is the cost, whichever library answers it.

**Two traps, both of which produced a wrong first number here.** The "one-rank"
binary links a threaded BLAS whose idle workers spin: left unpinned, a run used
422 CPU-seconds in 146 wall-seconds. And the solver's own "Advance completed in
N seconds" is CPU time summed over threads.

## 3. Operator parity with the frozen solver

### The hook

`evidence/oracle/oracle_shim.c` is loaded with `LD_PRELOAD` and interposes
PETSc's `TSSolve`. On the chosen call it asks PETSc for the right-hand side at
the current state — which runs the solver's production callback — writes state
and residual as raw float64, and exits. The caller may substitute any state and
any time. Nothing under `src/` is modified; the binary is the one that was
timed.

Measured properties: two evaluations of the same state are bit-identical; the
solution vector is ordered `[cell][node][component]`; Gmsh boundary lines are
stored as cells after the triangles, with zero residual (160 of 4,464 on the
pulse mesh). The ordering was found by running the deck with the initial
conditions "x", "y" and "component index", not by reading the C++.

### The comparison

`evidence/probe/dg_maxwell.py` is the perfectly-hyperbolic Maxwell operator at
P1, written from the equations with closed-form element integrals, about 50
lines, against an array namespace so that NumPy and JAX execute the same
source. `evidence/probe/parity.py` compares it with the oracle. Result:
`evidence/probe/results/parity-container.json`.

Difference from the oracle, relative to the largest residual:

| state | NumPy | JAX (CPU) |
| --- | --- | --- |
| the deck's initial condition | 5.7e-13 | 5.7e-13 |
| after 1, 2, 3 output frames | 4.9e-13, 4.3e-13, 4.4e-13 | 4.9e-13, 4.3e-13, 4.4e-13 |
| three random states | 1.1e-14, 8.8e-15, 9.9e-15 | 1.1e-14, 8.7e-15, 9.7e-15 |

The deck's own states are not the worse-matched ones. In absolute terms they
differ by 2e-12 to 5e-12 and the random states by 2e-11; the first two rows
read larger only because a smooth state's residual is itself a few hundred
times smaller (4–9 against 2,000–2,500), and the table divides by it.

**The test was seen to fail**, each defect applied to the probe and compared on
a random state (unbroken: 9.9e-15):

| seeded defect | difference |
| --- | --- |
| flux dissipation 0.1 % too small | 8.2e-04 |
| wall leaves φ unreflected (boundary edges only) | 0.38 |
| one sign wrong in the B_z flux | 0.82 |
| neighbour's edge traversed in the wrong direction | 0.70 |

Ten orders of magnitude separate agreement from the smallest of them.

**A whole run agrees too.** Integrating the pulse deck to t = 1 with the same
integrator and the same 940 steps, the probe's final frame differs from the C++
one by 2.3e-14. The C++ took 128.4 s; the NumPy probe 36.9 s, on the same core.

**Not yet shown:** parity for Euler or the two-fluid system, or above P1. The
closed-form integrals used here are exact only because Maxwell's flux is
linear. The nonlinear systems need the solver's own quadrature — 12, 19 and 36
cubature points and 4, 6 and 8 Gauss points per edge at P1, P2, P3 (read from
`src/lib/wxcubature2d.cc`) — and that port is tasks T103 and T105–T107.

## 4. The prototype on a CPU: speed, gradients, batching

`evidence/probe/bench.py`. Results: `probe/results/cpu-container-4threads.json`
and `cpu-container-1thread.json` (pinned with `taskset -c 0`).

### Speed

One right-hand side of the Maxwell operator, float64:

| | 4,304 triangles | 17,216 triangles (one refinement) |
| --- | --- | --- |
| C++ as shipped, one core | 28.6 ms (277 ns per unknown) | not run; 114 ms *estimated* at the same cost per triangle |
| NumPy probe | 8.5 ms pinned to one core; 7.1 ms unpinned | 57.5 ms pinned; 66.5 ms unpinned |
| JAX probe, one core, single call | 4.73 ms (46 ns per unknown) | 42.3 ms (102 ns) |
| JAX probe, one core, inside a compiled loop | 3.94 – 4.04 ms | 31.4 – 32.5 ms |
| JAX probe, four threads, single call | 2.50 ms (24 ns per unknown) | 15.4 ms (37 ns) |
| JAX probe, four threads, inside a compiled loop | 2.16 – 2.30 ms | 12.0 ms |

Against the C++ on the shipped mesh: NumPy 3.4–4.0×, JAX on one core 6.1–7.3×,
JAX on four threads 11.4–13.2×. NumPy and JAX agree with each other to 3.9e-16.

Three things have to be said about those factors.

- **They are restructuring.** No per-element library calls, no virtual call per
  quadrature point, and for a linear flux one closed-form integral where the
  C++ evaluates twelve points. The last of these does not carry over to Euler
  or the two-fluid system, so expect less there; T112 measures it.
- **The CPU backend is memory-bound above about 10⁴ triangles.** Four times the
  triangles cost 8.9 times as long on one core: per unknown, 46 ns becomes 102.
  The same operator in single precision is 2.5 times faster at that size (2.6
  on one core), which is what a bandwidth limit looks like. On a problem the
  size of the formation run, JAX on a CPU will not be where the speed comes
  from.
- **A rewritten C++ kernel would beat this on a CPU, by four to ten times.** A
  plain C++ loop of the formation run's shape (648,000 unknowns), written
  during the paper study, took 6.3 ms on one thread and 2.4 ms on four, where
  JAX took 27.8 ms and 16–23 ms: about 10 ns per unknown against 43. A simpler
  kernel of the same size reached 2.5 ns. These are toy kernels, not committed,
  and indicative only — but they say plainly that Apollo's 250–330 ns per
  unknown is a property of how the C++ is written, not of C++, and that JAX is
  not the fastest way to run one simulation on a CPU. What it is recommended
  for is in §8.

### Gradients through the time loop

Four parameters (pulse position x and y, pulse width, wave speed), 400 steps of
SSPRK(10,4) — 4,000 right-hand sides — on 4,304 triangles; the loss is the
misfit of B_z at 64 nodes to a run with other parameters.

| | reverse mode, checkpointed | forward mode | central differences |
| --- | --- | --- | --- |
| ∂/∂x | −2.891341052227 | −2.891341052227 | −2.891341052386 |
| ∂/∂y | −3.337966438234 | −3.337966438234 | −3.337966438144 |
| ∂/∂width | 2.402152106945 | 2.402152106945 | 2.402152107062 |
| ∂/∂c₀ | −1.459493215378 | −1.459493215378 | −1.459493215270 |

Reverse and forward agree to 3.8e-15; both agree with differences to 7.5e-11,
which is the accuracy of the differences.

| | time | × a forward run | compiled temporaries |
| --- | --- | --- | --- |
| forward run | 9.2 s | 1 | 18 MB |
| reverse mode, 20 checkpoints × 20 steps | 70.7 s | 7.7 | 1,023 MB |
| reverse mode, no checkpointing | not run | — | **17,886 MB** |
| forward mode, all four parameters | 63.1 s | 6.8 (1.7 per parameter) | — |

The state is 0.83 MB. The un-checkpointed tape is 44.7 MB per step — 54 states
— so checkpointing is not an optimisation, it is what makes reverse mode
possible at all; and even two levels leave 1 GB, which is the tape of one
20-step segment. The formation state is 6.3 times larger and the run 150 times
longer even to 1.73 periods: three levels (frame, step, stage) are needed, and
that is in the plan.

**For a handful of parameters forward mode is the better tool.** It costs 1.7
forward runs per parameter with no extra memory and no checkpointing, breaks
even with reverse mode at four or five parameters, and returns the full
Jacobian of the residuals — which is what a least-squares fit and its
uncertainty need. Reverse mode is for fields and for many parameters. Both are
kept, because each is the other's independent check.

### Batched runs

Members with different parameters advanced together by `vmap`, 50 steps each:

| batch | member-steps per second | relative to one member | member in batch vs alone |
| --- | --- | --- | --- |
| 1 | 47.9 | 1 | identical, bit for bit |
| 4 | 32.5 | 0.68 | identical |
| 16 | 28.5 | 0.59 | identical |

Correct, and on this CPU slower per member: there is no idle capacity for a
batch to use. Whether a GPU has any is the question of §6.

## 5. The four candidates against the three hard requirements

The requirements are the owner's (Constitution, Article I): float64 on the GPU;
runs with no NVIDIA hardware; gradients through the whole time loop from the
tool, not from hand-written adjoint code.

| | float64 on GPU | without NVIDIA | time-loop gradients from the tool |
| --- | --- | --- | --- |
| **JAX** 0.12.2 | Documented: JAX-Fluids 2.0 ran "exclusively with double-precision" on A100. Not run here | **Measured** on CPU. AMD GPUs through AMD's own plugin (documented); Apple GPUs have no float64 (documented) | **Measured** (§4): `scan` + `checkpoint` + `grad`, and `jvp`, with nothing written by hand |
| **NVIDIA Warp** 1.20.1 | Documented, and the study compiled a float64 kernel to GPU code without a GPU | CPU only, and single-threaded ("CPU kernel launches currently run serially"). No other vendor's GPU in NVIDIA's release; an AMD-maintained build is reported but could not be confirmed† | **Partial.** Each kernel's adjoint is generated; the time loop is not: "Applications currently implement [checkpointing] themselves" |
| **Rust**, nightly `std::autodiff` | The study compiled float64 reverse-mode kernels to GPU code; nothing was executed. The offload feature's own guide says "not ready for usage" | Yes on CPU | **Partial.** The step is differentiated by the tool; the loop reversal and checkpoints are hand-written. No end-to-end GPU example found anywhere |
| **C++ in place** (Kokkos + an AD tool) | Documented (GPU DG codes at 70 % of float64 peak) | Yes (Kokkos has CPU and non-NVIDIA backends) | **Forward mode yes** (Sacado). **Reverse mode only by assembly**: wrapper kernels, scatter transposes and the loop adjoint by hand. PETSc's TSAdjoint does not support the integrator Apollo uses and needs a Jacobian |

What else the study found, by candidate. The quoted probes were run in scratch
space, are **not committed**, and are given only as the reason a candidate was
not prototyped.

- **Warp.** Three ways to get a wrong gradient with no error, all reproduced:
  a loop over more than 16 items is not replayed in the backward pass (Apollo
  has 18 components); the ordinary two-buffer swap is wrong under a tape; and
  in-place `*=`. Its finite-element module does have float64 discontinuous
  elements on triangles up to P3. One finding matters for the fallback: a
  float64 Warp kernel called from inside a JAX `scan` with `checkpoint`, over
  1,000 steps, returned a gradient that matched differences to 2 parts in 10¹¹
  — so JAX can supply the loop and checkpointing Warp lacks. Forward mode
  through such a kernel fails.
- **Rust.** Further along than its reputation: Enzyme now installs with one
  `rustup` command and differentiated a DG-like explicit loop correctly on CPU
  at 5–7 times the forward cost. But everything on that route is nightly-only;
  threads inside differentiated code crash the compiler; there is no batching
  transform, no DG library, and the mesh and VTK crates are thin. Unchecked
  Rust matched C++ speed within 3–16 %; it was not faster. The maintainer would
  be learning the language.
- **C++ in place.** Kokkos 5 requires C++20 (Apollo is C++14). The hot loop
  would be rebuilt regardless: physics selected per kernel instead of a virtual
  call per quadrature point, DMPlex used only at set-up. PETSc does not move an
  application's residual callback to the GPU. Enzyme's CUDA support is
  described by its own guide as "highly experimental", and one December 2026
  study reports silently wrong Enzyme gradients in 3 of 10 build combinations
  of a CPU benchmark. Deploying a Kokkos, Clang, Enzyme and CUDA stack on Colab
  is a project of its own, against `pip install jax`.

**Precedents.** Published GPU DG and flux-reconstruction codes run float64 at
4–9 ns per degree of freedom per stage on A100- and H100-class cards, when the
card is full (HORSES3D, GALAEXI); one of them reports needing 16,000–20,000
elements per GPU to use it efficiently — the formation mesh has 11,989, which
is why batching matters here. JAX-Fluids is the closest differentiable
precedent (finite volume, structured, float64, a checkpoint per step). **No GPU
DG two-fluid code was found, and no adjoint or AD fit of a two-fluid plasma
model to experimental data.** Absence in a search is not proof.

## 6. The GPU question, and the bar set in advance

Everything in §4 was measured on a CPU, where JAX is not meant to be fast and
is not. The decision rests on a number this container cannot produce.

**What to run.** `evidence/probe/gpu_probe.ipynb` on Colab, or on a cluster
node `python3 bench.py --out results/gpu-<card>.json --refine 0 1 2 3 4
--steps 400 --grad 40 25 --batch 1 4 16 64 --batch-level 1 --batch-steps 100`.
It needs numpy and jax only, takes 5–15 minutes, and writes a file after each
section so that an interrupted session keeps what it finished.

**The bar, fixed before the result is seen:**

| | passes if |
| --- | --- |
| (a) correct on the device | JAX on the GPU equals NumPy to 1e-12 at every mesh size; a batched member equals itself alone to 1e-12; reverse and forward gradients agree to 1e-9 and with differences to 1e-6 |
| (b) fast, one run | inside the compiled loop at 17,216 triangles, one right-hand side takes at most 2.4 ms — five times faster than this container's four threads (12.0 ms) |
| (c) fast, batched | at 17,216 triangles, sixteen members together take at most four times as long as one — batching multiplies throughput by at least four |

(a) with (b) and (c): go. (a) with only one of them: go, and the one that
failed becomes a measured-optimisation task (T306 for a single run, T503 for
batched throughput). (a) with neither: the fallback in `plan.md`. Without (a)
nothing else counts.

**What is expected, and why it is only an expectation.** The published 4–9 ns
per degree of freedom would put a full card far inside (b). But this problem is
small, and two documented effects could dominate: the compiled loop body is
split into several GPU kernels with a fixed cost per launch (reported at 5–10
µs each†), and a right-hand side here is a few hundred microseconds of work at
most. The file also reports the cost at 4,304 triangles, which shows that
floor, and at 1.1 million, which shows the asymptote; and single precision
beside double, because the L4's double-precision arithmetic is reported at
1/64 of its single†.

## 7. Numerics: what stays, what changes, what waits

The owner left the discretization open to rethinking if the evidence justified
it. This is what the evidence says.

### Stays: nodal DG on unstructured triangles, Lax–Friedrichs flux

- Operator parity — the strongest test available — exists only for the scheme
  the C++ implements.
- All 74 shipped meshes are Gmsh 2.2 files (measured) and the 50 shipped decks
  refer to them. The formation geometry is a disc with a winding at one radius
  and a refined core.
- The indirect addressing of an unstructured mesh was not the bottleneck: the
  gather-based operator is the one that came out 6–13 times faster.
- The paper study found no measurement of triangles against quadrilaterals for
  explicit DG at P1–P3 in float64 on a current GPU. The nearest evidence
  (simplices at most 2.5 times slower than tensor-product elements per degree
  of freedom, for a different operator class at higher order) does not justify
  giving up the meshes.

Structured or quadrilateral elements stay possible: the mesh is a set of flat
arrays, and another element type is another implementation of the same
contract. The evidence that would justify building one is a GPU profile in
which gathers dominate.

### Changes: the time integrator

`evidence/probe/stability.py` applies the probe's own stepper functions to
u′ = λu. Result: `probe/results/stability.json`.

| scheme | stages | order | stable on the imaginary axis up to | growth per step at the formation run's ω_pe·dt = 0.2016 | the same, at equal cost |
| --- | --- | --- | --- | --- | --- |
| `rks2`, the C++ default | 5 | 2 | **0** | **+2.58e-05** | +2.58e-05 |
| SSPRK(3,3) | 3 | 3 | 1.732 | −6.78e-05 | −8.87e-06 |
| SSPRK(10,4) | 10 | 4 | 4.921 | −1.03e-08 | −6.62e-07 |

This reproduces known-issues §20 independently — the +2.58e-05 and the 4.9215
are the same to the digits given there. "Equal cost" means the step each scheme
may take for the same number of right-hand sides per unit of simulated time.

SSPRK(10,4) is the proposed default: it does not amplify an oscillation; it
barely damps one (the three-stage scheme would remove half the amplitude of a
physical plasma oscillation in about 10⁴ steps); it is fourth order; and at
twice the step it costs what `rks2` costs. On the pulse deck, run that way —
470 steps instead of 940 — its final frame differs from the `rks2` one by
3.4e-04, which is the two schemes' truncation error, not an instability.

Its largest stable step on each system is to be measured, not taken from the
real-axis column above (T108).

### Changes: the timestep bound

The maximum wave speed over every equation and every element. Known-issues §16
is then not reproducible by construction, and T108 tests it by reordering the
equations.

### Added: positivity

A scaling limiter of the Zhang–Shu kind — pull each element's nodal values
toward its mean by the factor that restores positive density and pressure — is
the standard construction for DG on triangles, is piecewise differentiable, and
counts its own activations. It replaces a limiter that produces NaN
(known-issues §2). Whether it is enough for the plasma-edge case of §22 is not
known; §23's failure is a drift exceeding the reduced speed of light, which is
a limit of the model and not of the scheme, and will be refused with that
reason rather than limited away.

### Higher order

P2 and P3 exist in the C++ scheme and come with the same port. With a
fourth-order integrator, the spatial order is what a convergence study will
see.

### Waits, with the evidence that would bring it forward

| | would be justified by |
| --- | --- |
| Locally implicit source terms (a small dense solve per node, stepping over ω_pe and ω_ce) | chemistry or a mass ratio that makes ω·dt approach the 4.92 limit; today it is 0.2–0.4 |
| An entropy-stable flux form | a robustness failure the positivity limiter does not cure |
| A less dissipative flux (HLL) | a convergence study in which Lax–Friedrichs dissipation limits accuracy at affordable resolution |
| Quadrilateral or structured elements | a GPU profile dominated by gathers |
| Mixed precision | a GPU on which float64 is the bottleneck; the probe records the ratio |
| Adaptive meshes | the refinement ladder (Story 6) showing where resolution is needed; compiled code needs fixed array shapes, so this is refinement between runs, not during them |

### Gradients over long horizons

Every measurement in §4 is over hundreds of steps. The formation run is 10⁵ to
10⁶. Two things are known from the literature and are independent of the tool:
gradients of chaotic or unstable trajectories grow exponentially with the
horizon, and a scheme's non-smooth parts (a limiter, a maximum in a wave speed)
give one-sided derivatives. Neither has been tested on Apollo. The calibration
is therefore planned over short windows first, and the horizon over which a
gradient was verified will be stated wherever one is used.

## 8. Recommendation

**Adopt JAX in float64 as the compute stack of the new core, conditional on
§6.** Keep NumPy as a second backend for the same operator source: it costs
nothing — the probe already runs on both — and it is an independent reference
that involves no compiler.

The reason is not CPU speed: §4 shows a rewritten C++ kernel would be four to
ten times faster there. JAX is recommended for the three things the other
candidates cannot supply at an acceptable cost — gradients through the whole
time loop from the tool, in both modes, each checking the other; many runs
advanced as one program; and a GPU path that installs with `pip` on Colab and
on a cluster. If §6 shows the GPU does not deliver, the first two remain and
the third is what the fallback addresses.

Chosen over:

- **Warp**, because the time loop's adjoint and its checkpointing would be
  hand-written and three silent wrong-gradient modes were reproduced. Kept as
  the fallback for the right-hand-side kernel alone if §6 fails.
- **Rust**, because the differentiable GPU path is nightly-only and
  undemonstrated end to end, with no measured speed advantage over C++ and a
  language to learn. Worth revisiting when `std::autodiff` and offload
  stabilise.
- **C++ in place**, because reverse mode on a GPU through a long loop exists
  only as an assembly of experimental parts, and the hot loop would have to be
  rebuilt in either case. Forward mode there (Sacado) is mature, and is the
  route if the C++ tree is ever to be made differentiable.

**Costs accepted with this choice:** a CPU backend that is memory-bound on
large meshes; fixed array shapes inside compiled code; no file output from
inside a compiled loop (hence one compiled loop per output frame); a library at
version 0.x with monthly releases, to be pinned; and four ways to be wrong with
no error raised, each of which the plan turns into an assertion or a test —
float64 silently truncated, out-of-range indices silently clamped, a NaN
gradient from an unguarded square root, run-to-run variation in GPU scatter.

**New runtime dependencies:** `jax` (Apache-2.0), `numpy` and `scipy`
(BSD-3-Clause), `pydantic` (MIT); for the prototype tool server, the MCP Python
SDK (MIT). JAX 0.12 and NumPy 2.5 require Python 3.12 or newer.

## 9. Data for the calibration

The owner's rule: published figures only, open-access sources first, the
dataset recommended after a survey.

**What the survey could read in full** is one family: the University of
Michigan RMFv2 thruster papers — Sercel, Gill and Jorns, *Plasma Sources Sci.
Technol.* 32, 105017 (2023), CC BY, and Gill, Sercel and Jorns, 33, 015006
(2024). They offer time-resolved induced current density on an r–z plane,
total induced current, antenna current with and without plasma, and density
and temperature against time. Shot-to-shot scatter is stated for the field
data; density and temperature carry an assumed 50 %. The first paper states
that its raw field data are on figshare. One thing to resolve before use: its
figure caption gives a 120 G bias field where two conference versions of what
appears to be the same case give 180 G.

**Why that is not obviously the right target.** It is a conical xenon thruster
that ionises its propellant during the pulse and ejects a plasmoid. Apollo's
model is an infinitely long, fully ionised hydrogen column in the r–θ plane. A
fit would be free to absorb ionisation, end losses and the cone into the one
resistivity it has, and report a number.

**What would be a closer match, and could not be opened:** internal-probe
measurements of RMF penetration in long cylinders — the Translation,
Confinement and Sustainment experiment (an IAEA conference paper is listed as
an open PDF†), the Star Thrust Experiment (a University of Washington thesis†),
and the rotamak-era measurements reviewed in a Los Alamos report available from
OSTI†. Their hosts are outside this environment's network allow-list, so
nothing about their figures is confirmed.

**Recommendation.** In order:

1. Check the model against closed forms first, which needs no data: the vacuum
   antenna field (already tested for the C++), the resistive skin depth, and
   the rigid-rotor full-penetration current j_θ = −n e ω r / [1 + 2 (n e η /
   B_ω)²] (Sercel et al., eq. 2).
2. Allow the five hosts in §11 so that the cylinder sources can be read, then
   choose. If one of them has a radial profile of the penetrated field with
   stated uncertainty, that is the target.
3. Otherwise fit the RMFv2 data, over a mid-plane or volume-averaged quantity,
   and say in the result what the model lacks.

This is the owner's decision; task T404 is blocked on it and nothing before
Milestone 4 is.

## 10. Thresholds proposed for the specification

The two criteria marked **[proposed]** in `spec.md` — until this document
they read "needs measurement":

- **SC-001, operator parity.** Proposed: at most 1e-11 of the largest residual,
  per component, on random admissible states, and at most 1e-9 on states a deck
  reaches. Measured on Maxwell at P1: 1e-14 and 6e-13. Every seeded defect must
  exceed 1e-6; the smallest measured is 8e-4. The specification planned to set
  this from the difference between two BLAS builds of the same binary; an
  independent implementation agreeing to 1e-14 is a stronger measurement of the
  same thing, and replaces it.
- **SC-005, the speed gate.** Proposed: the result is a headline if the
  formation run to 1.73 periods takes under 41 minutes on one GPU — 20 times
  faster than the 13.8 hours of §2 — and it is always reported as three
  numbers: the C++ on one core, the new core on CPU, the new core on GPU, so
  that the share that is restructuring and the share that is the GPU are both
  visible.

## 11. Not established

- **Anything on a GPU**: speed, float64 behaviour, batching gain, gradient cost
  and memory. §6.
- **Parity for Euler and the two-fluid system, and above P1.**
- The C++ cost on a refined mesh (one figure in §4 is an estimate).
- Whether the formation run survives longer in the new core. Known-issues §19
  attributes its death to resolution at the winding, not to the integrator.
- Whether the positivity limiter is enough for the §22 edge case.
- Whether gradients remain usable over 10⁵ steps of this system.
- The cluster: GPU models, **NVIDIA driver version**, wall-clock limit, and
  whether compute nodes reach the internet. JAX's CUDA 12 wheels need driver
  525 or newer and its CUDA 13 wheels 580 or newer; the next JAX release is
  documented to stop supporting CUDA 12 on A100-class and newer cards.
- What JAX version Colab ships today (documented as 0.11.1 with a CUDA 13
  plugin; the notebook prints what it finds).
- The calibration sources marked † in §9. The hosts that would have to be
  allowed to read them: `figshare.com`, `ndownloader.figshare.com`,
  `www.osti.gov`, `www-pub.iaea.org`, `digital.lib.washington.edu`.
- Everything marked † below.

## 12. Sources

Read on 2026-12-23 by the paper study unless marked †.

**JAX.** Changelog and installation pages, `docs.jax.dev` (version 0.12.2 of 21
December 2026; x64 off by default; driver floors; `while_loop` not
reverse-differentiable; the float64 scatter fix in 0.12.1). Bezgin et al.,
JAX-Fluids 2.0, arXiv:2402.05193 (float64 on A100; a checkpoint per step).
arXiv:2607.07385 (a differentiable finite-volume code on unstructured
triangles). Kernel-launch cost inside compiled loops: a blog post†.

**Warp.** Documentation for 1.20.1, `nvidia.github.io/warp` (serial CPU
launches; checkpointing left to applications; dynamic loops not replayed;
the unroll limit of 16; JAX interoperability "experimental").

**Rust.** `rustc-dev-guide`, autodiff and offload chapters ("not ready for
usage"); the 2026 project goal; arXiv:2608.13759 (offload performance against
CUDA and HIP).

**C++.** Kokkos changelog (C++20 from 5.0); the Enzyme CUDA guide ("highly
experimental"); PETSc manual, TS chapter (TSAdjoint method types) and GPU
roadmap ("does not make application residual … callbacks execute on the GPU");
arXiv:2507.13204 (Sacado on GPUs; no efficient reverse mode for Kokkos);
arXiv:2610.26694 (CuAD); arXiv:2612.26419 (wrong Enzyme gradients in 3 of 10
combinations).

**GPU DG precedents.** arXiv:2607.26674 (HORSES3D: 4–9 ns per degree of freedom
per stage on H100; 16,000–20,000 elements per GPU); arXiv:2404.12703 (GALAEXI
on A100; FLEXI at 1.02 µs per CPU core); arXiv:2408.16509 (PyFR);
arXiv:2604.04644 (tetrahedra at most 2.5 times slower than hexahedra);
arXiv:2605.16684 (float64 DG at 70 % of peak on A100).

**Calibration and gradients.** arXiv:2603.11231 (Thomson-scattering fits in
JAX with inverse-Hessian uncertainty); arXiv:2609.27435 (adjoint calibration
of a tokamak edge code); arXiv:2111.05803 and arXiv:1204.0159 (gradient growth
in chaotic systems); arXiv:2106.13879 (checkpointing schedules for Runge–Kutta
adjoints).

**Numerics.** Zhang, Xia and Shu, *J. Sci. Comput.* 50, 29 (2012)†
(positivity-preserving DG on triangles). Ketcheson, *SIAM J. Sci. Comput.* 30,
2113 (2008)† (SSPRK(10,4)). Wang et al., arXiv:1909.04125 (locally implicit
multifluid-Maxwell sources). Chan, arXiv:1708.01243 (entropy-stable DG). Munz
et al., *J. Comput. Phys.* 161, 484 (2000)†, and Dedner et al., 175, 645
(2002)† (hyperbolic divergence cleaning).

**RMF data.** Sercel, Gill and Jorns, *Plasma Sources Sci. Technol.* 32, 105017
(2023), and Gill, Sercel and Jorns, 33, 015006 (2024), both read in full. All
other RMF sources in §9†.
