# Research — specification 001

| | |
| --- | --- |
| **Status** | Investigation complete. The GPU measurement of §6 was taken on 2026-12-24 on a Colab T4 and, later that day, on an L4: on both, (a) and (b) pass and (c) fails, which the rule fixed in advance reads as go. An A100 was refused every time it was asked for on Colab that day; a rented one was probed on 2026-12-26 and gives the same verdict, with batching gaining 1.1 to 1.3 times where the bar asks for 4, and a formation step of 0.0062 s for the core as Milestone 3 left it (§6, "An A100"). The formation run itself was made on that card on 2026-12-30, with the core as Milestone 4 left it: 12.9 minutes to 1.73 periods, where the headline of SC-005 has 41 (§6, "An A100"). The first day's measurements say where the real core's right-hand side spends its time on each device, and give a form of it with which the formation step on the L4 is 0.0292 s, measured, where the core's is 0.0455 and the headline of SC-005 needs 0.036; the core does not have that form (§6). The owner accepted the recommendation of §8 and the thresholds of §10 on 2026-12-23, and the calibration targets of §9 later the same day |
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
   *Measured on 2026-12-24, on a Colab T4 and an L4:* the same answers as on
   the CPU to round-off, a right-hand side in 0.57 and 0.22 ms where the bar
   allows 2.4, and no gain from batching, because one run already fills either
   card. The real core is another matter: its formation step takes 0.147 s on
   the T4 and 0.046 s on the L4, 4.1 and 1.3 times what the headline of SC-005
   needs. Part of that distance is in how the operator puts its arrays
   together and takes its products, and not in the cards: written another
   way, and giving the same numbers to round-off, it steps in 0.029 s on the
   L4, which is inside the headline, and in 0.076 s on the T4, which is twice
   it. These are measured candidates, the best form differs from one device
   to the next, and the core has none of them yet (§6).
   *Measured on 2026-12-26, on a rented A100:* the same verdict a third time.
   A right-hand side takes 0.05 to 0.06 ms, a batch of sixteen gains 1.1 to
   1.3 times where the bar asks for 4, and the formation step of the core as
   Milestone 3 left it is 0.0062 s, where the L4 takes 0.030. No formation
   run was made on that card (§6, "An A100").
   *Measured on 2026-12-30:* the formation run on that card, with the loop
   compiled once that Milestone 4 wrote: 12.9 minutes to 1.73 periods, where
   the headline of SC-005 has 41 (§6, "An A100").
7. **The discretization stays; the time integrator changes.** The C++ default
   amplifies every undamped oscillation; SSPRK(10,4) does not, and costs the
   same per unit of simulated time (§7).

8. **Both calibration targets have their answer in print.** A published
   computation at the formation deck's own density and RMF frequency implies a
   resistivity of 5.2e-5 Ω·m, and the thesis on the STX experiment reports 130
   and 112 µΩ·m for the phase a two-dimensional model can describe. The deck's
   own penetration parameter is 0.38, where complete penetration needs less
   than 1. The experimental fit is the least certain item of the month: its
   cost is not known (§9).

Recommendation: §8.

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

**The result, 2026-12-24: go, with (c) failed, on two cards.** The first GPU
Colab would grant that day was a Tesla T4 (driver 580.82.07, 15 GB), with the
JAX 0.11.1 that Colab ships, which saw the card with nothing installed. An L4
and an A100 were each asked for nine times between 16:34 and 19:45 UTC while
no other GPU was held, and a G4 twice, and Colab answered every one of those
requests with HTTP 503 after 30 seconds, while it granted a T4 in 3. From
19:49 an L4 (23 GB, the same driver and JAX) was granted on three of seven
requests, each answer taking 30 seconds. An A100 was refused five more times
and was never granted
(`evidence/probe/results/colab-requests-2026-12-24.txt`). The runs were made
from a session with no browser by `evidence/probe/colab_probe.py`, which does
the notebook's steps, at commit 5672ce7 on the T4 and 38c7b0f on the L4; no
file of the core or of the benchmark differs between the two. `python3
judge.py results/gpu-<card>.json results/gpu-<card>-core-estimate.json` reads
the bars off a card's files:

| | on the T4 | on the L4 | bar | |
| --- | --- | --- | --- | --- |
| (a) JAX against NumPy, the worst of five mesh sizes | 4.8e-16 | 4.8e-16 | 1e-12 | pass |
| (a) a batched member against itself alone | 0 | 4.7e-15 | 1e-12 | pass |
| (a) reverse against forward gradient | 2.8e-15 | 2.7e-15 | 1e-9 | pass |
| (a) reverse gradient against differences | 1.8e-10 | 1.8e-10 | 1e-6 | pass |
| (b) one right-hand side inside the loop, 17,216 triangles | 0.567 ms | 0.216 ms | 2.4 ms | pass |
| (c) sixteen members against one, 17,216 triangles | 22.5 times as long | 26.3 times as long | 4 times | **fail** |

By the rule above that is (a) with (b) only, on both cards: go, and batched
throughput becomes a measured-optimisation task (T503).

What the same files say about (c), and what they do not:

- **One run already fills either card.** Inside the loop a right-hand side
  costs 34, 33, 38, 39 and 41 ns per triangle on the T4 at 4,304, 17,216,
  68,864, 275,456 and 1,101,824 triangles, and 19, 13, 15, 21 and 20 on the
  L4. The fixed cost per kernel launch that this section expected to dominate
  the small sizes is not seen on the T4, where the cost is in proportion to
  the work from the smallest mesh up. On the L4 the smallest mesh does cost
  half as much again per triangle as the next, and above 17,216 triangles the
  cost per triangle is higher again. Sixteen members are then sixteen runs'
  work on a card with no idle share: they took the time of 22.5 runs on the
  T4 and of 26.3 on the L4, and sixty-four took the time of 91 and of 94.5.
  Batching multiplies the T4's throughput by 0.71 and the L4's by 0.61.
- **A batch costs what one mesh of the same size costs.** On the L4 a single
  run on 275,456 triangles, sixteen times 17,216, takes 27.5 times as long as
  the run on 17,216, and sixteen members of 17,216 take 26.3 times as long as
  one. On the T4 the two figures are 19.0 and 22.5.
- **With a member small enough, batching gains a little.** The same benchmark
  with the smallest mesh as the member
  (`results/gpu-NVIDIA-L4-batch-4304.json`): on the L4 four members of 4,304
  triangles go through 1.71 times as many member-steps in a second as one,
  sixteen 1.33 times, and sixty-four 0.75 times. The most is had where the
  batch is as large as the mesh this card takes best. The formation mesh,
  11,989 triangles of 18 components, has 1.6 times the unknowns of that mesh.
- **An A100 has not been measured.** Nothing here says that (c) passes there,
  and nothing says that it fails. *Measured on 2026-12-26: it fails there as
  well, with sixteen members taking 12.5 to 14.5 times as long as one. See
  "An A100" at the end of this section.*
- Single precision is 3.1 times faster than double at 17,216 triangles and 3.6
  times at 1.1 million on the T4, and 1.9 and 1.5 times on the L4, where it is
  3.9 times at 68,864; all for one right-hand side called singly. Why it is
  that, and neither more nor less, was not measured.
- The reverse gradient through 1,000 steps costs 7.3 forward runs on the T4
  and 9.2 on the L4, and 1,057 and 1,064 MB of temporaries with checkpointing.
  The most memory in use on the card at any time in the benchmark, as JAX
  reports it, was 2,496 MB and 2,126 MB.

**The number without a bar, which matters more.** The same sessions timed the
real core with `python3 -m apollo estimate`, three times for each deck. The
command takes its time per step inside the compiled loop a run uses.

| | seconds per step | one right-hand side, at ten a step | against the probe |
| --- | --- | --- | --- |
| formation deck: two-fluid, 11,989 triangles, 647,406 unknowns, on the T4 | 0.1467 (0.1462 to 0.1480) | 14.7 ms, 22.7 ns per unknown | 16.5 times the probe's 1.37 ns per unknown at 17,216 triangles. One CPU core: 2.5 to 2.9 times |
| the same on the L4 | 0.0458 (0.0454 to 0.0463) | 4.58 ms, 7.1 ns per unknown | 13.6 times the probe's 0.52 ns per unknown |
| pulse deck: Maxwell, 4,304 triangles, on the T4 | 0.0112 | 1.12 ms | 7.6 times the probe's 0.146 ms on the same mesh. One CPU core: 2.5 times |
| the same on the L4 | 0.00195 | 0.195 ms | 2.3 times the probe's 0.083 ms |

- **The formation run to 1.73 periods, 67,700 steps, would take 2.76 hours on
  the T4 and 52 minutes on the L4.** That is 5.0 and 16.0 times faster than
  the 13.8 hours of §2, where SC-005 asks for 20. The headline needs 0.036 s
  per step: the T4 takes 4.1 times that and the L4 1.27 times, or 2.0 and
  0.63 times if the step can be doubled (`gates/G1.md` §5).
- **A GPU does not keep the proportion a CPU shows.** `gates/G1.md` §5 warned
  that the probe could pass and the headline stay out of reach, and gave 9 to
  11 ms for the real right-hand side on a card that just cleared the bar, if
  the GPU kept the CPU's proportion between the real operator and the probe's.
  The T4 clears the bar four times over and the real right-hand side costs
  14.7 ms: 26 times the probe's 0.567 ms, where one CPU core shows 3.9 to 4.6.
  On the L4 it costs 4.58 ms, 21 times the probe's 0.216.
  *Estimated:* at the CPU's proportion the T4 would take 2.2 to 2.6 ms, a step
  of 0.022 to 0.026 s, which is inside the 0.036 the headline needs.
- **So the distance to the headline is in the core's operator on a GPU before
  it is in the card.** Where it goes is measured below.
- **The estimate against a run, on both cards.**
  `evidence/probe/timed_runs.py` ran the pulse deck to its end three times
  with `python3 -m apollo run`, which makes its estimate and then runs. On
  the L4 the 1,045 steps took 2.59 to 2.60 s where the estimates said 6.48
  to 6.54: the runs took 0.40 of their estimates. On the T4 they took 12.7 to
  13.0 s against 16.6 to 17.2: 0.74 to 0.78. On this container's CPU the same
  script gave 0.96 to 0.99, and the step count was exact everywhere. The
  steps are right: at the time per step the estimate measured they come to
  2.03 s on the L4 and 12.0 to 12.3 s on the T4, and each run took 0.6 to 0.8
  s more than that. What is wrong is the compiler's share, 4.5 s on the L4
  and 4.4 to 5.2 s on the T4, which the estimate adds and the run did not
  spend. The estimate compiles the loop of the run's first interval itself,
  to read its memory, and a run in the same process uses that loop again:
  on this container's CPU the first call of that loop after an estimate cost
  0.4 s more than the calls after it, where a loop one step longer cost 1.7 s
  more, the same loop with no estimate before it 1.8 s, and the estimate
  counted 1.5 s for the compiler (`evidence/probe/compile_reuse.py`; not run
  on a card). So the share is paid once, before the run's clock starts, and
  counted in the estimate the run is scored against. On a run of hours it is
  nothing, and on the short runs of a notebook it is the whole error. The
  formation deck has not been run on a GPU: that is T305. The memory
  `estimate` names for that deck is 211 MB in the T4's file and 155 MB in the
  L4's, and neither was compared with what the card itself reports (T301).

**Where the real core's right-hand side spends its time, and a form of it that
is faster.** Measured the same day. `evidence/probe/core_pieces.py` takes
`Cubature.rhs` apart at the seams its own source has and times each piece,
and the whole, inside a compiled loop, on the state the deck reaches after 20
steps. It times the whole operator written in other ways too, and before any
time is taken each of them has to give `Cubature.rhs` itself, to 1e-12 of the
size of each component's terms: the worst difference in the five files is
2.4e-16. (Over the largest value of the right-hand side itself, which is
what is left where large terms cancel, the worst is 2.1e-12, for the products
taken by columns; the files keep both figures and only the first has a
bound.) Then it times a step: the driver's own compiled loop, compiled again
with one of the forms standing where it calls `Cubature.rhs`. For the core's
own form that step is 0.0455 s on the L4 and 0.1450 s on the T4, where
`estimate` had said 0.0458 and 0.1467. Twenty-nine defects were planted in
the program, in its forms and in how it times a step. Twenty-eight stopped
it. The other was in a line that nothing called, and the line was taken out.
No defect was planted in the form called `finished arrays`.
`python3 judge.py --pieces results/<device>-core-pieces.json` prints a file,
and refused each of ten files spoiled for it.

The formation deck on three devices. One right-hand side inside the loop, in
ms, and one step of `ssprk104` in the driver's loop, in seconds; in brackets,
the share of the core's own form on that device. The CPU's column is the
second of three runs of the program:

| one right-hand side, ms | L4 | T4 | four CPU threads |
| --- | --- | --- | --- |
| `Cubature.rhs`, as the core has it | 5.26 | 16.17 | 62.69 |
| the pieces put together again | 5.26 (1.00) | 16.18 (1.00) | 61.60 (0.98) |
| products taken column by column | 8.07 (1.53) | 11.09 (0.69) | 78.40 (1.25) |
| sources added up component by component | 5.32 (1.01) | 17.03 (1.05) | 55.66 (0.89) |
| sources put together component first | 3.64 (0.69) | 14.50 (0.90) | 55.90 (0.89) |
| component first in what the physics makes | 3.08 (0.59) | 16.20 (1.00) | 64.80 (1.03) |
| the same, sources by component | 3.02 (0.57) | 16.81 (1.04) | 59.06 (0.94) |
| component first throughout | 2.82 (0.54) | 13.17 (0.81) | 59.45 (0.95) |
| **component first throughout, sources by component** | 2.76 (0.52) | 13.20 (0.82) | 49.02 (0.78) |
| component first throughout, products by columns | 2.75 (0.52) | 15.94 (0.99) | 74.15 (1.18) |
| component first throughout, sources by component, products by columns | 2.49 (0.47) | 13.94 (0.86) | 48.85 (0.78) |
| `Cubature.rhs` with every array finished before it is put together | 4.97 (0.94) | 17.18 (1.06) | 125.3 (2.00) |

| one step, s | L4 | T4 | four CPU threads |
| --- | --- | --- | --- |
| as the core has it | 0.0455 | 0.1450 | 0.535 |
| products taken column by column | 0.0713 (1.57) | 0.0862 (0.59) | 0.454 (0.85) |
| **component first throughout, sources by component** | 0.0292 (0.64) | 0.1224 (0.84) | 0.470 (0.88) |
| the same, products by columns | 0.0351 (0.77) | 0.0760 (0.52) | 0.672 (1.26) |

The pulse deck (Maxwell alone, 4,304 triangles, 8 components, no sources),
steps only:

| one step, s | L4 | T4 | four CPU threads |
| --- | --- | --- | --- |
| as the core has it | 0.00195 | 0.0116 | 0.0545 |
| products taken column by column | 0.00214 (1.10) | 0.00543 (0.47) | 0.0257 (0.47) |
| component first throughout | 0.00247 (1.27) | 0.0172 (1.48) | 0.0351 (0.64) |
| the same, products by columns | 0.00468 (2.40) | 0.00679 (0.58) | 0.0322 (0.59) |

- **On the L4 the time is in how an array over the whole state is put
  together.** The eight sources, timed alone with their product, cost 3.0 of
  the 5.3 ms. Each is a few multiplications, yet each costs 0.19 to 0.72 ms
  alone with its product, and the cheapest, one multiplication into one
  component, costs as much as interpolating the whole state (0.20 ms). Put
  together with the component as the first index of the array, and not the
  last as the core has it, the same eight with the same product cost 0.54 ms.
  Adding them up component by component first, and then putting them together
  with the component last, changes nothing (3.1 ms). On an array of the size
  of the state at the cubature points the card does a multiplication and an
  addition in 0.10 ms.
- **Carried through the whole operator, that halves the right-hand side on the
  L4.** With the component first in everything the physics makes and through
  every product, one transposition on the way in and one on the way out, it
  costs 2.5 to 2.8 ms where the core's costs 5.3. No line of the physics is
  different: it is handed a namespace whose `stack` puts the components
  first, and a state that answers `q[..., i]` from an array held the other
  way round.
- **In a step it is 0.64 of the core's on the L4: 0.0292 s against 0.0455.**
  That is inside the 0.036 the headline needs. At 67,700 steps it is 33
  minutes, 25 times faster than the 13.8 hours of §2, where SC-005 asks for
  20. *This is a step, measured from a state 20 steps into the run and
  multiplied. It is not a run: T305 times the run, with the core as it then
  is.*
- **On the T4 the time is somewhere else: in the products with the small
  matrices.** The same form's step there is 0.84 of the core's, 0.122 s
  against 0.145. What the T4 pays for is each product of a matrix of the
  basis with an array over the mesh: the two with the basis gradients cost
  3.8 ms alone and 0.83 ms taken column by column, the lift and the inverse
  mass 2.0 and 0.46, and every source costs 1.7 to 2.9 ms alone with its
  product, the charge source, one multiplication into one component, 1.7.
  With the products by columns in the core's own layout the T4's step is
  0.086 s, and with the component first as well 0.076 s, 0.52 of the core's.
  At 67,700 steps that is 86 minutes, 9.7 times faster than the 13.8 hours
  of §2, and 2.1 times what the headline needs.
- **On four CPU threads both help, and the columns help more.** The core's
  own step moved between three runs of the program within forty minutes
  (0.50, 0.53 and 0.59 s), so the shares are ranges over the three: the
  component first throughout with the sources by component 0.81 to 0.90 of
  the core's, the products by columns in the core's own layout 0.76 to 0.85,
  and the two together 1.08 to 1.26.
- **No form is the best on all three devices, and what gains on one deck
  loses on the other.** For the formation deck the best step is the
  component first on the L4, the component first with the products by
  columns on the T4, and the products by columns alone on the CPU. One form
  is faster than the core's on all three: the component first throughout
  with the sources by component (0.64, 0.84, 0.81 to 0.90). For the pulse
  deck the component first is slower than the core's on both cards, 1.27 and
  1.48 times, and faster on the CPU; on the L4 nothing measured beats the
  core's own form for that deck, and on the T4 the products by columns
  halve its step. Whether the two decks differ by their size, by their 8 and
  18 components or by the sources was not separated.
- **The pieces do not add up to the whole, and the order of two forms by
  their right-hand side alone is not their order by step.** On the L4 the
  form with the cheapest right-hand side (2.49 ms) gives a slower step
  (0.0351 s) than the one next to it (2.76 ms, 0.0292 s). On the T4 that
  form's right-hand side is 0.86 of the core's and its step 0.52. So a
  change to the operator is decided on a step timed in the driver's loop, on
  every device it is claimed for, and on both decks.
- **Not established.** Why an array put together along its last index costs
  so much on the L4, and why a product with a small matrix costs so much on
  the T4: for the first, a kernel in which neighbouring elements of the
  output are computed by different code is the suspicion, and nothing here
  tested it. Whether a faster form changes the memory of the compiled loop,
  the cost of the reverse gradient, or what a batch costs. Anything on an
  A100. *(The probe and the core's step were measured on an A100 on
  2026-12-26, at the end of this section; none of these forms was.)* And the
  core has none of these forms: they are candidates for T306,
  whose own acceptance, parity and a timing before and after, is still owed
  for whichever it takes.

**A second L4, and the JAX the repository pins.** Measured on 2026-12-25. The
same program at the same checksum (`core_pieces.py` feb5a164, at commit
607d97a) ran on a rented Hugging Face L4 (flavor `l4x1`: 8 cores of an AMD
EPYC 7R13, driver 620.73.04, Python 3.12.16), once in an environment with the
JAX 0.11.1 and NumPy 2.4.6 that Colab ships and once with the JAX 0.12.2 that
`requirements-core.txt` pins, and NumPy 2.5.3: one after the other on one
machine, twelve minutes apart, one run each. Both files pass the program's
own check, every form equal to `Cubature.rhs` to 3.1e-16 or better. The
formation deck, a step in the driver's own loop, in seconds, and the
right-hand side as the core has it, in ms:

| form | Colab L4, JAX 0.11.1 | this L4, JAX 0.11.1 | this L4, JAX 0.12.2 |
| --- | --- | --- | --- |
| as the core has it | 0.0455 | 0.0441 | 0.0519 |
| products taken column by column | 0.0713 | 0.0714 | 0.0747 |
| component first throughout, sources by component | 0.0292 | 0.0276 | 0.0265 |
| the same, products by columns | 0.0351 | 0.0335 | 0.0352 |
| `Cubature.rhs`, ms | 5.26 | 5.03 | 5.80 |

- **With the same JAX the second L4 gives the first one's figures.** The four
  steps are 0.97, 1.00, 0.95 and 0.95 of Colab's, on another host, another
  driver and another Python. So the tables above belong to the card and the
  program, not to one Colab machine.
- **With the pinned JAX the core's own form is slower, and the candidate is
  not.** 0.0519 s a step against 0.0441, 1.18 times, and 5.80 ms against 5.03
  for the right-hand side; the component first with the sources by component
  0.0265 against 0.0276. At 67,700 steps the core's form takes 58.6 minutes
  with the pinned JAX and 49.8 with Colab's, where the headline has 41; the
  candidate takes 29.9 and 31.1. Every GPU figure above this paragraph was
  taken with JAX 0.11.1. So a GPU time names the JAX it was taken with, and
  a time claimed for the headline is taken with the pinned one.
- **Where the time is inside the operator moved with the JAX.** Alone, the
  sources as the core has them cost 3.03 ms with 0.11.1 and 0.69 with 0.12.2,
  and the numerical flux with the lift 2.01 and 1.22, while the whole
  operator went from 5.03 to 5.80. That the eight sources "cost 3.0 of the
  5.3 ms", as it says above, is a statement about JAX 0.11.1. The four
  steps of the formation deck keep their order across the two; for the
  pulse deck the component first with the products by columns went from
  4.67 ms a step to 2.78, from 2.4 times the core's step to 1.28, and the
  core's own from 1.95 to 2.17.
- **Not established.** The spread between two runs on this machine: with one
  JAX the two machines agree within 6%, and the same form was not timed
  twice with the other. Which change between 0.11.1 and 0.12.2 does it. A
  T4 or a CPU with 0.12.2 beside 0.11.1.

The files are `evidence/probe/results/gpu-NVIDIA-L4-hf-jax0.11.1-core-pieces.json`
and `gpu-NVIDIA-L4-hf-jax0.12.2-core-pieces.json`. They came from a Hugging
Face Job, 23 minutes of an L4 at $0.80 an hour; `.claude/skills/hf-runtime/`
has how.

**An A100.** Measured on 2026-12-26, on a rented Hugging Face machine (flavor
`a100-large`: an NVIDIA A100-SXM4-80GB, driver 595.112.13, on a host that
reports 96 cores of a Xeon Platinum 8275CL; Python 3.12.16). One job ran
`colab_probe.py --here` three times, one after the other on the one machine:
at commit 562522e, the branch as Milestone 3 left it, with the JAX 0.12.2 and
NumPy 2.5.3 that `requirements-core.txt` pins; at 607d97a with the JAX 0.11.1
and NumPy 2.4.6 that Colab ships, which is the core and the JAX that the T4
and the L4 above were probed with; and at 607d97a with the pinned pair.
`bench.py` is the same file at both commits and does not use the core, so in
the rows of the bars the second and the third column are two runs of one
program with one JAX. The core's files at 562522e are those of 6086de4, the
commit Milestone 3 timed on the L4 (`gates/G3-evidence.md`). `judge.py` on
each pair of files, with exit status 0 each time:

| | core of 607d97a, JAX 0.11.1 | the same core, JAX 0.12.2 | core of 562522e, JAX 0.12.2 | bar | |
| --- | --- | --- | --- | --- | --- |
| (a) JAX against NumPy, the worst of five mesh sizes | 5.7e-16 | 5.7e-16 | 5.7e-16 | 1e-12 | pass |
| (a) a batched member against itself alone | 3.2e-15 | 0 | 0 | 1e-12 | pass |
| (a) reverse against forward gradient | 2.2e-15 | 2.7e-15 | 2.7e-15 | 1e-9 | pass |
| (a) reverse gradient against differences | 1.8e-10 | 1.8e-10 | 1.8e-10 | 1e-6 | pass |
| (b) one right-hand side inside the loop, 17,216 triangles | 0.055 ms | 0.051 ms | 0.062 ms | 2.4 ms | pass |
| (c) sixteen members against one, 17,216 triangles | 14.5 times as long | 12.8 times | 12.5 times | 4 times | **fail** |
| no bar: the formation deck, seconds per step | 0.01114 | 0.01114 | 0.00624 | | |
| no bar: the pulse deck, seconds per step | 0.00055 | 0.00053 | 0.00053 | | |

- **The same verdict a third time: go, with (c) failed.** (a) and (b) pass in
  all three runs, (b) 39 to 47 times over, and sixteen members take 12.5 to
  14.5 times as long as one where the bar allows four.
- **For the probe this card is four to six times an L4, and less than that
  at the smallest mesh.** Inside the loop a right-hand side costs 6.9, 3.2,
  3.3, 3.7 and 3.6 ns per triangle at the five sizes with JAX 0.11.1, where
  the L4 took 19, 13, 15, 21 and 20 with the same JAX: 2.8, 3.9, 4.5, 5.8
  and 5.6 times faster. With the pinned JAX it is 6.9 to 7.0, 3.0 to 3.6,
  3.0 to 3.1, 3.1 and 3.0 in the two runs, which at the two largest sizes
  is 0.83 of the time with 0.11.1.
- **Batching gains on this card, and little.** Sixteen members of 17,216
  triangles go through 1.10 times the member-steps of one in a second with
  JAX 0.11.1, and 1.25 and 1.28 times with 0.12.2; sixty-four go through
  1.14, 1.30 and 1.34 times. On the T4 and the L4 the same batch lost: 0.71
  and 0.61. From 17,216 triangles up a run on this card costs 3.0 to 3.7 ns
  per triangle whatever its size, so that sixteen members are close to
  sixteen runs' work, which is how the bar failed on the other two. A single
  run on sixteen times the triangles takes 16.3 to 18.4 times as long as the
  run on 17,216, and the batch of sixteen 0.76 to 0.79 of that; in one of
  the six pairs of rows the figures are 13.5 and 0.93, and its smaller run
  is the slow row of the last bullet. Only the smallest mesh, at 6.9 ns per
  triangle, leaves this card room, and a batch with that mesh as the member
  was not run here.
- **The real core's step is 4.1 to 4.9 times faster than the L4's.**
  `python3 -m apollo estimate` ran three times for each deck in each of the
  three runs, and its three times agree to 1% or better. For the core of
  607d97a the formation step is 0.01114 s with either JAX, where the L4 took
  0.0458 with JAX 0.11.1 and 0.0519 with 0.12.2 (both above): 4.1 and 4.7
  times. For the core as it is now the step is 0.00624 s, where the L4 takes
  0.0303 (`gates/G3-evidence.md`, T306): 4.9 times. From the one core to the
  other the L4's step went to 0.58 of what it was, and this card's goes to
  0.56. The pulse deck's step is 0.00055 s with JAX 0.11.1, 3.5 times faster
  than the L4's 0.00195 with the same JAX, and 0.00053 with 0.12.2 at either
  commit.
- **On this card the JAX does not move the core's step.** It is 0.01114 s
  with both, where the L4 was 1.18 times slower with the pinned one.
- **The headline of SC-005 has not been run for on this card.** *Estimated:*
  26 to 28 minutes to 1.73 periods, about half of it compiling, where the
  headline has 41. The step the headline needed at 67,700 steps is 0.036 s,
  and this card's is 0.00624; but a run is more than its steps. The L4's
  run of this core (`gates/G3/results/T305/run-L4-jax0.12.2.json`) took
  81.0 minutes to 1.75 periods, and 75.8 to 1.73 as `gates/G3-evidence.md`
  counts its last interval. Of the 81.0, the 101,765 steps it kept are 52.8,
  at the 0.0312 s a step of its first interval. A loop with a new number of
  steps is compiled again, which took 30 s in each of the five intervals
  the record lists; *taken here, not separated in the record:* twenty
  intervals and four refused attempts each did so, 12.1 minutes, and the
  other 16.0 are the four refused attempts themselves, since the driver
  throws a refused interval's steps away and does the interval again with
  a smaller step. On the A100 a step takes 1/4.86 of the L4's, and the loop
  of the first interval took 33.0 s to compile where the L4's machine took
  26.7 (`first_loop_seconds` in the estimates of the two). With the steps,
  kept and thrown away, 4.86 times faster and every compilation 1.23 times
  slower, that run is 29 minutes to 1.75 periods, 14 of steps and 15 of
  compiling, and 28 to 1.73. The T4's run was refused three times and threw
  away 0.59 times as many steps; with its count the figure is 26. If only
  the steps that were kept went faster it would be 36. No formation run has
  been made on an A100, and SC-005 is judged on a run.
- **What that estimate says about the loop.** *Derived, not measured:* a
  loop compiled once for any number of steps would leave the A100 about 14
  minutes of the 28, and take 12 of the L4's 76. No such loop was written
  or timed.
- **The formation run on this card, measured on 2026-12-30.** The same
  flavor of machine, the same card and driver, the pinned JAX 0.12.2, the
  deck's `cfl`, and the core as Milestone 4 left it, whose loop is compiled
  once for any number of steps (T401): commit a501f36, with the files under
  `apollo/` of e0430d9. **12.9 minutes to 1.73 periods**, counted as
  `gates/G3-evidence.md` counts the L4's 75.8; 13.9 to the 1.75 periods the
  run ends at; 14.3 for the whole command, with its estimate and its one
  compilation. 101,514 steps were kept and four attempts refused, with 77
  scalings. The headline of SC-005 has 41 minutes.
  - *Where the minutes are.* A step takes 0.00627 s in the first interval,
    where the probe above had 0.00624. The five intervals after it took
    within 0.1 s of their steps at that rate, where each of the L4's
    carried 30 s of compiling. The steps that were kept are 10.6 minutes at
    that rate. The other 3.3 are in three intervals, the 18th, the 19th and
    the last, which took 25, 30 and 141 s more than their steps: *taken
    here* as the four refused attempts, which the record does not separate.
    The derivation above, about 14, was near.
  - *Against the others.* The C++ solver on one core: 827 minutes on the
    machine the threshold was set against and 560 on the faster one, each
    its seconds a step times its 60,916 steps and not a run; this is 64 and
    43 times faster. The L4's 75.8 minutes: 5.9 times, where a step of the
    first interval is 5.0 times faster than the L4's 0.0312 s and the loop
    compiled once is the rest. The T4's 291.4 and the 1,409 of four CPU
    cores: 23 and 109 times.
  - *Held to the solver's frames on the card*, since a rented machine gives
    back some tens of kB and no frame. The job stepped the core as the
    solver steps, over the window, and compared the run's six frames with
    those node by node: all within, the worst 0.8146 of the tolerance. The
    108 differences are those of Gate G3's three runs from the solver's own
    frames to 7.4e-6, 6.8e-6 and 3.2e-5 of themselves, and those three are
    7.8e-6 to 2.7e-5 from each other. At the first frame, four exact sums
    of each component under fixed signs are those of the C++ frame to
    4.4e-11 of the component's size.
    `evidence/formation/timed_window.py` is the job and its scoring, and
    `tasks.md`, "SC-005 on an A100, 2026-12-30", says what was not done.
  - *The machine.* It was there 5 s after it was asked for; cloning and
    installing took 61 s, the run 857 s, the solver's steps over the window
    67 s, at 0.0035 s a step, and the comparison 1 s. 16.6 minutes from the
    job's creation to its end: about $0.69 at the $2.50 an hour read that
    day. The card's memory in use peaked at 366 MB where the estimate named
    164, as the L4's first frame had 383 against 173 at Gate G3.
- **The reverse gradient gains less from the card than a run does.** Through
  1,000 steps it takes 3.0 to 3.1 s, where the L4 took 6.8 and the T4 10.6,
  and the forward run takes 0.24 to 0.27 s against 0.74 and 1.45. That is
  11.0 forward runs with JAX 0.11.1 and 12.8 and 12.6 with 0.12.2, where the
  L4 had 9.2 and the T4 7.3. The temporaries with checkpointing are 1,065
  and 1,071 MB, as on the other two cards, and the most memory in use on
  the card was 2,430 and 2,632 MB.
- Single precision is 1.2 to 1.3 times faster than double at 17,216
  triangles and 2.0 to 2.2 times at 1.1 million, for one right-hand side
  called singly. At 4,304 triangles the two take the same time to within 7%.
- **At the list prices of the day the A100 does more steps for a dollar
  than the L4.** *Derived from the steps above and from Hugging Face's list
  prices, not from a bill:* with the core as it is now and the pinned JAX,
  $2.50 an hour for this card and $0.80 for an L4 are 231,000 formation
  steps for a dollar against 149,000, 1.55 times.
- **Not established.** Any form of `core_pieces.py` on an A100. A run of the
  formation deck there. A batch with the core's own operator, or with the
  smallest mesh as the member. Whether another A100, Colab's among them,
  gives these figures. The spread between runs: the two runs of the probe
  with JAX 0.12.2 agree within 1.6% on eight of the ten rows of the loop,
  differ by 5% on one, and by 21% on one, 0.0513 and 0.0621 ms for a
  right-hand side with the five-stage integrator at 17,216 triangles. That
  row is the one (b) is read from in the third column.

The files are `evidence/probe/results/gpu-NVIDIA-A100-SXM4-80GB-hf-<commit>-jax<version>.json`
with a `-core-estimate.json` beside each, three pairs, and the packages each
of the two environments held, `gpu-NVIDIA-A100-SXM4-80GB-hf-jax<version>-packages.txt`.
The job was 27.6 minutes of an A100 at $2.50 an hour, $1.15 at the list
price.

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

*Accepted by the project owner on 2026-12-23, condition included.*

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
dataset recommended after a survey. The survey took two passes on 2026-12-23.
The first could open one family of papers. The second, after the owner allowed
five more hosts, read the long-cylinder sources this section first listed as
unopened. One of them, a thesis, is a scan with no text layer; it was read by
OCR, and every number and phrase quoted from it below was then checked against
the page image.

### What was read

| Source | Kind | What it offers | How it matches the model | Read |
| --- | --- | --- | --- | --- |
| The computation of Hugrass, Jones and Phillips, as reproduced in McKenna, Los Alamos report LA-8516-MS (1980), Figs. 4–5 | code-to-code | The depth of the axial-field well against time, ΔB_z(t), and the rotating field's line pattern at four times, for B_ω = 30 G (partial penetration, to 15 µs) and 160 G (complete, to 4 µs) | An infinitely long column in the r–θ plane with stationary ions and the Hall and resistive terms: a subset of Apollo's model. Its density, 1e20 m⁻³, and its ω, 5e6 s⁻¹, are **the shipped formation deck's own**; its radius is 2.5 cm against 3.0 | in full |
| STX — Miller, PhD thesis, University of Washington (2001) | experiment | A 24-coil internal probe. RMF amplitude against time at seven radii (Figs. 5.5–5.6); B_z, B_θ, B_r and density against radius at 300 µs (5.13); penetration radius against time (5.14); profile histories (5.15, 5.25); scans of bias field, fill pressure and RMF amplitude (6.13–6.25). Stated uncertainties: ±5 G on the axial field, ±3 G on the rotating field, 25 % on the interferometer's density. **Its own resistivity**, and that of a two-dimensional simulation matched to it | Fully ionized deuterium, 2 m long and 0.2 m in radius, 25 G at 350 kHz, 100 G bias, peak density 5e18 m⁻³, 60 eV. A long cylinder — but the standard shot starts from a pre-formed FRC, the density profile is derived from the probe and not measured, and the thesis itself finds that a two-dimensional model stops describing the shot once the flux has built up | abstract, contents and figure list; by OCR the theory chapter and the sections on probe uncertainty, the standard shot, the comparison with simulation, plasma resistivity and the scans; six figure pages. A 184-page scan, **not read through** |
| TCS — Hoffman et al., IAEA Fusion Energy Conference 2002, EX/P2-15 | experiment | B_z and rotating-field amplitude against radius from a 31-coil probe, with an analytic model's curves (Fig. 3); time traces of one pulse (Fig. 2); inferred resistivity against density (Fig. 4) | Flux-conserver radius 0.47 m, 64 G at 80 kHz, sustained for milliseconds. No error bars; the scatter of repeated points is visible. The gas is not stated in this paper | in full |
| RMFv2 thruster — Sercel, Gill and Jorns (2023); Gill, Sercel and Jorns (2024) | experiment | Induced current density on an r–z plane against time, total induced current, antenna current with and without plasma, density and temperature against time. Scatter stated for the field data; an assumed 50 % on density and temperature | A conical xenon thruster that ionizes its propellant during the pulse and ejects a plasmoid. One caption gives a 120 G bias where two conference versions of what appears to be the same case give 180 G | in full. The figshare page of its raw data answered automated requests with an empty reply; that was not pursued |
| Rotamak — McKenna, Figs. 9–12 | experiment | Field profiles against radius and along the axis at several times (Figs. 9–10); rotating-field amplitude against radius, with plasma over vacuum (Fig. 12) | A sphere, in argon | in full |

For the time when kinetic effects enter the plan: Belova and Davidson, IAEA
Fusion Energy Conference 2008, IC/P4-3, report three-dimensional hybrid
simulations of RMF in an FRC. Abstract and captions read only.

### What the published computation says about the shipped deck

`evidence/calibration/penetration_parameter.py` — arithmetic on the report's
numbers and the deck's preamble, no simulation. Result:
`evidence/calibration/results/penetration.json`.

The report states the condition for complete penetration as
(ν_ei/ω_ce)(R/δ) < 1 (its Eq. 12), with "the electron cyclotron frequency
calculated with respect to the rotating field", and gives that parameter for
its two cases: 1.7 at 30 G and 0.3 at 160 G. The 1.7 implies a resistivity of
5.2e-5 Ω·m, with which the 160 G case comes to 0.32;
the report's own Eq. (13), with ln Λ = 10, gives 1.64 and 0.31. The largest
well the column can carry, μ0 n e ω R²/2, comes to 315 G, and both figures draw
their dashed maximum just above the 300 G tick. Three routes reach the same
numbers, which is the check that the scan was read correctly. In the notation
of `docs/rmf-frc-model-assessment.md` the two cases are γ/λ = 0.59 (partial)
and 3.1 (complete).

Read off the scan by eye, not yet digitized: at 30 G the well levels off near
220 G by 14 µs, about 0.7 of the maximum; at 160 G it reaches the maximum at
about 1.5 µs, overshoots by a few per cent and settles.

For the shipped formation deck the parameter is 0.38 — γ = 62.4, λ = 23.8,
γ/λ = 2.63; the assessment carries 62.5, 23.8 and 2.63. That is the
complete-penetration side, near the published 160 G case, which penetrates
fully in about 1.5 µs: a little over one RMF period.

Two consequences.

- The assessment took ω_ce in the rotating field on the strength of an
  abstract, and records that the threshold "could not be sourced at all". The
  first now rests on two full texts. For the second there are two sources for
  the inequality — the STX thesis has it as "penetration tends to occur for
  γ > λ" — and one computed case on each side of it. That is not a
  sharper coefficient: nothing between 0.59 and 3.1 is published in either. A
  dated note in the assessment's §3.2 says so.
- The shipped run dies at 1.73 periods (known-issues §19). If the deck behaves
  as the published case does, its penetration transient lies inside those 1.73
  periods, and the early window of the speed gate (`spec.md`, assumption 3)
  holds the part of the run a calibration needs. That is a hypothesis: the
  deck has an antenna at 3.6 cm with a 30 ns rise where the published column
  has a field applied suddenly at its edge. T305 reads the C++ frames anyway,
  and is where it is checked.

### Recommendation

In this order:

1. **Closed forms**, which need no data: the vacuum antenna field (already
   tested for the C++), the resistive skin depth, and the rigid-rotor
   full-penetration current j_θ = −n e ω r / [1 + 2 (n e η / B_ω)²] (Sercel et
   al., eq. 2).
2. **The published computation, as an inverse problem with a published
   answer.** Set the model up as the report's column — uniform density, 7 eV,
   driven at its edge — digitize ΔB_z(t) from Fig. 4, and fit the resistivity.
   The answer is known beforehand, 5.2e-5 Ω·m, and the 160 G history of Fig. 5
   is then predicted with nothing left to adjust. It costs 3 to 12 RMF periods
   and tests the fit on RMF physics before an experiment's unknowns enter.
   Two things to expect. Apollo carries more physics than that computation —
   electron inertia, pressure, mobile ions, a reduced speed of light — so the
   two should agree only where those are small, and where they do not, which
   term is responsible is itself a result. And the column is driven at its
   edge: the shipped edge-driven boundary has a known defect (known-issues
   §13), so this step includes writing that boundary correctly.
3. **The experiment: the flux build-up of the STX standard shot** (shot 4957
   in the thesis's chapter 5). The RMF comes on at 100 µs and the flux builds
   until about 300 µs; fit the penetration history over that window (Figs.
   5.5–5.6, 5.14) and check the profile at 300 µs (Fig. 5.13). What is fitted
   is an *effective* resistivity, and **the thesis says what it should come
   to**: its energy balance gives 130 µΩ·m for the build-up, as an upper
   bound, and the two-dimensional resistive-MHD simulation that was matched to
   the same build-up used 112. It puts the classical value at 1.6. So this,
   too, is an inverse problem with an answer in print — and a two-dimensional
   precedent.

   The thesis is as clear about where a two-dimensional model stops. After
   300 µs it measures 20 µΩ·m, and with that value its simulation "predicts a
   much higher density and field equilibrium" than observed; it suggests the
   cause is axial flows that screen the RMF, which no r–θ model contains. The
   window therefore ends at 300 µs, and that is fixed here, before any fit.

   The prediction test is the thesis's RMF-amplitude scan (Figs. 6.24–6.25);
   there is little else, because the machine ran "at essentially only a single
   point in parameter space". Expect the test to be hard: the thesis reports
   that the RMF's penetration depth and profile were independent of what was
   scanned, the amplitude included, and offers axial flows as the explanation.
   A model that fails that test has found its own limit, and the result says
   so.
4. **TCS Fig. 3** as a second device, in dimensionless form, if time allows.
   The RMFv2 thruster is not recommended as a first target.

Step 2 is where it is found out cheaply whether the model reproduces RMF
penetration at all. If it cannot be made to, a fit to an experiment would be
absorbing a model error of unknown size, and the report has to lead with that.

Where the experiment sits: with the thesis's build-up resistivities the
penetration parameter of STX comes to 0.80–0.86, and the field is observed to
penetrate partially. With the 20 µΩ·m of the decay phase it comes to 0.34,
which in a uniform column would penetrate completely; in the experiment it
does not. Both numbers put the experiment's peak density into a formula for a
uniform column, so they are orders of magnitude and no more — but the second
is the thesis's own point, in one number.

Five cautions.

- **The experimental fit is the least certain item in the month.** The
  build-up is 70 RMF periods in a column 0.2 m in radius; the formation deck
  is 20 periods in one of 0.03 m. What such a run costs in the new core is not
  known, and a fit needs many of them. Step 2 costs 3 to 12 periods in a
  column of 0.025 m.
- The standard shot starts from a pre-formed FRC, not a uniform column, and
  its density profile is derived from the probe under two assumptions
  (electrons co-rotating where the RMF has penetrated, and a uniform electron
  temperature). The thesis does not know whether its high build-up resistivity
  comes from continuing ionization or from the dynamics; a fitted number
  cannot tell either.
- The thesis has still not been read through, and what was read came through
  OCR of a scan. Every number taken from it into a fit is checked against the
  page image first, as the ones quoted here were.
- Every target here is digitized from a scan. Each is digitized twice,
  independently, and the difference is carried as part of the uncertainty.
- Sources are cited, not copied. No page image and no PDF goes into the
  repository — only digitized values with their provenance. The thesis is
  under its author's copyright.

*Accepted by the project owner on 2026-12-23: these targets, in this order,
and the step they add under SC-007.* Tasks T404 and T405 follow from it;
nothing before Milestone 4 does. The cautions stand. What was accepted is the
choice of targets, not a finding that the experimental fit can be afforded:
T405 still opens with a cost estimate.

## 10. Thresholds proposed for the specification

*Both accepted by the project owner on 2026-12-23.*

The two criteria whose threshold `spec.md` had left open — until this document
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
  and memory. §6. *Measured on a T4 and on an L4 on 2026-12-24 (§6), with
  where the real core's cost goes on each, and with `apollo estimate` scored
  against runs of the pulse deck on both. Still not established: any of it
  on an A100; why an array put together along its last index costs what it
  does on the L4, and a product with a small matrix what it does on the T4;
  the estimate against a run of the formation deck on a GPU, and its memory
  against the card's own count; what the faster forms of the operator do to
  the gradient's cost and to a batch.*
  *An A100 was probed on 2026-12-26 (§6, "An A100"): speed, float64, the
  batch, the gradient's cost and memory, and the core's step. Still not
  established there: the faster forms of the operator, and a run of the
  formation deck.*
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
  plugin; the notebook prints what it finds). *Seen on 2026-12-24 on a T4
  machine and on an L4 machine: JAX 0.11.1, NumPy 2.4.6, Python 3.13.18,
  driver 580.82.07. Which CUDA plugin they carry was not looked at.*
- The STX thesis beyond the parts listed in §9.
- The raw field data of the RMFv2 thruster: the figshare page did not answer
  an automated request.
- Whether the edge-driven column of §9 can be run stably in the new core. The
  C++ boundary for it has a known defect (known-issues §13).
- What a run of the STX build-up costs — 70 RMF periods in a column 0.2 m in
  radius — and so whether the experimental fit fits in the month.
- Whether the formation deck's penetration transient is complete by 1.73
  periods (§9).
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
(2023), and Gill, Sercel and Jorns, 33, 015006 (2024), both read in full.
K. F. McKenna, "The RMF Concept: A Rotating-Magnetic-Field Technique for
Driving Steady Plasma Currents in Compact Toroid Devices", Los Alamos
Scientific Laboratory report LA-8516-MS (September 1980), OSTI 5041035; its
Figs. 4 and 5 are taken from W. N. Hugrass, I. R. Jones and M. G. R. Phillips,
Flinders University report FUPH-R-154 (1979), which was not seen. A. L. Hoffman
et al., "Formation and Steady State Maintenance of FRCs Using Rotating Magnetic
Field Current Drive", IAEA Fusion Energy Conference 2002, EX/P2-15. K. E.
Miller, "The Star Thrust Experiment, Rotating Magnetic Field Current Drive in
the Field Reversed Configuration", PhD dissertation, University of Washington
(2001), ResearchWorks handle 1773/9996. E. V. Belova and R. C. Davidson,
"Simulation Studies of Field-Reversed Configurations with Rotating Magnetic
Field Current Drive", IAEA Fusion Energy Conference 2008, IC/P4-3. How much of
each was read is in §9.
