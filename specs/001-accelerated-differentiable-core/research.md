# Research — specification 001

| | |
| --- | --- |
| **Status** | Investigation complete. The GPU measurement of §6 was taken on 2026-12-24 on a Colab T4, the one GPU Colab would grant that day: (a) and (b) pass and (c) fails, which the rule fixed in advance reads as go. The owner accepted the recommendation of §8 and the thresholds of §10 on 2026-12-23, and the calibration targets of §9 later the same day |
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
   *Measured on 2026-12-24, on a Colab T4:* the same answers as on the CPU to
   round-off, a right-hand side in 0.57 ms where the bar allows 2.4, and no
   gain from batching, because one run already fills that card. The real core
   is another matter: its formation step takes 0.147 s there, four times what
   the headline of SC-005 needs (§6).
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

**The result, 2026-12-24: go, with (c) failed.** One GPU could be had that
day: a Tesla T4 on Colab (driver 580.82.07, 15 GB), with the JAX 0.11.1 that
Colab ships, which saw the card with nothing installed. An L4 and an A100 were
each asked for seven times between 16:34 and 18:39 UTC while no other GPU was
held, and a G4 once, and Colab answered every one of those requests with HTTP
503 after 30 seconds, while it granted a T4 in 3
(`evidence/probe/results/colab-requests-2026-12-24.txt`). The run was made
from a session with no browser by `evidence/probe/colab_probe.py`, which does
the notebook's steps, at commit 5672ce7. `python3 judge.py
results/gpu-Tesla-T4.json results/gpu-Tesla-T4-core-estimate.json` reads the
bars off the file:

| | on the T4 | bar | |
| --- | --- | --- | --- |
| (a) JAX against NumPy, the worst of five mesh sizes | 4.8e-16 | 1e-12 | pass |
| (a) a batched member against itself alone | 0 | 1e-12 | pass |
| (a) reverse against forward gradient | 2.8e-15 | 1e-9 | pass |
| (a) reverse gradient against differences | 1.8e-10 | 1e-6 | pass |
| (b) one right-hand side inside the loop, 17,216 triangles | 0.567 ms | 2.4 ms | pass |
| (c) sixteen members against one, 17,216 triangles | 22.5 times as long | 4 times | **fail** |

By the rule above that is (a) with (b) only: go, and batched throughput becomes
a measured-optimisation task (T503).

What the same file says about (c), and what it does not:

- **One run already fills a T4.** Inside the loop a right-hand side costs 34,
  33, 38, 39 and 41 ns per triangle at 4,304, 17,216, 68,864, 275,456 and
  1,101,824 triangles. The fixed cost per kernel launch that this section
  expected to dominate the small sizes is not seen: the cost is in proportion
  to the work from the smallest mesh up. Sixteen members are then sixteen
  runs' work on a card with no idle share, and took the time of 22.5 runs;
  sixty-four took the time of 91. Batching multiplies this card's throughput
  by 0.71.
- **Whether a larger card has room is not measured.** Nothing here says that
  (c) passes on an L4 or an A100, and nothing says that it fails.
- Single precision is 3.1 times faster than double at 17,216 triangles and 3.6
  times at 1.1 million on this card, for one right-hand side called singly.
  Why it is that, and neither more nor less, was not measured.
- The reverse gradient through 1,000 steps costs 7.3 forward runs and 1,057 MB
  of temporaries with checkpointing. The most memory in use on the card at any
  time in the benchmark, as JAX reports it, was 2,496 MB.

**The number without a bar, which matters more.** The same session timed the
real core with `python3 -m apollo estimate`, three times for each deck. The
command takes its time per step inside the compiled loop a run uses; no run on
a GPU has yet been timed against it (`gates/G2.md` §7).

| | seconds per step | one right-hand side, at ten a step | against the probe |
| --- | --- | --- | --- |
| formation deck: two-fluid, 11,989 triangles, 647,406 unknowns | 0.1467 (0.1462 to 0.1480) | 14.7 ms, 22.7 ns per unknown | 16.5 times the probe's 1.37 ns per unknown at 17,216 triangles. One CPU core: 2.5 to 2.9 times |
| pulse deck: Maxwell, 4,304 triangles | 0.0112 | 1.12 ms | 7.6 times the probe's 0.146 ms on the same mesh. One CPU core: 2.5 times |

- **The formation run to 1.73 periods, 67,700 steps, would take 2.76 hours on
  this card.** That is 5.0 times faster than the 13.8 hours of §2, where SC-005
  asks for 20: the headline needs 0.036 s per step and the T4 takes 4.0 times
  that, or 2.0 times if the step can be doubled (`gates/G1.md` §5).
- **A GPU does not keep the proportion a CPU shows.** `gates/G1.md` §5 warned
  that the probe could pass and the headline stay out of reach, and gave 9 to
  11 ms for the real right-hand side on a card that just cleared the bar, if
  the GPU kept the CPU's proportion between the real operator and the probe's.
  The T4 clears the bar four times over and the real right-hand side costs
  14.7 ms: 26 times the probe's 0.567 ms, where one CPU core shows 3.9 to 4.6.
  *Estimated:* at the CPU's proportion the T4 would take 2.2 to 2.6 ms, a step
  of 0.022 to 0.026 s, which is inside the 0.036 the headline needs.
- **So the distance to the headline is in the core's operator on a GPU before
  it is in the card.** Where that factor of about six goes has not been
  measured. It is what T305 and T306 have to find.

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
  and memory. §6. *Measured on a T4 on 2026-12-24 (§6). Still not established:
  any of it on an L4 or an A100; whether batching gains on a card that one run
  does not fill; where the real core's cost on a GPU goes; and how good
  `apollo estimate` is on a GPU, where no run has been timed against it.*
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
  machine: JAX 0.11.1, NumPy 2.4.6, Python 3.13.18, driver 580.82.07. Which
  CUDA plugin it carries was not looked at.*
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
