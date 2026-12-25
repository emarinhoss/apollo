# The comparison window of T305, and how it is fixed

Written on 2026-12-25 at 06:05 UTC, when the C++ solver had two frames at both
of its steps and no frame of the new core had been compared with any of them.

**The tolerance**: for each component at each frame, twice the largest
difference between the solver's frame at the deck's step and its frame at half
of it (`apollo/verify/formation.py`). The two codes share the operator to
round-off, so inside the window they differ by their time integration. The
solver's is of second order: its error is 4/3 of that difference. The core's is
of fourth order. Twice leaves half as much again. It rests on the second order,
which three short runs, at the step, half and a quarter of it, have to show
before the window is made. If they do not, the window is not made and the owner
is told.

**The end**: frame 6, half an RMF period, or the frame before the first at which

- a density or a pressure of the solver is below a floor of its deck, or
- that difference is above a tenth of half the range of any component: from
  there on the solver's own step decides what the frame shows.

Six and not more, because a frame at half the step takes over an hour on a core.

## The order of the solver, checked

06:27 UTC, before the window is made. Three runs of `cpp_frames.py --part 8
--until 2`, at the deck's step, half and a quarter of it, to 0.25 of the first
output interval (`gates/G3/results/T305/solver-order.json`). The difference
between the first two over that between the last two, over the 18 components:
3.96 to 4.14 at the first frame and 3.39 to 4.31 at the second. Second order
gives 4. At the least of them, 3.39, the error is 1.42 times the difference
that the tolerance takes twice.

## The window

11:01 UTC. Both runs have the frames 1 to 6 (`gates/G3/results/T305/solver.json`).
Every density and pressure of the solver is at least 48 times its floor. The
largest difference between its two steps is in E_z: 8.3, 2.9, 2.6, 0.95, 0.31 %
of half the range at frames 1 to 5 and less at frame 6; the next largest is
2.9 %. So neither condition ends the window early, and it is frames 1 to 6:
`window.json`. No frame of the new core has been compared with any of these.
