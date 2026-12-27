# The open actions of Gate G3, closed before T401

Results: `gates/G4/results/`. Programs: `gates/G3/review/planted.py`,
`edge_again.py`, `gates/G4/mutate.py`. Nothing here changes what a run computes.

**1. A test for each of the eight planted defects.** `planted.py` in clean clones
of `0866833`, solver built: all 33 seen, the control unseen (`planted.json`; three
clones at once, each with a share of the names). In the modules it names:
`test_limiter` (the margin of a thousandth of the mean; a limited run is refused
where the limited loop goes wrong, at t = 0.11 where the unlimited one does at
0.02), `test_driver` (a stiff frame that one step throws below zero and two do
not), `test_formation` (another initial state; 1e-13 on a right-hand side),
`test_independence` (each position of a batch; the start of the loop beside
itself), `test_estimate` (the loops it times come from `frame_loop`).
The program replaces text of the code it was written for: it runs on the commits
before T401 changed the loop.

**2. The plasma-edge record says what made it.** `edge.py table` writes the
provenance the frames carry, the first and the last date, and refuses frames made
by two commits, devices or versions. Mutation, the commit left out: seen. The runs
made again: see the end of `notes/T304.md`.

**3. A test runs the notebook** (`test_notebook`, 2 tests), by
`gates/G3/review/notebook.py`: on the CPU 1045 steps and a zip of four files are
left; with a GPU asked for and none there, neither, and the cells stop. Mutation,
the case misspelt in the run cell: seen.

**4. FR-009's bound** is ten times the largest of at least three measures of what
rounding does, each a whole run through the driver. `independence.bound` refuses
fewer, and `held` refuses measures taken by another route.

| case, steps | rounding, largest of 3 | the bound | CPU against T4 | of the bound |
| --- | --- | --- | --- | --- |
| pulse, 105 | 3.4e-15 | 3.4e-14 | 3.5e-15 | 0.10 |
| vortex, 17 | 4.6e-15 | 4.6e-14 | 4.2e-15 | 0.09 |
| vortex at P3, 14 | 6.7e-15 | 6.7e-14 | 1.0e-14 | 0.15 |
| formation, 33 | 5.7e-14 | 5.7e-13 | 5.3e-14 | 0.09 |
| formation, 327 | 4.8e-13 | 4.8e-12 | 3.3e-13 | 0.07 |
| gap, 145 | 9.8e-4 | 9.8e-3 | 9.1e-4 | 0.09 |

`python3 -m apollo.verify.independence bound MEASURES COMPARED`, exit status 0. The
batches of T302, up to 8.4e-10 on the gap deck, are inside it too. The mutation of
`tasks.md`, twice the smallest measure whatever its route, is 2.4e-13 for the
formation deck over 327 steps, and 3.3e-13 is outside.
