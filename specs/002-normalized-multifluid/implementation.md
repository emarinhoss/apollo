# Specification 002: what was built

Written on 2026-12-31, after the gate. `analysis.md` says why and what it is
worth (its section 11 is the verdict), `plan.md` what was decided, `tasks.md`
what each task had to show and what its review found, `notes/N01.md` to
`N08.md` what each task did. This file is the description of the result for
someone who uses or changes it.

The source of the units is U. Shumlak, "Extensible Normalization for
Multi-Species Plasma Models", technical note, 8 July 2016.

## In one paragraph

A configuration of a two-fluid case may carry reference values. With them the
core computes in the units those values make, which are the note's; without
them nothing is different, bit for bit. The physics parts, the limiter and the
state (mass density) are unchanged: the note's equations are the core's own
with mu0 = 1, a species' mass A, its charge Z L/delta_p, and epsilon0 =
(V_A/c0)^2. Frames, `.vtu` files and the values of parameters are in SI
whatever the core computed in.

## The units

From `n0` [1/m3], `B0` [T], `L` [m], a proton mass and an elementary charge:

| | |
| --- | --- |
| speed | V_A = B0/sqrt(mu0 m_p n0) |
| time | tau = L/V_A |
| pressure, energy density | p0 = B0^2/mu0 |
| electric field | V_A B0 |
| mass density, the core's state | m_p n0 |
| phi, psi | B0, V_A B0 |
| resistivity | mu0 V_A L, so that its value is one over a Lundquist number |
| delta_p | sqrt(m_p/(mu0 e^2 n0)), and L/delta_p = omega_c tau |

## A configuration

Two optional keys (`apollo/config/schema.py`):

```json
"references": {"n0": 1e20, "B0": 50e-4, "L": 0.030,
               "proton_mass": 1.67e-27, "elementary_charge": 1.6e-19},
"units": "normalized"
```

| `units` | `references` | the numbers of the configuration are in | the core computes in |
| --- | --- | --- | --- |
| absent or `"SI"` | absent | SI | SI, as before this specification |
| absent or `"SI"` | given | SI | the note's units |
| `"normalized"` | given | the note's units; initial expressions in x/L | the note's units |
| `"normalized"` | absent | refused | |

The two constants default to 1.67262192369e-27 and 1.602176634e-19. Keys left
out stay out of the canonical dictionary, so every configuration that existed
before hashes as it did (`apollo/tests/configuration_hashes.json`, and a test
that holds the 29 kept configurations and T404's two to it).

Only a system of two fluids and Maxwell takes `references`; any other, and any
kind of block or key that `apollo/config/units.py` has no unit for, is refused
by name.

## A deck

`references.json` in a deck's folder gives every deck there its reference
values; the converter (`apollo/config/deck.py`) reads it when it is there. The
`.pin` files are not edited. Seven folders under
`examples/unstructuredDG/multifluid/rmf_frc/` have one, all with n0 = 1e20,
B0 = 50e-4, L = 0.030 and the decks' own constants, 1.67e-27 and 1.6e-19, with
which their ions have Z = 1 and A = 1. A test holds each file to the preamble
of every deck beside it.

**The configurations kept beside the decks (`X.json`) stay in SI**, byte for
byte: specification 001's evidence reads them and records their hashes. So
`X.pin` is computed in the note's units and the `X.json` beside it in SI. The
frames of both are in SI; their hashes differ, and neither resumes a run of
the other.

## Commands

```bash
R=examples/unstructuredDG/multifluid/rmf_frc/phase3/03-formation
python3 -m apollo.config.deck $R/formation.pin > /tmp/formation.json
python3 -m apollo.config.units /tmp/formation.json
python3 -m apollo.verify.units --only 03-formation
python3 -m apollo.verify.units                     # all 27 cases, about a minute on four cores
```

The second prints, for the formation deck (run on 2026-12-31):

```
frc2d: n0 = 1e+20 /m3, B0 = 0.005 T, L = 0.03 m, m_p = 1.67e-27 kg, e = 1.6e-19 C
    V_A = 1.091e+04 m/s   tau = 2.749e-06 s   delta_p = 0.02278 m   L/delta_p = 1.317   p0 = 19.89 Pa
    the speed of light: V_A/c = 3.641e-05   omega_p tau = 3.617e+04   (V_A/c)^2 = 1.325e-09
    c0 = 3e+06 m/s: V_A/c = 0.003638   omega_p tau = 361.9   (V_A/c)^2 = 1.324e-05
    eulerElc: A = 0.0005447   Z = -1
    eulerIon: A = 1   Z = 1
    Lundquist number = 82.29
```

`python3 -m apollo.config.units FILE --write-normalized OUT` writes the same
case with `units: "normalized"`, for a configuration whose initial condition
is uniform, and refuses any other by name: expressions in x and y cannot be
divided like numbers.

## Where it is in the code

| file | what it holds |
| --- | --- |
| `apollo/config/schema.py` | `References`, and `units` and `references` of a `Configuration` |
| `apollo/config/units.py` | `Units`; `table`, the unit of every key of every block; `normalized`, `in_si`, `written_normalized`; `numbers` |
| `apollo/config/problem.py` | `build` with `references`: the mesh over L, the numbers over their units, the initial state evaluated as written and divided; `Problem.units`, `Problem.outside`, `Problem.mesh_in_si`; `in_si` |
| `apollo/core/driver.py` | `Outside`, and `run(..., outside=)`: frames in SI, and the run going on from what a frame holds |
| `apollo/io/frames.py` | `resume(..., outside=)` |
| `apollo/config/parameters.py` | values given and taken in SI on a problem with `references` |
| `apollo/config/deck.py` | `references.json` |
| `apollo/verify/units.py` | the comparison with SI, 27 cases |
| `apollo/verify/column.py`, `column_fit.py`, `decks.py`, `costs.py` | readers of frames built with `in_si`; `column_fit fit --references` |
| `apollo/tests/test_units.py` | 32 tests; with `test_config`, `test_io`, `test_runs`, `test_problem` what this specification added to the suite, 295 to 341 |

No file under `src/`, `apollo/core/physics/` or `apollo/core/limiter.py` was
changed, and no `.pin`.

## Three rules for whoever changes it

1. **With `references`, `Problem.mesh`, `disc`, `system`, `u0` and `loop` are
   in the note's units; frames and parameters are in SI.** Whoever reads
   frames builds the problem from `problem.in_si(configuration)`. Mixing the
   two gives numbers that look like results: a well of -53,173 G where 1.1e-7
   belongs, in the review that found it.
2. **A run with `references` goes to SI and back at every output time**,
   whether or not anyone restarts, so that a resumed run is the straight one
   bit for bit. It differs from the same run without `references` in the last
   digits for that reason and for the units' own round-off.
3. **A new kind of block or a new key needs its unit in `units.table`**, or a
   configuration with `references` that has it is refused. `test_units` holds
   the table to the schema.

## What was measured

| | result | where |
| --- | --- | --- |
| one right-hand side, with `references` against SI, 27 cases | worst 1.5e-14 of the largest value; bar 1e-12 | `evidence/results/references.txt` |
| without `references`: mesh, state, operator, right-hand side of 29 configurations and the column | the same bits as before | `evidence/results/bits.txt` |
| frames against the SI run, 4 x 65 steps | 1.2e-13 of each component's largest value in the run; bar 1e-11 | `notes/N04.md` |
| a run resumed after frame 2 | the straight run, bit for bit | `notes/N04.md` |
| the column to 15 us, 58,320 steps | wells within 1.3e-11 G; 0.2 G would have stopped the task | `evidence/results/whole-run.txt` |
| a derivative with `references` against without | 6.2e-12 for the resistivity; bar 1e-9 | `notes/N07.md` |
| T404's fit with `references`, on an L4 | 5.0289733302096e-5 against the stored 5.0289733302111e-5 ohm m: 2.4e-11 of the stored sigma | `evidence/results/fit-with-references.txt` |
| the 29 decks against the C++ solver | the line of specification 001's Gate G2 | `evidence/results/gate-checks-2026-12-31.txt` |
| `gate_g1` to `gate_g4 --check`, on this branch and on a trial merge | the evidence is reproduced | the same file |

Every mutation the tasks name was applied and seen to fail, with more of the
implementation's own and five of the review's; each is in the notes or in
`tasks.md` with the line it failed on.

## What is not done

- **The merge with `claude/confident-ptolemy-3rpz92`.** It has three
  conflicts, and two defects that appear only once the branches meet: a sweep
  of a configuration with `references`, and `parameters.written` on a
  configuration written normalized. Both are described in
  `gates/G4/review/merge-002/README.md` on that branch.
- **Number density as the state**, which the note has and the core does not.
  `analysis.md` section 5 measured that it changes no number.
- **The note's reduced models**, and anything that removes the stiffness of
  the speed of light: `analysis.md` section 11.
- **Single precision.** Not tried; the core refuses anything but float64.
- Of the stored sigma of T404's fit, only the fit's own part was made again
  with `references`; the parts of the mesh and of the digitization were not.
