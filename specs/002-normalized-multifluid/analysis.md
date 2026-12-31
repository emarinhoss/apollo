# A normalized two-fluid model for Apollo: the analysis

Written on 2026-12-28. This is the analysis that comes before any plan. Nothing
under `apollo/` or `src/` was changed for it.

The source is U. Shumlak, "Extensible Normalization for Multi-Species Plasma
Models", technical note, 8 July 2016 (18 pages, equations 1 to 73). It is cited
here and not copied; equation numbers in brackets are the note's.

Every number below was produced by `evidence/units.py` in this folder, on the
core at commit `65f08b7`, and
is kept in `evidence/results/`:

```bash
python3 specs/002-normalized-multifluid/evidence/units.py numbers    # 2 s
python3 specs/002-normalized-multifluid/evidence/units.py decks      # 70 s
python3 specs/002-normalized-multifluid/evidence/units.py limiter    # 2 s
python3 specs/002-normalized-multifluid/evidence/units.py run --end 2e-7 --frames 4   # 2 min
```

## 1. What was asked for

The owner's answers on 2026-12-28, which this analysis is held to:

- **Purpose**: conditioning, and of that the thresholds of the limiter and of
  the positivity test, stated in normalized units.
- **Scope**: configurations, the converter from `.pin` decks, and the frames. A
  configuration is either SI with declared reference values or already
  normalized.
- **Reference values**: B0 is the rotating field, L the column's radius, n0 the
  column's density. A scan declares one set for all its runs.
- **State**: the number density of each species, as in the note, in place of
  the mass density.
- **Order of work**: analysis and plan now; implementation after Milestone 4's
  gate, replacing the mass-density parts.
- **Done** means: every two-fluid deck the converter accepts yields a normalized
  configuration whose right-hand side matches the SI one, and frames read back
  in SI.

## 2. The findings, shortest first

1. **The note's multi-fluid system is the system the core already solves.**
   Written in the note's units, with the core's own parts and nothing else
   changed, one right-hand side agrees with the SI one to 1.3e-14 of its
   largest value on the column and on all 25 shipped two-fluid decks that have
   a plasma (section 4).
2. **So is the note's system with number density as the state.** The note's
   equations (13), (25), (26), written as new parts for this measurement, agree
   with the SI right-hand side to the same 1.3e-14 on the same 26 cases. The
   two states differ by a division by A_a, a constant per species
   (section 5).
3. **The limiter's and the positivity test's thresholds are already ratios.**
   `limiter.FRACTION` is 1e-3 of the element's own mean, and the refusals are
   tests of sign and of finiteness. On a state made to trigger it, the limiter
   acted 180 times on the same 90 of 629 elements in SI, in the note's units
   and in the note's variables, and the results agree to 5e-14. **The purpose
   the owner named is therefore not served by normalizing: there is no
   absolute threshold in the core to restate** (section 6).
4. **Nothing in double precision changes.** The column at 30 G, run for 1040
   steps in SI and in the note's variables, takes the same steps of the same
   size and ends 3.8e-13 apart, 2e-12 G in B_z (section 7).
5. **With B0 the rotating field, the state is not of order one.** The column's
   pressure is 15.7, its energy 1566 (its gamma is 1.01), its axial field 5.3
   and its speed of light 458 (section 3).
6. **A deck does not say its reference values, and its constants are not the
   note's.** n0, B0 and L have to be declared beside a deck; and the shipped
   decks have `Q = 1.6e-19` and `MP = 1.67e-27`, so that their ions come out
   with Z = 0.9986 and A = 0.9984 (section 8).

What normalization does give, then, is not numerical: a case stated by a few
dimensionless numbers, the reduced speed of light as one declared number, and
frames whose 1 means something. Whether that is worth replacing the fluid
parts for is the decision in section 10.

**Measured since.** Dated lines like these were appended by the tasks; the text
above them is as it was written on 2026-12-28. They are in sections 4, 7 and 8.

## 3. The note, checked against its pages

The equations this work started from were a transcription. All 18 pages were
read on 2026-12-28 and every equation used here was compared. The model:

- Reference values n0, B0, L; the proton's mass m_p and the elementary charge
  e. v0 = V_A = B0/sqrt(mu0 m_p n0), tau = L/V_A, E0 = v0 B0 (4),
  p0 = m_p n0 v0^2 = B0^2/mu0 (16). A_a = m_a/m_p, Z_a = q_a/e.
- omega_c tau = omega_p L/c = L/delta_p (22), and
  (L/delta_p)^2/(omega_p tau)^2 = (V_A/c)^2.
- (13) dn_a/dt + div(n_a v_a) = 0
- (25) d(n_a v_a)/dt + div(n_a v_a v_a) + grad p_a / A_a
  = (L/delta_p)(Z_a/A_a) n_a (E + v_a x B)
- (26) d eps_a/dt + div((eps_a + p_a) v_a) = (L/delta_p) Z_a n_a v_a . E,
  with (21) eps_a = p_a/(gamma - 1) + A_a n_a v_a^2 / 2
- (23) -(V_A/c)^2 dE/dt + curl B = (L/delta_p) j, with (69) j = sum Z_a n_a v_a
- (9) dB/dt + curl E = 0
- (24) (1/(omega_p tau)^2)(L/delta_p) div E = rho_c, with (70)
  rho_c = sum Z_a n_a

The transcription was right in every equation. Four places in the note itself
are slips, none of them in an equation used here:

| where | as printed | what it has to be |
| --- | --- | --- |
| (5) | v0 = tau/L = V_A | v0 = L/tau, as the note's own table on page 12 has it |
| (72) | an electron pressure equation with Z_a n_a on its right side | Z_e n_e, that is -n_e |
| (73) | j = rho_c v - e n_e w_e | no e: the equation is normalized, and (42) gives -n_e w_e |
| table, page 12 | f_a = f~_a n0 | a distribution function has n0/v0^3; the kinetic model is not used here |

The note leaves out collisions and reactions and takes the pressure as
isotropic. Its other models (centre-of-mass, charge-neutral, massless
electrons, Hall MHD) are new equations, were not asked for, and were not
examined beyond the reading.

### The note's numbers for the cases that exist

| | column, B0 = 30 G rotating | column, B0 = 160 G axial | formation deck, B0 = 50 G rotating | formation deck, B0 = 60 G bias |
| --- | --- | --- | --- | --- |
| L | 25 mm | 25 mm | 30 mm | 30 mm |
| V_A [m/s] | 6544 | 3.49e4 | 1.091e4 | 1.309e4 |
| tau [s] | 3.821e-6 | 7.163e-7 | 2.751e-6 | 2.292e-6 |
| L/delta_p | 1.098 | 1.098 | 1.317 | 1.317 |
| V_A/c, the speed of light | 2.183e-5 | 1.164e-4 | 3.638e-5 | 4.365e-5 |
| V_A/c, c0 = 3e6 m/s | 2.181e-3 | 1.163e-2 | 3.635e-3 | 4.362e-3 |
| omega_p tau, the speed of light | 5.03e4 | 9431 | 3.622e4 | 3.018e4 |
| omega_p tau, c0 = 3e6 m/s | 503.3 | 94.38 | 362.4 | 302.0 |
| p0 [Pa] | 7.162 | 203.7 | 19.89 | 28.65 |

n0 is 1e20 /m3 throughout, so delta_p is 22.77 mm, and A_e is 5.446e-4 (5.438e-4
in the decks, whose mass ratio is 1836). The formation deck's L is the column
its preamble calls `RAD_PLASMA`; the deck's configuration does not carry it
(section 8).

Read against the note's ladder: L/delta_p is about 1, so these cases are far
from Hall MHD's limit of small delta_p/L, and (V_A/c)^2 with the reduced speed
of light is 1e4 times its true value.

The column at 30 G in the owner's units (B0 the rotating field):

| quantity | value |
| --- | --- |
| speed of light, c0/V_A | 458.5 |
| resistivity, eta/(mu0 V_A L) | 0.2530, a Lundquist number of 3.95 |
| frequency times tau | 3.040 |
| axial field | 5.333 |
| pressure of each fluid | 15.66 |
| energy of each fluid (gamma is 1.01) | 1566 |
| rise time | 0.0262 |
| end of the run | 3.926 |

So the choice of B0 puts the drive at 1 and leaves the plasma at a beta of 31
and the fastest wave at 458. No choice of B0 makes all of them 1: the case has
three fields (rotating, axial, thermal) of different sizes.

## 4. The core's system is the note's, in other units

A configuration says the same physics in the note's units when

| the configuration's | becomes |
| --- | --- |
| mu0 | 1 |
| `mass` of a species | A_a |
| `charge` of a species | Z_a L/delta_p |
| `epsilon0` | (V_A/c0)^2 |
| `c0` | c0/V_A |
| `resistivity` | eta/(mu0 V_A L) |
| lengths, the mesh included | over L |
| times, and one over frequencies | over tau |
| fields of an edge or an antenna | over B0 |
| densities (of mass), pressures | over m_p n0, over p0 |
| `chi`, `gamma`, `gas_gamma`, phases | unchanged |

and the state is read in m_p n0, m_p n0 V_A, p0 for a fluid, V_A B0 for E, B0
for B, B0 for phi and V_A B0 for psi.

`units.py decks` does this to the column and to every shipped two-fluid deck
the core accepts, and compares one right-hand side on a random state, at the
largest difference over the largest value of each of the 18 components:

| | cases | worst, same parts in the note's units | worst, the note's equations | fastest wave |
| --- | --- | --- | --- | --- |
| column (P2, 629 triangles) and 25 decks | 26 | 1.3e-14 | 1.3e-14 | 2.2e-16 |

All 18 components of the right-hand side are nonzero in every case, or the
script stops. The whole table is `evidence/results/decks.txt`.

That the comparison would notice an error was seen by making four
(`evidence/results/mutations.txt`), on the formation deck:

| what was made wrong | same parts | the note's equations |
| --- | --- | --- |
| nothing | 3.8e-15 | 4.1e-15 |
| epsilon0's unit, by a thousandth | 1.9e-4 | 1.9e-4 |
| the resistivity's unit, without L | 5.4e-4 | 5.4e-4 |
| (25) without the 1/A_a on grad p | 3.8e-15 | 1.4e-1 |
| (26) with Z_a/A_a for Z_a | 3.8e-15 | 4.9e+1 |

**What this does not show.** The reference is the core in SI, not the C++
solver. The core's parity with the C++ solver, operator against operator, is
`apollo/verify/parity.py` and was not run here; it is unaffected, since nothing
in `apollo/` changed.

*2026-12-30, N03*: with `problem.build` doing the conversion, 27 cases instead of
26, `vacuum.pin` among them at 2.9e-15; the worst is 1.3e-14 as above
(`evidence/results/build.txt`).
*2026-12-30, N05*: with the reference values that `references.json` declares, the
worst is 1.5e-14 (`evidence/results/references.txt`).

## 5. Number density as the state

The note's state is (n_a, n_a v_a, eps_a); the core's is (rho_a, rho_a v_a,
eps_a) with rho_a = m_a n_a. In the note's units the two differ by A_a in the
first four components of each fluid and not at all in the energy. That is a
constant diagonal change of variables, so the operator, the Lax-Friedrichs
flux, the wave speeds and the limiter all carry over exactly, and section 4's
second column is the measurement.

What the change is in the code:

- `euler.Euler` gets the species' A: the pressure is
  (gamma - 1)(eps - A n v^2/2), the momentum flux has p/A, the sound speed
  sqrt(gamma p/(A n)).
- `LorentzForce`, `Current`, `Charge` lose their charge-to-mass ratio:
  (L/delta_p) Z/A on the momentum, (L/delta_p) Z on the energy and in the
  current and the charge.
- `Resistivity`: the friction is a force on A n v, so the momentum's source is
  it over A.
- `DrivenEdge`'s `density` becomes a number density; `ConductingWall` is
  unchanged, as are `PHMaxwell` and `RMFAntenna`.
- Every initial condition, every frame's component names, and every reader of
  a frame that divides a density by a mass (`verify/column.py`,
  `verify/column_fit.py` among them).
- Parity with the C++ solver goes through the division by A_a. A random state
  for the core is the C++ one over A_a, and the right-hand sides compare the
  same way.

What it gives: densities of both species are 1 where the column is, whatever
the masses. In the column the mass densities are 5.4e-4 and 1e6 in the note's
units, 9.1e-11 and 0.167 in SI. What it does not give is a different answer:
section 7.

## 6. The limiter and the positivity test

This is the purpose the owner named, and the finding is against it.

- `limiter.FRACTION = 1e-3` is a fraction of the density and of the pressure of
  the element's own mean. `limiter.py` says why: "Not a floor in the units of
  a deck: a plasma edge spans decades."
- The refusals (`limiter.inadmissible`, the NaN wave speed of `max_speed`) test
  a sign or finiteness.
- A search of `apollo/core`, `apollo/config` and `apollo/io` for absolute
  numbers found only dimensionless slack on step sizes (1e-9 and 1e-12 of a
  step in `driver.py`).

Measured, on the column's random state with the density of both fluids at one
node of every seventh element at 1e-5 of its value, and the energy at another
at a third (`evidence/results/limiter.txt`):

| | times it acted | elements changed | difference from the SI result |
| --- | --- | --- | --- |
| SI | 180 | 90 of 629 | 0 |
| note's units, mass density | 180 | 90 of 629 | 2.1e-14 |
| note's units, number density | 180 | 90 of 629 | 5.0e-14 |

Where absolute numbers in SI do exist:

- **The decks' floors** (`minDensity`, `minPressure`, `elcMinPressure`,
  `ionMinPressure`). The core does not apply them and says so
  (`problem._differences`, docs/known-issues.md section 26). A normalized
  configuration carries them as fractions of m_p n0 and p0, to no effect.
- **The rules of the verification**, such as the 0.2 G of
  `evidence/column/RULES.md`. They are about a published figure in gauss.
- `column._field` keeps a radius above 1e-12 m.

The owner did not choose the verification's tolerances or the run diagnostics
for this work. They are where a normalized statement would change something a
person reads: v_e/c, n/n0, psi over E and Gauss's residual over n e are
already ratios in `column table`.

## 7. Does a run change?

The column at 30 G (P2, `cfl` 1.5, SSPRK(10,4), the limiter on), from 0 to
0.2 us, once in SI and once with the note's equations and number density, each
choosing its own steps (`evidence/results/run.txt`):

| time [s] | steps, SI | steps, note | dt [s], both | times limited | largest difference over largest value | largest difference of B_z [G] |
| --- | --- | --- | --- | --- | --- | --- |
| 5e-8 | 260 | 260 | 1.923077e-10 | 0, 0 | 1.5e-13 | 1.1e-12 |
| 1e-7 | 260 | 260 | 1.923077e-10 | 0, 0 | 1.3e-13 | 1.4e-12 |
| 1.5e-7 | 260 | 260 | 1.923077e-10 | 0, 0 | 3.3e-13 | 1.8e-12 |
| 2e-7 | 260 | 260 | 1.923077e-10 | 0, 0 | 3.8e-13 | 2.0e-12 |

Each run took 59 s on this container's CPU: the units change no cost.

**Not established:**

- The full 15 us (77,760 steps) was not run both ways. The difference grew by
  a factor of 2.5 over the last 780 steps; what it is after 77,760 is not
  known, and a run that breaks up amplifies round-off without bound.
- Single precision was not tried. The owner did not ask for it, and the core
  refuses anything but float64 (`backend.require_float64`).
- Gradients were not compared. A fitted resistivity of 0.25 in place of 5.2e-5
  ohm m is the same derivative times a constant, and the fit already works in
  each parameter's own size: `apollo/fit/least_squares.py` takes
  `scale = np.abs(at)` when none is given and decomposes the Jacobian with each
  column times that scale (read on 2026-12-28, not run). So a fit gains
  nothing from the note's units either.

*2026-12-30, N04*: the core with `references`, its frames in SI and the run going
on from each, is at most 1.2e-13 from the run in SI over 260 steps, each component
over its largest value in the run. Within the first frame, at 12.5 ns, it is
1.4e-11 of the largest value there; the run in SI from one unit in the last place
off is 9.0e-12 from itself at that frame (`notes/N04.md`).
*2026-12-31, N07*: the whole 15 us was run both ways, in the case that RULES.md
re-ruled on 2026-12-28 (a rise of 1 us, `cfl` 2, so 58,320 steps and not 77,760).
The same steps, the limiter never acting, the wells at most 1.3e-11 G apart, the
state 3.0e-12 apart at the end (`evidence/results/whole-run.txt`). So the
difference grows slowly and stays round-off. The case of 77,760 steps was not run.
*2026-12-30, N07*: gradients were compared: the derivative of the state along the
resistivity, `B_rmf`, the rise time and c0, over 65 steps, is the same with and
without `references` to 4.3e-11 of its size (`notes/N07.md`).
*2026-12-31, N07*: the fit of 001's T404 was made again with `references`, on the
same kind of card: 5.0290e-5 ohm m, 1.5e-17 from the stored value, 2.4e-11 of its
sigma, after the same five evaluations (`evidence/results/fit-with-references.txt`).
A fit gains nothing from the note's units, as said above, and loses nothing.

## 8. What Apollo has that the note does not, and what a deck does not say

Each of these was either measured in section 4 or is a decision for the plan.

- **Resistivity.** The note has no collisions. The core's friction maps with
  eta in units of mu0 V_A L, one over a Lundquist number; measured. The
  Boltzmann constant in the block is read by nothing in the core.
- **The cleaning potentials.** chi and gamma are ratios already; phi is in B0
  and psi in V_A B0; measured.
- **The antenna.** Its radius, width and conductor radius in L, its `epsilon0`
  and `mu0` as in section 4; measured on 24 decks.
- **The driven edge.** Its fields in B0, frequency and rise in tau, the
  reservoir's density and pressure in n0 and p0; measured on the column.
- **Initial conditions are expressions in x and y** with the deck's own
  constants, and cannot be converted by scaling numbers. `units.py` evaluates
  them in SI and divides the result. A configuration written normalized would
  have its own expressions in x/L; a converted one needs either that
  evaluate-then-divide step or a rewrite of the expression.
- **The mesh files are in metres.** `units.py` divides the vertices by L when
  it loads them.
- **A deck does not say n0, B0 or L.** `units.py` takes n0 from the largest
  electron density of the initial state and B0 from the antenna's `B_rmf`.
  The column's radius is a variable of the preamble (`RAD_PLASMA`) that the
  preprocessed deck no longer has; the script used the mesh's radius, 50 mm,
  which gives L/delta_p = 2.196 where the column's 30 mm gives 1.317. The
  comparison does not depend on the choice. A run does not either; what a
  person reads does.
- **The decks' constants.** `Q = 1.6e-19` and `MP = 1.67e-27` against
  1.602176634e-19 and 1.67262192369e-27, so with the note's m_p and e the ions
  have Z = 0.9986 and A = 0.99843. Either the references are made with each
  deck's own constants, and Z and A are 1 with a delta_p 0.1 % off, or with
  the real ones, and the configuration says 0.9986.
- **`antenna/vacuum.pin`** has two fluids that nothing couples to the fields,
  so no block states a mass and the number density is not defined. It is the
  one two-fluid deck of the 26 the core accepts that was not compared.
- **One reference for a scan.** The nine decks of `02-threshold-scan` each
  normalized to their own `B_rmf` have V_A/c0 from 3.6e-4 to 1.1e-2 and a
  different unit of time each. With the 50 G deck's values for all nine, the
  drive is 0.1 to 3 and everything else is the same number in every deck.
- **Frames** hold their configuration. A frame of a normalized run reads back
  in SI only if that configuration holds the reference values.

*2026-12-30, N03 and N05*: with the mass density as the state `vacuum.pin` needs no
mass and is compared like the others. With the declared L of 30 mm L/delta_p is
1.3167 in every deck, where the mesh's radius gave 2.196 (2.635 for the gap's), and
with each deck's own constants Z and A of its ions are 1 to 1e-12.

## 9. What the done criterion needs

"Every two-fluid deck the converter accepts yields a normalized configuration
whose right-hand side matches the SI one, and frames read back in SI":

- `units.py decks` is that comparison for 25 of 26 decks, as a measurement
  outside the package. As a task it becomes a module of `apollo/verify` and a
  test with a tolerance, with the mutations of section 4.
- The schema has no place for reference values or for a statement of units;
  the converter has no way to be given them; the frames have no reader that
  returns SI. Those three are the work that is certain.
- `vacuum.pin` needs a rule: refused, or given masses.

## 10. The decision this analysis puts to the owner

The owner chose number density as the state and conditioning as the purpose.
The measurements say the two are not connected: the thresholds are ratios, and
neither the units nor the state changes a result in double precision.

Three ways to go on, in rising cost:

1. **Units at the edges, the core's parts as they are.** Reference values in
   the schema, the conversion of section 4 on input, frames that say their
   units and read back in SI, the deck comparison as a test. The core computes
   in the note's units with mass density. This meets the done criterion. It
   touches `apollo/config` and `apollo/io` and no physics part, so it does not
   wait for anything Milestone 4 has open in `twofluid.py`.
2. **The same, and number density as the state.** Adds section 5: the fluid
   parts replaced, initial conditions, component names, every reader, and
   parity through A_a. It buys densities of 1 for both species and equations
   that read as the note's. It changes no number.
3. **The same, and the note's other models.** Not asked for.

The constitution's first principle is that value is shown before it is
adopted. For the first way the value is the done criterion itself. For the
second, this analysis could show none that can be measured; its value is
readability and the match with the note. The recommendation is the first way
now, and the second as its own decision once there is a use that needs it:
single precision, or a model from the note's ladder, both of which do need the
note's variables.

Questions the plan needs answered, whichever way:

- L of a deck, and where a deck's reference values are written.
- The note's constants or each deck's own.
- Whether a normalized run's frames are written normalized or in SI.
- What becomes of `vacuum.pin`.

## 11. The verdict, after the implementation

Added on 2026-12-31, after the gate of this specification was accepted. The
numbers are those of `tasks.md`'s "Reviewed" sections and of
`evidence/results/`; nothing here was measured anew. `implementation.md`
beside this file says what was built.

**It is correct and it changes no result.** Over the column and the 26
two-fluid decks the core accepts, one right-hand side with `references` is
within 1.5e-14 of the one in SI. The column's whole run of 58,320 steps ends
with its wells 1.3e-11 G apart. T404's fit gives the stored resistivity to 13
digits, 2.4e-11 of its sigma away.

**What is gained** is none of it numerical:

- A case is stated by its dimensionless numbers, and one command prints them
  (`python3 -m apollo.config.units FILE`). For the formation deck: L/delta_p
  1.317, V_A/c0 3.638e-3, omega_p tau 361.9, a Lundquist number of 82.3.
- The reduced speed of light is one declared number. epsilon0 in these units
  is (V_A/c0)^2, 1e4 times what the true speed of light gives in every case
  here.
- A scan has one set of units: the nine decks of `02-threshold-scan` differ in
  the drive alone, 0.1 to 3 of the 50 G deck's.
- The note's reduced models are written in these units. None is built.

**What is not gained.**

- Accuracy, or speed: the steps are the same size and a run costs the same.
- The purpose first named, section 6: the limiter's and the positivity test's
  thresholds were ratios already.
- A state of order one, section 3: with B0 the rotating field the column's
  pressure is 15.7, its energy 1566 and its speed of light 458.

**What got worse.**

- Two systems of units are in the code. With `references` a problem's mesh,
  operator and state are normalized and its frames and parameters are in SI.
  Whoever reads frames has to build the problem with `problem.in_si`. The plan
  had this wrong once (`tasks.md`, the review of N01 to N03), and a test was
  missing once (the review of N07).
- A deck and the configuration kept beside it are not computed in the same
  units: `X.pin` gets its folder's `references`, `X.json` stays in SI because
  specification 001 records its hash. Neither resumes a run of the other, and
  a formation run made from the `.pin` is refused by
  `apollo.verify.formation compare`.
- Two defects appear where this meets Milestone 5 of specification 001, and
  are not settled: a sweep of a configuration with `references` has rows in
  the references' units under the names of SI, and `parameters.written` puts
  a value in SI into a configuration written normalized
  (`gates/G4/review/merge-002/README.md` on
  `claude/confident-ptolemy-3rpz92`).

**Whether it should be the standard.** Not now. As the default it would put
every reader of frames, the sweep and the hashes that specification 001
records on the path with two systems of units, for no measured gain. It is an
option, off unless a configuration has `references`. The time to ask again is
when something needs these units: a model of the note's ladder, or single
precision.

**It does not remove the stiffness that the speed of light brings.** A change
of units cannot: stiffness is a ratio of speeds and of frequencies, and a
ratio has no units.

- The step is the same. The column took steps of 1.923077e-10 s in SI and
  with `references` (section 7), and its fastest wave is 458 V_A in both.
- What bounds the step is what it was: the light wave across a cell, and the
  plasma and cyclotron frequencies in the sources. The reduced `c0` is still
  what makes a run affordable, with what it does to a run
  (docs/known-issues.md, sections 19, 22 and 23).
- What the units do is make the stiffness plain to read: it is the (V_A/c)^2
  before dE/dt in (23), and omega_p tau, 503 for the column at 30 G.

Removing it takes other equations or another way of stepping, and neither was
in scope or measured:

- The note's limits. omega_p tau to infinity takes the light wave and the
  plasma oscillation out (the charge-neutral model, its section 2.1); with
  massless electrons as well that is Hall MHD (2.3), whose whistler wave has a
  stiffness of its own, a step that goes as the square of the cell.
- The stiff terms stepped implicitly in the model as it is.
