# Proposal: an edge for STX. For the reviewer; nothing here is built or run

T405 stopped because T404's edge is sound for 1.75 us of the 200 wanted (`notes/T405.md`). This
asks for a change to the plan, tier 1. Its reasons are in `LITERATURE.md`; its numbers are
printed by `edge.py` and kept in `gates/G4/results/T405/edge.json`.

## What is asked for

**1. The field: hold the tangential field at the wall, not the normal one.** With coils far outside,
the field at the wall is twice the vacuum's less what crosses the wall. A column of 60 to
130 uohm m gives 49.2 to 48.8 G for the 25 G of the coils, so 2 B_vacuum(t) is right to 3 % and
hardly depends on what is fitted. T404's edge, given the same 25 G, would make 740 to 1,090 G.
B_vacuum(t) is the measured black trace of Fig. 5.6 (p. 88), digitized twice. The probe at 19.2 cm
stays a datum. The axial field at the wall is the measured one, against time.
*It holds only while the plasma keeps the field out.* Each frame reports the normal field at the
wall over 2 B_vacuum; above 0.05 the run no longer counts, and the full relation, which needs
the wall's first harmonic and so a boundary that sees the whole wall, is a further request.

**2. The wall: closed to both fluids.** Neither is held at a density, so the column cannot charge up
through the edge and the plasma may leave the wall.

**3. A supply of plasma where it runs thin.** Pairs, an electron and an ion at the same place and
rate, at the start's temperatures and at rest, wherever the ions fall below n_min:
S = (n_min - n_i)/tau. It stands for the thesis's minimum density and for ionization at once. It is
an addition to the model with two numbers of its own, and says so in every result.
n_min = 4.8e17 1/m3 is the most the probe could have missed, 0.12 of the later peak of 4e18;
tau is a tenth of a period. Neither is tuned.

**4. c0 = 2e7 m/s, twice the opening's.** At n_min a sheet of 50 G carried by inertia alone moves the
electrons at 6.7e6 m/s: 0.67 of the present c0, 0.34 of the new. Resistivity thickens the sheet and
lowers it; the opening's 0.3 wall had 0.17 at 30 G. The bar is 0.3, so this may still be too
little, and step 4 says so. It doubles the cost.

Nothing in the contract of a boundary changes. It adds one kind of boundary, one source and an
amplitude read from a table.

## What the supply does to the fit

It can take the place of the resistivity: more plasma screens more, and so does a lower
resistivity. So the fit is made at n_min and at half and twice it (at half the electrons
go 1.4 times faster, and that one may not be sound). **If the fitted value moves by more
than its uncertainty, the result is a curve of resistivity against n_min and not a number**, and
T405's acceptance would have to say that this counts. The supply also makes the density rise;
its rate is reported beside the eightfold rise the thesis shows from 110 to 160 us, and not fitted.

## The steps, each with its bar, on this CPU and at no cost

| step | what | bar |
| --- | --- | --- |
| 1 | the new edge on a column of fixed conductivity, against the closed form | 0.02, as T404 |
| 2 | mutation: hold the normal field instead | step 1 fails |
| 3 | the supply alone in a uniform box | both fluids gain the same number, to round-off |
| 4 | STX, nothing fitted, to 5 us | sound by `RULES.md`, past the 1.73 periods (4.94 us) of the formation deck |
| 5 | the same to 20 us | sound, and the normal field at the wall under 0.05 |

The opening took 5.5 minutes for a quarter microsecond with two runs side by side; at twice the
steps, step 4 is about 4 hours and step 5 about 15. **At most two tries at step 4**: each is one
setup written down before it runs. If both fail, T405 closes without a fit, and that is its result.

## What a fit would then cost, on an L4 at $0.80 an hour, 10 mm cells

| window | the fit | with P3 and half the side beside it |
| --- | --- | --- |
| 100 to 140 us | 15 h, $12 | 27 h, $22 |
| 100 to 300 us | 73 h, $58 | 137 h, $109 |

The fits at two more n_min would triple the first column. No hours are asked for until step 5 holds.

## What stays wrong

No axial flow, which the thesis thinks screens the field; no shrinking along the axis, which
is where the published model's density came from; one resistivity where TCS needed two. The
second kind, edge and inside, is proposed as a variation after the fit and not as a second
fitted number. A value near 112 would therefore agree with a model that differs from this one
in its supply, and is not by itself a confirmation.

## What the reviewer is asked

1. Is the edge of 1 and 2 accepted, with 0.05 as the bar on the normal field?
2. Is a supply of plasma allowed in T405, with n_min and tau as given?
3. Does a curve of resistivity against n_min count as T405's result?
4. Is c0 = 2e7 m/s accepted, and the two tries at step 4?

**The alternatives.** Close T405 now, unfitted, with the opening as its result: sound, and it
costs nothing. Or mesh the vacuum out to the coils at 33.5 cm: about 2.7 times the area, and it
needs a region with fields and no fluid, which the core does not have; not recommended.
