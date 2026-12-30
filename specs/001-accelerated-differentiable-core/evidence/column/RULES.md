# T404: what is chosen, and how, before the runs it governs

Written on 2026-12-27, before any run that chooses a step or fits anything. What had
been seen by then is at the end.

**The time step.** The `cfl` is the largest of 1, 1.5, 2 and 3 for which the well of
the 30 G case, at every frame to 4 us, is within 0.2 G of its value at half that
`cfl`, with no refused frame and the limiter's count at 0. 0.2 G is a tenth of the
2 G by which the two digitizations differ. It uses the core's agreement with itself
and nothing of the published curve or of the reference model.

**The mesh.** P2 on triangles of 2.5 mm, 629 of them. Its error is not chosen but
measured: the fitted run is made again at P3 on the same mesh, the difference of the
wells goes through the Jacobian as a shift of the fitted value, and that shift is a
part of the stated uncertainty.

**The data.** Fig. 4 at 0.5, 1.0, ..., 15.0 us, the mean of the two digitizations.
The sigma of a point: 2 G for the zero of the axis and the width of the line, and
0.1 us times the slope of the curve there for the zero of time, added as squares.

**What is fitted**: the resistivity alone, everything else as `column.configuration`
has it, the field switched on over 0.1 us, since the report says "suddenly applied".
Each digitization is fitted by itself as well; half their difference is a part of the
uncertainty. (*Changed the same day, before any fit: that is one linear step from the
fit to the mean, with its Jacobian, and no runs of its own. The two are 1 G either
side of the mean; as searches they would have been a third of the whole cost.*) If chi2 per degree of freedom is above 1 the residuals are not noise,
and the interval is widened by its square root and called that.

**The ions** are a million protons heavy. (*Changed the same day, before any fit: they
were a thousand. The run of the 30 G case showed those moving: at 5 us the density of
both fluids was 1.20 at 19 mm and 0.8 at the edge, the same at P2 and P3, and the well
6 % behind the model whose ions stand still.*)

**What each run says of itself.** (*Added on 2026-12-27 at the reviewer's request, before
any fit.*) Beside every fitted number, for every run behind it and at every frame: the
limiter's count, what Gauss's law is off by over n e, and the electrons' least and
greatest density. And the derivative the fit used is held against a difference over all
77,760 steps, by one run at a resistivity a thousandth higher with the same steps.

**What is varied afterwards, one at a time, at the fitted value**: the ions' mass (the
proton's, and 100 of them), the electrons' mass (half), the speed of light (6e6 m/s),
the temperature (14 eV); and, sixth and not in `tasks.md`, the time over which the
field rises (1 us). For each, by how much it moves the well and the fitted value.

**The prediction**: 160 G to 4.2 us with the fitted resistivity and nothing else
changed, against Fig. 5 with the same rule for its sigma.

**What had been seen.** The core to 4 us at a `cfl` of 1.5 on this mesh and to 1.5 us
at P3; the report's model by `verify/hall_column.py` at 3.5e-5, 5.2e-5 and 7e-5 ohm m;
and that with 5.2e-5 that model ends at 225 G where the figure has 227, climbs some
0.35 us before the figure does when the field is switched on at once, and follows the
figure to 3.3 G rms when the field takes 1 us to rise. The last is why the rise is on
the list of what is varied, and why it is not fitted.

**The prediction as ruled fails, and what is run beside it.** (*Added on 2026-12-27 after
the fit, before the run it governs.*) At 160 G with everything as at 30 G the electrons
reach the speed of light by 0.1 us, the density goes from 0.4 to 3.5 of the column's, and
the run breaks up at 0.9 us (`hundred-and-sixty-as-ruled.json`). That is recorded as a
failed prediction. The pressure of the field is 102 Pa there and the plasma's 112; what
holds the electrons against it is a charge separation of eps0 E/(n e), and eps0 is
1/(mu0 c0^2): it goes as (B/c0)^2, and the electrons' speed over c0 as B/c0. So one more
run is made with the speed of light raised in the proportion of the fields, to
3e6 x 160/30 = 1.6e7 m/s, which leaves both ratios as they were in the fitted case. The
resistivity stays the fitted one and nothing is chosen from Fig. 5. The report's model
has no speed of light. Whether that counts as the prediction is the owner's to say.

*What came of it: that run broke up too, sooner (`hundred-and-sixty-light-raised.json`).
The reading above was wrong, and `notes/T404.md` says what the frames show instead.*

## Re-ruled on 2026-12-28, before any further run

The reviewer's rulings after the first fit (`notes/T404.md`), accepted by the owner. Where
they differ from what stands above, these hold. The files of the first round stay in
`gates/G4/results/T404/fit/`; the second goes to `gates/G4/results/T404/fit-1us/`.

**How the fitted value is read.** *Settled after the first fit.* The report prints its
penetration parameter as 1.7, two figures, and the resistivity goes as its square:
5.1605e-5 ohm m (`evidence/calibration/results/penetration.json`) stands for anything from
4.86e-5 to 5.47e-5. The fitted value agrees if it is in that interval. Its distances from
5.2e-5 and from 5.1605e-5 in its own sigmas are given beside it.

**The rise is 1 us, at both amplitudes.** Two reasons, neither from Fig. 5. The model
cannot make the sudden start at 160 G: the flux is held at the edge while the plasma keeps
it out, the field there is the applied one times the radius over the layer's depth, and
the current that takes asks the electrons for more than the speed of light. And Fig. 4
asks for it: at the first fitted value a rise of 1 us leaves chi2 51.5 of 30 points where
0.1 us leaves 372.8. The rise is still not fitted: 1 us is the one other value that was
named above. 1.5 us is a variation, at the fitted value, reported like the others.

**The time step** is chosen again by the same rule with this rise.

**The mesh's part of the uncertainty** comes from two runs at the fitted value, P3 on the
2.5 mm triangles and P2 on triangles of 1.25 mm. Each difference from the fitted run goes
through the Jacobian as before; the larger of the two is the part. If the two differ from
each other by less than half of the larger the mesh is called converged, and otherwise not.
The value itself is not corrected for them.

**The prediction** is made at P2 and at P3, with everything as in the fit. The reviewer,
before the runs of it here, holds it to: the run finishes with the limiter at 0 and no step
refused; half height within 0.2 us of the figure's; the mean of 2.5 to 4.2 us within 5 % of
the figure's; the largest difference over 2.1 to 4.2 us under 32 G. The range of the
electrons' density and what Gauss's law is off by are given by frame beside it.

**The mutation is made at 15 G**, in place of 160 G, since a column at 160 G cannot be
relied on to reach 15 us. It is seen when the runs behind it are sound (the limiter at 0,
nothing refused) and the comparison fails: the value it gives, or the last it tried if it
does not converge, is outside 4.86e-5 to 5.47e-5 and more than five of the real fit's
sigmas from the real fit. A fit without a value because a run broke up does not count.
(*Withdrawn on 2026-12-30, at Gate G4:* "or the last it tried if it does not converge". A
search that did not converge has no value to compare, whatever kind of search it was, and
does not count. No stored result had counted by the clause.)

**What had been seen before this.** The first round. And the reviewer's run at 160 G with
the 1 us rise to 4.2 us, at 5.0747e-5 ohm m, a cfl of 1, P2: limiter 0, nothing refused, electrons at
0.32 c0 at most; 16.1 G rms from Fig. 5 over the 42 points and 45.8 G at most, at 1.2 us;
half height at 1.41 us against 1.35; greatest well 352 G against 334; over 2.1 to 4.2 us
4.5 G rms and 8.3 G at most; the mean of 2.5 to 4.2 us 312.4 G against 315.5; density 0.88
to 1.18 at 2.1 us, 0.73 to 1.52 at 3.1 us, 0.43 to 2.10 at 4.0 us, where Gauss's law is off
by 0.98 n e. So the prediction is no longer blind.

**The mutation's search is made on a CPU, by runs alone.** (*Added on 2026-12-28 after the
second round, before the runs it governs.*) On the L4 the fit at 15 G was cut at 110
minutes with no value written. The same sum of squares, on the same column at the same
order, mesh and cfl, is now made small by secant steps: runs at 1.2e-5 and 0.9e-5 ohm m,
near where a coarse column (P1, 5 mm: chi2 7,270 at 1.2e-5, 36,669 at 2.5e-5) was heading,
and from then on each step's slope is the difference of the last two runs. It has
converged when a step is less than the sigma of the value, chi2 per degree of freedom not
counted. Since it starts away from the real fit it counts only if it converges; the other
conditions stand.

**What that search gave** (*added on 2026-12-28, after its eight runs*). It did not converge,
so by the paragraph above it does not count and the mutation is not seen. Its runs are sound
and are in `fifteen-tried.json`, written by `tried.py`: chi2 falls to 62,226 at 1.99e-5 ohm m
and rises on both sides, from 1.2e-5 to 3.72e-5. The secant steps fail because no resistivity
brings 15 G near the figure: a slope taken between two runs is then no guide to the lowest
sum of squares. The coarse column's chi2 quoted above were a poor guide too: 7,270 at 1.2e-5
where this mesh gives 75,312. Why they differ so much was not looked into.

**The search at 15 G is made again by bracketing.** (*Added on 2026-12-28, approved by the
owner, after the eight runs above and before any further one: it is written knowing that the
least lies near 2e-5 ohm m.*) `column_fit bracket`, on the same column, order, mesh and cfl,
from the same sum of squares. The eight runs are its start. A parabola of chi2 in the
logarithm of the resistivity through the lowest run and the two beside it says where the
least is; two runs are made a factor 1.1 to either side of it. From then on a parabola is
fitted to all runs within a factor 1.25 of the lowest, and a run is made at its least, again
and again. It has converged when the least has moved by less than a sigma from where the last
run was made, with runs on both sides of the lowest within that factor; sigma is the
value's, from the slope between the outermost of those runs, chi2 per degree of freedom not
counted. At most six runs are added. It counts only if it converges, and then on the conditions
already ruled: every run behind it, the eight included, sound; the value outside 4.86e-5 to
5.47e-5 and more than five of the real fit's sigmas from it. If it does not converge the
mutation is not seen, and no third search is made without the reviewer.

**What the bracketing gave** (*added on 2026-12-29*). Converged after three runs, at 1.872e-5,
2.265e-5 and 2.036e-5: 2.036e-5 +- 0.037e-5 ohm m, chi2 62,205. The mutation is seen.
