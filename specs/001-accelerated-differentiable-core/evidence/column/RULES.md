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
