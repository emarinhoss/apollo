# T405's opening: what its runs are held to

Written on 2026-12-29 before the runs it governs. Nothing here is fitted, and nothing is
chosen from how close a run comes to the thesis's figures.

**The drive.** The probe's azimuthal field at the wall is about 50 G where the coils alone
make 25 (p. 88 and its text on p. 86): the plasma keeps the field out and doubles it at its
edge, all through 100 to 300 us. T404's edge holds the normal field at the wall, whatever the
plasma answers. Given 25 G it would make a tangential field R sqrt(omega mu0/eta) = 30 times
that before the field gets in, 740 G. So its amplitude is not the coils' 25 G. The runs take
3.3 G, which aims at 50 G at the wall: the trial before this (10 G, rising over 2 us) had
15.7 G there at 0.5 us, when 1.04 G was applied, a ratio of 15. That ratio depends on the
resistivity to be fitted, so an edge of this kind does not stand for distant coils in a fit.

**The start.** The field rises over 5 us. The experiment takes about 40; 5 us is a choice that
reaches the full amplitude within what a CPU can run, 1.75 periods, and the runs go to 8 us,
2.8 periods, past the 1.73 at which the formation deck fails.

**The density at the wall**, the unknown the task asks about. Two runs side by side: 0.05 of
the peak, thin as the probe has it (it could not tell less than 0.12 from none), and 0.3.
A current sheet of 50 G is 4 kA/m; in one centimetre at 0.05 of the peak density it takes
electrons at about 1.8 times the c0 of 1e7 m/s, and at 0.3 of it 0.3 c0. So the thin wall is
expected to fail and the other to be at the reviewer's limit. P2, cells of 10 mm, cfl 1.5.

**Sound** means, at every frame: the limiter at 0, no step refused, the electrons at 0.3 c0 or
under, their density above half of the least at the start and under 1.5 of the peak, and
Gauss's law off by less than 0.3 of n e at the peak density. A run is sound as far as the last
frame before one of these fails, and the report leads with that time.

## Added at 03:43 UTC, the runs' verdicts known: is it the mesh?

By the rule above the thin wall is sound to 0.75 us and the other to 1.75 us. In both the
limiter acts on the ions, in the cells at the wall: the edge holds the electrons' density
there and lets no ion across, the ions leave the wall inward, and their density at it goes to
nothing. The thin run was stopped by hand in its sixth frame, which it had been refused and was
doing over with smaller steps for 1 h 50 min; its verdict does not depend on that frame.

Before its two runs: the 0.3 wall again to 2.5 us, all else the same, with cells of 14 mm and
of 7 mm. The mesh is the cause if the time to which the run is sound, or the time at which the
ions' least density passes half of its start, moves later by more than one frame (0.25 us) from
10 to 7 mm. If neither does, the edge is the cause and refining does not buy a window.

**What came of it** (06:02 UTC). All three meshes are sound to 1.75 us and the limiter acts first
in the frame that ends at 2.00. The ions' least density passes half of its start in the frame
that ends at 1.75 us on all three; between frames, by a straight line, at 1.56, 1.64 and 1.55 us
on 14, 10 and 7 mm. By the rule the edge is the cause and refining buys no window. What the
rule does not cover: no mesh here resolves the Debye length at the wall (0.13, 0.18 and 0.26
of a cell), and no run has yet changed the edge, so the cause is by exclusion.
